//! Solstrale at work on one scene, on threads of its own.
//!
//! Solstrale's `ray_trace` blocks and sends word of each batch. It builds a renderer for one
//! size and one count of samples, cannot rest in the middle of a picture, and takes a new
//! camera between two batches. So a [`Job`] is a scene and its settings, and outlives the
//! requests for its pictures: it builds Solstrale's tree, which is the slow part, once, and
//! hands every camera after that to the renderer at work on it.
//!
//! Where whoever asks has no other picture (a request that is `live`) and a sample of the
//! picture as set would hold a drag up, a second, smaller renderer on the same tree is what
//! follows the camera ([`Which`]).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use solstrale::camera::CameraConfig;
use solstrale::geo::vec3::Vec3;
use solstrale::hittable::Hittables;
use solstrale::post::{DenoisePostProcessor, PostProcessors};
use solstrale::renderer::{RenderConfig, RenderProgress};

use crate::gpu;
use crate::world::{Lens, Shape, Stage};

/// How long a camera is let be before the picture as set is begun beside a quick one: longer
/// than the gap between two moves of a drag.
const STILL: Duration = Duration::from_millis(150);
/// What a sample of the picture that follows the camera may take. m00d draws on the same GPU,
/// so this is what a drag gives up of each frame.
const QUICK: Duration = Duration::from_millis(6);
/// The samples of a quick picture, and the smallest it is made: one pixel in so many each way.
/// It is on show from a move of the camera until the picture as set has a batch through the
/// camera where it was left, a fifth of a second after, so more samples than it gets through in
/// that are never seen.
const QUICK_SAMPLES: u32 = 16;
const QUICK_SMALLEST: u32 = 4;
/// What a sample of a pixel is taken to cost, in seconds, before any has been timed: what it
/// does on an M1 Max in a scene of glass, metal and wax, 13 ms for a 768 square.
pub const COST: f64 = 2.2e-8;

/// What a picture is made with besides the scene and the camera.
#[derive(Clone, Debug, PartialEq)]
pub struct Setup {
    pub size: (u32, u32),
    pub samples: u32,
    pub bounces: u32,
    pub denoise: bool,
    /// What the sky gives out.
    pub sky: [f64; 3],
}

/// A scene's tree, which the first job that needs it builds and others share.
pub struct Site {
    /// The scene but for its camera and its sky.
    pub key: String,
    shape: Shape,
    built: OnceLock<Result<Hittables, String>>,
}

impl Site {
    pub fn new(key: String, shape: Shape) -> Self {
        Self { key, shape, built: OnceLock::new() }
    }

    fn world(&self) -> Result<&Hittables, String> {
        let build = || {
            let built =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.shape.build()));
            built.unwrap_or_else(|_| Err("its tree could not be built".to_owned()))
        };
        self.built.get_or_init(build).as_ref().map_err(String::clone)
    }
}

/// What a job is begun with, which is also what tells it from another.
#[derive(Clone)]
pub struct Brief {
    pub site: Arc<Site>,
    pub stage: Stage,
    pub setup: Setup,
    /// Whether whoever asks has no other picture, and wants a first one at once.
    pub live: bool,
    /// Whether the scene is a coarser stand-in for one still being changed.
    pub draft: bool,
}

/// How many times smaller each way the quick picture is, for a picture of `size` whose sample
/// of a pixel takes `cost` seconds: 1 for none, where the picture as set is quick enough
/// itself. `before` is what the job before had, and a job after one with a quick picture goes
/// without only where it is well inside the time: a scene about at it would have one at every
/// other change.
pub fn quick_scale(cost: f64, size: (u32, u32), before: u32) -> u32 {
    let sample = cost * f64::from(size.0) * f64::from(size.1);
    let most = QUICK.as_secs_f64();
    let scale = (1..QUICK_SMALLEST)
        .find(|scale| sample / f64::from(scale * scale) <= most)
        .unwrap_or(QUICK_SMALLEST);
    if scale == 1 && before > 1 && sample > most * 0.7 { 2 } else { scale }
}

/// A job's renderers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Which {
    /// A smaller picture of a few samples, which is given every move of the camera as it comes
    /// and stands in for the other while that has none of the camera as it is.
    Quick,
    /// The picture as it is set. Alone it follows the camera itself. With a quick one beside
    /// it, a move of the camera stops it, and it is begun again when the camera has been let
    /// be.
    Fine,
}

/// What the threads send back.
enum Word {
    /// So much of a renderer's picture through the camera of this number is in the buffer,
    /// from 0 to 1, and a sample of a pixel has been seen to take `cost` seconds.
    Progress { which: Which, camera: u64, progress: f64, light: Light, cost: Option<f64> },
    /// What was asked of a renderer's buffer is in the computer's memory, or could not be.
    Read { which: Which, done: bool },
    /// The threads are over, with what went wrong if they were not told to stop.
    Over(Option<String>),
}

/// Solstrale's picture so far, on the GPU.
struct Light {
    buffer: wgpu::Buffer,
    device: wgpu::Device,
    queue: wgpu::Queue,
}

/// What is wanted of a renderer: the picture through this camera, which has a number, or for
/// now none.
struct Order {
    camera: Option<(u64, Lens)>,
    /// The number of the camera Solstrale was given last.
    sent: u64,
    /// The number of the last camera a batch has been heard of. The next is not given before
    /// then, so there is one on its way at the most, and the first batch after it is its own.
    /// See [`attributed`].
    heard: u64,
    quit: bool,
}

struct Desk {
    order: Mutex<Order>,
    changed: Condvar,
}

impl Desk {
    fn order(&self) -> MutexGuard<'_, Order> {
        self.order.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wait<'a>(&self, order: MutexGuard<'a, Order>) -> MutexGuard<'a, Order> {
        self.changed.wait(order).unwrap_or_else(PoisonError::into_inner)
    }

    fn ask(&self, camera: Option<(u64, Lens)>) {
        self.order().camera = camera;
        self.changed.notify_all();
    }

    fn quit(&self) {
        self.order().quit = true;
        self.changed.notify_all();
    }
}

/// One of a job's renderers as its thread has it.
struct Lane {
    which: Which,
    /// The job's setup with this renderer's size and samples.
    setup: Setup,
    /// Whether it follows the camera, and is not stopped by its moves.
    follows: bool,
    first_batch: u32,
    desk: Arc<Desk>,
}

/// One of a job's renderers as the job has it.
struct View {
    which: Which,
    follows: bool,
    size: (u32, u32),
    desk: Arc<Desk>,
    /// Since when a camera has been waiting to be given to a renderer that does not follow it.
    held: Option<Instant>,
    /// Solstrale's picture so far, the number of the camera it is through and how far it has
    /// got, and whether that is news since it was last read.
    light: Option<Light>,
    shown: u64,
    progress: f64,
    fresh: bool,
    /// Where it is read to, a buffer the computer can look into. It is looked into from when a
    /// read is done until the next.
    staging: Option<wgpu::Buffer>,
    /// The read under way: of the picture through which camera, and how far it had got.
    reading: Option<(u64, f64)>,
    /// What `staging` holds, as `reading` said it.
    held_light: Option<(u64, f64)>,
}

impl View {
    /// Whether the picture it has is through the camera of this number.
    fn current(&self, number: u64) -> bool {
        self.light.is_some() && self.shown == number
    }

    /// Whether its picture through the camera of this number is whole.
    fn finished(&self, number: u64) -> bool {
        self.held.is_none() && self.current(number) && self.progress >= 1.0
    }

    /// Has the picture as it is brought into the computer's memory. It is copied on the GPU in
    /// between two batches and nothing waits for it: [`Word::Read`] says when it is there.
    fn read(&mut self, words: &Sender<Word>) {
        let Some(light) = self.light.as_ref().filter(|_| self.fresh && self.reading.is_none())
        else {
            return;
        };
        if self.held_light.take().is_some()
            && let Some(staging) = &self.staging
        {
            staging.unmap();
        }
        let len = light.buffer.size();
        let staging = self.staging.get_or_insert_with(|| {
            light.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("picture"),
                size: len,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let mut encoder = light.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&light.buffer, 0, staging, 0, len);
        light.queue.submit([encoder.finish()]);
        let (words, which) = (words.clone(), self.which);
        staging.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            let _ = words.send(Word::Read { which, done: result.is_ok() });
        });
        self.fresh = false;
        self.reading = Some((self.shown, self.progress));
    }
}

/// A picture to give out, in the computer's memory.
pub struct Picture<'a> {
    pub which: Which,
    pub size: (u32, u32),
    /// The number of the camera it is through, and how far it has got, from 0 to 1.
    pub camera: u64,
    pub progress: f64,
    /// Whether it is the last through that camera.
    pub whole: bool,
    staging: &'a wgpu::Buffer,
}

impl Picture<'_> {
    pub fn look_at(&self, look: impl FnOnce(&[[f32; 4]])) -> Result<(), String> {
        let bytes = self.staging.slice(..).get_mapped_range().map_err(|error| error.to_string())?;
        look(bytemuck::cast_slice(&bytes));
        Ok(())
    }
}

/// How far a job has got, for the node's status.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Got {
    /// There is no picture yet.
    Nothing,
    /// The quick one, so many times smaller each way than the picture as set.
    Small(u32),
    /// So much of the picture as set, from 0 to 1.
    Part(f64),
}

/// What there is to see, for the node's header.
pub fn status(draft: bool, got: Got, samples: u32) -> String {
    let said = match got {
        Got::Nothing => return "Building the scene".to_owned(),
        Got::Small(scale) => format!("1/{scale} size"),
        Got::Part(part) if part >= 1.0 => format!("{samples} samples"),
        Got::Part(part) => {
            let done = (part.min(0.999) * f64::from(samples)).round() as u32;
            format!("{done} / {samples} samples")
        }
    };
    match (draft, got) {
        (true, _) => format!("Draft mesh, {said}"),
        (false, Got::Small(_)) => format!("Draft, {said}"),
        (false, _) => said,
    }
}

/// A scene's pictures under way: one after another, as the camera moves.
pub struct Job {
    brief: Brief,
    /// How many times smaller each way the quick picture is. 1 where there is none.
    scale: u32,
    words: Receiver<Word>,
    /// For what is asked to be read.
    word: Sender<Word>,
    views: Vec<View>,
    /// The camera as it is now, and its number: the one ordered last, or held to be.
    lens: Lens,
    number: u64,
    /// What a sample of a pixel was last seen to take, in seconds.
    cost: Option<f64>,
    /// Whether it was told to leave off, before it was done.
    resting: bool,
    failed: Option<String>,
}

impl Drop for Job {
    fn drop(&mut self) {
        for view in &self.views {
            view.desk.quit();
        }
    }
}

impl Job {
    /// Begins on the scene through `lens`, with a quick renderer `scale` times smaller each way
    /// where that is more than 1.
    pub fn start(brief: Brief, lens: Lens, scale: u32) -> Result<Self, String> {
        let setup = &brief.setup;
        let mut wanted = Vec::with_capacity(2);
        if scale > 1 {
            // A few samples of a small picture, with nothing done to them after: it is on show
            // for a moment.
            let size = (setup.size.0.div_ceil(scale), setup.size.1.div_ceil(scale));
            let samples = setup.samples.min(QUICK_SAMPLES);
            wanted.push((
                Which::Quick,
                true,
                Setup { size, samples, denoise: false, ..setup.clone() },
            ));
        }
        // A draft is gone before the picture as set would be worth beginning.
        if scale == 1 || !brief.draft {
            wanted.push((Which::Fine, scale == 1, setup.clone()));
        }
        let mut views = Vec::with_capacity(wanted.len());
        let mut lanes = Vec::with_capacity(wanted.len());
        for (which, follows, setup) in wanted {
            let order = Order { camera: Some((1, lens)), sent: 0, heard: 0, quit: false };
            let desk = Arc::new(Desk { order: Mutex::new(order), changed: Condvar::new() });
            views.push(View {
                which,
                follows,
                size: setup.size,
                desk: Arc::clone(&desk),
                held: None,
                light: None,
                shown: 0,
                progress: 0.0,
                fresh: false,
                staging: None,
                reading: None,
                held_light: None,
            });
            let first_batch = if brief.live { 1 } else { 4 };
            lanes.push(Lane { which, setup, follows, first_batch, desk });
        }
        let (word, words) = channel();
        let (site, stage, send) = (Arc::clone(&brief.site), brief.stage, word.clone());
        std::thread::Builder::new()
            .name("solstrale".to_owned())
            .spawn(move || {
                let over = run(&site, &stage, &lanes, &send).err();
                let _ = send.send(Word::Over(over));
            })
            .map_err(|error| format!("could not start: {error}"))?;
        Ok(Self {
            brief,
            scale,
            words,
            word,
            views,
            lens,
            number: 1,
            cost: None,
            resting: false,
            failed: None,
        })
    }

    pub fn brief(&self) -> &Brief {
        &self.brief
    }

    pub fn scale(&self) -> u32 {
        self.scale
    }

    pub fn cost(&self) -> Option<f64> {
        self.cost
    }

    pub fn failed(&self) -> Option<&str> {
        self.failed.as_deref()
    }

    pub fn lens(&self) -> &Lens {
        &self.lens
    }

    /// Whether any of its renderers has had a picture, and so its scene is built.
    pub fn drawn(&self) -> bool {
        self.views.iter().any(|view| view.light.is_some())
    }

    /// Whether the picture as set, through the camera as it is now, is whole.
    pub fn finished(&self) -> bool {
        self.views.last().is_some_and(|view| view.finished(self.number))
    }

    /// Whether it has nothing under way on the GPU, nor will have.
    pub fn idle(&self) -> bool {
        self.resting
            || self.failed.is_some()
            || self.views.iter().all(|view| view.finished(self.number))
    }

    /// The camera is to be this one. A renderer that follows it is given it, and Solstrale
    /// starts the picture again through it between two batches. One that does not is stopped at
    /// once, and begun again when the camera has been let be. The camera it had already is no
    /// news, and the picture goes on, unless it was told to leave off.
    pub fn look(&mut self, lens: Lens) {
        let same = self.lens == lens;
        if same && (!self.resting || self.finished()) {
            return;
        }
        self.resting = false;
        self.lens = lens;
        self.number += 1;
        for view in &mut self.views {
            view.held = (!view.follows).then(Instant::now);
            view.desk.ask(view.follows.then_some((self.number, lens)));
        }
    }

    /// Leaves off: nobody asks for its pictures. What is whole is kept, and so is the tree.
    pub fn rest(&mut self) {
        for view in self.views.iter_mut().filter(|view| !view.finished(self.number)) {
            view.held = None;
            view.desk.ask(None);
        }
        self.resting = true;
    }

    /// Orders the picture as set through a camera that has been let be for [`STILL`].
    pub fn settle(&mut self) {
        for view in &mut self.views {
            if view.held.is_some_and(|since| since.elapsed() >= STILL) {
                view.held = None;
                view.desk.ask(Some((self.number, self.lens)));
            }
        }
    }

    /// Takes what the threads have sent, waiting for the first of it for as long as `wait`.
    pub fn hear(&mut self, wait: Duration) {
        let mut wait = wait;
        for view in self.views.iter().filter(|view| view.reading.is_some()) {
            // Solstrale's own wait for its batch would find the read done as well, but not
            // after its last.
            if let Some(light) = &view.light {
                let _ = light.device.poll(wgpu::PollType::Poll);
            }
            wait = wait.min(Duration::from_millis(1));
        }
        loop {
            match self.words.recv_timeout(wait) {
                Ok(word) => self.take(word),
                // This holds a sender itself, so it is never the last.
                Err(RecvTimeoutError::Timeout | RecvTimeoutError::Disconnected) => return,
            }
            wait = Duration::ZERO;
        }
    }

    fn take(&mut self, word: Word) {
        let number = self.number;
        match word {
            Word::Progress { which, camera, progress, light, cost } => {
                // The picture as set is timed over all its batches. A quick one's few are
                // traced in the middle of a drag, behind whatever else is drawn of it.
                if which == Which::Fine {
                    self.cost = cost.or(self.cost);
                }
                // What is left of a picture that was stopped is of a camera before.
                if camera == number
                    && let Some(view) = self.views.iter_mut().find(|view| view.which == which)
                {
                    view.light = Some(light);
                    view.fresh = true;
                    view.shown = camera;
                    view.progress = progress;
                }
            }
            Word::Read { which, done } => {
                if let Some(view) = self.views.iter_mut().find(|view| view.which == which) {
                    view.held_light = view.reading.take().filter(|_| done);
                    if !done {
                        self.failed = Some("its picture could not be read from the GPU".to_owned());
                    }
                }
            }
            Word::Over(error) => {
                let early = || "it stopped before the picture was done".to_owned();
                self.failed = Some(error.unwrap_or_else(early));
            }
        }
    }

    /// The renderer whose picture is the one to show: the picture as set where it has one
    /// through the camera as it is, and otherwise the quick one's.
    fn on_show(&mut self) -> Option<&mut View> {
        let number = self.number;
        self.views.iter_mut().rev().find(|view| view.current(number))
    }

    /// Has the picture to show read, if there is one that is news and none is being read.
    pub fn read(&mut self) {
        let words = self.word.clone();
        if let Some(view) = self.on_show() {
            view.read(&words);
        }
    }

    /// The picture to show, if it has been read: through the camera as it is, and maybe a batch
    /// or two behind.
    pub fn picture(&mut self) -> Option<Picture<'_>> {
        let (number, last) = (self.number, self.views.last()?.which);
        let view = self.on_show()?;
        let (camera, progress) = view.held_light.filter(|(camera, _)| *camera == number)?;
        Some(Picture {
            which: view.which,
            size: view.size,
            camera,
            progress,
            whole: view.which == last && progress >= 1.0,
            staging: view.staging.as_ref()?,
        })
    }

    /// How far the picture to show has got.
    pub fn got(&self) -> Got {
        let current = self.views.iter().rev().find(|view| view.current(self.number));
        match current {
            None => Got::Nothing,
            Some(view) if view.which == Which::Quick => Got::Small(self.scale),
            Some(view) => Got::Part(view.progress),
        }
    }
}

/// Which camera a word of progress is of. Solstrale does not say, but it starts a picture again
/// with a batch of one sample, and with one camera on its way at the most, given only after a
/// batch of the one before was heard, anything else it sends in between is further on than
/// that: the second batch at the least of the camera before.
///
/// `showing` is the camera of the word before, `sent` the one given last, and `progress` what
/// the word says of `samples`.
fn attributed(showing: u64, sent: u64, progress: f64, samples: u32) -> u64 {
    let done = (progress * f64::from(samples)).round() as u32;
    if sent != showing && done <= 1 { sent } else { showing }
}

/// How a picture ended.
enum End {
    /// It was told to stop.
    Told,
    /// Solstrale, or wgpu under it, panicked in the making.
    Panicked,
}

/// How many times in a row a picture that ended in a panic is begun again before it is given up.
const TRIES: u32 = 3;
/// Makes the next picture of this width panic where Solstrale would be called, once.
#[cfg(test)]
static TRIP: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Pictures by one renderer, through one camera after another, starting with `first`: until the
/// order is to quit or for none, and for one that does not follow the camera until it is for
/// another.
fn picture(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    lane: &Lane,
    stage: &Stage,
    (first, camera): (u64, CameraConfig),
    world: &Hittables,
    words: &Sender<Word>,
) -> Result<End, String> {
    let Lane { which, setup, follows, desk, .. } = lane;
    let mut post_processors: Vec<PostProcessors> = Vec::new();
    if setup.denoise {
        let denoise = DenoisePostProcessor::new(1.0, None, None, device);
        post_processors.push(denoise.map_err(|error| error.to_string())?.into());
    }
    let scene = solstrale::renderer::Scene {
        world: world.clone(),
        camera,
        background_color: Vec3::new(setup.sky[0], setup.sky[1], setup.sky[2]),
        render_config: RenderConfig {
            width: setup.size.0 as usize,
            height: setup.size.1 as usize,
            samples_per_pixel: setup.samples,
            samples_per_batch: lane.first_batch,
            max_depth: setup.bounces,
            post_processors,
            ..RenderConfig::default()
        },
    };
    let (progress, heard) = channel::<RenderProgress>();
    let (stop, stopping) = channel::<bool>();
    // Solstrale takes a closed channel for the order to end, so this is kept for as long as it
    // runs whether or not anything is sent on it.
    let (cameras, moved) = channel::<CameraConfig>();
    let (done, told) = (AtomicBool::new(false), AtomicBool::new(false));
    std::thread::scope(|scope| {
        scope.spawn(move || {
            let pixels = f64::from(setup.size.0) * f64::from(setup.size.1);
            let mut showing = first;
            // The word before: when it came and how many samples it said.
            let mut last: Option<(Instant, u32)> = None;
            let mut cost: Option<f64> = None;
            for update in heard {
                {
                    let mut order = desk.order();
                    showing = attributed(showing, order.sent, update.progress, setup.samples);
                    order.heard = showing;
                }
                // The next camera may be waiting for this.
                desk.changed.notify_all();
                // From one batch to the next of the same picture is those samples' time, and the
                // least seen is the nearest to what they take with the GPU free.
                let now = Instant::now();
                let samples = (update.progress * f64::from(setup.samples)).round() as u32;
                if let Some((at, had)) = last.filter(|(_, had)| samples > *had) {
                    let each =
                        now.duration_since(at).as_secs_f64() / f64::from(samples - had) / pixels;
                    cost = Some(cost.map_or(each, |least| least.min(each)));
                }
                last = Some((now, samples));
                let light = Light {
                    buffer: update.output_buffer,
                    device: device.clone(),
                    queue: queue.clone(),
                };
                let word = Word::Progress {
                    which: *which,
                    camera: showing,
                    progress: update.progress,
                    light,
                    cost,
                };
                if words.send(word).is_err() {
                    return;
                }
            }
        });
        // Solstrale looks for the order to stop between batches and nowhere else, and for a
        // camera there too.
        scope.spawn(|| {
            let mut order = desk.order();
            while !done.load(Ordering::Acquire) {
                match order.camera {
                    _ if order.quit => told.store(true, Ordering::Release),
                    Some((number, lens)) if *follows => {
                        if number != order.sent
                            && order.heard == order.sent
                            && cameras.send(stage.camera(&lens)).is_ok()
                        {
                            order.sent = number;
                        }
                    }
                    Some((number, _)) if number == first => {}
                    _ => told.store(true, Ordering::Release),
                }
                if told.load(Ordering::Acquire) {
                    break;
                }
                order = desk.wait(order);
            }
            let _ = stop.send(true);
        });
        // It stays, at no cost, once the picture is whole: until it is told to stop, or given
        // another camera.
        // A panic in there is caught, or the two threads above would wait for ever on a picture
        // nobody is making, and this one on them. wgpu has one to give: Solstrale waits for its
        // batch in slices of 50 ms, and a slice that runs out as another thread's poll empties
        // the queue trips an assertion in wgpu-core, with nothing the worse for it but this
        // picture. The only other thread here is the one that reads a picture back.
        let trace = || {
            #[cfg(test)]
            assert!(
                TRIP.compare_exchange(setup.size.0, 0, Ordering::AcqRel, Ordering::Acquire)
                    .is_err(),
                "tripped by a test"
            );
            solstrale::ray_trace(scene, &progress, &moved, &stopping, device, queue, true)
                .map_err(|error| error.to_string())
        };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(trace));
        drop(progress);
        {
            // Under the lock, or the one above could miss it and wait for ever.
            let _order = desk.order();
            done.store(true, Ordering::Release);
        }
        desk.changed.notify_all();
        match result {
            Err(_) => Ok(End::Panicked),
            Ok(Err(error)) => Err(error),
            Ok(Ok(())) if told.load(Ordering::Acquire) => Ok(End::Told),
            // Which Solstrale does not do. Going round again would start it over for ever.
            Ok(Ok(())) => Err("it stopped before the picture was done".to_owned()),
        }
    })
}

/// A renderer's work once the world is built: a picture at every order for one.
fn pictures(
    lane: &Lane,
    stage: &Stage,
    world: &Hittables,
    words: &Sender<Word>,
) -> Result<(), String> {
    let (device, queue) = gpu::open()?;
    gpu::holds(&device, lane.setup.size)?;
    let desk = &lane.desk;
    let mut panics = 0;
    loop {
        let next = {
            let mut order = desk.order();
            loop {
                if order.quit {
                    return Ok(());
                }
                if let Some((number, lens)) = order.camera {
                    (order.sent, order.heard) = (number, 0);
                    break (number, stage.camera(&lens));
                }
                order = desk.wait(order);
            }
        };
        match picture((&device, &queue), lane, stage, next, world, words)? {
            End::Told => panics = 0,
            // What made it panic was a matter of a moment (see `picture`): the order still
            // stands, and the picture is begun again.
            End::Panicked => {
                panics += 1;
                if panics == TRIES {
                    return Err("it panicked: see the console".to_owned());
                }
            }
        }
    }
}

/// The threads' work: the tree, once, and then the pictures, each renderer's on a thread of its
/// own.
fn run(site: &Site, stage: &Stage, lanes: &[Lane], words: &Sender<Word>) -> Result<(), String> {
    let Some((first, others)) = lanes.split_first() else { return Ok(()) };
    if first.desk.order().quit {
        return Ok(());
    }
    let world = site.world()?;
    // One that fails stops the others, or the threads would never be over to say so.
    let lane = |lane: &Lane| {
        let pictures = || pictures(lane, stage, world, words);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(pictures))
            .unwrap_or_else(|_| Err("it panicked: see the console".to_owned()));
        if result.is_err() {
            lanes.iter().for_each(|lane| lane.desk.quit());
        }
        result
    };
    std::thread::scope(|scope| {
        let others: Vec<_> = others.iter().map(|other| scope.spawn(|| lane(other))).collect();
        let mine = lane(first);
        others.into_iter().fold(mine, |result, other| {
            result.and(other.join().unwrap_or_else(|_| Err("its thread panicked".to_owned())))
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::tests::pyramid;

    fn setup(size: (u32, u32), samples: u32) -> Setup {
        Setup { size, samples, bounces: 4, denoise: false, sky: [0.5; 3] }
    }

    fn brief(setup: Setup, live: bool) -> Brief {
        let scene = pyramid();
        let site = Arc::new(Site::new("pyramid".to_owned(), Shape::of(&scene)));
        Brief { site, stage: Stage::of(&scene.geometry), setup, live, draft: false }
    }

    fn lens(size: (u32, u32), nearer: f64) -> Lens {
        let mut scene = pyramid();
        scene.camera.position[2] += nearer;
        scene.camera.distance -= nearer;
        Lens::of(&scene.camera, size, &Stage::of(&scene.geometry))
    }

    /// Goes on until `until` says so, which has to be soon.
    fn until(job: &mut Job, until: impl Fn(&mut Job) -> bool) {
        let began = Instant::now();
        while !until(job) {
            assert!(began.elapsed() < Duration::from_secs(60), "{:?}", job.got());
            job.hear(Duration::from_millis(4));
            assert_eq!(job.failed(), None);
            job.settle();
        }
    }

    /// The last picture's pixels, as Solstrale has them.
    fn whole(job: &mut Job) -> Vec<[f32; 4]> {
        until(job, |job| {
            job.read();
            job.picture().is_some_and(|picture| picture.whole)
        });
        let mut pixels = Vec::new();
        job.picture().unwrap().look_at(|light| pixels = light.to_vec()).unwrap();
        pixels
    }

    #[test]
    fn a_word_of_progress_is_of_the_camera_given_last_once_it_starts_again() {
        // Before any other camera is given, every word is of the first.
        assert_eq!(attributed(1, 1, 1.0 / 64.0, 64), 1);
        assert_eq!(attributed(1, 1, 0.5, 64), 1);
        // With another on its way, what is further on than a first batch is still of the one
        // before, and the batch of one sample is the new one's.
        assert_eq!(attributed(1, 2, 2.0 / 64.0, 64), 1);
        assert_eq!(attributed(1, 2, 1.0, 64), 1);
        assert_eq!(attributed(1, 2, 1.0 / 64.0, 64), 2);
        // A picture of one sample is whole at its first batch, and sends nothing more until it
        // is given a camera: the next word is that camera's.
        assert_eq!(attributed(4, 5, 1.0, 1), 5);
    }

    #[test]
    fn the_quick_picture_is_as_small_as_the_time_asks() {
        // The size whose sample takes so many milliseconds.
        let scale = |ms: f64, before| quick_scale(ms * 1e-3, (1, 1), before);
        assert_eq!([3.0, 6.0, 7.0, 24.0, 25.0, 1000.0].map(|ms| scale(ms, 1)), [1, 1, 2, 2, 3, 4]);
        // After a job that had one, 5 ms a sample is too near the time to go without.
        assert_eq!((scale(5.0, 2), scale(3.0, 2)), (2, 1));
    }

    #[test]
    fn a_status_says_what_there_is_to_see() {
        assert_eq!(status(false, Got::Nothing, 256), "Building the scene");
        assert_eq!(status(false, Got::Small(3), 256), "Draft, 1/3 size");
        assert_eq!(status(false, Got::Part(0.25), 256), "64 / 256 samples");
        assert_eq!(status(true, Got::Part(0.25), 256), "Draft mesh, 64 / 256 samples");
        assert_eq!(status(true, Got::Small(4), 256), "Draft mesh, 1/4 size");
        assert_eq!(status(false, Got::Part(1.0), 256), "256 samples");
    }

    #[test]
    fn a_new_camera_goes_to_the_renderer_at_work() {
        let size = (48, 32);
        let mut job = Job::start(brief(setup(size, 24), false), lens(size, 0.0), 1).unwrap();
        let far = whole(&mut job);
        assert!(job.finished() && job.idle() && job.got() == Got::Part(1.0));
        // The same camera is no news, and another is.
        job.look(lens(size, 0.0));
        assert!(job.finished());
        job.look(lens(size, 500.0));
        assert!(!job.finished() && job.picture().is_none() && job.got() == Got::Nothing);
        let near = whole(&mut job);
        // The pyramid is in more of the picture from nearer by. The sky is all of 0.5.
        let covered =
            |pixels: &[[f32; 4]]| pixels.iter().filter(|p| (p[0] - 0.5).abs() > 1e-3).count();
        assert!(
            covered(&near) > 2 * covered(&far) && covered(&far) > 20,
            "{} {}",
            covered(&near),
            covered(&far)
        );
        assert!(near.iter().all(|p| (0.0..=0.51).contains(&p[0])));
    }

    #[test]
    fn a_quick_picture_stands_in_until_the_camera_has_been_let_be() {
        let size = (96, 64);
        let mut job = Job::start(brief(setup(size, 4000), true), lens(size, 0.0), 2).unwrap();
        until(&mut job, |job| matches!(job.got(), Got::Part(_)));
        job.look(lens(size, 100.0));
        until(&mut job, |job| job.got() != Got::Nothing);
        assert_eq!(job.got(), Got::Small(2));
        until(&mut job, |job| {
            job.read();
            job.picture().is_some()
        });
        let picture = job.picture().unwrap();
        assert_eq!((picture.which, picture.size, picture.whole), (Which::Quick, (48, 32), false));
        until(&mut job, |job| matches!(job.got(), Got::Part(_)));
        // Of a draft there is nothing but the quick one, which then is the last.
        let draft = Brief { draft: true, ..brief(setup(size, 4000), true) };
        let mut job = Job::start(draft, lens(size, 0.0), 2).unwrap();
        assert_eq!(whole(&mut job).len(), 48 * 32);
    }

    #[test]
    fn a_job_that_rests_begins_again_where_it_is_asked_to() {
        let size = (64, 64);
        let mut job = Job::start(brief(setup(size, 60_000), false), lens(size, 0.0), 1).unwrap();
        until(&mut job, |job| job.got() != Got::Nothing);
        job.rest();
        assert!(job.idle());
        // What was under way comes to its end, and then there is no more of it.
        std::thread::sleep(Duration::from_millis(200));
        job.hear(Duration::ZERO);
        let got = job.got();
        job.hear(Duration::from_millis(200));
        assert_eq!(job.got(), got);
        job.look(lens(size, 0.0));
        assert!(!job.idle() && job.got() == Got::Nothing);
        until(&mut job, |job| job.got() != Got::Nothing);
    }

    #[test]
    fn a_picture_that_panicked_is_begun_again() {
        let size = (37, 16);
        TRIP.store(size.0, Ordering::Release);
        let mut job = Job::start(brief(setup(size, 4), false), lens(size, 0.0), 1).unwrap();
        assert_eq!(whole(&mut job).len(), 37 * 16);
        assert_eq!(TRIP.load(Ordering::Acquire), 0);
    }

    #[test]
    fn what_solstrale_will_not_draw_is_said() {
        let size = (16, 16);
        let dark = Setup { sky: [0.0; 3], ..setup(size, 4) };
        let mut job = Job::start(brief(dark, false), lens(size, 0.0), 1).unwrap();
        let began = Instant::now();
        while job.failed().is_none() && began.elapsed() < Duration::from_secs(60) {
            job.hear(Duration::from_millis(4));
        }
        assert!(job.failed().unwrap().contains("at least one light"), "{:?}", job.failed());
    }
}
