//! The worker of Render Solstrale (External): scenes of m00d's SDF Modeller traced by Solstrale,
//! Daniel Pettersson's path tracer (<https://github.com/DanielPettersson/solstrale-rust>,
//! Apache-2.0).
//!
//! It is a port of m00d's own Render Solstrale, which traces on m00d's device in m00d's process,
//! to a process and a device of its own. m00d meshes the scene and sends its triangles; what is
//! here is the rest: the materials ([`surface`]), the lights, the floor and the camera
//! ([`world`]), Solstrale at work ([`job`]), what is kept of that from request to request
//! ([`studio`]), and the picture on its way out ([`picture`], [`look`]).

mod gpu;
mod job;
mod look;
mod m00d_worker;
mod picture;
mod studio;
mod surface;
mod world;

use std::time::{Duration, Instant};

use job::{Got, Job, Setup, Which, status};
use look::Look;
use m00d_worker::{Outputs, Request};
use studio::{Ask, Studio};

/// The requests worked on at once: a modeller's viewport does not wait for a node's picture to
/// be whole.
const AT_ONCE: usize = 4;
/// The least from one picture to the next of a request, after the first.
const EVERY: Duration = Duration::from_millis(100);
/// How often a request that has no picture to show says that it is being worked on.
const SAY: Duration = Duration::from_millis(500);
/// How long the threads are listened to before a cancel is looked for.
const TICK: Duration = Duration::from_millis(4);

fn main() {
    let studio = Studio::new();
    m00d_worker::run_at_once(AT_ONCE, |request, outputs| match request.node {
        "render" => render(&studio, request, outputs),
        other => Err(format!("this worker has no node {other:?}")),
    })
}

fn render(studio: &Studio, request: &Request, outputs: &mut Outputs) -> Result<(), String> {
    let output = outputs.images.first().ok_or("the node has an image output")?;
    let size = (output.width, output.height);
    let scene = request.scene()?;
    outputs.warning = world::warning(&scene.lights);
    // Before the scene is copied and its tree is built.
    outputs.progress(f32::NAN, &status(false, Got::Nothing, 0));
    let color = request.params["backgroundColor"].as_array().ok_or("the node has a sky colour")?;
    let channel = |at: usize| color.get(at).and_then(|channel| channel.as_f64()).unwrap_or(0.0);
    let setup = Setup {
        size,
        samples: request.f32("samples").clamp(1.0, 65536.0) as u32,
        bounces: request.f32("bounces").clamp(1.0, 32.0) as u32,
        denoise: request.bool("denoise"),
        sky: world::sky(&scene, [channel(0), channel(1), channel(2)]),
    };
    let look = Look::new(request.str("toneMap"), f64::from(request.f32("exposure")));
    let samples = setup.samples;
    let mut job = studio.take(&scene, Ask { setup, live: request.live })?;
    let result = follow(request, outputs, &mut job, &look, (scene.geometry.draft, samples));
    studio.put(job);
    result.map_err(|error| format!("Solstrale: {error}"))
}

/// Shows the job's picture as it gets on, until it is whole or nobody wants it any more.
fn follow(
    request: &Request,
    outputs: &mut Outputs,
    job: &mut Job,
    look: &Look,
    (draft, samples): (bool, u32),
) -> Result<(), String> {
    // When the next picture may go out: the first at once.
    let mut next = Instant::now();
    // What was shown last, and when something was last said.
    let mut shown: Option<Shown> = None;
    let mut said = Instant::now();
    loop {
        if request.cancelled() {
            return Ok(());
        }
        job.hear(TICK);
        if let Some(error) = job.failed() {
            return Err(error.to_owned());
        }
        job.settle();
        // The first of the picture as set takes the place of the quick one at once.
        let better = matches!(job.got(), Got::Part(_))
            && matches!(shown, Some((Which::Quick, ..)));
        let due = better || Instant::now() >= next;
        let got = job.got();
        if let Some(picture) = job.picture() {
            let of = (picture.which, picture.camera, picture.progress);
            let news = shown != Some(of) && due && outputs.can_show();
            // The last waits for the outputs, which m00d may still have.
            if (picture.whole && outputs.writable()) || news {
                let began = Instant::now();
                let output = outputs.images.first_mut().ok_or("the outputs are not here")?;
                picture.look_at(|light| picture::write(light, picture.size, look, output))?;
                let got = match got {
                    Got::Part(_) => Got::Part(picture.progress),
                    other => other,
                };
                let text = status(draft, got, samples);
                if picture.whole {
                    outputs.status = Some(text);
                    return Ok(());
                }
                outputs.partial(fraction(got), &text);
                shown = Some(of);
                said = Instant::now();
                // Writing a large picture takes a while, and the machine has more to do.
                next = began + EVERY.max(began.elapsed() * 4);
            }
        }
        let has = job.picture().map(|picture| (picture.which, picture.camera, picture.progress));
        if job.finished() || (reads(has, shown, due) && outputs.can_show()) {
            job.read();
        }
        if said.elapsed() >= SAY {
            said = Instant::now();
            outputs.progress(fraction(got), &status(draft, got, samples));
        }
    }
}

/// A picture: which renderer's, through which camera and how far it had got.
type Shown = (Which, u64, f64);

/// Whether a picture that is not whole is read from the GPU now, where `has` is the last that
/// was: once one is due, as nothing is read that could not be written, and not in place of one
/// that has not been shown. Where a batch takes about as long as a read there would be another
/// at every one, and never a picture.
fn reads(has: Option<Shown>, shown: Option<Shown>, due: bool) -> bool {
    due && (has.is_none() || has == shown)
}

/// How much of the picture as set there is, where there is any of it.
fn fraction(got: Got) -> f32 {
    match got {
        Got::Nothing | Got::Small(_) => f32::NAN,
        Got::Part(part) => part as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_that_was_read_is_shown_before_another_is_read() {
        let (first, second) = ((Which::Fine, 1, 0.25), (Which::Fine, 1, 0.5));
        assert!(reads(None, None, true));
        assert!(!reads(Some(first), None, true), "it is still to be shown");
        assert!(reads(Some(first), Some(first), true));
        assert!(!reads(Some(second), Some(first), true));
        assert!(!reads(Some(first), Some(first), false), "it could not be shown yet");
    }
}
