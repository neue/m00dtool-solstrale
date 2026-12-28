//! m00d node pack worker SDK, protocol 1. One file with serde_json as its only
//! dependency: copy it into your own worker and call [`run`] from `main`, or
//! [`run_with_body`] if the worker also draws its nodes' bodies. [`run_at_once`] and
//! [`run_at_once_with_body`] are for a worker that takes several requests at once.
//!
//! The protocol, in short. m00d starts the worker in the pack folder and writes one JSON
//! object per line to its stdin; the worker answers each with one line on stdout.
//! - Handshake: `{"m00d":1,"protocol":1,"pack":…,"nodes":[…],"features":[…]}` ->
//!   `{"protocol":1,"features":[…]}`. `features` lists the optional parts of the protocol
//!   each side uses, and neither sends a message of a part the other did not list.
//! - Request: `{"id","node","scale","domain","params","inputs":[{name,shm,width,
//!   height,key}],"outputs":[{name,shm,width,height}],"release"?:[shm…]}` ->
//!   `{"id","ok":true,"outputs":[{name,width,height}],"values"?:{…},"status"?,
//!   "warning"?}` or `{"id","ok":false,"error"}`. Both `outputs` list the images. `values`
//!   has the node's other outputs by name: a number, a text, or a colour as text or linear
//!   straight `[r,g,b]` or `[r,g,b,a]`; null for no value.
//! - Progress, any number of times before a reply, when both sides list `progress`:
//!   `{"id","progress":0.4,"status"?,"warning"?}`.
//! - A picture before the last, when both sides list `partial` and the manifest says so of an
//!   output: a line of progress with `"partial":true`, once all image outputs are written in
//!   full. m00d copies them and answers `{"taken":<id>}`; until then the worker leaves them
//!   alone, and neither sends another nor replies.
//! - Cancel, from m00d while a request runs, when both sides list `cancel`:
//!   `{"cancel":<id>}` -> `{"id","ok":false,"cancelled":true}` in place of the reply, or
//!   the reply as if nothing had been said.
//! - Release, from m00d at any time, also while a request runs that does not use them, when
//!   both sides list `release`: `{"release":[shm…]}`, as in a request, with no answer.
//! - Body call, from m00d at any time, also while a request runs, when both sides list
//!   `body`: `{"body":<number>,"node","call","input":{…},"event"?:{…}}` ->
//!   `{"body":<number>,"list":[…],"effects"?:{…},"layout"?:{…}}` or
//!   `{"body":<number>,"error"}`, within 2 seconds. [`Body`] is both of them.
//! - Several requests at once, when both sides list `concurrent`: the worker's half of the
//!   handshake then has `"at_once":<number>`, and m00d sends up to that many before the first
//!   is answered. Answers may come in any order. Otherwise there is one at a time.
//! - `inputs` leaves out an input the manifest marks `optional` while it has no image.
//! - A node with a scene input gets `"live"` and `"scene":{…}` besides, which is not among
//!   `inputs`: the camera, the lights and the setting as numbers, and the surface as triangles
//!   in a segment of its own. [`Scene`] is all of it.
//! - Pixels are in shared memory that m00d made: `shm` names a POSIX shared memory object
//!   (`shm_open`) on macOS and Linux, a named file mapping (`OpenFileMappingW`) on
//!   Windows. Each holds raw native-endian f32 RGBA, row-major from the top-left, with no
//!   header: width * height * 16 bytes. They follow m00d's pixel contract: scene-linear
//!   Rec.709, premultiplied alpha, unbounded (HDR above 1 and negatives are real values).
//! - Inputs are read-only. Write each output in full, at the size the request gives.
//!   Touch a segment only while answering a request that names it: m00d writes to it
//!   between those (an input's next image goes into the same segment).
//! - Attach to every segment a request names before replying `ok`, and keep it mapped:
//!   m00d removes the name once it has your reply, and sends the same name again while
//!   the size stays the same. Unmap the names a request lists in `release`.
//! - `key` is the input's content key: equal keys mean equal pixels, so work prepared
//!   from an input can be kept until its key changes.
//! - stdout belongs to the protocol. Log with `eprintln!`: m00d shows stderr in its
//!   console and the last lines of it in a node's error after a crash.
//! - The worker exits when stdin closes, which is how m00d stops it and how it learns
//!   that m00d has gone.

#![allow(dead_code)] // Helpers a given worker does not use.

use std::collections::{HashMap, HashSet};
use std::io::{BufRead, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, mpsc};
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};

/// An input image in m00d's pixel contract: `pixels` holds `width * height * 4` floats,
/// straight from shared memory.
pub struct Image<'a> {
    /// The input's name in the manifest.
    pub name: &'a str,
    pub width: u32,
    pub height: u32,
    pub pixels: &'a [f32],
    /// Equal keys mean equal pixels, across requests and nodes.
    pub key: &'a str,
}

/// An output to fill: `pixels` is `width * height * 4` floats of shared memory, holding
/// whatever was there before. m00d chose the size from the manifest's output rules.
pub struct ImageMut<'a> {
    pub width: u32,
    pub height: u32,
    pub pixels: &'a mut [f32],
}

/// The outputs of one request, and optional status text that m00d logs and publishes.
pub struct Outputs<'a> {
    /// The image outputs, in the manifest's order. Empty while m00d has them, from
    /// [`Outputs::partial`] until it has copied the picture.
    pub images: Vec<ImageMut<'a>>,
    /// They, while m00d has them.
    shown: Vec<ImageMut<'a>>,
    /// How many there are.
    count: usize,
    /// The others, by name: [`Outputs::set`].
    values: Map<String, Value>,
    pub status: Option<String>,
    /// What is poor about the result, if anything: a light the renderer cannot follow, a
    /// model that was not found. m00d publishes it, and `m00d render` writes no file for a
    /// result with a warning unless it is told to. Set it before the first
    /// [`Outputs::progress`], and every line from then on has it.
    pub warning: Option<String>,
    /// The id to report progress under, unless m00d does not take any.
    reports: Option<&'a Value>,
    /// Whether m00d takes pictures before the last.
    partial: bool,
    flags: &'a Flags,
}

impl Outputs<'_> {
    /// Gives a `number`, `text` or `color` output its value. Every such output of the node
    /// needs one, at each request. A colour is `"#rrggbb"`, or linear and straight:
    /// `[r, g, b]` or `[r, g, b, a]` as a `Vec<f32>`. `Value::Null` is no value, as is a
    /// number that is NaN or infinite: what the output is wired to then uses its own.
    pub fn set(&mut self, name: &str, value: impl Into<Value>) {
        self.values.insert(name.to_owned(), value.into());
    }

    /// Tells m00d the request is still being worked on: `fraction` of it, 0 to 1 (NaN when
    /// there is no telling), and what is being done, which the node can show. Each call
    /// starts the pack's `timeout_ms` again, up to its `max_ms` in all, so a slow step such
    /// as loading a model wants one before it. An older m00d takes no progress; then this
    /// does nothing.
    ///
    /// It borrows all of `outputs`. To report while writing to an image, take the images
    /// out first: `let mut images = std::mem::take(&mut outputs.images);`.
    pub fn progress(&self, fraction: f32, text: &str) {
        self.report(json!({ "progress": fraction, "status": text }));
    }

    fn report(&self, mut line: Value) {
        let Some(id) = self.reports else { return };
        line["id"] = id.clone();
        if let Some(warning) = &self.warning {
            line["warning"] = json!(warning);
        }
        send(&line);
    }

    /// Whether a picture could be shown before the last one now: m00d takes such, and has
    /// copied the one before. If so `images` has the outputs, to write in full and then hand
    /// over with [`Outputs::partial`]. It costs next to nothing, so ask as often as there is
    /// something new, and leave out a picture it says no to.
    pub fn can_show(&mut self) -> bool {
        self.partial && self.reports.is_some() && self.writable()
    }

    /// Whether the outputs can be written now, and are in `images`: always, but for the
    /// moment from [`Outputs::partial`] until m00d has copied that picture.
    pub fn writable(&mut self) -> bool {
        if !*lock(&self.flags.away) {
            self.images.append(&mut self.shown);
        }
        self.shown.is_empty()
    }

    /// Waits until the outputs can be written, which takes milliseconds: for the last
    /// picture, after some with [`Outputs::partial`]. False if nobody wants it any more.
    pub fn wait_writable(&mut self) -> bool {
        self.flags.wait_back();
        self.writable()
    }

    /// Shows what the outputs hold as a picture that is not the last, with [progress] as
    /// `progress` reports it. The manifest has to say `partial = true` of an output. Every
    /// image output has to be written in full first, as all of them are read.
    ///
    /// m00d then has the outputs until it has copied them, a few milliseconds, and `images` is
    /// empty meanwhile: see [`Outputs::can_show`]. Go on working. False, with nothing sent and
    /// `images` as it was, if `can_show` would have said so. A handler whose last partial
    /// picture is the finished one just returns `Ok`.
    ///
    /// [progress]: Outputs::progress
    pub fn partial(&mut self, fraction: f32, text: &str) -> bool {
        if !self.can_show() {
            return false;
        }
        // One taken out of `images` could still be written while m00d reads it.
        assert!(self.images.len() == self.count, "`outputs.images` has to be whole for `partial`");
        self.shown.append(&mut self.images);
        // Before the line, as the answer may come before `send` returns.
        *lock(&self.flags.away) = true;
        self.report(json!({ "progress": fraction, "status": text, "partial": true }));
        true
    }
}

pub struct Request<'a> {
    /// The node's id in the manifest, such as "pixel-sort".
    pub node: &'a str,
    /// "Linear" or "Gamma": the node's processing domain.
    pub domain: &'a str,
    /// How large the first required input is against the image at full resolution: the preview
    /// scale, times what the manifest's `max_side` took off. Params marked `pixels = true` are
    /// already multiplied by it.
    pub scale: f32,
    /// Param values: numbers (angles in radians), combo strings, toggles as bools,
    /// colours as linear straight `[r, g, b, a]`, xy pads as `[x, y]`, text as strings.
    pub params: &'a Map<String, Value>,
    /// The images, in the manifest's order. An input marked `optional` is not among them
    /// while it has none, so a node with one finds its inputs with [`Request::input`].
    pub inputs: Vec<Image<'a>>,
    /// Of a node with a scene input: whoever asks has no other picture and wants a first one
    /// at once, however rough, and one of every move of the camera.
    pub live: bool,
    /// The scene as the request has it, and its segments.
    scene: Option<SceneSource<'a>>,
    /// Has `cancel`, set once m00d has cancelled it.
    flags: &'a Flags,
    /// `cancelled` has said so to the handler.
    told: AtomicBool,
}

impl Request<'_> {
    /// The image of the input with this name in the manifest, or `None` for an optional one
    /// that has none.
    pub fn input(&self, name: &str) -> Option<&Image<'_>> {
        self.inputs.iter().find(|image| image.name == name)
    }

    /// Whether m00d no longer wants the result, because the user has moved on. Ask now and
    /// then in anything slow, from any thread, and return as soon as it says true: what
    /// the handler returns is dropped then, and the outputs may be left half written. A
    /// handler that never asks answers as usual, and the next request waits for it.
    pub fn cancelled(&self) -> bool {
        let cancelled = self.flags.unwanted();
        if cancelled {
            self.told.store(true, Ordering::Relaxed);
        }
        cancelled
    }

    /// The scene of a node with an input of `type = "scene"`. An error if the node has none,
    /// or if what m00d says of it does not fit the memory it is in, which `?` hands on to the
    /// node. It looks at every triangle, which is a millisecond for a million: call it once.
    pub fn scene(&self) -> Result<Scene<'_>, String> {
        self.scene.as_ref().ok_or("the request has no scene")?.read()
    }

    pub fn f32(&self, key: &str) -> f32 {
        self.params.get(key).and_then(Value::as_f64).unwrap_or(0.0) as f32
    }

    pub fn bool(&self, key: &str) -> bool {
        self.params.get(key).and_then(Value::as_bool).unwrap_or(false)
    }

    pub fn str(&self, key: &str) -> &str {
        self.params.get(key).and_then(Value::as_str).unwrap_or("")
    }
}

/// stdin has closed: nobody wants anything any more.
static CLOSED: AtomicBool = AtomicBool::new(false);

/// What the thread that reads stdin has heard of one request.
#[derive(Default)]
struct Flags {
    /// m00d has cancelled it.
    cancel: AtomicBool,
    /// m00d has the outputs, to copy a partial picture out of them.
    away: Mutex<bool>,
    /// Notified when it has given them back.
    back: Condvar,
}

/// How long the outputs of a cancelled request are waited for. m00d copies them in
/// milliseconds if it does so at all, and the cancel is to be answered.
const CANCELLED_WAIT: Duration = Duration::from_millis(200);

impl Flags {
    fn unwanted(&self) -> bool {
        self.cancel.load(Ordering::Relaxed) || CLOSED.load(Ordering::Relaxed)
    }

    /// Waits until m00d does not have the outputs, and for as long as someone wants them.
    /// If it never answers, `timeout_ms` ends the wait and the worker.
    fn wait_back(&self) {
        let mut unwanted: Option<Instant> = None;
        let mut away = lock(&self.away);
        while *away {
            if CLOSED.load(Ordering::Relaxed) {
                return;
            }
            if self.unwanted()
                && unwanted.get_or_insert_with(Instant::now).elapsed() >= CANCELLED_WAIT
            {
                return;
            }
            // In short waits, as nothing notifies this of a cancel.
            let waited = self.back.wait_timeout(away, Duration::from_millis(20));
            away = waited.unwrap_or_else(|poisoned| poisoned.into_inner()).0;
        }
    }
}

/// Answers m00d until stdin closes, calling `handler` for each request to fill its
/// outputs. A handler that returns `Err` or panics fails that request only; the worker
/// carries on. The handler runs on this thread, so it may keep what it likes. stdin is
/// read on another, so that a cancel is heard while the handler works.
pub fn run(mut handler: impl FnMut(&Request, &mut Outputs) -> Result<(), String>) -> ! {
    serve(1, None, |work| work.until_done(&mut handler))
}

/// As [`run`], for a worker that also draws the bodies of nodes with `body = "worker"`.
/// `body` is called each time such a node's drawing has to change: it deals with what
/// happened, if anything did, and then draws the whole body.
///
/// It runs on the thread that reads stdin, so it is called while `handler` works on an
/// image. What the two share needs a lock, held only to copy something in or out: while
/// `body` waits or works, the node's drawing stands still and no cancel is heard. A panic in
/// it turns that node's body off, with the message on the node, and the worker carries on.
pub fn run_with_body(
    mut handler: impl FnMut(&Request, &mut Outputs) -> Result<(), String>,
    body: impl FnMut(&mut Body) + Send + 'static,
) -> ! {
    serve(1, Some(Box::new(body)), |work| work.until_done(&mut handler))
}

/// As [`run`], for up to `at_once` requests at the same time, so that a slow node does not
/// hold up the pack's others. Each comes from another node of the graph; one node never has
/// two. `handler` is called on as many threads, so what it keeps needs a lock, held only
/// while it is looked at: a handler that holds one while it works on pixels has the others
/// wait after all, with their `timeout_ms` running.
///
/// It is for work that waits, or leaves cores or the GPU idle. A handler that uses all of
/// the machine by itself gains nothing, and takes `at_once` times the memory. m00d sends at
/// most 8 at once, and an older one a single one.
pub fn run_at_once(
    at_once: usize,
    handler: impl Fn(&Request, &mut Outputs) -> Result<(), String> + Sync,
) -> ! {
    serve(at_once, None, |work| on_threads(at_once, work, &handler))
}

/// [`run_at_once`] and [`run_with_body`] in one.
pub fn run_at_once_with_body(
    at_once: usize,
    handler: impl Fn(&Request, &mut Outputs) -> Result<(), String> + Sync,
    body: impl FnMut(&mut Body) + Send + 'static,
) -> ! {
    serve(at_once, Some(Box::new(body)), |work| on_threads(at_once, work, &handler))
}

fn on_threads(
    threads: usize,
    work: &Work,
    handler: &(impl Fn(&Request, &mut Outputs) -> Result<(), String> + Sync),
) {
    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            scope.spawn(|| work.until_done(&mut |request, outputs| handler(request, outputs)));
        }
    });
}

type BodyHandler = Box<dyn FnMut(&mut Body) + Send>;

/// Shakes hands, listens, and has `answer_all` answer requests until there are no more.
fn serve(at_once: usize, body: Option<BodyHandler>, answer_all: impl FnOnce(&Work)) -> ! {
    let mut line = String::new();
    let (progress, partial) = match std::io::stdin().read_line(&mut line) {
        Ok(1..) => {
            let hello: Value = serde_json::from_str(&line).unwrap_or_default();
            if hello.get("protocol").and_then(Value::as_u64) != Some(1) {
                eprintln!("m00d asked for protocol {}; this worker speaks 1", hello["protocol"]);
            }
            let offered = hello["features"].as_array().map(Vec::as_slice).unwrap_or(&[]);
            let mut used: Vec<&&str> =
                FEATURES.iter().filter(|f| offered.contains(&json!(f))).collect();
            used.retain(|f| **f != "body" || body.is_some());
            used.retain(|f| **f != "concurrent" || at_once > 1);
            let mut reply = json!({ "protocol": 1, "features": used });
            if used.contains(&&"concurrent") {
                reply["at_once"] = json!(at_once);
            }
            send(&reply);
            let progress = used.contains(&&"progress");
            (progress, progress && used.contains(&&"partial"))
        }
        _ => std::process::exit(0),
    };

    let (requests, incoming) = mpsc::channel();
    let heard = Arc::new(Mutex::new(HashMap::new()));
    let running = heard.clone();
    std::thread::spawn(move || listen(requests, &running, body));
    answer_all(&Work {
        incoming: Mutex::new(incoming),
        heard,
        mapped: Mutex::new(HashMap::new()),
        progress,
        partial,
    });
    std::process::exit(0)
}

/// What m00d has said of each request, by its id, from when it arrives until it is answered.
type Heard = Mutex<HashMap<u64, Arc<Flags>>>;

/// The segments attached, by name.
type Mapped = Mutex<HashMap<String, Arc<Mapping>>>;

/// The requests to answer, and what the threads that do share.
struct Work {
    incoming: Mutex<mpsc::Receiver<Value>>,
    heard: Arc<Heard>,
    mapped: Mapped,
    /// Whether m00d takes progress, and pictures with it.
    progress: bool,
    partial: bool,
}

/// Nothing here is left half changed by a panic.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

impl Work {
    /// Answers one request after another on this thread, until stdin has closed.
    fn until_done(&self, handler: &mut impl FnMut(&Request, &mut Outputs) -> Result<(), String>) {
        loop {
            // One thread waits for the next message here, and the others for the lock.
            let message = lock(&self.incoming).recv();
            let Ok(message) = message else { return };
            // It can name a segment never attached, from a request that failed first. No
            // request at work names one of these.
            for name in message["release"].as_array().into_iter().flatten() {
                lock(&self.mapped).remove(name.as_str().unwrap_or(""));
            }
            // Only a `release`, which wants no answer.
            let Some(id) = message.get("id").cloned() else { continue };
            let number = id.as_u64().unwrap_or(0);
            let flags = lock(&self.heard).get(&number).cloned().unwrap_or_default();
            let reports = (self.progress.then_some(&id), self.partial);
            let answer = || answer(&message, reports, &flags, &self.mapped, handler);
            let mut answer = catch_unwind(AssertUnwindSafe(answer))
                .unwrap_or_else(|panic| Err(format!("the worker panicked: {}", said(&*panic))));
            // However it ended, m00d may write a next request's outputs where it is still
            // reading this one's.
            flags.wait_back();
            if *lock(&flags.away) {
                answer = Ok(Done::Cancelled);
            }
            lock(&self.heard).remove(&number);
            send(&match answer {
                Ok(Done::Cancelled) => json!({ "id": id, "ok": false, "cancelled": true }),
                Ok(Done::Written(outputs, values, [status, warning])) => {
                    let mut reply = json!({ "id": id, "ok": true, "outputs": outputs });
                    if !values.is_empty() {
                        reply["values"] = values.into();
                    }
                    if let Some(status) = status {
                        reply["status"] = json!(status);
                    }
                    if let Some(warning) = warning {
                        reply["warning"] = json!(warning);
                    }
                    reply
                }
                Err(error) => json!({ "id": id, "ok": false, "error": error }),
            });
        }
    }
}

/// The optional parts of the protocol this file uses, with an m00d that knows them.
const FEATURES: [&str; 6] = ["progress", "cancel", "release", "body", "concurrent", "partial"];

/// What a panic said.
fn said(panic: &(dyn std::any::Any + Send)) -> &str {
    let text = panic.downcast_ref::<String>().map(String::as_str);
    text.or_else(|| panic.downcast_ref::<&str>().copied()).unwrap_or("no message")
}

/// Reads stdin until it closes: notes a cancel, and a partial picture taken, and answers a
/// body call at once, and passes the rest on.
fn listen(requests: mpsc::Sender<Value>, heard: &Heard, mut body: Option<BodyHandler>) {
    for line in std::io::stdin().lock().lines().map_while(Result::ok) {
        let message = match serde_json::from_str::<Value>(&line) {
            Ok(message) => message,
            Err(e) => {
                eprintln!("not a request: {e}");
                continue;
            }
        };
        if let Some(id) = message["cancel"].as_u64() {
            // Not there if its answer has gone out by now.
            if let Some(flags) = lock(heard).get(&id) {
                flags.cancel.store(true, Ordering::Relaxed);
            }
        } else if let Some(id) = message["taken"].as_u64() {
            if let Some(flags) = lock(heard).get(&id) {
                *lock(&flags.away) = false;
                flags.back.notify_all();
            }
        } else if let (Some(number), Some(handler)) = (message["body"].as_u64(), &mut body) {
            let mut body = Body::read(message);
            let done = catch_unwind(AssertUnwindSafe(|| handler(&mut body)));
            send(&match done {
                Ok(()) => body.answer(number),
                Err(panic) => {
                    let error = format!("the worker panicked: {}", said(&*panic));
                    json!({ "body": number, "error": error })
                }
            });
        } else {
            // Before it is handed on, so that a cancel for it is not missed.
            if let Some(id) = message["id"].as_u64() {
                lock(heard).insert(id, Arc::default());
            }
            let _ = requests.send(message);
        }
    }
    // The worker exits once its handler returns, which one that asks `cancelled` soon does.
    // m00d closes stdin between requests, so one still at work has lost its m00d.
    CLOSED.store(true, Ordering::Relaxed);
    drop(requests);
    std::thread::sleep(Duration::from_millis(500));
    std::process::exit(0)
}

/// Writes one line of the protocol whole, from any thread.
fn send(message: &Value) {
    let mut stdout = std::io::stdout().lock();
    // m00d has gone if this fails; the next read sees EOF and exits.
    let _ = writeln!(stdout, "{message}").and_then(|()| stdout.flush());
}

/// How a request ended that did not fail.
enum Done {
    /// The images, the other outputs, and the status text and the warning for the reply.
    Written(Vec<Value>, Map<String, Value>, [Option<String>; 2]),
    /// The handler stopped because nobody wants the result.
    Cancelled,
}

/// Attaches the request's segments, runs the handler on them and says what it wrote.
fn answer(
    message: &Value,
    (reports, partial): (Option<&Value>, bool),
    flags: &Flags,
    mapped: &Mapped,
    handler: &mut impl FnMut(&Request, &mut Outputs) -> Result<(), String>,
) -> Result<Done, String> {
    let empty = Vec::new();
    let list = |key: &str| message.get(key).and_then(Value::as_array).unwrap_or(&empty);
    let (inputs, outputs) = (list("inputs"), list("outputs"));
    let scene = message.get("scene").filter(|scene| scene.is_object());
    let around =
        scene.map(|scene| &scene["environment"]["image"]).filter(|image| image.is_object());

    // Each slice below is made from its own segment, so a name given twice would hand
    // out the same memory twice, once writable.
    let mut seen = HashSet::new();
    let mut sizes = Vec::new();
    // Held until this is answered, whatever another request releases.
    let mut held = Vec::new();
    for (entry, writable) in inputs
        .iter()
        .map(|e| (e, false))
        .chain(outputs.iter().map(|e| (e, true)))
        .chain(around.map(|e| (e, false)))
    {
        let name = entry["shm"].as_str().ok_or("an image has no shm name")?;
        if !seen.insert(name) {
            return Err(format!("{name} is named twice in one request"));
        }
        let side = |key: &str| entry[key].as_u64().filter(|v| (1..=1 << 16).contains(v));
        let (Some(width), Some(height)) = (side("width"), side("height")) else {
            return Err(format!("{name} has no usable width and height"));
        };
        let len = (width * height * 16) as usize;
        let mapping = attached(mapped, name, writable, len)?;
        if mapping.len < len {
            return Err(format!("{name} holds {} bytes, not {width}x{height} pixels", mapping.len));
        }
        sizes.push((width as u32, height as u32, mapping.ptr, len / 4));
        held.push(mapping);
    }
    let table = match scene {
        None => None,
        Some(scene) => {
            let geometry = &scene["geometry"];
            let name = geometry["shm"].as_str().ok_or("the scene's geometry has no shm name")?;
            if !seen.insert(name) {
                return Err(format!("{name} is named twice in one request"));
            }
            let len = geometry["bytes"].as_u64().filter(|len| *len > 0);
            let len = len.ok_or("the scene's geometry has no usable size")? as usize;
            let mapping = attached(mapped, name, false, len)?;
            if mapping.len < len {
                return Err(format!("{name} holds {} bytes, not {len}", mapping.len));
            }
            Some((mapping, len))
        }
    };

    let (input_sizes, rest) = sizes.split_at(inputs.len());
    let (output_sizes, around_sizes) = rest.split_at(outputs.len());
    // SAFETY: each is a live mapping of at least that many floats (checked above), page-aligned,
    // that no output slice overlaps (names are distinct, and two requests at once never name
    // the same one), and that m00d does not write while the request is in flight.
    let image = |(at, entry)| unsafe { input_image(at, entry) };
    let scene = scene.zip(table.as_ref()).map(|(said, (mapping, len))| SceneSource {
        said,
        // SAFETY: as for an image: `len` bytes of a live mapping, which m00d does not write
        // while the request is in flight.
        bytes: unsafe { std::slice::from_raw_parts(mapping.ptr, *len) },
        around: around_sizes.iter().zip(around).map(image).next(),
    });
    let request = Request {
        node: message["node"].as_str().unwrap_or(""),
        domain: message["domain"].as_str().unwrap_or("Linear"),
        scale: message["scale"].as_f64().unwrap_or(1.0) as f32,
        params: message["params"].as_object().unwrap_or(&EMPTY),
        inputs: input_sizes.iter().zip(inputs).map(image).collect(),
        live: message["live"].as_bool().unwrap_or(false),
        scene,
        flags,
        told: AtomicBool::new(false),
    };
    let mut out = Outputs {
        images: output_sizes
            .iter()
            .map(|&(width, height, ptr, floats)| {
                // SAFETY: as for the inputs, and each output is a segment of its own, so
                // these are the only references to their memory.
                let pixels = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<f32>(), floats) };
                ImageMut { width, height, pixels }
            })
            .collect(),
        shown: Vec::new(),
        count: outputs.len(),
        values: Map::new(),
        status: None,
        warning: None,
        reports,
        partial,
        flags,
    };
    let handled = handler(&request, &mut out);
    if request.told.load(Ordering::Relaxed) {
        return Ok(Done::Cancelled);
    }
    handled?;
    let written = outputs
        .iter()
        .zip(output_sizes)
        .map(|(entry, (width, height, ..))| {
            json!({ "name": entry["name"], "width": width, "height": height })
        })
        .collect();
    Ok(Done::Written(written, out.values, [out.status, out.warning]))
}

/// The segment called `name`, mapped now if it is not yet.
fn attached(
    mapped: &Mapped,
    name: &str,
    writable: bool,
    len: usize,
) -> Result<Arc<Mapping>, String> {
    // Windows maps as much as the first request needed, and the next may need more of it.
    let known = lock(mapped).get(name).cloned().filter(|m| cfg!(unix) || m.len >= len);
    let mapping = match known {
        Some(mapping) => mapping,
        None => {
            let mapping = Arc::new(Mapping::attach(name, writable, len)?);
            lock(mapped).insert(name.to_owned(), mapping.clone());
            mapping
        }
    };
    if mapping.writable != writable {
        return Err(format!("{name} changed between input and output"));
    }
    Ok(mapping)
}

/// # Safety
/// The pointer has to be to that many floats, which nothing writes for as long as `entry` is
/// borrowed.
unsafe fn input_image<'a>(
    &(width, height, ptr, floats): &(u32, u32, *mut u8, usize),
    entry: &'a Value,
) -> Image<'a> {
    // SAFETY: as the caller says.
    let pixels = unsafe { std::slice::from_raw_parts(ptr.cast::<f32>(), floats) };
    let text = |key: &str| entry[key].as_str().unwrap_or("");
    Image { name: text("name"), width, height, pixels, key: text("key") }
}

static EMPTY: std::sync::LazyLock<Map<String, Value>> = std::sync::LazyLock::new(Map::new);

/// A 3D scene to draw: what a node with an input of `type = "scene"` is given.
///
/// The world is left-handed: `+X` right, `+Y` up, `+Z` ahead of a front view. Colours are
/// linear. Nothing in here but `camera` changes when the camera does, so a worker that keeps
/// what it built of a scene goes by the two keys, the lights, the floor and the environment.
pub struct Scene<'a> {
    /// The input's name in the manifest.
    pub name: &'a str,
    /// The size, at full scale, of the picture the scene was framed for.
    pub canvas: [u32; 2],
    pub camera: Camera,
    pub lights: Vec<Light>,
    /// The colour of the floor, which is at [`Geometry::lowest`], or `None` for no floor.
    pub floor: Option<[f64; 3]>,
    pub environment: Environment<'a>,
    pub geometry: Geometry<'a>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub position: [f64; 3],
    /// Where its picture's right, its top and what is ahead of it are, each of length 1.
    pub right: [f64; 3],
    pub up: [f64; 3],
    pub forward: [f64; 3],
    /// What it turns about, `distance` ahead of it.
    pub target: [f64; 3],
    pub distance: f64,
    /// Half the width of the view one unit ahead, or of the whole view if it is `parallel`.
    /// The height follows from the output's shape.
    pub half_width: f64,
    pub parallel: bool,
    /// The radius of its lens, 0 for a pinhole. Above 0 the picture is sharp `distance`
    /// ahead: a ray starts anywhere on a disc that wide about `position`, across `right` and
    /// `up`, and goes through where the pinhole's ray is at that distance.
    pub lens_radius: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Light {
    pub kind: LightKind,
    pub position: [f64; 3],
    /// Its own axes, each of length 1. A sun and an area light shine along `z`.
    pub x: [f64; 3],
    pub y: [f64; 3],
    pub z: [f64; 3],
    /// Its colour times its strength: the light a surface facing it gets, of which a white
    /// matte one gives back a part in pi each way. From a sun it gets that anywhere, and from a
    /// point or an area light 400 units away, more or less by the square of the distance.
    pub light: [f64; 3],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LightKind {
    /// `angle` is degrees to either side of its middle.
    Sun { angle: f64 },
    /// A ball. `radiance` is what each point of it gives out, to a unit of its area as seen
    /// and of solid angle: `light * 400 * 400 / (pi * radius * radius)`.
    Point { radius: f64, radiance: [f64; 3] },
    /// A rectangle, with half of its sides along `x` and `y`. `radiance` is as a ball's, by
    /// its own area.
    Area { half: [f64; 2], radiance: [f64; 3] },
}

/// What is about the scene.
pub struct Environment<'a> {
    /// What the image is times, or without one the renderer's own sky.
    pub strength: f64,
    /// Degrees the image is turned by.
    pub turn: f64,
    /// A whole view, twice as wide as high: its middle is at `+Z`, `+X` is a quarter of the
    /// image to the right of that, and the top row is straight up. Its size is after the
    /// manifest's `max_side`.
    pub image: Option<Image<'a>>,
}

/// The scene's surface as triangles, straight from shared memory.
pub struct Geometry<'a> {
    /// Equal keys mean equal triangles, across requests and nodes.
    pub key: &'a str,
    /// Whether it is a coarser stand-in while the scene is being changed.
    pub draft: bool,
    /// A ball about all of it.
    pub center: [f64; 3],
    pub radius: f64,
    /// The height of the scene's lowest point.
    pub lowest: Option<f64>,
    pub positions: &'a [[f32; 3]],
    /// Each three indices into `positions`, all of them within it.
    /// `(b - a) x (c - a)` points out of the surface.
    pub triangles: &'a [[u32; 3]],
    /// The way the surface faces at each corner of each triangle, of length 1.
    pub normals: &'a [[[f32; 3]; 3]],
    /// What each triangle is made of: an index into `materials`, within it.
    pub material: &'a [u32],
    pub materials: &'a [Material],
}

/// What a triangle is made of.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material {
    pub color: [f32; 3],
    pub roughness: f32,
    pub metallic: f32,
    /// How much of the reflection `ior` gives a surface that is not a metal it has.
    pub specular: f32,
    pub ior: f32,
    pub transmission: f32,
    pub coat: f32,
    pub coat_roughness: f32,
    pub emission: [f32; 3],
    pub subsurface: f32,
    pub subsurface_color: [f32; 3],
    pub subsurface_radius: f32,
    pub subsurface_anisotropy: f32,
    /// How much of the surface is a lamp's where one is blended into something else. In
    /// `emission` the lamp's light is already times this: add it to what the surface reflects
    /// as it is, or divide it by this for a lamp that is mixed in by this share.
    pub emitter_share: f32,
}

/// What a table of a geometry segment can be made of: four-byte numbers without padding, of
/// which any bits are a value.
///
/// # Safety
/// Only for such.
unsafe trait Plain {}
// SAFETY: arrays of f32 and u32, and a `repr(C)` struct of twenty f32.
unsafe impl Plain for u32 {}
unsafe impl Plain for [f32; 3] {}
unsafe impl Plain for [u32; 3] {}
unsafe impl Plain for [[f32; 3]; 3] {}
unsafe impl Plain for Material {}
const _: () = assert!(size_of::<Material>() == 80);

/// A scene as a request has it, which [`Request::scene`] reads.
struct SceneSource<'a> {
    said: &'a Value,
    /// The geometry's segment, as much of it as the request says is used.
    bytes: &'a [u8],
    around: Option<Image<'a>>,
}

impl SceneSource<'_> {
    fn read(&self) -> Result<Scene<'_>, String> {
        let said = self.said;
        let lights = said["lights"].as_array().map(Vec::as_slice).unwrap_or(&[]);
        let floor = Some(&said["floor"]).filter(|floor| !floor.is_null());
        let around = &said["environment"];
        let canvas: [f64; 2] = numbers(said, "canvas")?;
        Ok(Scene {
            name: said["name"].as_str().unwrap_or(""),
            canvas: canvas.map(|side| side as u32),
            camera: Camera::read(&said["camera"]).map_err(|e| format!("the camera: {e}"))?,
            lights: lights.iter().map(Light::read).collect::<Result<_, _>>()?,
            floor: floor.map(|_| numbers(said, "floor")).transpose()?,
            environment: Environment {
                strength: number(around, "strength")
                    .map_err(|e| format!("the environment: {e}"))?,
                turn: number(around, "turn").map_err(|e| format!("the environment: {e}"))?,
                image: self.around.as_ref().map(|image| Image { ..*image }),
            },
            geometry: self.geometry().map_err(|e| format!("the scene's geometry: {e}"))?,
        })
    }

    fn geometry(&self) -> Result<Geometry<'_>, String> {
        let said = &self.said["geometry"];
        let geometry = Geometry {
            key: said["key"].as_str().unwrap_or(""),
            draft: said["draft"].as_bool().unwrap_or(false),
            center: numbers(&said["bounds"], "center")?,
            radius: number(&said["bounds"], "radius")?,
            lowest: said["lowest"].as_f64(),
            positions: self.table("positions")?,
            triangles: self.table("triangles")?,
            normals: self.table("normals")?,
            material: self.table("material")?,
            materials: self.table("materials")?,
        };
        let count = geometry.triangles.len();
        if geometry.normals.len() != count || geometry.material.len() != count {
            let (normals, material) = (geometry.normals.len(), geometry.material.len());
            return Err(format!("{count} triangles, {normals} normals and {material} materials"));
        }
        // The largest index of each, or 0 where there is no triangle and nothing to look up.
        let corner = geometry.triangles.as_flattened().iter().fold(0, |most, i| most.max(*i));
        let material = geometry.material.iter().fold(0, |most, i| most.max(*i));
        if count > 0 && corner as usize >= geometry.positions.len() {
            return Err(format!("position {corner} of {}", geometry.positions.len()));
        }
        if count > 0 && material as usize >= geometry.materials.len() {
            return Err(format!("material {material} of {}", geometry.materials.len()));
        }
        Ok(geometry)
    }

    /// One of the segment's tables, if it is all within it.
    fn table<T: Plain>(&self, name: &str) -> Result<&[T], String> {
        let said = &self.said["geometry"][name];
        let whole = |key: &str| {
            let value = said[key].as_u64().and_then(|value| usize::try_from(value).ok());
            value.ok_or_else(|| format!("`{name}` has no {key}"))
        };
        let (offset, count) = (whole("offset")?, whole("count")?);
        let end = count.checked_mul(size_of::<T>()).and_then(|len| len.checked_add(offset));
        let bytes = end.and_then(|end| self.bytes.get(offset..end)).ok_or_else(|| {
            format!("`{name}` is {count} entries from {offset}, in {} bytes", self.bytes.len())
        })?;
        if !bytes.as_ptr().cast::<T>().is_aligned() {
            return Err(format!("`{name}` starts at {offset}, not a multiple of 4"));
        }
        // SAFETY: `count` entries within the segment and aligned, both checked above, that any
        // bits are a value of (`Plain`), borrowed for as long as the segment is.
        Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<T>(), count) })
    }
}

impl Camera {
    fn read(said: &Value) -> Result<Self, String> {
        Ok(Self {
            position: numbers(said, "position")?,
            right: numbers(said, "right")?,
            up: numbers(said, "up")?,
            forward: numbers(said, "forward")?,
            target: numbers(said, "target")?,
            distance: number(said, "distance")?,
            half_width: number(said, "half_width")?,
            parallel: said["parallel"].as_bool().unwrap_or(false),
            lens_radius: number(said, "lens_radius")?,
        })
    }
}

impl Light {
    fn read(said: &Value) -> Result<Self, String> {
        let read = || {
            let kind = match said["kind"].as_str().unwrap_or("") {
                "sun" => LightKind::Sun { angle: number(said, "angle")? },
                "point" => LightKind::Point {
                    radius: number(said, "radius")?,
                    radiance: numbers(said, "radiance")?,
                },
                "area" => LightKind::Area {
                    half: numbers(said, "half")?,
                    radiance: numbers(said, "radiance")?,
                },
                other => return Err(format!("this worker knows no light of kind {other:?}")),
            };
            Ok(Self {
                kind,
                position: numbers(said, "position")?,
                x: numbers(said, "x")?,
                y: numbers(said, "y")?,
                z: numbers(said, "z")?,
                light: numbers(said, "light")?,
            })
        };
        read().map_err(|e| format!("a light: {e}"))
    }
}

fn number(said: &Value, key: &str) -> Result<f64, String> {
    said[key].as_f64().ok_or_else(|| format!("`{key}` is no number"))
}

fn numbers<const N: usize>(said: &Value, key: &str) -> Result<[f64; N], String> {
    let list = said[key].as_array().filter(|list| list.len() == N);
    let mut numbers = [0.0; N];
    for (at, number) in numbers.iter_mut().enumerate() {
        let read = list.and_then(|list| list[at].as_f64());
        *number = read.ok_or_else(|| format!("`{key}` is not {N} numbers"))?;
    }
    Ok(numbers)
}

/// Why a body is asked for its drawing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Call {
    /// Something it can read has changed, or it is on screen for the first time.
    Draw,
    Press,
    Drag,
    Release,
    Wheel,
    Action,
}

/// What the pointer did, in graph units from the body's top-left corner.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Event {
    /// The region pressed, wherever the pointer is by now, or the one under the wheel.
    pub region: String,
    pub x: f32,
    pub y: f32,
    /// From where the press was.
    pub dx: f32,
    pub dy: f32,
    /// The wheel's, above 0 away from the user.
    pub delta: f32,
    /// "left", "middle" or "right".
    pub button: String,
    pub shift: bool,
    pub alt: bool,
    /// Command, or Ctrl.
    pub cmd: bool,
    /// 2 for the second press of a double click.
    pub clicks: u32,
}

/// The pointer over a region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cursor {
    Default,
    Crosshair,
    Grab,
    Grabbing,
    NwseResize,
    NeswResize,
    Text,
    Pointer,
    Move,
    EwResize,
    NsResize,
    Alias,
}

impl Cursor {
    fn name(self) -> &'static str {
        match self {
            Cursor::Default => "default",
            Cursor::Crosshair => "crosshair",
            Cursor::Grab => "grab",
            Cursor::Grabbing => "grabbing",
            Cursor::NwseResize => "nwse-resize",
            Cursor::NeswResize => "nesw-resize",
            Cursor::Text => "text",
            Cursor::Pointer => "pointer",
            Cursor::Move => "move",
            Cursor::EwResize => "ew-resize",
            Cursor::NsResize => "ns-resize",
            Cursor::Alias => "alias",
        }
    }
}

/// Where a text is, about its `x`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Align {
    Left,
    Center,
    Right,
}

/// One node's body: what it may read, what it can ask for, and the drawing. A handler first
/// deals with what happened, then draws all of it:
///
/// ```ignore
/// if let Some(drag) = body.dragged("low") {
///     body.set("low", ((drag.x - 10.0) / (body.width() - 20.0)).clamp(0.0, 1.0));
/// }
/// let x = 10.0 + body.f32("low") * (body.width() - 20.0);
/// body.top(60.0);
/// body.rect(10.0, 10.0, body.width() - 20.0, 24.0, "body.panel");
/// body.line(x, 10.0, x, 34.0, "body.handle").width(2.0);
/// body.region("low", x - 6.0, 10.0, 12.0, 24.0, Cursor::EwResize);
/// ```
///
/// Nothing is kept from call to call but `state`, which m00d holds: after a restart of the
/// worker the next call goes on from there.
pub struct Body {
    /// The node's id in the manifest, such as "pixel-sort".
    pub node: String,
    /// This node's own, to keep things in such as which tab shows. It lasts for the session
    /// and is not saved. It may change only while something is being dealt with, not in a
    /// [`Call::Draw`], as is the case with everything the node can be asked to do.
    pub state: Map<String, Value>,
    call: Call,
    event: Option<Event>,
    action: String,
    input: Value,
    /// `state` as it came.
    was: Map<String, Value>,
    list: Vec<Value>,
    effects: Map<String, Value>,
    layout: Map<String, Value>,
    /// The first number that was none.
    wrong: Option<String>,
}

impl Body {
    fn read(mut message: Value) -> Self {
        let mut input = message["input"].take();
        let state = input["state"].as_object().cloned().unwrap_or_default();
        if !input["params"].is_object() {
            input["params"] = json!({});
        }
        let event = message.get("event").filter(|event| event.is_object()).map(|event| {
            let number = |key: &str| event[key].as_f64().unwrap_or(0.0) as f32;
            let text = |key: &str| event[key].as_str().unwrap_or("").to_owned();
            let held = |key: &str| event[key].as_bool().unwrap_or(false);
            Event {
                region: text("region"),
                x: number("x"),
                y: number("y"),
                dx: number("dx"),
                dy: number("dy"),
                delta: number("delta"),
                button: text("button"),
                shift: held("shift"),
                alt: held("alt"),
                cmd: held("cmd"),
                clicks: number("clicks") as u32,
            }
        });
        Self {
            node: message["node"].as_str().unwrap_or("").to_owned(),
            call: match message["call"].as_str() {
                Some("press") => Call::Press,
                Some("drag") => Call::Drag,
                Some("release") => Call::Release,
                Some("wheel") => Call::Wheel,
                Some("action") => Call::Action,
                _ => Call::Draw,
            },
            event,
            action: message["event"]["action"].as_str().unwrap_or("").to_owned(),
            input,
            was: state.clone(),
            state,
            list: Vec::new(),
            effects: Map::new(),
            layout: Map::new(),
            wrong: None,
        }
    }

    fn answer(mut self, number: u64) -> Value {
        if let Some(wrong) = self.wrong {
            return json!({ "body": number, "error": wrong });
        }
        if self.state != self.was {
            self.effects.insert("state".into(), self.state.into());
        }
        let mut answer = json!({ "body": number, "list": self.list, "effects": self.effects });
        // Left out, m00d keeps the room it has given.
        if !self.layout.is_empty() {
            answer["layout"] = self.layout.into();
        }
        answer
    }

    // What happened.

    pub fn call(&self) -> Call {
        self.call
    }

    /// What the pointer did, for a press, a drag, a release or the wheel.
    pub fn event(&self) -> Option<Event> {
        self.event.clone().filter(|_| self.call != Call::Action)
    }

    fn event_on(&self, call: Call, region: &str) -> Option<Event> {
        self.event().filter(|event| self.call == call && event.region == region)
    }

    /// A press on this region just now.
    pub fn pressed(&self, region: &str) -> Option<Event> {
        self.event_on(Call::Press, region)
    }

    /// A move during a press on this region, wherever the pointer is. Of several moves made
    /// while the worker was busy only the last comes, so go by where it is (`x`, or `dx` from
    /// where the press was), not by how often.
    pub fn dragged(&self, region: &str) -> Option<Event> {
        self.event_on(Call::Drag, region)
    }

    /// The end of a press on this region, let go or cut short.
    pub fn released(&self, region: &str) -> Option<Event> {
        self.event_on(Call::Release, region)
    }

    /// The wheel over this region, which has to be one that [takes it](Shape::wheel).
    pub fn wheeled(&self, region: &str) -> Option<Event> {
        self.event_on(Call::Wheel, region)
    }

    /// Whether the `button` row with this `action` was pressed.
    pub fn action(&self, name: &str) -> bool {
        self.call == Call::Action && self.action == name
    }

    // The node.

    pub fn width(&self) -> f32 {
        self.input["width"].as_f64().unwrap_or(0.0) as f32
    }

    pub fn height(&self) -> f32 {
        self.input["height"].as_f64().unwrap_or(0.0) as f32
    }

    pub fn selected(&self) -> bool {
        self.input["selected"].as_bool().unwrap_or(false)
    }

    /// Whether the pointer is over this region.
    pub fn hover(&self, region: &str) -> bool {
        self.input["hover"] == region
    }

    /// Whether this region is being pressed.
    pub fn active(&self, region: &str) -> bool {
        self.input["active"] == region
    }

    /// Whether a link drives this param. Setting it then changes nothing that shows.
    pub fn driven(&self, key: &str) -> bool {
        self.input["driven"].as_array().is_some_and(|keys| keys.iter().any(|k| k == key))
    }

    /// The stored value of a param, with what was `set` in this call. Not what a link
    /// delivers, and not as a request has it: angles are in degrees and colours are text.
    pub fn param(&self, key: &str) -> &Value {
        &self.input["params"][key]
    }

    pub fn f32(&self, key: &str) -> f32 {
        self.param(key).as_f64().unwrap_or(0.0) as f32
    }

    pub fn bool(&self, key: &str) -> bool {
        self.param(key).as_bool().unwrap_or(false)
    }

    pub fn str(&self, key: &str) -> &str {
        self.param(key).as_str().unwrap_or("")
    }

    /// What the node published while running, such as "status". Null if it did not.
    pub fn info(&self, key: &str) -> &Value {
        &self.input["info"][key]
    }

    // What the node is asked to do.

    /// Stores a param. m00d holds a number to the param's range; hold it yourself too, or the
    /// drawing shows the other value until m00d has asked for it again.
    pub fn set(&mut self, key: &str, value: impl Into<Value>) {
        let value = value.into();
        if value.is_null() {
            self.wrong.get_or_insert_with(|| format!("set({key:?}): not a finite number"));
        }
        self.input["params"][key] = value.clone();
        let set = self.effects.entry("set").or_insert_with(|| json!({}));
        set[key] = value;
    }

    /// Opens the colour picker on a `color` or `color_alpha` param, which it then sets.
    pub fn pick_color(&mut self, key: &str) {
        self.effects.insert("pick_color".into(), json!(key));
    }

    /// Opens a field to type a number param in, over this rectangle.
    pub fn prompt_number(&mut self, key: &str, x: f32, y: f32, w: f32, h: f32) {
        let mut prompt = self.numbers("prompt_number", [("x", x), ("y", y), ("w", w), ("h", h)]);
        prompt.insert("key".into(), json!(key));
        self.effects.insert("prompt_number".into(), prompt.into());
    }

    /// Asks for a node size. m00d keeps the node large enough for its content.
    pub fn resize(&mut self, w: f32, h: f32) {
        self.numbers("resize", [("w", w), ("h", h)]);
        self.effects.insert("resize".into(), json!([w, h]));
    }

    /// The room the body wants above the widget rows.
    pub fn top(&mut self, top: f32) {
        let top = self.numbers("top", [("top", top)]);
        self.layout.extend(top);
    }

    /// The least size the node may have.
    pub fn min_size(&mut self, w: f32, h: f32) {
        let size = self.numbers("min_size", [("min_width", w), ("min_height", h)]);
        self.layout.extend(size);
    }

    // The drawing. A colour is a theme token such as "body.panel", or "#rrggbb" or
    // "#rrggbbaa". What a shape may have besides is added to it: `.width(2.0)`.

    /// Numbers by name. JSON has no way to write NaN or an infinity, so such a one is told
    /// here, by name, in place of the drawing.
    fn numbers<const N: usize>(
        &mut self,
        what: &str,
        numbers: [(&str, f32); N],
    ) -> Map<String, Value> {
        for (name, value) in numbers {
            if !value.is_finite() {
                self.wrong.get_or_insert_with(|| format!("{what}: {name} is {value}"));
            }
        }
        numbers.into_iter().map(|(name, value)| (name.to_owned(), json!(value))).collect()
    }

    fn shape<const N: usize>(&mut self, op: &'static str, numbers: [(&str, f32); N]) -> Shape<'_> {
        let mut shape = self.numbers(op, numbers);
        shape.insert("op".into(), json!(op));
        self.list.push(shape.into());
        Shape { body: self, op }
    }

    pub fn rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: &str) {
        self.shape("rect", [("x", x), ("y", y), ("w", w), ("h", h)]).with("color", color);
    }

    pub fn round_rect(&mut self, x: f32, y: f32, w: f32, h: f32, radius: f32, color: &str) {
        let numbers = [("x", x), ("y", y), ("w", w), ("h", h), ("radius", radius)];
        self.shape("round_rect", numbers).with("color", color);
    }

    /// A line inside the edge. May have `width` (1) and `radius` (0).
    pub fn stroke_rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: &str) -> Shape<'_> {
        self.shape("stroke_rect", [("x", x), ("y", y), ("w", w), ("h", h)]).with("color", color)
    }

    pub fn circle(&mut self, x: f32, y: f32, radius: f32, color: &str) {
        self.shape("circle", [("x", x), ("y", y), ("radius", radius)]).with("color", color);
    }

    /// A circle's outline. May have a `width` (1).
    pub fn ring(&mut self, x: f32, y: f32, radius: f32, color: &str) -> Shape<'_> {
        self.shape("ring", [("x", x), ("y", y), ("radius", radius)]).with("color", color)
    }

    /// May have a `width` (1).
    pub fn line(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, color: &str) -> Shape<'_> {
        self.shape("line", [("x1", x1), ("y1", y1), ("x2", x2), ("y2", y2)]).with("color", color)
    }

    /// Straight segments through the points. Give it `fill`, `stroke` or both; it may have a
    /// `width` (1) and be `closed`.
    pub fn path(&mut self, points: &[[f32; 2]]) -> Shape<'_> {
        if let Some([x, y]) = points.iter().find(|p| !(p[0].is_finite() && p[1].is_finite())) {
            self.wrong.get_or_insert_with(|| format!("path: a point is {x}, {y}"));
        }
        self.shape("path", []).with("points", json!(points))
    }

    /// One line; `y` is the baseline. May have a `size` (10), a `color` ("body.text") and an
    /// `align` (left).
    pub fn text(&mut self, x: f32, y: f32, text: impl std::fmt::Display) -> Shape<'_> {
        let shape = self.shape("text", [("x", x), ("y", y)]);
        shape.with("text", text.to_string()).with("color", "body.text")
    }

    /// The preview of an output, which the node's `preview` in the manifest must list. May
    /// have an `output` (0) and a `radius` (0).
    pub fn image(&mut self, x: f32, y: f32, w: f32, h: f32) -> Shape<'_> {
        self.shape("image", [("x", x), ("y", y), ("w", w), ("h", h)])
    }

    /// An area that takes presses. The one drawn last is on top. May take the `wheel`.
    pub fn region(
        &mut self,
        name: &str,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        cursor: Cursor,
    ) -> Shape<'_> {
        let shape = self.shape("region", [("x", x), ("y", y), ("w", w), ("h", h)]);
        shape.with("id", name).with("cursor", cursor.name())
    }

    /// What `draw` draws is cut off at the rectangle, its regions too.
    pub fn clip(&mut self, x: f32, y: f32, w: f32, h: f32, draw: impl FnOnce(&mut Body)) {
        self.group("clip", [("x", x), ("y", y), ("w", w), ("h", h)], draw);
    }

    /// What `draw` draws, more transparent.
    pub fn alpha(&mut self, alpha: f32, draw: impl FnOnce(&mut Body)) {
        self.group("alpha", [("alpha", alpha)], draw);
    }

    fn group<const N: usize>(
        &mut self,
        op: &'static str,
        numbers: [(&str, f32); N],
        draw: impl FnOnce(&mut Body),
    ) {
        let outside = std::mem::take(&mut self.list);
        draw(self);
        let inside = std::mem::replace(&mut self.list, outside);
        self.shape(op, numbers).with("ops", inside);
    }
}

/// The shape just drawn, for what it may have besides. Each drawing call says what that is;
/// m00d takes no notice of the rest.
pub struct Shape<'a> {
    body: &'a mut Body,
    op: &'static str,
}

impl Shape<'_> {
    fn with(self, name: &str, value: impl Into<Value>) -> Self {
        if let Some(shape) = self.body.list.last_mut() {
            shape[name] = value.into();
        }
        self
    }

    fn number(self, name: &str, value: f32) -> Self {
        self.body.numbers(self.op, [(name, value)]);
        self.with(name, value)
    }

    pub fn width(self, width: f32) -> Self {
        self.number("width", width)
    }

    pub fn radius(self, radius: f32) -> Self {
        self.number("radius", radius)
    }

    pub fn size(self, size: f32) -> Self {
        self.number("size", size)
    }

    pub fn color(self, color: &str) -> Self {
        self.with("color", color)
    }

    pub fn align(self, align: Align) -> Self {
        self.with(
            "align",
            match align {
                Align::Left => "left",
                Align::Center => "center",
                Align::Right => "right",
            },
        )
    }

    pub fn fill(self, color: &str) -> Self {
        self.with("fill", color)
    }

    pub fn stroke(self, color: &str) -> Self {
        self.with("stroke", color)
    }

    /// Which output, by its number from 0.
    pub fn output(self, output: u32) -> Self {
        self.with("slot", output)
    }

    pub fn closed(self) -> Self {
        self.with("closed", true)
    }

    /// The wheel over this region comes to the body, and does not zoom the canvas. m00d
    /// cannot wait to be told as it turns, so it goes by the last drawing.
    pub fn wheel(self) -> Self {
        self.with("wheel", true)
    }
}

/// One of m00d's segments, mapped into this process until dropped.
struct Mapping {
    ptr: *mut u8,
    len: usize,
    writable: bool,
}

// SAFETY: plain memory, mapped until this is dropped, on whichever thread. Who may read and
// write it when is up to `answer`, which alone uses `ptr`.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

#[cfg(unix)]
mod sys {
    #[cfg(target_os = "macos")]
    use std::ffi::c_char;
    use std::ffi::{c_int, c_void};

    pub const O_RDONLY: c_int = 0;
    pub const O_RDWR: c_int = 2;
    pub const PROT_READ: c_int = 1;
    pub const PROT_WRITE: c_int = 2;
    pub const MAP_SHARED: c_int = 1;

    unsafe extern "C" {
        // Variadic on macOS, where a mode would follow for O_CREAT; nothing does here.
        #[cfg(target_os = "macos")]
        pub fn shm_open(name: *const c_char, oflag: c_int, ...) -> c_int;
        pub fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> c_int;
    }
}

#[cfg(unix)]
impl Mapping {
    fn attach(name: &str, writable: bool, _len: usize) -> Result<Mapping, String> {
        use std::os::fd::AsRawFd;
        let fail = |e: std::io::Error| format!("{name}: {e}");
        // glibc's shm_open is an open() in /dev/shm, which needs no librt.
        #[cfg(not(target_os = "macos"))]
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(writable)
            .open(format!("/dev/shm/{}", name.trim_start_matches('/')))
            .map_err(fail)?;
        #[cfg(target_os = "macos")]
        let file = {
            use std::os::fd::FromRawFd;
            let c_name = std::ffi::CString::new(name).map_err(|e| e.to_string())?;
            let flags = if writable { sys::O_RDWR } else { sys::O_RDONLY };
            // SAFETY: a valid C string; without O_CREAT no mode follows.
            let fd = unsafe { sys::shm_open(c_name.as_ptr(), flags) };
            if fd < 0 {
                return Err(fail(std::io::Error::last_os_error()));
            }
            // SAFETY: a new descriptor that nothing else owns.
            unsafe { std::fs::File::from_raw_fd(fd) }
        };
        let len = file.metadata().map_err(fail)?.len() as usize;
        if len == 0 {
            return Err(format!("{name} is empty"));
        }
        let prot = if writable { sys::PROT_READ | sys::PROT_WRITE } else { sys::PROT_READ };
        // SAFETY: maps the whole object; the descriptor may close once it is mapped.
        let ptr = unsafe {
            sys::mmap(std::ptr::null_mut(), len, prot, sys::MAP_SHARED, file.as_raw_fd(), 0)
        };
        if ptr as isize == -1 {
            return Err(fail(std::io::Error::last_os_error()));
        }
        Ok(Mapping { ptr: ptr.cast(), len, writable })
    }
}

#[cfg(unix)]
impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: the range mmap returned, unmapped once.
        unsafe { sys::munmap(self.ptr.cast(), self.len) };
    }
}

#[cfg(windows)]
mod sys {
    use std::ffi::c_void;

    pub const FILE_MAP_WRITE: u32 = 2;
    pub const FILE_MAP_READ: u32 = 4;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn OpenFileMappingW(access: u32, inherit: i32, name: *const u16) -> *mut c_void;
        pub fn MapViewOfFile(
            mapping: *mut c_void,
            access: u32,
            offset_high: u32,
            offset_low: u32,
            bytes: usize,
        ) -> *mut c_void;
        pub fn UnmapViewOfFile(address: *const c_void) -> i32;
        pub fn CloseHandle(handle: *mut c_void) -> i32;
    }
}

#[cfg(windows)]
impl Mapping {
    fn attach(name: &str, writable: bool, len: usize) -> Result<Mapping, String> {
        let wide: Vec<u16> = name.encode_utf16().chain([0]).collect();
        let access =
            if writable { sys::FILE_MAP_READ | sys::FILE_MAP_WRITE } else { sys::FILE_MAP_READ };
        // SAFETY: a NUL-terminated wide string.
        let handle = unsafe { sys::OpenFileMappingW(access, 0, wide.as_ptr()) };
        if handle.is_null() {
            return Err(format!("{name}: {}", std::io::Error::last_os_error()));
        }
        // A view of exactly what this request needs; asking for more than the section
        // holds fails rather than mapping past its end. The view keeps the section alive
        // after the handle closes.
        // SAFETY: the handle was just opened.
        let ptr = unsafe { sys::MapViewOfFile(handle, access, 0, 0, len) };
        let error = std::io::Error::last_os_error();
        // SAFETY: as above, closed once.
        unsafe { sys::CloseHandle(handle) };
        if ptr.is_null() {
            return Err(format!("{name}: {error}"));
        }
        Ok(Mapping { ptr: ptr.cast(), len, writable })
    }
}

#[cfg(windows)]
impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: the view MapViewOfFile returned, unmapped once.
        unsafe { sys::UnmapViewOfFile(self.ptr.cast()) };
    }
}

// Colour helpers, matching m00d's prelude.wgsl so a worker sees what a shader would.

/// Below this alpha, colour is left as it is rather than divided: additive light can
/// have colour with no coverage.
const ALPHA_EPSILON: f32 = 1e-6;

pub fn unpremultiply(c: [f32; 4]) -> [f32; 4] {
    if c[3].abs() < ALPHA_EPSILON { c } else { [c[0] / c[3], c[1] / c[3], c[2] / c[3], c[3]] }
}

pub fn premultiply(c: [f32; 4]) -> [f32; 4] {
    if c[3].abs() < ALPHA_EPSILON { c } else { [c[0] * c[3], c[1] * c[3], c[2] * c[3], c[3]] }
}

/// Extended sRGB encode: odd-symmetric and unbounded, so HDR and negatives survive.
pub fn srgb_encode(linear: f32) -> f32 {
    let a = linear.abs();
    let encoded = if a <= 0.003_130_8 { a * 12.92 } else { 1.055 * a.powf(1.0 / 2.4) - 0.055 };
    encoded.copysign(linear)
}

pub fn srgb_decode(encoded: f32) -> f32 {
    let a = encoded.abs();
    let linear = if a <= 0.040_45 { a / 12.92 } else { ((a + 0.055) / 1.055).powf(2.4) };
    linear.copysign(encoded)
}

/// Rec.601 weights on encoded values in Gamma, as m00d's web nodes did; Rec.709 on
/// linear values.
pub fn luma_for_domain(rgb: [f32; 3], domain: &str) -> f32 {
    let w = if domain == "Gamma" { [0.299, 0.587, 0.114] } else { [0.2126, 0.7152, 0.0722] };
    rgb[0] * w[0] + rgb[1] * w[1] + rgb[2] * w[2]
}
