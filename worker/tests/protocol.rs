//! The worker as m00d has it: started, sent requests with their pictures and triangles in shared
//! memory, and read. It draws with the machine's GPU.
#![cfg(unix)]

mod driver;

use std::process::Command;
use std::time::{Duration, Instant};

use driver::{Segment, Tables, Worker};
use serde_json::{Value, json};

fn start() -> Worker {
    let command = Command::new(env!("CARGO_BIN_EXE_m00dtool-solstrale-worker"));
    let worker =
        Worker::start(command, &["progress", "cancel", "release", "concurrent", "partial"]);
    let features = worker.hello["features"].as_array().unwrap();
    assert!(
        features.contains(&json!("partial")) && worker.hello["at_once"] == 4,
        "{}",
        worker.hello
    );
    worker
}

/// A ball of 100 in radius, `around` faces about its middle.
fn ball(around: u32) -> Tables {
    let down = around / 2;
    let at = |x: u32, y: u32| {
        let (turn, tilt) = (
            x as f32 / around as f32 * std::f32::consts::TAU,
            y as f32 / down as f32 * std::f32::consts::PI,
        );
        [tilt.sin() * turn.sin(), tilt.cos(), tilt.sin() * turn.cos()]
    };
    let (mut positions, mut triangles, mut normals) = (Vec::new(), Vec::new(), Vec::new());
    for y in 0..down {
        for x in 0..around {
            let corners = [at(x, y), at(x + 1, y), at(x + 1, y + 1), at(x, y + 1)];
            let first = positions.len() as u32;
            positions.extend(corners.map(|p| p.map(|c| c * 100.0)));
            // At the poles two corners are one, and one of the two triangles is none.
            for (index, triangle) in [[0, 2, 1], [0, 3, 2]].into_iter().enumerate() {
                if (index == 0 && y == 0) || (index == 1 && y + 1 == down) {
                    continue;
                }
                triangles.push(triangle.map(|corner| first + corner));
                normals.push(
                    <[f32; 9]>::try_from(triangle.map(|c| corners[c as usize]).as_flattened())
                        .unwrap(),
                );
            }
        }
    }
    let mut tables = Tables::default();
    tables.floats("positions", &positions);
    tables.indices("triangles", &triangles);
    tables.floats("normals", &normals);
    tables.indices("material", &vec![[0]; triangles.len()]);
    // A matte, of no reflection.
    let mut material = [0.0; 20];
    material[..4].copy_from_slice(&[0.8, 0.8, 0.8, 0.5]);
    material[6] = 1.5;
    tables.floats("materials", &[material]);
    tables
}

/// The ball in white light from the right, looked at from the front.
struct Shot {
    tables: Tables,
    geometry: Segment,
    output: Segment,
    size: (u32, u32),
}

impl Shot {
    fn new(size: (u32, u32), around: u32) -> Self {
        let tables = ball(around);
        let geometry = Segment::holding(&tables.bytes);
        let output = Segment::new((size.0 * size.1 * 16) as usize);
        Self { tables, geometry, output, size }
    }

    fn request(&self, id: u64, samples: u32, live: bool) -> Value {
        let mut geometry = self.tables.layout.clone();
        let said = json!({
            "shm": self.geometry.name, "key": "ball", "bytes": self.tables.bytes.len(),
            "draft": false, "bounds": { "center": [0, 0, 0], "radius": 100.0 }, "lowest": -100.0,
        });
        geometry.extend(said.as_object().unwrap().clone());
        json!({
            "id": id, "node": "render", "scale": 1.0, "domain": "Linear",
            "params": {
                "canvasWidth": 0, "canvasHeight": 0, "samples": samples, "bounces": 4, "detail": "Medium",
                "denoise": false, "backgroundColor": [0.1, 0.1, 0.1, 1.0], "toneMap": "None",
                "exposure": 0.0,
            },
            "inputs": [],
            "outputs": [{
                "name": "image", "shm": self.output.name,
                "width": self.size.0, "height": self.size.1,
            }],
            "live": live,
            "scene": {
                "name": "scene", "canvas": [self.size.0, self.size.1],
                "camera": camera(0.0),
                "lights": [{
                    "kind": "sun", "position": [0, 0, 0], "x": [0, 0, 1], "y": [0, 1, 0],
                    "z": [-1, 0, 0], "light": [2, 2, 2], "angle": 1.0,
                }],
                "floor": null,
                "environment": { "strength": 1.0, "turn": 0.0 },
                "geometry": geometry,
            },
        })
    }

    fn pixel(&self, pixels: &[f32], x: f32, y: f32) -> [f32; 4] {
        let (width, height) = (self.size.0 as f32, self.size.1 as f32);
        let at = ((y * height) as usize * self.size.0 as usize + (x * width) as usize) * 4;
        pixels[at..at + 4].try_into().unwrap()
    }
}

/// From the front, turned about the ball by some degrees.
fn camera(turn: f64) -> Value {
    let (sin, cos) = turn.to_radians().sin_cos();
    json!({
        "position": [-400.0 * sin, 0, -400.0 * cos], "right": [cos, 0, -sin], "up": [0, 1, 0],
        "forward": [sin, 0, cos], "target": [0, 0, 0], "distance": 400.0, "half_width": 0.36,
        "parallel": false, "lens_radius": 0.0,
    })
}

#[test]
fn a_scene_is_drawn_a_little_at_a_time() {
    let mut worker = start();
    let shot = Shot::new((160, 120), 48);
    worker.send(&shot.request(1, 2000, false));
    let (mut partial, mut last) = (Vec::new(), 0.0);
    let reply = loop {
        let line = worker.next();
        if line.get("ok").is_some() {
            break line;
        }
        if line["partial"] == true {
            let progress = line["progress"].as_f64().unwrap();
            assert!(progress > last, "{line} after {last}");
            last = progress;
            partial.push((Instant::now(), line["status"].as_str().unwrap().to_owned()));
            // Whole every time, down to its last pixel, and opaque.
            let pixels = shot.output.floats();
            assert!(pixels[..160 * 120 * 4].chunks(4).all(|p| p[3] == 1.0 && p[0] > 0.0));
            worker.send(&json!({ "taken": 1 }));
        }
    };
    assert_eq!((&reply["ok"], &reply["status"]), (&json!(true), &json!("2000 samples")), "{reply}");
    assert_eq!(reply["outputs"], json!([{ "name": "image", "width": 160, "height": 120 }]));
    assert!(partial.len() > 1 && partial[0].1.ends_with(" / 2000 samples"), "{partial:?}");
    // The first at once, and the others no closer than a tenth of a second, less what it takes
    // a line to get here.
    assert!(partial.windows(2).all(|two| two[1].0 - two[0].0 > Duration::from_millis(80)));

    // The sun is on the right, as the scene has it: the picture is the right way about.
    let pixels = shot.output.floats();
    let (lit, dark) = (shot.pixel(&pixels, 0.7, 0.5)[0], shot.pixel(&pixels, 0.3, 0.5)[0]);
    // A matte of 0.8 in the sky's 0.1, and where the ray meets the ball at 45.5 of its 100 to the
    // right also in a light of 2 at that slant.
    let expected = 0.8 * (2.0 / std::f32::consts::PI * 0.455 + 0.1);
    assert!((lit - expected).abs() < 0.01 && (dark - 0.08).abs() < 0.002, "{lit} {dark}");
    let sky = shot.pixel(&pixels, 0.02, 0.02);
    assert!((sky[0] - 0.1).abs() < 1e-3, "{sky:?}");

    // Another look is the same picture shown another way, with nothing traced again.
    let mut look = shot.request(2, 2000, false);
    look["params"]["exposure"] = json!(1.0);
    let began = Instant::now();
    worker.send(&look);
    assert_eq!(worker.reply(2)["ok"], true);
    assert!(began.elapsed() < Duration::from_millis(200), "{:?}", began.elapsed());
    let brighter = shot.output.floats();
    let shown = 160 * 120 * 4;
    assert!(
        brighter[..shown]
            .iter()
            .zip(&pixels)
            .enumerate()
            .all(|(at, (b, p))| { if at % 4 == 3 { *b == 1.0 } else { *b == 2.0 * p } })
    );
}

#[test]
fn a_cancel_is_answered_at_once_and_the_next_camera_goes_on_from_there() {
    let mut worker = start();
    let shot = Shot::new((640, 480), 96);
    let mut id = 0;
    let mut ask = |worker: &mut Worker, turn: f64| {
        id += 1;
        let mut request = shot.request(id, 60_000, true);
        request["scene"]["camera"] = camera(turn);
        worker.send(&request);
        id
    };
    // The picture of a request that is far from done, and how long it was in coming.
    let first = |worker: &mut Worker, id: u64| {
        let began = Instant::now();
        loop {
            let line = worker.next();
            assert_eq!(line["id"], id, "{line}");
            assert!(line.get("ok").is_none(), "{line}");
            if line["partial"] == true {
                worker.send(&json!({ "taken": id }));
                return began.elapsed();
            }
        }
    };
    let cancel = |worker: &mut Worker, id: u64| {
        worker.send(&json!({ "cancel": id }));
        let began = Instant::now();
        loop {
            let line = worker.next();
            assert_eq!(line["id"], id, "{line}");
            if line["partial"] == true {
                worker.send(&json!({ "taken": id }));
            }
            if line["ok"] == false {
                assert_eq!(line["cancelled"], true, "{line}");
                return began.elapsed();
            }
        }
    };
    let now = ask(&mut worker, 0.0);
    let built = first(&mut worker, now);
    cancel(&mut worker, now);
    let (mut waits, mut stops) = (Vec::new(), Vec::new());
    for turn in 1..=30 {
        let now = ask(&mut worker, f64::from(turn) * 3.0);
        waits.push(first(&mut worker, now));
        stops.push(cancel(&mut worker, now));
    }
    waits.sort();
    stops.sort();
    eprintln!(
        "first {built:?}, then {:?}, at most {:?}; cancelled in {:?}, at most {:?}",
        waits[15], waits[29], stops[15], stops[29]
    );
    // The scene is not built again for a camera.
    assert!(waits[15] < Duration::from_millis(100), "{waits:?}");
    assert!(stops[15] < Duration::from_millis(50), "{stops:?}");
    // From where the sun is, the ball is lit in the middle.
    let now = ask(&mut worker, -90.0);
    first(&mut worker, now);
    cancel(&mut worker, now);
    let pixels = shot.output.floats();
    assert!(shot.pixel(&pixels, 0.5, 0.5)[0] > 0.5);
}

#[test]
fn a_lens_blurs_what_is_off_its_focus() {
    let mut worker = start();
    let shot = Shot::new((160, 120), 48);
    // Just right of the ball's outline, on the side the light is from.
    let mut beside = |id: u64, radius: f64, distance: f64| {
        let mut request = shot.request(id, 64, false);
        request["scene"]["camera"]["lens_radius"] = json!(radius);
        request["scene"]["camera"]["distance"] = json!(distance);
        worker.send(&request);
        let reply = worker.reply(id);
        assert_eq!(reply["ok"], true, "{reply}");
        shot.pixel(&shot.output.floats(), 0.93, 0.5)[0]
    };
    let pinhole = beside(1, 0.0, 400.0);
    // Focused on the ball the lens leaves its outline where it was.
    let sharp = beside(2, 15.0, 400.0);
    assert!((sharp - pinhole).abs() < 0.01, "{sharp} for {pinhole}");
    // Focused well in front of it, the ball is spread over the sky beside it.
    let soft = beside(3, 15.0, 50.0);
    assert!(soft > pinhole + 0.05, "{soft} for {pinhole}");
}

#[test]
fn requests_of_two_nodes_do_not_wait_for_one_another() {
    let mut worker = start();
    let (slow, quick) = (Shot::new((320, 240), 48), Shot::new((64, 64), 48));
    worker.send(&slow.request(1, 60_000, false));
    while worker.next()["partial"] != true {}
    worker.send(&quick.request(2, 16, false));
    loop {
        let line = worker.next();
        if line["id"] == 2 && line["partial"] == true {
            worker.send(&json!({ "taken": 2 }));
        }
        if line.get("ok").is_some() {
            assert_eq!((&line["id"], &line["ok"]), (&json!(2), &json!(true)), "{line}");
            break;
        }
    }
    // Stopped in the middle of the other, with a picture out that nobody takes.
    let (status, took) = worker.close();
    assert!(status.success() && took < Duration::from_secs(3), "{status} {took:?}");
}

#[test]
fn a_lamp_beside_a_sun_is_warned_of_with_every_line() {
    let mut worker = start();
    let shot = Shot::new((32, 32), 24);
    let mut both = shot.request(1, 64, false);
    let mut lamp = both["scene"]["lights"][0].clone();
    lamp["kind"] = json!("point");
    lamp["position"] = json!([300, 300, -300]);
    (lamp["radius"], lamp["radiance"]) = (json!(20.0), json!([200, 200, 200]));
    both["scene"]["lights"].as_array_mut().unwrap().push(lamp.clone());
    worker.send(&both);
    loop {
        let line = worker.next();
        assert!(line["warning"].as_str().unwrap().contains("beside a sun"), "{line}");
        if line["partial"] == true {
            worker.send(&json!({ "taken": 1 }));
        }
        if line.get("ok").is_some() {
            assert_eq!(line["ok"], true, "{line}");
            break;
        }
    }
    // Either by itself is drawn well.
    let mut alone = shot.request(2, 4, false);
    worker.send(&alone);
    assert!(worker.reply(2).get("warning").is_none());
    alone["id"] = json!(3);
    alone["scene"]["lights"] = json!([lamp]);
    worker.send(&alone);
    assert!(worker.reply(3).get("warning").is_none());
}

#[test]
fn a_scene_that_cannot_be_drawn_is_an_error_and_the_next_is_drawn() {
    let mut worker = start();
    let shot = Shot::new((32, 32), 24);
    let mut dark = shot.request(1, 4, false);
    dark["scene"]["lights"] = json!([]);
    dark["scene"]["environment"]["strength"] = json!(0.0);
    worker.send(&dark);
    let error = worker.reply(1)["error"].to_string();
    assert!(error.contains("Solstrale: ") && error.contains("at least one light"), "{error}");
    let mut empty = shot.request(2, 4, false);
    empty["scene"]["geometry"]["key"] = json!("nothing");
    for table in ["triangles", "normals", "material"] {
        empty["scene"]["geometry"][table]["count"] = json!(0);
    }
    worker.send(&empty);
    assert!(worker.reply(2)["error"].to_string().contains("nothing in the scene"));
    worker.send(&shot.request(3, 4, false));
    assert_eq!(worker.reply(3)["status"], "4 samples");
}
