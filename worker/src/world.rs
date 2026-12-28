//! The scene as Solstrale is given it: the stage it stands on, its lights, its floor, its sky
//! and its camera.

use solstrale::camera::CameraConfig;
use solstrale::geo::Uv;
use solstrale::geo::transformation::NopTransformer;
use solstrale::geo::vec3::Vec3;
use solstrale::hittable::{Bvh, Hittables, Quad, Sphere, Triangle};
use solstrale::material::{DiffuseLight, Materials};

use crate::m00d_worker::{Camera, Geometry, Image, Light, LightKind, Material, Scene};
use crate::surface::Surface;

type V3 = [f64; 3];

/// The radius the scene is handed to Solstrale at, whatever its own. Solstrale's rays end
/// 10,000 units out and start 0.001 off a surface, whatever the scene's size, so a scene of a
/// few hundred units with a light far beyond it is past what it can reach and finer than it
/// can tell apart. At this size the light and the floor are well inside, and a thousandth is a
/// ten-thousandth of the scene. m00d leaves out triangles too small for a ray at this size.
const STAGE_RADIUS: f64 = 10.0;
/// How far off a sun is, in radii of the scene: far enough to light all of it alike to within
/// a hundredth.
const LIGHT_FAR: f64 = 200.0;
/// What a sun's angle may be, in degrees to either side of its middle.
const SUN_ANGLE: (f64, f64) = (0.25, 60.0);
/// The least a point light's ball is, in what it is from the far side of the scene.
/// Solstrale's sums are in 32 bits, and the angle a smaller ball is seen under is lost in them:
/// at a tenth of this its light is a tenth out, and smaller it gives none.
const BALL_LEAST: f64 = 5e-3;
/// The side of a light that gives no light, on the stage: so small that Solstrale's test of a
/// ray against a triangle (`abs(det) < 1e-8`) turns every ray away, however long the ray. A
/// parallel camera stands thousands of stage units off and its rays carry on as far again, so
/// a speck of any size to speak of would be a dark dot in a view from straight above or below.
/// It is still a light in the count. See [`lights_rounded`].
const SPECK: f64 = 1e-9;
/// The furthest a lens is focused, in what it is from the camera to the far side of the scene.
/// Solstrale sees nothing nearer than a thousandth of its focus, so one at infinity would leave
/// nothing to see. From here on the scene is blurred within a twentieth of what it is at infinity.
const FOCUS_FAR: f64 = 20.0;

fn v(p: V3) -> Vec3 {
    Vec3::new(p[0], p[1], p[2])
}

fn along(from: V3, dir: V3, far: f64) -> V3 {
    std::array::from_fn(|axis| from[axis] + dir[axis] * far)
}

/// Where a scene stands on Solstrale's stage: about the middle of it, [`STAGE_RADIUS`] in
/// radius.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stage {
    centre: V3,
    radius: f64,
    shrink: f64,
}

impl Stage {
    pub fn of(geometry: &Geometry) -> Self {
        let (centre, radius) = (geometry.center, geometry.radius);
        Self { centre, radius, shrink: STAGE_RADIUS / radius.max(1e-6) }
    }

    fn put(&self, p: V3) -> Vec3 {
        v(std::array::from_fn(|axis| (p[axis] - self.centre[axis]) * self.shrink))
    }

    /// Solstrale's camera where it is on the stage.
    pub fn camera(&self, lens: &Lens) -> CameraConfig {
        CameraConfig {
            vertical_fov_degrees: lens.fov,
            aperture_size: lens.aperture * self.shrink,
            look_from: self.put(lens.from),
            look_at: self.put(lens.at),
            up: v(lens.up),
        }
    }
}

/// The scene's camera as Solstrale has one: where it is, what it looks at, which is where it
/// is sharp, which way is up, the angle it sees from top to bottom, degrees, and how wide its
/// lens is open, 0 for a pinhole.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lens {
    from: V3,
    at: V3,
    up: V3,
    fov: f64,
    aperture: f64,
}

impl Lens {
    /// Solstrale's camera for the scene's, for a picture of `size`. It has no parallel camera:
    /// such a view is taken from far enough off, through a lens long enough, that nothing of it
    /// converges, and has no lens to blur by.
    pub fn of(camera: &Camera, size: (u32, u32), stage: &Stage) -> Self {
        let shape = f64::from(size.1) / f64::from(size.0);
        let (from, at, tan) = if camera.parallel {
            let far = 200.0 * (camera.half_width + stage.radius + camera.distance);
            let from = along(camera.target, camera.forward, -far);
            (from, camera.target, camera.half_width * shape / far)
        } else {
            let off: f64 = (0..3).map(|i| (stage.centre[i] - camera.position[i]).powi(2)).sum();
            // A pinhole is sharp wherever it is focused, so no further than the scene will do.
            let far = if camera.lens_radius > 0.0 { FOCUS_FAR } else { 1.0 };
            let focus = camera.distance.min((off.sqrt() + stage.radius) * far).max(1.0);
            let at = along(camera.position, camera.forward, focus);
            (camera.position, at, camera.half_width * shape)
        };
        let aperture = if camera.parallel { 0.0 } else { 2.0 * camera.lens_radius };
        Self { from, at, up: camera.up, fov: 2.0 * tan.atan().to_degrees(), aperture }
    }
}

/// What is said of a scene whose lights Solstrale draws poorly, a sun beside lights that stand
/// in the scene, in the words of m00d's own.
///
/// Solstrale aims at a light as often as it gives light in all, which a ball far enough off to
/// be a sun does thousands of times more than a lamp close by of the same strength. The lamp is
/// then aimed at next to never, and what a bounce happens to find of it is cut short by
/// Solstrale's own cap on what a sample may add.
pub fn warning(lights: &[Light]) -> Option<String> {
    let suns = lights.iter().filter(|light| matches!(light.kind, LightKind::Sun { .. })).count();
    let beside = suns > 0 && suns < lights.len();
    beside.then(|| "Solstrale draws point and area lights dim and grainy beside a sun".to_owned())
}

/// The one colour of the sky: `plain`, or the mean of the image about the scene, as bright as
/// the scene has its surroundings.
///
/// Solstrale's sky is one colour, and a light of its is one colour too, so the image is not
/// there to be seen or reflected. Its mean lights the scene as brightly and in the image's
/// colour, from every side alike.
pub fn sky(scene: &Scene, plain: V3) -> V3 {
    let strength = scene.environment.strength;
    let strength = if strength.is_finite() { strength.max(0.0) } else { 0.0 };
    let image = scene.environment.image.as_ref();
    image.map_or(plain, |image| mean(image, scene.floor.is_some())).map(|c| c * strength)
}

/// The mean colour of an image over all the directions it is seen in, or with `upper` over
/// those above the horizon, which with a floor are all that a surface can see. A texel near
/// the top or the bottom of the image is a smaller part of the view than one at the horizon.
fn mean(image: &Image, upper: bool) -> V3 {
    let (width, height) = (image.width as usize, image.height as usize);
    let (mut sum, mut angle) = ([0.0_f64; 3], 0.0);
    for (y, row) in image.pixels.as_chunks::<4>().0.chunks(width).enumerate() {
        if upper && 2 * y >= height {
            break;
        }
        let part = (std::f64::consts::PI * (y as f64 + 0.5) / height as f64).sin();
        for texel in row {
            // What no number can say is no light, and neither is less than none.
            if texel[..3].iter().all(|channel| channel.is_finite()) {
                for channel in 0..3 {
                    sum[channel] += f64::from(texel[channel].max(0.0)) * part;
                }
            }
            angle += part;
        }
    }
    sum.map(|channel| if angle > 0.0 { channel / angle } else { 0.0 })
}

/// All of a scene that Solstrale's tree is built of: a copy, as a segment may be read only
/// while its request runs and the tree takes longer than some requests do.
pub struct Shape {
    stage: Stage,
    positions: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    normals: Vec<[[f32; 3]; 3]>,
    material: Vec<u32>,
    materials: Vec<Material>,
    lights: Vec<Light>,
    /// The floor's height and colour.
    floor: Option<(f64, V3)>,
}

impl Shape {
    pub fn of(scene: &Scene) -> Self {
        let geometry = &scene.geometry;
        Self {
            stage: Stage::of(geometry),
            positions: geometry.positions.to_vec(),
            triangles: geometry.triangles.to_vec(),
            normals: geometry.normals.to_vec(),
            material: geometry.material.to_vec(),
            materials: geometry.materials.to_vec(),
            lights: scene.lights.clone(),
            floor: geometry.lowest.zip(scene.floor),
        }
    }

    /// Solstrale's tree of it, over the machine's cores.
    pub fn build(&self) -> Result<Hittables, String> {
        if self.triangles.is_empty() {
            return Err("There is nothing in the scene".to_owned());
        }
        Ok(Bvh::new(self.world()).into())
    }

    /// Everything Solstrale is to trace, on its stage: the scene's faces, its lights and its
    /// floor.
    fn world(&self) -> Vec<Hittables> {
        let stage = &self.stage;
        let still = NopTransformer();
        // Each with whether it is a light.
        let materials: Vec<(Materials, bool)> = (self.materials.iter().map(Surface::of))
            .map(|surface| (surface.built(stage.shrink), surface.is_light()))
            .collect();
        let mut world: Vec<Hittables> = Vec::with_capacity(self.triangles.len() + 2);
        let flat = [Uv { u: 0.0, v: 0.0 }; 3];
        // The faces that are lights, with the scene's own: see [`lights_rounded`].
        let mut lights = self.lights.len() as u32;
        let faces = self.triangles.iter().zip(&self.normals).zip(&self.material);
        for ((triangle, normals), material) in faces {
            let (material, glows) = &materials[*material as usize];
            lights += u32::from(*glows);
            let corner = |index: u32| stage.put(self.positions[index as usize].map(f64::from));
            let normals = normals.map(|normal| v(normal.map(f64::from)));
            let points = triangle.map(corner);
            let face = Triangle::new_with_normals(points, normals, flat, material.clone(), &still);
            world.push(face.into());
        }
        if let Some((height, colour)) = self.floor {
            // Its top is the side `u x v` points out of.
            let half = 100.0 * STAGE_RADIUS;
            let corner = Vec3::new(-half, (height - stage.centre[1]) * stage.shrink, -half);
            let sides = (Vec3::new(0.0, 0.0, 2.0 * half), Vec3::new(2.0 * half, 0.0, 0.0));
            let matte = Surface::Matte(colour).built(stage.shrink);
            world.push(Quad::new(corner, sides.0, sides.1, matte, &still).into());
        }
        world.extend(self.lights.iter().map(|light| lamp(light, stage)));
        // Lights that give no light, to make their number a round one. They are specks far
        // under the scene, too small for any ray to meet (see `SPECK`), and Solstrale aims at a
        // light as often as it is bright, which for these is never.
        let dark = glow([0.0; 3]);
        let under = -2.0 * LIGHT_FAR * STAGE_RADIUS;
        for speck in 0..lights_rounded(lights) - lights {
            let at = Vec3::new(f64::from(speck % 64), under, f64::from(speck / 64));
            let corners = [at, at + Vec3::new(SPECK, 0.0, 0.0), at + Vec3::new(0.0, 0.0, SPECK)];
            let up = [v([0.0, 1.0, 0.0]); 3];
            world.push(Triangle::new_with_normals(corners, up, flat, dark.clone(), &still).into());
        }
        world
    }
}

fn glow(light: V3) -> Materials {
    DiffuseLight::new(light[0], light[1], light[2], None).into()
}

/// One of the scene's lights as Solstrale has it, a shape of its own that glows:
///
/// - a sun is a ball far off that is seen under the sun's angle from the scene, as bright as
///   gives a surface facing it the sun's light;
/// - a point light is a ball where it stands, and an area light a rectangle, which Solstrale
///   lights from the side its two sides' cross product points out of: each as bright as its
///   radiance says. That holds on the stage as it is: a light there is as many times smaller
///   as it is nearer, and is seen under the angle it was.
///
/// They are shapes like any other: the camera sees them, and they are in the way of rays and
/// of each other's light.
fn lamp(light: &Light, stage: &Stage) -> Hittables {
    match light.kind {
        LightKind::Sun { angle } => {
            let far = LIGHT_FAR * STAGE_RADIUS;
            let sin = angle.clamp(SUN_ANGLE.0, SUN_ANGLE.1).to_radians().sin();
            let radiance = light.light.map(|c| c / (std::f64::consts::PI * sin * sin));
            Sphere::new(v(along([0.0; 3], light.z, -far)), far * sin, glow(radiance)).into()
        }
        LightKind::Point { radius, radiance } => {
            let off: f64 = (0..3).map(|a| (light.position[a] - stage.centre[a]).powi(2)).sum();
            let ball = radius.max(BALL_LEAST * (off.sqrt() + stage.radius));
            // As much light from a larger ball.
            let radiance = radiance.map(|c| c * (radius / ball).powi(2));
            Sphere::new(stage.put(light.position), ball * stage.shrink, glow(radiance)).into()
        }
        LightKind::Area { half: [x, y], radiance } => {
            let corner = along(along(light.position, light.x, -x), light.y, -y);
            let side = |axis: V3, half: f64| v(axis.map(|c| c * 2.0 * half * stage.shrink));
            let sides = (side(light.x, x), side(light.y, y));
            let still = NopTransformer();
            Quad::new(stage.put(corner), sides.0, sides.1, glow(radiance), &still).into()
        }
    }
}

/// The number of lights a world is given for `lights` that shine: the next of four round
/// numbers to each doubling, which is at most a quarter more.
///
/// Solstrale compiles its shader for a scene's number of lights, among other things, and a
/// shader it has not compiled before takes half a second where one it has takes a few
/// hundredths. Every face of a body that glows is a light, and how many faces a body has
/// changes with every move of anything in the scene, as the grid it is meshed on moves with the
/// scene's bounds. Without this a scene with a lamp in it would be half a second in coming at
/// every move.
fn lights_rounded(lights: u32) -> u32 {
    if lights < 8 {
        return lights;
    }
    let step = (1 << lights.ilog2()) / 4;
    lights.div_ceil(step) * step
}

#[cfg(test)]
pub mod tests {
    use solstrale::hittable::Hittable;

    use super::*;
    use crate::m00d_worker::Environment;
    use crate::surface::PLASTIC;

    const FRONT: Camera = Camera {
        position: [0.0, 0.0, -900.0],
        right: [1.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        forward: [0.0, 0.0, 1.0],
        target: [0.0; 3],
        distance: 900.0,
        half_width: 0.36,
        parallel: false,
        lens_radius: 0.0,
    };

    /// A pyramid of 100 to a side, with its point towards a front view and no base.
    const POSITIONS: [[f32; 3]; 5] = [
        [0.0, 0.0, -50.0],
        [-50.0, -50.0, 50.0],
        [50.0, -50.0, 50.0],
        [50.0, 50.0, 50.0],
        [-50.0, 50.0, 50.0],
    ];
    const TRIANGLES: [[u32; 3]; 4] = [[0, 2, 1], [0, 3, 2], [0, 4, 3], [0, 1, 4]];
    const NORMALS: [[[f32; 3]; 3]; 4] = [
        [[0.0, -0.894, -0.447]; 3],
        [[0.894, 0.0, -0.447]; 3],
        [[0.0, 0.894, -0.447]; 3],
        [[-0.894, 0.0, -0.447]; 3],
    ];

    /// The pyramid seen from the front, in plastic, with no light but the sky.
    pub fn pyramid() -> Scene<'static> {
        Scene {
            name: "scene",
            canvas: [64, 64],
            camera: FRONT,
            lights: Vec::new(),
            floor: None,
            environment: Environment { strength: 1.0, turn: 0.0, image: None },
            geometry: Geometry {
                key: "pyramid",
                draft: false,
                center: [0.0; 3],
                radius: 100.0,
                lowest: Some(-50.0),
                positions: &POSITIONS,
                triangles: &TRIANGLES,
                normals: &NORMALS,
                material: &[0; 4],
                materials: &[PLASTIC],
            },
        }
    }

    #[test]
    fn the_camera_is_the_scenes() {
        let stage = Stage { centre: [0.0; 3], radius: 200.0, shrink: 0.05 };
        // It is where the scene's is, looks at the target, and sees as much up and down.
        let seen = Lens::of(&FRONT, (640, 320), &stage);
        assert_eq!((seen.from, seen.at, seen.up), (FRONT.position, [0.0; 3], FRONT.up));
        assert!(((seen.fov / 2.0).to_radians().tan() - 0.18).abs() < 1e-9);
        // A parallel view is as wide at its target from far off as it is at home.
        let flat = Camera { parallel: true, half_width: 324.0, target: [0.0, 5.0, 0.0], ..FRONT };
        let seen = Lens::of(&flat, (640, 320), &stage);
        let far = -seen.from[2];
        assert!(far > 100.0 * 900.0 && seen.from[1] == 5.0 && seen.at == flat.target);
        assert!(((seen.fov / 2.0).to_radians().tan() * far - 162.0).abs() < 1e-6);
        // On the stage it is as many times nearer.
        let near = stage.camera(&Lens::of(&FRONT, (64, 64), &stage));
        assert_eq!((near.look_from.z, near.look_at.z, near.aperture_size), (-45.0, 0.0, 0.0));
        // A lens is as wide as the camera's, as many times smaller, and sharp where it looks.
        let open = Camera { lens_radius: 10.0, ..FRONT };
        let wide = stage.camera(&Lens::of(&open, (64, 64), &stage));
        assert_eq!((wide.aperture_size, wide.look_at.z), (20.0 * 45.0 / 900.0, 0.0));
        assert_eq!(Lens::of(&Camera { parallel: true, ..open }, (64, 64), &stage).aperture, 0.0);
        // Focused at infinity it is still near enough for Solstrale to see the scene.
        let away = |camera: &Camera| Lens::of(camera, (64, 64), &stage).at[2] + 900.0;
        assert_eq!(away(&Camera { distance: 1e6, ..FRONT }), 1100.0);
        assert_eq!(away(&Camera { distance: 1e6, ..open }), 22000.0);
        assert_eq!(away(&Camera { distance: 5000.0, ..open }), 5000.0);
    }

    #[test]
    fn a_world_has_the_faces_the_floor_and_the_lights() {
        let axes = Light {
            kind: LightKind::Sun { angle: 0.5 },
            position: [0.0; 3],
            x: [1.0, 0.0, 0.0],
            y: [0.0, 1.0, 0.0],
            z: [0.0, 0.0, 1.0],
            light: [3.0; 3],
        };
        let radiance = [9.0; 3];
        let scene = Scene {
            floor: Some([0.2; 3]),
            lights: vec![
                axes,
                Light { kind: LightKind::Point { radius: 10.0, radiance }, ..axes },
                Light { kind: LightKind::Area { half: [50.0, 25.0], radiance }, ..axes },
            ],
            ..pyramid()
        };
        let world = Shape::of(&scene).world();
        assert_eq!(world.len(), 4 + 1 + 3);
        assert_eq!(world.iter().filter(|shape| shape.has_lights()).count(), 3);
        // The sun stands behind a front view, far out on the stage.
        let sun = world[5].bounding_box().center();
        assert!((sun.z + 2000.0).abs() < 1e-6 && sun.x.abs() < 1e-6, "{sun:?}");
        // A sun beside no other lights asks for no specks, and many lights do.
        assert_eq!([1, 7, 8, 9, 17, 100].map(lights_rounded), [1, 7, 8, 10, 20, 112]);
        let glowing = Material { emission: [4.0; 3], emitter_share: 1.0, ..PLASTIC };
        let (triangles, normals) = (vec![TRIANGLES[0]; 9], vec![NORMALS[0]; 9]);
        let shape = Shape {
            triangles,
            normals,
            material: vec![0; 9],
            materials: vec![glowing],
            ..Shape::of(&pyramid())
        };
        assert_eq!(shape.world().len(), 10);
        // A floor needs something to stand on, and an empty scene is no picture.
        let shape = Shape { triangles: Vec::new(), ..shape };
        assert!(shape.build().is_err());
    }

    #[test]
    fn the_sky_is_the_mean_of_the_image_by_angle() {
        // White above the horizon and black below, but for a texel that is no number.
        let mut pixels = [[1.0f32; 4]; 32];
        pixels[16..].fill([0.0, 0.0, 0.0, 1.0]);
        let image =
            |pixels: &'static [f32]| Image { name: "", width: 8, height: 4, pixels, key: "" };
        let pixels: &'static [[f32; 4]] = Vec::from(pixels).leak();
        let around = |floor| Scene {
            floor,
            environment: Environment {
                strength: 2.0,
                turn: 90.0,
                image: Some(image(pixels.as_flattened())),
            },
            ..pyramid()
        };
        assert!((sky(&around(None), [0.5; 3])[0] - 1.0).abs() < 1e-12);
        // With a floor nothing sees the lower half.
        assert!((sky(&around(Some([0.2; 3])), [0.5; 3])[1] - 2.0).abs() < 1e-12);
        // Rows by the angle they are seen in: the top one is sin 22.5 to the next's sin 67.5.
        let mut rows = vec![[0.0f32, f32::NAN, 0.0, 1.0]; 32];
        rows[..8].fill([3.0, 0.0, 0.0, 1.0]);
        let rows: &'static [[f32; 4]] = rows.leak();
        let (top, next) = (22.5_f64.to_radians().sin(), 67.5_f64.to_radians().sin());
        let expected = 3.0 * top / (2.0 * (top + next));
        assert!((mean(&image(rows.as_flattened()), false)[0] - expected).abs() < 1e-9);
        // Without an image it is the node's own, as bright as the scene says.
        assert_eq!(sky(&pyramid(), [0.5, 0.25, 0.0]), [0.5, 0.25, 0.0]);
    }
}
