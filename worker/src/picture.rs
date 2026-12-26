//! Solstrale's picture as m00d is given it.

use rayon::prelude::*;

use crate::look::Look;
use crate::m00d_worker::ImageMut;

/// Writes `picture`, which is `small` pixels, over all of `out`, with `look`.
///
/// Solstrale's buffer holds a pixel in each four numbers, rows from the top: the mean of the
/// samples so far in the first three, scene linear, and their spread in the last, which is
/// nothing of the picture. The picture is opaque.
///
/// Solstrale's camera has its right where a right-handed world has it, and the scene's is
/// left-handed, so it is handed the scene as it is and draws it mirrored: each row is read from
/// its far end.
///
/// A picture smaller than the output is spread over it, each pixel a blend of the four nearest:
/// the quick picture that follows a moving camera.
pub fn write(picture: &[[f32; 4]], small: (u32, u32), look: &Look, out: &mut ImageMut) {
    let size = (out.width, out.height);
    let row = |y: usize| &picture[y * small.0 as usize..(y + 1) * small.0 as usize];
    let rows = out.pixels.as_chunks_mut::<4>().0.par_chunks_mut(size.0 as usize);
    rows.enumerate().for_each(|(y, out)| {
        if small == size {
            for (out, pixel) in out.iter_mut().zip(row(y).iter().rev()) {
                *out = opaque(look.of(light(pixel)));
            }
            return;
        }
        // Where this row's middle is among the small picture's.
        let (above, below, down) = between(y, size.1, small.1);
        let (above, below) = (row(above), row(below));
        for (x, out) in out.iter_mut().enumerate() {
            let (left, right, across) = between(x, size.0, small.0);
            let last = small.0 as usize - 1;
            let mix = |a: f32, b: f32, part: f32| a * (1.0 - part) + b * part;
            let blend = |row: &[[f32; 4]]| -> [f32; 3] {
                let (a, b) = (light(&row[last - left]), light(&row[last - right]));
                std::array::from_fn(|channel| mix(a[channel], b[channel], across))
            };
            let (top, bottom) = (blend(above), blend(below));
            let colour = std::array::from_fn(|channel| mix(top[channel], bottom[channel], down));
            *out = opaque(look.of(colour));
        }
    });
}

fn opaque([r, g, b]: [f32; 3]) -> [f32; 4] {
    [r, g, b, 1.0]
}

/// The pixels of `small` that pixel `at` of `size` lies between, and how far to the second.
fn between(at: usize, size: u32, small: u32) -> (usize, usize, f32) {
    let place = (at as f32 + 0.5) * small as f32 / size as f32 - 0.5;
    let base = place.floor();
    let within = |at: f32| at.clamp(0.0, small as f32 - 1.0) as usize;
    (within(base), within(base + 1.0), place - base)
}

/// A pixel's light. A sample that is not a number would spread through whatever blurs the
/// picture after, so it is black.
fn light(&[r, g, b, _]: &[f32; 4]) -> [f32; 3] {
    let real = r >= 0.0 && g >= 0.0 && b >= 0.0 && r + g + b < 1e30;
    if real { [r, g, b] } else { [0.0; 3] }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn written(picture: &[[f32; 4]], small: (u32, u32), size: (u32, u32)) -> Vec<[f32; 4]> {
        let mut pixels = vec![7.0; (size.0 * size.1 * 4) as usize];
        let mut out = ImageMut { width: size.0, height: size.1, pixels: &mut pixels };
        write(picture, small, &Look::new("None", 0.0), &mut out);
        pixels.as_chunks::<4>().0.to_vec()
    }

    #[test]
    fn rows_are_turned_about_and_the_picture_is_opaque() {
        let pixel = |v: f32| [v, v, v, 0.01];
        let picture = [pixel(1.0), pixel(2.0), [f32::NAN, 1.0, 1.0, 0.0], pixel(f32::INFINITY)];
        let black = [0.0, 0.0, 0.0, 1.0];
        let out = written(&picture, (2, 2), (2, 2));
        assert_eq!(out, [[2.0, 2.0, 2.0, 1.0], [1.0, 1.0, 1.0, 1.0], black, black]);
    }

    #[test]
    fn a_small_picture_is_spread_over_a_larger() {
        // A slope in the picture as it is seen, so falling in the buffer.
        let picture: Vec<[f32; 4]> =
            (0..12).map(|i| [4.0 - (i % 4) as f32, (i / 4) as f32, 0.0, 0.0]).collect();
        let out = written(&picture, (4, 3), (8, 6));
        let across: Vec<f32> = out[..8].iter().map(|p| p[0]).collect();
        assert_eq!(across, [1.0, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4.0]);
        let down: Vec<f32> = out.iter().step_by(8).map(|p| p[1]).collect();
        assert_eq!(down, [0.0, 0.25, 0.75, 1.25, 1.75, 2.0]);
    }
}
