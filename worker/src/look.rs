//! The look of the picture: an exposure, and a tone curve that brings the light Solstrale
//! found into what a screen without HDR can show.
//!
//! m00d's own renderers do this in a shader (`look.wgsl`, with the curves of its
//! `tonemap.wgsl`). Here the picture has to be in the computer's memory in any case, to be
//! handed over, so it is done on the way there. It is the same arithmetic in the same 32 bits,
//! and is no part of tracing: another look is the same picture written out again.

/// A tone curve, as the `toneMap` param names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Curve {
    /// The light as it is, for a graph that goes on with it.
    None,
    Neutral,
    AgX,
    Aces,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    pub curve: Curve,
    /// Two to the exposure's stops.
    gain: f32,
}

/// The stops either way the exposure goes.
const EXPOSURE_RANGE: f64 = 8.0;

type Rgb = [f32; 3];

impl Look {
    pub fn new(curve: &str, exposure: f64) -> Self {
        let curve = match curve {
            "None" => Curve::None,
            "AgX" => Curve::AgX,
            "ACES" => Curve::Aces,
            _ => Curve::Neutral,
        };
        // A driven input may bring anything.
        let stops = if exposure.is_nan() { 0.0 } else { exposure };
        Self { curve, gain: stops.clamp(-EXPOSURE_RANGE, EXPOSURE_RANGE).exp2() as f32 }
    }

    /// `colour` as it is given out. Solstrale's pixels are opaque, so there is no alpha to
    /// take out first and put back.
    pub fn of(&self, colour: Rgb) -> Rgb {
        let colour = colour.map(|channel| channel * self.gain);
        let mapped = match self.curve {
            Curve::None => return colour,
            Curve::Neutral => neutral(colour),
            Curve::AgX => agx(colour),
            Curve::Aces => aces(colour),
        };
        // A curve can overshoot, as AgX does, and the point of one is a picture that every
        // screen shows alike.
        mapped.map(|channel| channel.clamp(0.0, 1.0))
    }
}

/// `columns` times `v`, the matrix given a column after another as WGSL has them.
fn times(columns: [Rgb; 3], v: Rgb) -> Rgb {
    std::array::from_fn(|row| {
        columns[0][row] * v[0] + columns[1][row] * v[1] + columns[2][row] * v[2]
    })
}

/// Troy Sobotka's AgX, with Benjamin Wrensch's polynomial fit of the default contrast.
fn agx(c: Rgb) -> Rgb {
    const INSET: [Rgb; 3] = [
        [0.842_479_1, 0.042_328_24, 0.042_375_655],
        [0.0784336, 0.878_468_63, 0.0784336],
        [0.079_223_745, 0.079_166_13, 0.879_143],
    ];
    const OUTSET: [Rgb; 3] = [
        [1.196_879, -0.052_896_85, -0.052_971_635],
        [-0.098_020_88, 1.151_903_1, -0.098_043_45],
        [-0.099_029_74, -0.098_961_174, 1.151_073_7],
    ];
    const MIN_EV: f32 = -12.47393;
    const MAX_EV: f32 = 4.026069;
    let v = times(INSET, c.map(|channel| channel.max(1e-10)));
    let v = v.map(|channel| (channel.log2().clamp(MIN_EV, MAX_EV) - MIN_EV) / (MAX_EV - MIN_EV));
    let contrast = v.map(|x| {
        let x2 = x * x;
        let x4 = x2 * x2;
        15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x
            - 0.00232
    });
    times(OUTSET, contrast).map(|channel| channel.max(0.0).powf(2.2))
}

/// Stephen Hill's fit of the ACES 1.x RRT and sRGB ODT.
fn aces(c: Rgb) -> Rgb {
    const INPUT: [Rgb; 3] =
        [[0.59719, 0.07600, 0.02840], [0.35458, 0.90834, 0.13383], [0.04823, 0.01566, 0.83777]];
    const OUTPUT: [Rgb; 3] = [
        [1.60475, -0.10208, -0.00327],
        [-0.53108, 1.10813, -0.07276],
        [-0.07367, -0.00605, 1.07602],
    ];
    let v = times(INPUT, c.map(|channel| channel.max(0.0)));
    let v =
        v.map(|v| (v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.432951) + 0.238081));
    times(OUTPUT, v)
}

/// Khronos PBR Neutral.
fn neutral(c: Rgb) -> Rgb {
    const START: f32 = 0.8 - 0.04;
    const DESATURATION: f32 = 0.15;
    let c = c.map(|channel| channel.max(0.0));
    let least = c[0].min(c[1]).min(c[2]);
    let offset = if least < 0.08 { least - 6.25 * least * least } else { 0.04 };
    let c = c.map(|channel| channel - offset);
    let peak = c[0].max(c[1]).max(c[2]);
    if peak < START {
        return c;
    }
    let d = 1.0 - START;
    let new_peak = 1.0 - d * d / (peak + d - START);
    let g = 1.0 - 1.0 / (DESATURATION * (peak - new_peak) + 1.0);
    c.map(|channel| {
        let channel = channel * new_peak / peak;
        channel * (1.0 - g) + new_peak * g
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(name: &str, stops: f64, colour: Rgb, expected: Rgb) {
        let got = Look::new(name, stops).of(colour);
        for channel in 0..3 {
            let off = (got[channel] - expected[channel]).abs();
            assert!(off < 2e-4, "{name} at {stops} of {colour:?}: {got:?}, not {expected:?}");
        }
    }

    #[test]
    fn without_a_curve_the_light_is_only_exposed() {
        assert_eq!(Look::new("None", 0.0).of([0.25, 4.0, 1e-3]), [0.25, 4.0, 1e-3]);
        assert_eq!(Look::new("None", 2.0).of([0.25, 4.0, 0.0]), [1.0, 16.0, 0.0]);
        assert_eq!(Look::new("None", -1.0).of([0.5, 4.0, 0.0]), [0.25, 2.0, 0.0]);
        // Further than the slider goes is as far as it goes, and what is no number is none.
        assert_eq!(Look::new("None", 40.0), Look::new("None", 8.0));
        assert_eq!(Look::new("None", f64::NAN), Look::new("None", 0.0));
    }

    /// The numbers are of m00d's `look.wgsl` and `tonemap.wgsl` as written there, worked out
    /// apart from this file in 64 bits.
    #[test]
    fn the_curves_are_the_ones_of_the_shader() {
        close("Neutral", 0.0, [0.18, 0.18, 0.18], [0.14000, 0.14000, 0.14000]);
        close("Neutral", 0.0, [14.0, 4.5, 0.6], [0.99571, 0.76560, 0.67113]);
        close("Neutral", 1.0, [0.5, 0.05, 0.02], [0.87200, 0.07465, 0.02149]);
        close("Neutral", -2.0, [3.0, 1.0, 0.25], [0.71191, 0.21191, 0.02441]);
        close("AgX", 0.0, [0.18, 0.18, 0.18], [0.21447, 0.21453, 0.21454]);
        close("AgX", 0.0, [14.0, 4.5, 0.6], [1.00000, 0.89576, 0.64733]);
        close("AgX", 1.0, [0.5, 0.05, 0.02], [0.67117, 0.15927, 0.09181]);
        close("AgX", -2.0, [3.0, 1.0, 0.25], [0.56298, 0.28745, 0.11312]);
        close("ACES", 0.0, [0.18, 0.18, 0.18], [0.10559, 0.10559, 0.10559]);
        close("ACES", 0.0, [14.0, 4.5, 0.6], [1.00000, 0.93036, 0.72288]);
        close("ACES", 1.0, [0.5, 0.05, 0.02], [0.68597, 0.05796, 0.02053]);
        close("ACES", -2.0, [3.0, 1.0, 0.25], [0.53458, 0.18009, 0.03515]);
    }

    #[test]
    fn a_curve_never_leaves_what_a_screen_shows() {
        for curve in ["Neutral", "AgX", "ACES"] {
            for level in [0.0, 1e-6, 0.18, 1.0, 14.0, 1e6] {
                for colour in [[level; 3], [level, 0.0, 0.0], [level, level * 0.3, level * 0.04]] {
                    let got = Look::new(curve, 0.0).of(colour);
                    assert!(
                        got.iter().all(|c| (0.0..=1.0).contains(c)),
                        "{curve} {colour:?}: {got:?}"
                    );
                }
            }
        }
    }
}
