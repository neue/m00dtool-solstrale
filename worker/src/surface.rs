//! What a scene's faces are made of, as Solstrale can have it.

use solstrale::material::texture::{SolidColor, Textures};
use solstrale::material::{Blend, Dielectric, DiffuseLight, Lambertian, Materials, Metal};

use crate::m00d_worker::Material;

/// The share of its light a face gives to a gloss, which stands in for the reflection off a
/// surface that is not a metal. See [`Surface::of`].
const GLOSS: f64 = 0.15;
/// How thick a body of glass shows its colour in full, in the scene's units: Solstrale's glass
/// takes its colour from light by the distance gone through it, and a material has only a
/// colour.
const GLASS_DEPTH: f64 = 100.0;

/// A material as Solstrale can have it.
#[derive(Clone, Debug, PartialEq)]
pub enum Surface {
    Matte([f64; 3]),
    /// A mirror of roughness `roughness`, `f0` what it reflects seen face on.
    Metal {
        f0: [f64; 3],
        roughness: f64,
    },
    /// `through` is what is left of light after one of the scene's units of the glass.
    Glass {
        through: [f64; 3],
        ior: f64,
        roughness: f64,
    },
    Light([f64; 3]),
    /// The first, with the second in its place for `share` of the light.
    Mix(Box<Surface>, Box<Surface>, f64),
}

fn mixed(a: Surface, b: Surface, share: f64) -> Surface {
    if share <= 0.0 {
        a
    } else if share >= 1.0 {
        b
    } else {
        Surface::Mix(Box::new(a), Box::new(b), share)
    }
}

impl Surface {
    /// The nearest Solstrale has to `material`. It has a matte, a metal, a glass and a light,
    /// and a mix of any two by chance, so:
    ///
    /// - a lamp is a light Solstrale can aim at. Where one is blended into another surface each
    ///   of its light and that surface has its share. Taking such a face for a light alone
    ///   would leave out what it reflects, and a dark rim about the lamp;
    /// - the reflection off a surface that is not a metal, and off a coat, is a metal's lobe
    ///   mixed in for a fixed share of the light, right seen face on and too dim at a grazing
    ///   angle, where a real one reflects everything;
    /// - glass takes its colour by depth ([`GLASS_DEPTH`]), not at its surface;
    /// - light under the surface is not followed at all: such a body is matte in its colour.
    pub fn of(material: &Material) -> Self {
        let emission = material.emission.map(f64::from);
        let share = f64::from(material.emitter_share);
        if !emission.iter().any(|channel| *channel > 0.0) {
            return Self::unlit(material);
        }
        if share <= 0.0 || share >= 1.0 {
            return Self::Light(emission);
        }
        // The light has its share in it, and the mix would take that a second time.
        mixed(Self::unlit(material), Self::Light(emission.map(|light| light / share)), share)
    }

    fn unlit(material: &Material) -> Self {
        let color = material.color.map(f64::from);
        let part = |value: f32| f64::from(value).clamp(0.0, 1.0);
        let rough = part(material.roughness);
        let ior = f64::from(material.ior).max(1.0);
        let face_on = ((ior - 1.0) / (ior + 1.0)).powi(2) * part(material.specular);
        let gloss = |face_on: f64, roughness: f64| Self::Metal {
            f0: [(face_on / GLOSS).min(1.0); 3],
            roughness,
        };
        let matte = Self::Matte(color);
        let plain = if face_on > 1e-4 { mixed(matte, gloss(face_on, rough), GLOSS) } else { matte };
        let metallic = part(material.metallic);
        let opaque = mixed(plain, Self::Metal { f0: color, roughness: rough }, metallic);
        let through = color.map(|channel| channel.clamp(0.0, 1.0).powf(1.0 / GLASS_DEPTH));
        let glass = Self::Glass { through, ior, roughness: rough };
        let body = mixed(opaque, glass, part(material.transmission) * (1.0 - metallic));
        mixed(body, gloss(0.04, part(material.coat_roughness)), GLOSS * part(material.coat))
    }

    pub fn is_light(&self) -> bool {
        matches!(self, Self::Light(_))
    }

    /// Solstrale's material for it, on a stage `shrink` times the scene's size.
    pub fn built(&self, shrink: f64) -> Materials {
        match self {
            Self::Matte(c) => Lambertian::new(colour(*c), None).into(),
            Self::Metal { f0, roughness } => Metal::new(colour(*f0), None, *roughness).into(),
            Self::Glass { through, ior, roughness } => {
                // A unit of the stage is `1 / shrink` of the scene's, and as much glass.
                let through = through.map(|channel| channel.powf(1.0 / shrink));
                Dielectric::new(colour(through), None, *ior, *roughness).into()
            }
            Self::Light(c) => DiffuseLight::new(c[0], c[1], c[2], None).into(),
            Self::Mix(a, b, share) => Blend::new(a.built(shrink), b.built(shrink), *share).into(),
        }
    }
}

fn colour(c: [f64; 3]) -> Textures {
    SolidColor::new(c[0], c[1], c[2]).into()
}

#[cfg(test)]
pub const PLASTIC: Material = Material {
    color: [0.5; 3],
    roughness: 0.5,
    metallic: 0.0,
    specular: 1.0,
    ior: 1.5,
    transmission: 0.0,
    coat: 0.0,
    coat_roughness: 0.125,
    emission: [0.0; 3],
    subsurface: 0.0,
    subsurface_color: [1.0, 0.25, 0.125],
    subsurface_radius: 0.0,
    subsurface_anisotropy: 0.0,
    emitter_share: 0.0,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_material_becomes_the_nearest_solstrale_has() {
        let matte = Material { specular: 0.0, ..PLASTIC };
        assert_eq!(Surface::of(&matte), Surface::Matte([0.5; 3]));
        // A plastic is its colour with a gloss over it that is right seen face on.
        let Surface::Mix(under, gloss, share) = Surface::of(&PLASTIC) else {
            panic!("a plastic is a mix")
        };
        assert_eq!((*under, share), (Surface::Matte([0.5; 3]), GLOSS));
        let Surface::Metal { f0, roughness } = *gloss else {
            panic!("its gloss is a mirror's lobe")
        };
        assert!((f0[0] * GLOSS - 0.04).abs() < 1e-9 && roughness == 0.5);
        // All metal and all glass are each just that.
        let gold = Material { metallic: 1.0, color: [1.0, 0.75, 0.25], ..PLASTIC };
        assert_eq!(Surface::of(&gold), Surface::Metal { f0: [1.0, 0.75, 0.25], roughness: 0.5 });
        let glass = Material { transmission: 1.0, color: [0.25, 1.0, 1.0], ..PLASTIC };
        let Surface::Glass { through, ior, roughness } = Surface::of(&glass) else {
            panic!("glass")
        };
        assert!((through[0].powf(GLASS_DEPTH) - 0.25).abs() < 1e-9 && through[1] == 1.0);
        assert_eq!((ior, roughness), (1.5, 0.5));
        // A metal lets nothing through, whatever it is asked.
        let both = Material { metallic: 1.0, transmission: 1.0, ..PLASTIC };
        assert!(matches!(Surface::of(&both), Surface::Metal { .. }));
        // A coat is one more gloss over the rest.
        let coated = Material { coat: 0.5, coat_roughness: 0.25, ..matte };
        let Surface::Mix(_, coat, share) = Surface::of(&coated) else { panic!("a coat is a mix") };
        assert!((share - GLOSS * 0.5).abs() < 1e-12);
        assert!(matches!(*coat, Surface::Metal { roughness: 0.25, .. }));
    }

    #[test]
    fn a_lamp_is_a_light_and_its_rim_reflects_and_emits_its_share_once() {
        let lamp = Material { emission: [4.0, 2.0, 1.0], emitter_share: 1.0, ..PLASTIC };
        assert_eq!(Surface::of(&lamp), Surface::Light([4.0, 2.0, 1.0]));
        assert!(Surface::of(&lamp).is_light());
        let rim = Material { emitter_share: 0.25, metallic: 1.0, ..lamp };
        let Surface::Mix(body, light, share) = Surface::of(&rim) else { panic!("a mix") };
        assert_eq!(*body, Surface::Metal { f0: [0.5; 3], roughness: 0.5 });
        assert_eq!((*light, share), (Surface::Light([16.0, 8.0, 4.0]), 0.25));
    }
}
