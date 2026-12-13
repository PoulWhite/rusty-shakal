//! Uniform random noise, seeded for reproducibility.

use image::{Rgba, RgbaImage};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Adds independent uniform noise to every RGB channel.
///
/// Each channel gets a random offset in `[-amount * 255, +amount * 255]`.
/// Alpha is copied unchanged. The same `seed` always produces the same result.
pub fn add_noise(image: &RgbaImage, amount: f32, seed: u64) -> RgbaImage {
    let amount = amount.clamp(0.0, 1.0);
    if amount == 0.0 || image.width() == 0 || image.height() == 0 {
        return image.clone();
    }

    let amplitude = amount * 255.0;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut output = RgbaImage::new(image.width(), image.height());

    for (x, y, pixel) in image.enumerate_pixels() {
        let mut channels = [0u8; 3];
        for (channel, value) in channels.iter_mut().enumerate() {
            let offset: f32 = rng.gen_range(-amplitude..=amplitude);
            *value = (pixel[channel] as f32 + offset).round().clamp(0.0, 255.0) as u8;
        }
        output.put_pixel(
            x,
            y,
            Rgba([channels[0], channels[1], channels[2], pixel[3]]),
        );
    }

    output
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_image() -> RgbaImage {
        let mut image = RgbaImage::new(4, 4);
        for (x, y, pixel) in image.enumerate_pixels_mut() {
            *pixel = Rgba([(x * 60) as u8, (y * 60) as u8, 128, 200]);
        }
        image
    }

    #[test]
    fn zero_amount_is_a_no_op() {
        let image = sample_image();
        assert_eq!(add_noise(&image, 0.0, 42), image);
    }

    #[test]
    fn same_seed_produces_same_result() {
        let image = sample_image();
        assert_eq!(add_noise(&image, 0.3, 7), add_noise(&image, 0.3, 7));
    }

    #[test]
    fn different_seeds_produce_different_results() {
        let image = sample_image();
        assert_ne!(add_noise(&image, 0.3, 7), add_noise(&image, 0.3, 8));
    }

    #[test]
    fn alpha_is_preserved() {
        let image = sample_image();
        for pixel in add_noise(&image, 1.0, 1).pixels() {
            assert_eq!(pixel[3], 200);
        }
    }
}
