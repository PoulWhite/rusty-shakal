//! Dithering algorithms that map an image onto a fixed palette.

use clap::ValueEnum;
use image::{Rgba, RgbaImage};

use crate::quantize::{nearest_index, Palette};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum DitherMode {
    #[value(name = "none")]
    None,
    #[value(name = "floyd-steinberg")]
    FloydSteinberg,
    #[value(name = "ordered")]
    Ordered,
}

/// Bayer 4x4 threshold matrix. It contains every value from 0 to 15 exactly once;
/// adding these thresholds before palette lookup spreads quantization error in a
/// regular, cross-hatched pattern instead of clustering it.
pub const BAYER_4X4: [[u8; 4]; 4] = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];

/// Classic Floyd-Steinberg error diffusion.
///
/// For every pixel we first add the error accumulated from already processed
/// neighbours, then pick the nearest palette color and diffuse the remaining
/// error with the standard weights:
///
/// ```text
///         X   7/16
/// 3/16  5/16  1/16
/// ```
///
/// The error is kept in floating point so repeated additions do not overflow or
/// truncate too aggressively.
pub fn floyd_steinberg(image: &RgbaImage, palette: &Palette) -> RgbaImage {
    let width = image.width();
    let height = image.height();
    let mut output = RgbaImage::new(width, height);

    if width == 0 || height == 0 || palette.is_empty() {
        return output;
    }

    // Work buffer holding the original colors plus diffused error.
    let mut work: Vec<[f32; 3]> = image
        .pixels()
        .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
        .collect();

    for y in 0..height {
        for x in 0..width {
            let position = (y * width + x) as usize;
            let corrected = work[position];

            let rgb = [
                corrected[0].round().clamp(0.0, 255.0) as u8,
                corrected[1].round().clamp(0.0, 255.0) as u8,
                corrected[2].round().clamp(0.0, 255.0) as u8,
            ];
            let index = nearest_index(palette, rgb);
            let chosen = palette.colors[index];

            let original = image.get_pixel(x, y);
            output.put_pixel(x, y, Rgba([chosen[0], chosen[1], chosen[2], original[3]]));

            let error = [
                corrected[0] - chosen[0] as f32,
                corrected[1] - chosen[1] as f32,
                corrected[2] - chosen[2] as f32,
            ];

            // 7/16 to the right.
            add_error(
                &mut work,
                width,
                height,
                x as i32 + 1,
                y as i32,
                scale(error, 7.0 / 16.0),
            );
            // 3/16 to the bottom-left.
            add_error(
                &mut work,
                width,
                height,
                x as i32 - 1,
                y as i32 + 1,
                scale(error, 3.0 / 16.0),
            );
            // 5/16 to the bottom.
            add_error(
                &mut work,
                width,
                height,
                x as i32,
                y as i32 + 1,
                scale(error, 5.0 / 16.0),
            );
            // 1/16 to the bottom-right.
            add_error(
                &mut work,
                width,
                height,
                x as i32 + 1,
                y as i32 + 1,
                scale(error, 1.0 / 16.0),
            );
        }
    }

    output
}

/// Ordered dithering with a 4x4 Bayer matrix.
///
/// The matrix value is normalized to `[-0.5, 0.5)` and multiplied by one
/// approximate quantization step (`255 / cbrt(palette_len)`), which keeps the
/// dithering strength proportional to the palette density.
pub fn ordered_dither(image: &RgbaImage, palette: &Palette) -> RgbaImage {
    let width = image.width();
    let height = image.height();
    let mut output = RgbaImage::new(width, height);

    if width == 0 || height == 0 || palette.is_empty() {
        return output;
    }

    let levels = (palette.len() as f32).cbrt().max(1.0);
    let step = 255.0 / levels;

    for y in 0..height {
        for x in 0..width {
            let threshold =
                (BAYER_4X4[(y % 4) as usize][(x % 4) as usize] as f32 + 0.5) / 16.0 - 0.5;
            let offset = threshold * step;

            let original = image.get_pixel(x, y);
            let rgb = [
                (original[0] as f32 + offset).round().clamp(0.0, 255.0) as u8,
                (original[1] as f32 + offset).round().clamp(0.0, 255.0) as u8,
                (original[2] as f32 + offset).round().clamp(0.0, 255.0) as u8,
            ];
            let chosen = palette.colors[nearest_index(palette, rgb)];
            output.put_pixel(x, y, Rgba([chosen[0], chosen[1], chosen[2], original[3]]));
        }
    }

    output
}

fn scale(error: [f32; 3], factor: f32) -> [f32; 3] {
    [error[0] * factor, error[1] * factor, error[2] * factor]
}

fn add_error(work: &mut [[f32; 3]], width: u32, height: u32, x: i32, y: i32, error: [f32; 3]) {
    if x < 0 || y < 0 || x >= width as i32 || y >= height as i32 {
        return;
    }
    let position = (y as u32 * width + x as u32) as usize;
    for channel in 0..3 {
        work[position][channel] += error[channel];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantize::median_cut;

    fn gradient_image() -> RgbaImage {
        let mut image = RgbaImage::new(8, 8);
        for (x, y, pixel) in image.enumerate_pixels_mut() {
            *pixel = Rgba([(x * 32) as u8, (y * 32) as u8, ((x + y) * 16) as u8, 255]);
        }
        image
    }

    fn assert_palette_only(image: &RgbaImage, palette: &Palette) {
        for pixel in image.pixels() {
            assert!(
                palette.colors.contains(&[pixel[0], pixel[1], pixel[2]]),
                "pixel {:?} is not in the palette",
                [pixel[0], pixel[1], pixel[2]]
            );
        }
    }

    #[test]
    fn bayer_matrix_contains_all_values_once() {
        let mut values: Vec<u8> = BAYER_4X4.iter().flatten().copied().collect();
        values.sort_unstable();
        assert_eq!(values, (0..16).collect::<Vec<u8>>());
    }

    #[test]
    fn floyd_steinberg_uses_only_palette_colors() {
        let image = gradient_image();
        let palette = median_cut(&image, 4);
        let dithered = floyd_steinberg(&image, &palette);
        assert_eq!(dithered.dimensions(), image.dimensions());
        assert_palette_only(&dithered, &palette);
    }

    #[test]
    fn ordered_uses_only_palette_colors_and_preserves_alpha() {
        let mut image = gradient_image();
        image.put_pixel(0, 0, Rgba([10, 20, 30, 7]));
        let palette = median_cut(&image, 4);
        let dithered = ordered_dither(&image, &palette);
        assert_eq!(dithered.dimensions(), image.dimensions());
        assert_palette_only(&dithered, &palette);
        assert_eq!(dithered.get_pixel(0, 0)[3], 7);
    }

    #[test]
    fn ordered_is_deterministic() {
        let image = gradient_image();
        let palette = median_cut(&image, 4);
        assert_eq!(
            ordered_dither(&image, &palette),
            ordered_dither(&image, &palette)
        );
    }
}
