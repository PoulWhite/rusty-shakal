//! Aspect-preserving resize and the optional unsharp mask.

use image::imageops::{self, FilterType};
use image::{Rgba, RgbaImage};

/// Computes the target dimensions so that the longer side equals `max_side`
/// while the aspect ratio is preserved. The shorter side is rounded to the
/// nearest integer and never drops below 1.
pub fn target_dimensions(width: u32, height: u32, max_side: u32) -> (u32, u32) {
    if width == 0 || height == 0 {
        return (max_side.max(1), max_side.max(1));
    }

    let max_side = max_side.max(1);
    if width >= height {
        let scaled = (height as f64 * max_side as f64 / width as f64).round() as u32;
        (max_side, scaled.max(1))
    } else {
        let scaled = (width as f64 * max_side as f64 / height as f64).round() as u32;
        (scaled.max(1), max_side)
    }
}

/// Resizes with Nearest Neighbour, which keeps the result crunchy and blocky.
pub fn resize_nearest(image: &RgbaImage, max_side: u32) -> RgbaImage {
    let (width, height) = target_dimensions(image.width(), image.height(), max_side);
    imageops::resize(image, width, height, FilterType::Nearest)
}

/// 3x3 Gaussian kernel used by the unsharp mask. Its weights sum to 16, so the
/// blur is `weighted_sum / 16`.
const GAUSSIAN_3X3: [[f32; 3]; 3] = [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]];

/// Applies an unsharp mask: `result = original + amount * (original - blur)`.
///
/// The 3x3 Gaussian blur is implemented manually with edge clamping. Alpha is
/// left untouched. A mild amount (0.8) makes edges read better after the image
/// is downscaled to a tiny resolution.
pub fn unsharp_mask(image: &RgbaImage, amount: f32) -> RgbaImage {
    let width = image.width();
    let height = image.height();
    let mut output = RgbaImage::new(width, height);

    if width == 0 || height == 0 {
        return output;
    }

    for y in 0..height {
        for x in 0..width {
            let mut blurred = [0.0f32; 3];

            for (kernel_y, row) in GAUSSIAN_3X3.iter().enumerate() {
                for (kernel_x, weight) in row.iter().enumerate() {
                    let sample_x =
                        (x as i32 + kernel_x as i32 - 1).clamp(0, width as i32 - 1) as u32;
                    let sample_y =
                        (y as i32 + kernel_y as i32 - 1).clamp(0, height as i32 - 1) as u32;
                    let sample = image.get_pixel(sample_x, sample_y);
                    for channel in 0..3 {
                        blurred[channel] += sample[channel] as f32 * weight;
                    }
                }
            }

            let original = image.get_pixel(x, y);
            let mut sharpened = [0u8; 3];
            for channel in 0..3 {
                let blur = blurred[channel] / 16.0;
                let value = original[channel] as f32 + amount * (original[channel] as f32 - blur);
                sharpened[channel] = value.round().clamp(0.0, 255.0) as u8;
            }

            output.put_pixel(
                x,
                y,
                Rgba([sharpened[0], sharpened[1], sharpened[2], original[3]]),
            );
        }
    }

    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn landscape_keeps_aspect_ratio() {
        assert_eq!(target_dimensions(1920, 1080, 128), (128, 72));
        assert_eq!(target_dimensions(1000, 500, 64), (64, 32));
    }

    #[test]
    fn portrait_keeps_aspect_ratio() {
        assert_eq!(target_dimensions(1080, 1920, 128), (72, 128));
        assert_eq!(target_dimensions(500, 1000, 64), (32, 64));
    }

    #[test]
    fn square_stays_square() {
        assert_eq!(target_dimensions(800, 800, 128), (128, 128));
    }

    #[test]
    fn short_side_never_becomes_zero() {
        let (_, height) = target_dimensions(10_000, 10, 32);
        assert_eq!(height, 1);
    }

    #[test]
    fn resize_produces_requested_dimensions() {
        let image = RgbaImage::new(300, 150);
        let resized = resize_nearest(&image, 64);
        assert_eq!(resized.dimensions(), (64, 32));
    }

    #[test]
    fn unsharp_mask_leaves_flat_images_unchanged() {
        let image = RgbaImage::from_pixel(4, 4, Rgba([40, 80, 120, 255]));
        assert_eq!(unsharp_mask(&image, 0.8), image);
    }

    #[test]
    fn unsharp_mask_preserves_alpha_and_dimensions() {
        let mut image = RgbaImage::new(3, 3);
        for (x, y, pixel) in image.enumerate_pixels_mut() {
            *pixel = Rgba([(x * 100) as u8, (y * 100) as u8, 50, 123]);
        }
        let sharpened = unsharp_mask(&image, 0.8);
        assert_eq!(sharpened.dimensions(), image.dimensions());
        for pixel in sharpened.pixels() {
            assert_eq!(pixel[3], 123);
        }
    }

    #[test]
    fn unsharp_mask_increases_edge_contrast() {
        // Left half dark, right half bright: after sharpening the edge pixels
        // should be at least as far apart as before.
        let mut image = RgbaImage::new(4, 1);
        for x in 0..4 {
            let value = if x < 2 { 50 } else { 200 };
            image.put_pixel(x, 0, Rgba([value, value, value, 255]));
        }
        let sharpened = unsharp_mask(&image, 1.0);
        let before = (image.get_pixel(2, 0)[0] as i32 - image.get_pixel(1, 0)[0] as i32).abs();
        let after =
            (sharpened.get_pixel(2, 0)[0] as i32 - sharpened.get_pixel(1, 0)[0] as i32).abs();
        assert!(after >= before);
    }
}
