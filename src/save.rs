//! Writing the processed image in every supported output format.

use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use anyhow::{Context, Result};
use clap::ValueEnum;
use image::codecs::jpeg::JpegEncoder;
use image::{save_buffer_with_format, DynamicImage, ExtendedColorType, ImageFormat, RgbaImage};
use png::{BitDepth, ColorType};

use crate::quantize::{map_to_indices, Palette};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum OutputFormat {
    #[value(name = "png")]
    Png,
    #[value(name = "jpg")]
    Jpg,
    #[value(name = "bmp")]
    Bmp,
    #[value(name = "tga")]
    Tga,
    #[value(name = "gif")]
    Gif,
    /// Indexed PNG with a palette (PLTE) and optional transparency (tRNS)
    #[value(name = "png8")]
    Png8,
    #[value(name = "webp")]
    Webp,
}

/// Saves `image` in the requested format.
///
/// `palette` is required for `png8` and ignored for other formats. The pipeline
/// always passes it when the format is `png8`.
pub fn save_image(
    image: &RgbaImage,
    path: &Path,
    format: OutputFormat,
    quality: u8,
    palette: Option<&Palette>,
) -> Result<()> {
    match format {
        OutputFormat::Png8 => {
            let palette = palette
                .context("png8 output requires a quantization palette, but none was provided")?;
            save_png8(image, path, palette)
                .with_context(|| format!("failed to save indexed PNG '{}'", path.display()))
        }
        OutputFormat::Jpg => save_jpeg(image, path, quality)
            .with_context(|| format!("failed to save JPEG '{}'", path.display())),
        OutputFormat::Png => save_rgba(image, path, ImageFormat::Png)
            .with_context(|| format!("failed to save PNG '{}'", path.display())),
        OutputFormat::Bmp => save_rgba(image, path, ImageFormat::Bmp)
            .with_context(|| format!("failed to save BMP '{}'", path.display())),
        OutputFormat::Tga => save_rgba(image, path, ImageFormat::Tga)
            .with_context(|| format!("failed to save TGA '{}'", path.display())),
        OutputFormat::Gif => save_rgba(image, path, ImageFormat::Gif)
            .with_context(|| format!("failed to save GIF '{}'", path.display())),
        OutputFormat::Webp => save_rgba(image, path, ImageFormat::WebP)
            .with_context(|| format!("failed to save WebP '{}'", path.display())),
    }
}

fn save_rgba(image: &RgbaImage, path: &Path, format: ImageFormat) -> Result<()> {
    save_buffer_with_format(
        path,
        image.as_raw(),
        image.width(),
        image.height(),
        ExtendedColorType::Rgba8,
        format,
    )?;
    Ok(())
}

fn save_jpeg(image: &RgbaImage, path: &Path, quality: u8) -> Result<()> {
    // JPEG has no alpha channel; flatten to RGB first.
    let rgb = DynamicImage::ImageRgba8(image.clone()).to_rgb8();
    let file = File::create(path)?;
    let mut encoder = JpegEncoder::new_with_quality(BufWriter::new(file), quality);
    encoder.encode(
        rgb.as_raw(),
        rgb.width(),
        rgb.height(),
        ExtendedColorType::Rgb8,
    )?;
    Ok(())
}

/// Writes a real indexed PNG: one byte per pixel (8-bit indices), a PLTE chunk,
/// and a tRNS chunk when transparency is present.
///
/// If the image contains fully transparent pixels and the palette has a free
/// slot, a dedicated transparent entry is appended. This preserves binary
/// transparency without making unrelated opaque pixels transparent. If all 256
/// slots are taken, per-entry alpha is derived from the pixels instead.
fn save_png8(image: &RgbaImage, path: &Path, palette: &Palette) -> Result<()> {
    let mut colors = palette.colors.clone();
    let mut indices = map_to_indices(image, palette);

    let has_transparent_pixels = image.pixels().any(|pixel| pixel[3] == 0);
    if has_transparent_pixels && colors.len() < 256 {
        let transparent_index = colors.len() as u8;
        colors.push([0, 0, 0]);
        for (pixel, index) in image.pixels().zip(indices.iter_mut()) {
            if pixel[3] == 0 {
                *index = transparent_index;
            }
        }
    }

    // Per-palette-entry alpha: the most transparent pixel using that entry wins.
    // Fully transparent pixels are ignored when a dedicated slot was added.
    let mut transparency = vec![255u8; colors.len()];
    for (pixel, &index) in image.pixels().zip(indices.iter()) {
        let entry = index as usize;
        if pixel[3] < transparency[entry] {
            transparency[entry] = pixel[3];
        }
    }

    let palette_bytes: Vec<u8> = colors.iter().flatten().copied().collect();

    let file = File::create(path)?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), image.width(), image.height());
    encoder.set_color(ColorType::Indexed);
    encoder.set_depth(BitDepth::Eight);
    encoder.set_palette(palette_bytes);

    if transparency.iter().any(|&alpha| alpha < 255) {
        encoder.set_trns(transparency);
    }

    let mut writer = encoder.write_header()?;
    writer.write_image_data(&indices)?;
    writer.finish()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantize::median_cut;
    use image::{Rgba, RgbaImage};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(extension: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let counter = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock is after 1970")
            .as_nanos();
        std::env::temp_dir().join(format!(
            "rusty-shakal-test-{}-{}-{}.{}",
            std::process::id(),
            counter,
            nanos,
            extension
        ))
    }

    fn test_image() -> RgbaImage {
        let mut image = RgbaImage::new(4, 4);
        for (x, y, pixel) in image.enumerate_pixels_mut() {
            let color = if x < 2 {
                [255, 0, 0, 255]
            } else {
                [0, 0, 255, 255]
            };
            let _ = y;
            *pixel = Rgba(color);
        }
        image
    }

    #[test]
    fn png8_is_indexed_and_readable() {
        let image = test_image();
        let palette = median_cut(&image, 2);
        let path = temp_path("png");

        save_image(&image, &path, OutputFormat::Png8, 90, Some(&palette)).expect("save png8");

        let bytes = std::fs::read(&path).expect("read png8");
        assert!(
            bytes.windows(4).any(|window| window == b"PLTE"),
            "indexed PNG must contain a palette chunk"
        );

        let reloaded = image::open(&path).expect("reload png8");
        assert_eq!(reloaded.width(), 4);
        assert_eq!(reloaded.height(), 4);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn png8_requires_a_palette() {
        let path = temp_path("png");
        let result = save_image(&test_image(), &path, OutputFormat::Png8, 90, None);
        assert!(result.is_err());
    }

    #[test]
    fn png_and_jpeg_can_be_saved() {
        let image = test_image();

        let png_path = temp_path("png");
        save_image(&image, &png_path, OutputFormat::Png, 90, None).expect("save png");
        assert!(png_path.exists());

        let jpg_path = temp_path("jpg");
        save_image(&image, &jpg_path, OutputFormat::Jpg, 90, None).expect("save jpeg");
        assert!(jpg_path.exists());

        let _ = std::fs::remove_file(png_path);
        let _ = std::fs::remove_file(jpg_path);
    }

    #[test]
    fn png8_preserves_binary_transparency() {
        let mut image = test_image();
        image.put_pixel(0, 0, Rgba([0, 0, 0, 0]));
        let palette = median_cut(&image, 2);
        let path = temp_path("png");

        save_image(&image, &path, OutputFormat::Png8, 90, Some(&palette)).expect("save png8");

        let bytes = std::fs::read(&path).expect("read png8");
        assert!(
            bytes.windows(4).any(|window| window == b"tRNS"),
            "transparent pixels must produce a tRNS chunk"
        );

        let _ = std::fs::remove_file(path);
    }
}
