//! Orchestrates the degradation pipeline.

use anyhow::{Context, Result};
use image::RgbaImage;

use crate::cli::{Args, Config};
use crate::dither::{floyd_steinberg, ordered_dither, DitherMode};
use crate::noise::add_noise;
use crate::quantize::{map_to_palette, quantize, Palette, QuantizeMode};
use crate::resize::{resize_nearest, target_dimensions, unsharp_mask};
use crate::save::{save_image, OutputFormat};

/// Parses the CLI arguments into a resolved configuration and runs the pipeline.
pub fn process_image(args: Args) -> Result<()> {
    let config = Config::from_args(args)?;
    run(&config)
}

/// Applies the full chain:
///
/// load -> (sharpen) -> resize -> (quantize) -> (dither) -> (noise) -> save.
pub fn run(config: &Config) -> Result<()> {
    log::info!("Loading '{}'", config.input.display());
    let source = image::open(&config.input)
        .with_context(|| format!("failed to open input image '{}'", config.input.display()))?;
    let mut image: RgbaImage = source.to_rgba8();
    log::info!("Source image: {}x{}", image.width(), image.height());

    if config.sharpen {
        log::info!("Applying unsharp mask before downscaling");
        image = unsharp_mask(&image, 0.8);
    }

    let (target_width, target_height) =
        target_dimensions(image.width(), image.height(), config.size);
    log::info!(
        "Resizing {}x{} -> {}x{} with Nearest Neighbour{}",
        image.width(),
        image.height(),
        target_width,
        target_height,
        if config.nearest { " (--nearest)" } else { "" }
    );
    log::debug!("Resize filter: {:?}", image::imageops::FilterType::Nearest);
    image = resize_nearest(&image, config.size);

    // A palette is needed for indexed output, for explicitly reduced palettes,
    // and for any dithering mode (dithering is meaningless without a target
    // palette).
    let needs_palette = config.format == OutputFormat::Png8
        || (config.colors as usize) < 256
        || config.dither != DitherMode::None;

    let mut palette: Option<Palette> = None;

    if needs_palette {
        let color_count = if config.format == OutputFormat::Png8 {
            (config.colors as usize).min(256)
        } else {
            config.colors as usize
        };

        log::info!(
            "Quantizing to at most {} colors ({})",
            color_count,
            match config.quantize {
                QuantizeMode::MedianCut => "median-cut",
                QuantizeMode::Kmeans => "kmeans",
            }
        );
        let quantized = quantize(&image, color_count, config.quantize, config.seed);
        log::info!("Palette contains {} unique colors", quantized.len());

        image = match config.dither {
            DitherMode::None => {
                log::info!("Mapping pixels to the palette (no dithering)");
                map_to_palette(&image, &quantized)
            }
            DitherMode::FloydSteinberg => {
                log::info!("Applying Floyd-Steinberg dithering");
                floyd_steinberg(&image, &quantized)
            }
            DitherMode::Ordered => {
                log::info!("Applying ordered dithering (Bayer 4x4)");
                ordered_dither(&image, &quantized)
            }
        };

        palette = Some(quantized);
    } else {
        log::debug!("No palette quantization needed");
    }

    if config.noise > 0.0 {
        log::info!(
            "Adding noise: amount {:.3}, seed {}",
            config.noise,
            config.seed
        );
        image = add_noise(&image, config.noise, config.seed);
    }

    log::info!(
        "Saving {}x{} image to '{}' as {:?}",
        image.width(),
        image.height(),
        config.output.display(),
        config.format
    );
    save_image(
        &image,
        &config.output,
        config.format,
        config.quality,
        palette.as_ref(),
    )?;
    log::info!("Done");

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::Config;
    use crate::dither::DitherMode;
    use crate::quantize::QuantizeMode;
    use crate::save::OutputFormat;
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
            "rusty-shakal-pipeline-{}-{}-{}.{}",
            std::process::id(),
            counter,
            nanos,
            extension
        ))
    }

    fn write_test_input(path: &PathBuf) {
        let mut image = RgbaImage::new(40, 20);
        for (x, y, pixel) in image.enumerate_pixels_mut() {
            *pixel = Rgba([(x * 6) as u8, (y * 12) as u8, 100, 255]);
        }
        image.save(path).expect("save test input");
    }

    fn config(input: PathBuf, output: PathBuf) -> Config {
        Config {
            input,
            output,
            format: OutputFormat::Png,
            size: 32,
            colors: 16,
            dither: DitherMode::Ordered,
            noise: 0.05,
            sharpen: true,
            quantize: QuantizeMode::MedianCut,
            seed: 123,
            quality: 90,
            nearest: true,
        }
    }

    #[test]
    fn full_pipeline_writes_expected_size() {
        let input = temp_path("png");
        let output = temp_path("png");
        write_test_input(&input);

        run(&config(input.clone(), output.clone())).expect("pipeline");

        let result = image::open(&output).expect("open result");
        assert_eq!((result.width(), result.height()), (32, 16));

        let _ = std::fs::remove_file(input);
        let _ = std::fs::remove_file(output);
    }

    #[test]
    fn pipeline_with_png8_creates_indexed_file() {
        let input = temp_path("png");
        let output = temp_path("png");
        write_test_input(&input);

        let mut config = config(input.clone(), output.clone());
        config.format = OutputFormat::Png8;
        config.colors = 8;
        run(&config).expect("pipeline");

        let bytes = std::fs::read(&output).expect("read output");
        assert!(bytes.windows(4).any(|window| window == b"PLTE"));

        let _ = std::fs::remove_file(input);
        let _ = std::fs::remove_file(output);
    }
}
