use std::path::{Path, PathBuf};

use anyhow::{ensure, Result};
use clap::{Parser, ValueEnum};
use rand::Rng;

use crate::dither::DitherMode;
use crate::quantize::QuantizeMode;
use crate::save::OutputFormat;

/// CLI arguments of `rusty-shakal`.
///
/// Options that participate in presets are deliberately `Option<T>`: this lets us
/// distinguish "the user did not pass the flag" from "the user passed the default
/// value", which is required to implement "explicit options win over presets".
#[derive(Debug, Parser)]
#[command(
    name = "rusty-shakal",
    version,
    about = "Degrade images into PS1 / Half-Life GoldSrc style textures"
)]
pub struct Args {
    /// Path to the source image
    #[arg(value_name = "INPUT")]
    pub input: PathBuf,

    /// Path to the resulting image
    #[arg(value_name = "OUTPUT")]
    pub output: PathBuf,

    /// Output format (inferred from the OUTPUT extension when omitted)
    #[arg(long, value_enum)]
    pub format: Option<OutputFormat>,

    /// Target size of the longer side in pixels
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(32..=512))]
    pub size: Option<u32>,

    /// Number of colors in the resulting palette
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u16).range(2..=256))]
    pub colors: Option<u16>,

    /// Dithering mode
    #[arg(long, value_enum)]
    pub dither: Option<DitherMode>,

    /// Noise amount in the 0.0..=1.0 range
    #[arg(long, value_name = "AMOUNT", value_parser = parse_noise)]
    pub noise: Option<f32>,

    /// Force Nearest Neighbour resizing (this is already the default)
    #[arg(long)]
    pub nearest: bool,

    /// Apply an unsharp mask before downscaling
    #[arg(long)]
    pub sharpen: bool,

    /// Palette quantization algorithm
    #[arg(long, value_enum)]
    pub quantize: Option<QuantizeMode>,

    /// Named preset; explicitly passed options take priority
    #[arg(long, value_enum)]
    pub preset: Option<Preset>,

    /// Seed for noise and k-means initialization (random by default)
    #[arg(long, value_name = "N")]
    pub seed: Option<u64>,

    /// JPEG quality (1..=100), only used for --format jpg
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u8).range(1..=100))]
    pub quality: Option<u8>,

    /// Print progress information
    #[arg(short, long, conflicts_with = "quiet")]
    pub verbose: bool,

    /// Suppress all non-error output
    #[arg(short, long)]
    pub quiet: bool,
}

/// Built-in presets. Values are described in `Preset::defaults`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Preset {
    /// PS1 look: 128 px, 256 colors, ordered dithering, a little noise
    #[value(name = "ps1")]
    Ps1,
    /// Half-Life GoldSrc: 256 px, 256 colors, no dithering, no noise
    #[value(name = "hl")]
    Hl,
    /// Half-Life model skins: 128 px, 256 colors, no dithering, no noise
    #[value(name = "hl-skin")]
    HlSkin,
    /// Deliberately destroyed look: 32 px, 16 colors, Floyd-Steinberg, noise
    #[value(name = "extreme")]
    Extreme,
}

/// Values contributed by a preset.
#[derive(Debug, Clone, Copy)]
struct PresetDefaults {
    size: u32,
    colors: u16,
    dither: DitherMode,
    noise: f32,
}

impl Preset {
    fn defaults(self) -> PresetDefaults {
        match self {
            Preset::Ps1 => PresetDefaults {
                size: 128,
                colors: 256,
                dither: DitherMode::Ordered,
                noise: 0.02,
            },
            Preset::Hl => PresetDefaults {
                size: 256,
                colors: 256,
                dither: DitherMode::None,
                noise: 0.0,
            },
            Preset::HlSkin => PresetDefaults {
                size: 128,
                colors: 256,
                dither: DitherMode::None,
                noise: 0.0,
            },
            Preset::Extreme => PresetDefaults {
                size: 32,
                colors: 16,
                dither: DitherMode::FloydSteinberg,
                noise: 0.1,
            },
        }
    }
}

/// Fully resolved options used by the pipeline.
#[derive(Debug, Clone)]
pub struct Config {
    pub input: PathBuf,
    pub output: PathBuf,
    pub format: OutputFormat,
    pub size: u32,
    pub colors: u16,
    pub dither: DitherMode,
    pub noise: f32,
    pub sharpen: bool,
    pub quantize: QuantizeMode,
    pub seed: u64,
    pub quality: u8,
    pub nearest: bool,
}

impl Config {
    /// Merges CLI arguments with the optional preset and the hard-coded defaults.
    pub fn from_args(args: Args) -> Result<Self> {
        let preset = args.preset.map(Preset::defaults);

        let size = args.size.or(preset.map(|p| p.size)).unwrap_or(128);
        let colors = args.colors.or(preset.map(|p| p.colors)).unwrap_or(256);
        let dither = args
            .dither
            .or(preset.map(|p| p.dither))
            .unwrap_or(DitherMode::None);
        let noise = args.noise.or(preset.map(|p| p.noise)).unwrap_or(0.0);

        ensure!(
            (32..=512).contains(&size),
            "size must be between 32 and 512, got {size}"
        );
        ensure!(
            (2..=256).contains(&colors),
            "colors must be between 2 and 256, got {colors}"
        );
        ensure!(
            noise.is_finite() && (0.0..=1.0).contains(&noise),
            "noise must be between 0.0 and 1.0, got {noise}"
        );

        let format = match args.format {
            Some(format) => format,
            // If --format is omitted, a known output extension selects the format.
            None => format_from_extension(&args.output).unwrap_or(OutputFormat::Png),
        };

        let seed = args.seed.unwrap_or_else(|| rand::thread_rng().gen());

        Ok(Self {
            input: args.input,
            output: args.output,
            format,
            size,
            colors,
            dither,
            noise,
            sharpen: args.sharpen,
            quantize: args.quantize.unwrap_or(QuantizeMode::MedianCut),
            seed,
            quality: args.quality.unwrap_or(90),
            nearest: args.nearest,
        })
    }
}

/// Maps a file extension to an output format. `png8` has no extension and must be
/// requested explicitly with `--format png8`.
fn format_from_extension(path: &Path) -> Option<OutputFormat> {
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    match extension.as_str() {
        "png" => Some(OutputFormat::Png),
        "jpg" | "jpeg" => Some(OutputFormat::Jpg),
        "bmp" => Some(OutputFormat::Bmp),
        "tga" => Some(OutputFormat::Tga),
        "gif" => Some(OutputFormat::Gif),
        "webp" => Some(OutputFormat::Webp),
        _ => None,
    }
}

/// Parses and validates `--noise`. `clap`'s `range` helper only works for integers,
/// so floating point bounds are checked here.
fn parse_noise(raw: &str) -> Result<f32, String> {
    let value: f32 = raw
        .parse()
        .map_err(|_| format!("'{raw}' is not a valid number"))?;
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err("noise must be between 0.0 and 1.0".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    fn parse(extra: &[&str]) -> Args {
        let mut argv = vec!["rusty-shakal", "in.png", "out.png"];
        argv.extend_from_slice(extra);
        Args::try_parse_from(argv).expect("arguments must parse")
    }

    #[test]
    fn defaults_are_applied() {
        let config = Config::from_args(parse(&[])).expect("config");
        assert_eq!(config.size, 128);
        assert_eq!(config.colors, 256);
        assert_eq!(config.dither, DitherMode::None);
        assert_eq!(config.noise, 0.0);
        assert_eq!(config.quantize, QuantizeMode::MedianCut);
        assert_eq!(config.format, OutputFormat::Png);
        assert_eq!(config.quality, 90);
    }

    #[test]
    fn preset_ps1_is_applied() {
        let config = Config::from_args(parse(&["--preset", "ps1"])).expect("config");
        assert_eq!(config.size, 128);
        assert_eq!(config.colors, 256);
        assert_eq!(config.dither, DitherMode::Ordered);
        assert!((config.noise - 0.02).abs() < f32::EPSILON);
    }

    #[test]
    fn explicit_options_override_preset() {
        let config = Config::from_args(parse(&[
            "--preset", "ps1", "--size", "64", "--noise", "0.5",
        ]))
        .expect("config");
        assert_eq!(config.size, 64);
        assert_eq!(config.colors, 256, "preset value must survive");
        assert_eq!(config.dither, DitherMode::Ordered);
        assert!((config.noise - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn extension_infers_format() {
        let args = Args::try_parse_from(["rusty-shakal", "in.png", "out.jpeg"]).expect("args");
        let config = Config::from_args(args).expect("config");
        assert_eq!(config.format, OutputFormat::Jpg);

        let args = Args::try_parse_from(["rusty-shakal", "in.png", "out.unknown"]).expect("args");
        let config = Config::from_args(args).expect("config");
        assert_eq!(config.format, OutputFormat::Png);
    }

    #[test]
    fn explicit_format_wins_over_extension() {
        let args = Args::try_parse_from(["rusty-shakal", "in.png", "out.jpg", "--format", "bmp"])
            .expect("args");
        let config = Config::from_args(args).expect("config");
        assert_eq!(config.format, OutputFormat::Bmp);
    }

    #[test]
    fn invalid_noise_is_rejected() {
        assert!(
            Args::try_parse_from(["rusty-shakal", "in.png", "out.png", "--noise", "2.0",]).is_err()
        );
    }

    #[test]
    fn invalid_size_is_rejected() {
        assert!(
            Args::try_parse_from(["rusty-shakal", "in.png", "out.png", "--size", "16",]).is_err()
        );
    }

    #[test]
    fn invalid_colors_are_rejected() {
        assert!(
            Args::try_parse_from(["rusty-shakal", "in.png", "out.png", "--colors", "1",]).is_err()
        );
    }
}
