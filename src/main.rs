mod cli;
mod dither;
mod noise;
mod pipeline;
mod quantize;
mod resize;
mod save;

use std::process::ExitCode;

use clap::Parser;
use log::LevelFilter;

use crate::cli::Args;

fn main() -> ExitCode {
    let args = Args::parse();
    init_logging(args.verbose, args.quiet);

    match pipeline::process_image(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            // The logging filter may be off (--quiet), so always report fatal errors.
            eprintln!("error: {err:#}");
            ExitCode::FAILURE
        }
    }
}

/// Configures `env_logger`.
///
/// * `--quiet` disables logging completely.
/// * `--verbose` enables debug messages (and info messages with the progress steps).
/// * By default only warnings are printed, so the tool is silent on success.
fn init_logging(verbose: bool, quiet: bool) {
    if quiet {
        let _ = env_logger::Builder::new()
            .filter_level(LevelFilter::Off)
            .try_init();
        return;
    }

    let default_level = if verbose { "debug" } else { "warn" };
    let _ =
        env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(default_level))
            .format_timestamp(None)
            .try_init();
}
