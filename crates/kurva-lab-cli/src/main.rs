//! CLI entry point for running `kurva-lab` experiments, scoring, and profiling.

mod commands;
mod io;

use commands::profile::run_profile;
use commands::run::{run_classify, run_single_image};
use commands::score::run_score;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("classify") => run_classify(&args[2..]),
        Some("run") => run_single_image(&args[2..]),
        Some("score") => run_score(&args[2..]),
        Some("profile") => run_profile(&args[2..]),
        _ => println!(
            "usage:\n  kurva-lab classify <input.(bgra|png|jpg|bmp)>\n  kurva-lab run <input.(bgra|png|jpg|bmp)> <output.svg> <preset_code|auto> [--engine v1|v2] [--detail low|med|high] [--fixed <k>] [--aa] [--classify-prng] [--no-stack] [--stroke|--no-stroke] [--stroke-width <w>] [--gradients]\n  kurva-lab score [--baseline <path>] [--save-baseline <path>] [--engine v1|v2] [--extra <file>]\n  kurva-lab profile [--engine v1|v2]"
        ),
    }
}
