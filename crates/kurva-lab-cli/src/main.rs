//! Minimal CLI entry point for running `kurva-lab` experiments and parity checks.

fn main() {
    println!("{}", kurva_lab_core::status());
}
