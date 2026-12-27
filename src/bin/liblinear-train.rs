// SPDX-License-Identifier: BSD-3-Clause
#![forbid(unsafe_code)]
//! The command `liblinear-train`. Run it with `--help` for the options.

use std::{env, io, process::ExitCode};

fn main() -> ExitCode {
    let arguments: Vec<_> = env::args_os().skip(1).collect();
    liblinear::cli::run_train(
        &arguments,
        &mut io::BufWriter::new(io::stdout().lock()),
        &mut io::stderr().lock(),
    )
}
