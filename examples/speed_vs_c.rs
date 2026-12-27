// SPDX-License-Identifier: BSD-3-Clause
//! Measure the public train and predict calls without case-file I/O.
//!
//! `train_without_scores` does the work of C `train`. With `--with-scores` the
//! program times `train` instead, which also scores the training rows.

#![expect(
    clippy::print_stdout,
    reason = "The measured times go to standard output"
)]

use liblinear::{read_problem, train, train_without_scores};
use std::{env, hint::black_box, time::Instant};

const USE: &str = "Use: speed_vs_c CASE.txt [--with-scores]";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut arguments = env::args_os().skip(1);
    let path = arguments.next().ok_or(USE)?;
    let with_scores = match arguments.next() {
        None => false,
        Some(option) if option == "--with-scores" => true,
        Some(_) => return Err(USE.into()),
    };
    if arguments.next().is_some() {
        return Err(USE.into());
    }
    let problem = read_problem(path)?;
    if problem.solvers.len() != 1 {
        return Err("The case must select exactly one solver".into());
    }
    let mut parameter = problem.parameter.clone();
    parameter.solver_type = problem.solvers.first().copied().ok_or("No solver")?;
    let call = if with_scores {
        train
    } else {
        train_without_scores
    };
    let started = Instant::now();
    let model = call(black_box(&problem), black_box(&parameter))?;
    let train_seconds = started.elapsed().as_secs_f64();
    let started = Instant::now();
    let predictions = model.predict(black_box(&problem))?;
    let predict_seconds = started.elapsed().as_secs_f64();
    black_box(&predictions);
    // A checksum keeps the result observable without timing output formatting.
    let checksum: f64 = predictions.iter().sum();
    println!(
        "{{\"train_seconds\":{train_seconds:.9},\"predict_seconds\":{predict_seconds:.9},\"rows\":{},\"checksum\":{checksum:.17}}}",
        predictions.len()
    );
    Ok(())
}
