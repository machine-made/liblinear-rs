// SPDX-License-Identifier: BSD-3-Clause
//! Time the parameter search with 1, 2, 4 and more threads, and compare the results.
//!
//! Usage: `cargo run --release --example search_threads -- DATA SOLVER FOLDS`

#![expect(
    clippy::print_stdout,
    reason = "The measured times go to standard output"
)]

use std::{env, error::Error, num::NonZeroUsize, thread::available_parallelism, time::Instant};

use liblinear::{
    Parameter, SolverType, find_parameters, find_parameters_with_threads, read_libsvm,
};

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<String> = env::args().skip(1).collect();
    let [data, solver, folds] = arguments.as_slice() else {
        return Err("Name the data file, the solver (0, 2 or 11) and the fold count.".into());
    };
    let problem = read_libsvm(data, -1.0)?;
    let parameter = Parameter::new(SolverType::try_from(solver.parse::<i32>()?)?);
    let folds: usize = folds.parse()?;
    let expected = find_parameters(&problem, &parameter, folds, None, None)?;
    let most = available_parallelism()?.get();
    println!("threads,best_of_3_seconds,equal_to_one_thread");
    for threads in (0..)
        .map(|power| 1_usize << power)
        .take_while(|threads| *threads <= most)
    {
        let threads = NonZeroUsize::new(threads).ok_or("The thread count is zero.")?;
        let mut best = f64::INFINITY;
        let mut equal = true;
        for _ in 0..3 {
            let start = Instant::now();
            let result =
                find_parameters_with_threads(&problem, &parameter, folds, None, None, threads)?;
            best = best.min(start.elapsed().as_secs_f64());
            equal &= result == expected;
        }
        println!("{threads},{best:.3},{equal}");
    }
    Ok(())
}
