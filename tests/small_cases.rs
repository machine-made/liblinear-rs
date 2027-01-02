// SPDX-License-Identifier: BSD-3-Clause
//! Compare small edge cases with C, and check the rules for the training input.
//!
//! `reference/small` holds 35 data sets of 1 to 52 rows. They have equal rows,
//! empty rows, whole numbers and costs that put a value exactly on a limit.
//! Some start from given weights, which are in a file with the ending `.init`.
//! `scripts/freeze_models.sh` makes the C model files in `reference/small_models`.
#![expect(
    clippy::unwrap_used,
    reason = "Tests read known files and saved results"
)]

mod support;

use liblinear::{Feature, Parameter, Problem, SolverType, read_problem, train};
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};

fn files(folder: &str, ending: &str) -> Vec<PathBuf> {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("reference")
        .join(folder);
    let mut paths: Vec<_> = fs::read_dir(folder)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().unwrap() == ending)
        .collect();
    paths.sort();
    paths
}

#[test]
fn small_edge_cases_give_the_model_files_of_c() {
    let cases = files("small", "txt");
    let mut models = support::c_models("small_models");
    assert_eq!(cases.len(), 35);
    assert_eq!(models.len(), 35);
    let mut solvers = BTreeSet::new();
    let mut starts = 0;
    for case in &cases {
        let problem = read_problem(case).unwrap();
        let mut parameter = problem.parameter.clone();
        let start = case.with_extension("init");
        if start.exists() {
            let text = fs::read_to_string(start).unwrap();
            parameter.init_sol = Some(text.lines().map(|line| line.parse().unwrap()).collect());
            starts += 1;
        }
        let stem = case.file_stem().unwrap().to_str().unwrap();
        let solver = parameter.solver_type as i32;
        let model = models.remove(&format!("{stem}.solver{solver}.model"));
        let fitted = train(&problem, &parameter).unwrap();
        assert_eq!(fitted.to_text().unwrap(), model.unwrap(), "{stem}");
        solvers.insert(solver);
    }
    assert_eq!(files("small", "init").len(), starts);
    assert_eq!(
        Vec::from_iter(solvers),
        [0, 2, 3, 4, 5, 6, 7, 11, 13, 21],
        "solvers 1 and 12 share their loops with solvers 3 and 13"
    );
}

fn problem(labels: [f64; 2], bias: f64) -> Problem {
    let row = |value| vec![Feature { index: 1, value }];
    Problem::new(labels.to_vec(), vec![row(1.0), row(-1.0)], bias).unwrap()
}

fn error(problem: &Problem, parameter: &Parameter) -> String {
    train(problem, parameter).unwrap_err().to_string()
}

#[test]
fn start_weights_need_the_right_count() {
    let problem = problem([1.0, -1.0], 1.0);
    let with = |weights: &[f64]| Parameter {
        init_sol: Some(weights.to_vec()),
        ..Parameter::new(SolverType::L2rLr)
    };
    train(&problem, &with(&[0.5, 0.5])).unwrap();
    for wrong in [&[0.5][..], &[0.5, 0.5, 0.5]] {
        let message = error(&problem, &with(wrong));
        assert!(
            message.contains("Set one initial weight for each model weight."),
            "{wrong:?}: {message}"
        );
    }
    // C passes a NaN initial weight into the solver without rejecting it.
    assert!(train(&problem, &with(&[0.5, f64::NAN])).is_ok());
}

#[test]
fn class_labels_use_the_whole_i32_range() {
    let parameter = Parameter::new(SolverType::L2rL2lossSvcDual);
    let (low, high) = (f64::from(i32::MIN), f64::from(i32::MAX));
    let model = train(&problem([low, high], -1.0), &parameter).unwrap();
    assert_eq!(model.labels, Some(vec![i32::MIN, i32::MAX]));
    for labels in [[low - 1.0, high], [low, high + 1.0]] {
        let mut wrong = problem([1.0, -1.0], -1.0);
        wrong.labels = labels.to_vec();
        let message = error(&wrong, &parameter);
        assert!(
            message.contains("Set each class label to a number in the i32 range."),
            "{labels:?}: {message}"
        );
    }
    // C converts a fractional class label to int before grouping the classes.
    let model = train(&problem([0.5, 1.0], -1.0), &parameter).unwrap();
    assert_eq!(model.labels, Some(vec![0, 1]));
}

#[test]
fn the_feature_count_has_two_limits() {
    let parameter = Parameter::new(SolverType::L2rL2lossSvcDual);
    for count in [0, i32::MAX as usize] {
        let mut wrong = problem([1.0, -1.0], -1.0);
        wrong.nr_feature = count;
        let message = error(&wrong, &parameter);
        assert!(
            message.contains(if count == 0 {
                "Use features with ordered indices"
            } else {
                "Use row and feature counts below 2147483647."
            }),
            "{count}: {message}"
        );
    }
}

#[test]
fn each_row_ends_with_the_bias_feature() {
    let parameter = Parameter::new(SolverType::L2rL2lossSvcDual);
    let right = problem([1.0, -1.0], 0.5);
    train(&right, &parameter).unwrap();
    let last = Feature {
        index: 2,
        value: 0.25,
    };
    let mut wrong_value = right.clone();
    *wrong_value.rows.last_mut().unwrap().last_mut().unwrap() = last;
    let mut missing = right.clone();
    missing.rows.last_mut().unwrap().pop();
    // The last feature has the value of the bias, but not its place.
    let mut wrong_place = right;
    *wrong_place.rows.last_mut().unwrap() = vec![Feature {
        index: 1,
        value: 0.5,
    }];
    for wrong in [wrong_value, missing, wrong_place] {
        let message = error(&wrong, &parameter);
        assert!(
            message.contains("Append the bias feature once at the end of each row."),
            "{message}"
        );
    }
}
