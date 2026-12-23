// SPDX-License-Identifier: BSD-3-Clause
//! Check training with one weight for each row.
//!
//! `scripts/check_row_weights.py` makes the saved results from a changed copy
//! of the C source and compares the command with it on new random data.
#![expect(
    clippy::unwrap_used,
    reason = "Tests read known files and saved results"
)]

use liblinear::{
    Model, Parameter, Problem, SolverType, cross_validation, cross_validation_with_row_weights,
    parse_libsvm, train, train_with_row_weights,
};
use serde_json::Value;
use std::{
    collections::BTreeSet,
    fs,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    process::Command,
};

const ONE: NonZeroUsize = NonZeroUsize::MIN;
const TRAIN: &str = env!("CARGO_BIN_EXE_liblinear-train");

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn same_model(left: &Model, right: &Model) {
    assert_eq!(left.labels, right.labels);
    assert_eq!(bits(&left.weights), bits(&right.weights));
    assert_eq!(
        bits(&left.decision_values.concat()),
        bits(&right.decision_values.concat())
    );
    assert_eq!(left.predictions, right.predictions);
}

/// Make an empty folder that no other test run uses.
fn new_folder(name: &str) -> PathBuf {
    let name = format!("{name}-{}", std::process::id());
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_dir_all(&folder);
    fs::create_dir_all(&folder).unwrap();
    folder
}

fn saved() -> Vec<Value> {
    let text = include_str!("fixtures/row_weights.json");
    serde_json::from_str(text).unwrap()
}

fn text<'a>(entry: &'a Value, key: &str) -> &'a str {
    entry[key].as_str().unwrap()
}

/// Return rows in classes, or with targets for the regression solvers.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "The row count is below 100, so no product overflows"
)]
fn data(solver: SolverType, classes: u32, rows: u32) -> Problem {
    let regression = matches!(solver as i32, 11..=13);
    let line = |i: u32| {
        let x = f64::from(i * 7919 % 101) / 50.0 - 1.0;
        let y = f64::from(i * 104_729 % 97) / 48.0 - 1.0;
        let class = i * i % 11 % classes;
        let label = if regression {
            x - 0.5 * y + f64::from(class) * 0.2
        } else {
            f64::from(class)
        };
        format!("{label} 1:{} 2:{y}", x + f64::from(class))
    };
    let lines = (0..rows).map(line).collect::<Vec<_>>().join("\n");
    parse_libsvm(&lines, 1.0).unwrap()
}

fn weighted_solvers() -> impl Iterator<Item = SolverType> {
    [0, 1, 2, 3, 4, 5, 6, 7, 11, 12, 13]
        .into_iter()
        .map(|number| SolverType::try_from(number).unwrap())
}

#[test]
fn commands_write_the_results_of_the_changed_c_source() {
    let folder = new_folder("row-weights");
    let entries = saved();
    assert_eq!(entries.len(), 40);
    let mut solvers = BTreeSet::new();
    for (i, entry) in entries.iter().enumerate() {
        let folder = folder.join(i.to_string());
        fs::create_dir_all(&folder).unwrap();
        fs::write(folder.join("data"), text(entry, "data")).unwrap();
        fs::write(folder.join("weights"), text(entry, "weights")).unwrap();
        let options = entry["options"].as_array().unwrap();
        let done = Command::new(TRAIN)
            .args(["-W", "weights"])
            .args(options.iter().map(|word| word.as_str().unwrap()))
            .args(["data", "model"])
            .current_dir(&folder)
            .output()
            .unwrap();
        assert!(done.status.success(), "{options:?}");
        assert_eq!(String::from_utf8(done.stdout).unwrap(), entry["output"]);
        let model = fs::read_to_string(folder.join("model")).ok();
        assert_eq!(model.as_deref(), entry["model"].as_str(), "{options:?}");
        solvers.insert(entry["solver"].as_i64().unwrap());
    }
    assert_eq!(solvers.len(), 11);
    fs::remove_dir_all(folder).unwrap();
}

#[test]
fn weights_of_one_change_no_bit() {
    for solver in weighted_solvers() {
        let problem = data(solver, 3, 60);
        let parameter = Parameter {
            class_weights: vec![(1, 2.5)],
            ..Parameter::new(solver)
        };
        let ones = vec![1.0; problem.rows.len()];
        same_model(
            &train_with_row_weights(&problem, &parameter, &ones).unwrap(),
            &train(&problem, &parameter).unwrap(),
        );
        assert_eq!(
            bits(&cross_validation_with_row_weights(&problem, &parameter, &ones, 5, ONE).unwrap()),
            bits(&cross_validation(&problem, &parameter, 5).unwrap())
        );
    }
}

#[test]
fn equal_weights_in_a_class_act_as_a_class_weight() {
    // The unchanged C source has class weights, so this check needs no changed copy.
    for solver in weighted_solvers().filter(|solver| (*solver as i32) < 8) {
        let classes = if solver == SolverType::McsvmCs { 3 } else { 2 };
        let problem = data(solver, classes, 60);
        let parameter = Parameter::new(solver);
        let by_class = Parameter {
            class_weights: vec![(1, 2.7)],
            ..parameter.clone()
        };
        let by_row: Vec<f64> = problem
            .labels
            .iter()
            .map(|label| {
                if *label > 0.5 && *label < 1.5 {
                    2.7
                } else {
                    1.0
                }
            })
            .collect();
        same_model(
            &train_with_row_weights(&problem, &parameter, &by_row).unwrap(),
            &Model {
                parameter,
                ..train(&problem, &by_class).unwrap()
            },
        );
    }
}

#[test]
fn a_row_with_weight_zero_does_not_count() {
    for solver in weighted_solvers() {
        let problem = data(solver, 3, 60);
        // Class 2 has no other row, so the model must not know it.
        let regression = matches!(solver as i32, 11..=13);
        let keep: Vec<bool> = problem
            .labels
            .iter()
            .enumerate()
            .map(|(i, label)| i % 4 != 1 && (regression || *label < 1.5))
            .collect();
        let weights: Vec<f64> = keep.iter().map(|&keep| f64::from(u8::from(keep))).collect();
        let mut smaller = problem.clone();
        let mut flags = keep.iter();
        smaller.rows.retain(|_| *flags.next().unwrap());
        let mut flags = keep.iter();
        smaller.labels.retain(|_| *flags.next().unwrap());
        let parameter = Parameter::new(solver);
        let model = train_with_row_weights(&problem, &parameter, &weights).unwrap();
        let expected = train(&smaller, &parameter).unwrap();
        assert_eq!(model.labels, expected.labels);
        assert_eq!(bits(&model.weights), bits(&expected.weights));
        assert_eq!(model.predictions.len(), problem.rows.len());
        assert_eq!(model.predictions, expected.predict(&problem).unwrap());
    }
}

#[test]
fn a_weight_of_three_acts_as_three_copies() {
    // Both problems have the same minimum. The steps to it differ, so this
    // check needs a small stop limit and compares close values, not bits.
    for solver in [
        SolverType::L2rLr,
        SolverType::L2rL2lossSvc,
        SolverType::L2rL2lossSvcDual,
        SolverType::L2rLrDual,
        SolverType::L2rL2lossSvr,
        SolverType::L2rL2lossSvrDual,
    ] {
        let problem = data(solver, 2, 40);
        let parameter = Parameter {
            eps: 1e-10,
            c: 0.1,
            ..Parameter::new(solver)
        };
        let weights: Vec<f64> = (0_u8..40).map(|i| f64::from(i % 3 + 1)).collect();
        let mut repeated = problem.clone();
        for (i, (row, label)) in problem.rows.iter().zip(&problem.labels).enumerate() {
            for _ in 0..i % 3 {
                repeated.rows.push(row.clone());
                repeated.labels.push(*label);
            }
        }
        let weighted = train_with_row_weights(&problem, &parameter, &weights).unwrap();
        let copied = train(&repeated, &parameter).unwrap();
        let plain = train(&problem, &parameter).unwrap();
        // The largest difference below ignores NaN.
        for model in [&weighted, &copied, &plain] {
            assert!(model.weights.iter().all(|v| v.is_finite()), "{solver:?}");
        }
        let distance = |left: &Model| {
            let pairs = left.weights.iter().zip(&copied.weights);
            pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
        };
        assert!(
            distance(&weighted) < 1e-7,
            "{solver:?} {}",
            distance(&weighted)
        );
        assert!(distance(&plain) > 1e-3, "{solver:?}");
    }
}

#[test]
fn folds_have_the_same_bits_on_many_threads() {
    let problem = data(SolverType::L2rLr, 3, 60);
    let weights: Vec<f64> = (0_u8..60).map(|i| f64::from(i % 5) * 0.37).collect();
    for solver in [SolverType::L2rLr, SolverType::L2rL1lossSvcDual] {
        let parameter = Parameter::new(solver);
        let folds = |threads: usize| {
            let threads = NonZeroUsize::new(threads).unwrap();
            cross_validation_with_row_weights(&problem, &parameter, &weights, 6, threads).unwrap()
        };
        assert_eq!(folds(4), folds(1));
        assert_ne!(folds(1), cross_validation(&problem, &parameter, 6).unwrap());
    }
}

#[test]
fn wrong_weights_are_errors() {
    let problem = parse_libsvm("1 1:1\n-1 1:-1\n1 1:2\n", -1.0).unwrap();
    let cases: [(&[f64], &str); 7] = [
        (&[1.0, 1.0], "Set one weight for each data row."),
        (&[1.0; 4], "Set one weight for each data row."),
        (&[1.0, -1.0, 1.0], "Set each row weight"),
        (&[1.0, f64::NAN, 1.0], "Set each row weight"),
        (&[1.0, f64::INFINITY, 1.0], "Set each row weight"),
        (&[0.0, -0.0, 0.0], "Set the weight of at least one"),
        (&[1.0, 1e-310, 1.0], "C times a row weight"),
    ];
    for solver in weighted_solvers() {
        let parameter = Parameter {
            c: 1e-20,
            ..Parameter::new(solver)
        };
        for (weights, message) in cases {
            let error = train_with_row_weights(&problem, &parameter, weights).unwrap_err();
            assert!(error.to_string().starts_with(message), "{error}");
            let error = cross_validation_with_row_weights(&problem, &parameter, weights, 3, ONE);
            let error = error.unwrap_err();
            assert!(error.to_string().starts_with(message), "{error}");
        }
        let large = Parameter {
            c: 1e200,
            ..parameter
        };
        let error = train_with_row_weights(&problem, &large, &[1.0, 1e200, 1.0]).unwrap_err();
        assert!(error.to_string().starts_with("C times a row weight"));
    }
    let outliers = Parameter::new(SolverType::OneclassSvm);
    let error = train_with_row_weights(&problem, &outliers, &[1.0; 3]).unwrap_err();
    assert!(error.to_string().starts_with("Solver 21 does not take"));
    // One fold trains on the two rows without weight.
    let error = cross_validation_with_row_weights(
        &problem,
        &Parameter::new(SolverType::L2rLr),
        &[1.0, 0.0, 0.0],
        3,
        ONE,
    );
    assert!(error.is_err());
}

#[test]
fn a_model_that_is_not_finite_is_an_error() {
    let problem = parse_libsvm("1 1:1\n-1 1:-1\n1 1:2\n-1 1:-2\n", -1.0).unwrap();
    let parameter = Parameter::new(SolverType::L2rLrDual);
    // The first dual value of solver 7 is a thousandth of the cost, here 0.
    let weights = [1.0, 1.0, f64::from_bits(1), 1.0];
    let error = train_with_row_weights(&problem, &parameter, &weights).unwrap_err();
    let start = "The model weights are not finite.";
    assert!(error.to_string().starts_with(start), "{error}");
    let error = cross_validation_with_row_weights(&problem, &parameter, &weights, 4, ONE);
    assert!(error.unwrap_err().to_string().starts_with(start));
    // C gives the same model for a C this small, without row weights.
    let small = Parameter {
        c: 1e-322,
        ..parameter
    };
    let error = train(&problem, &small).unwrap_err();
    assert!(error.to_string().starts_with(start), "{error}");
    let error = cross_validation(&problem, &small, 4).unwrap_err();
    assert!(error.to_string().starts_with(start), "{error}");
}

#[test]
fn the_command_explains_wrong_weight_files() {
    let folder = new_folder("row-weight-errors");
    fs::write(folder.join("data"), "1 1:1\n-1 1:-1\n").unwrap();
    fs::write(folder.join("good"), "1\n 2.5\r\n").unwrap();
    fs::write(folder.join("empty-line"), "1\n\n2\n").unwrap();
    fs::write(folder.join("short"), "1\n").unwrap();
    fs::write(folder.join("infinite"), "1\ninf\n").unwrap();
    let cases: [(&[&str], &str); 7] = [
        (&["-W", "good", "data"], ""),
        (&["-W", "empty-line", "data"], "ERROR: Line 2: "),
        (&["-W", "infinite", "data"], "ERROR: Line 2: "),
        (
            &["-W", "short", "data"],
            "ERROR: Set one weight for each data row.",
        ),
        (
            &["-W", "none", "data"],
            "ERROR: Cannot read the weight file.",
        ),
        (&["-W"], "ERROR: Name a file after -W."),
        (
            &["-C", "-s", "0", "-W", "good", "data"],
            "ERROR: The search -C does not take row weights.",
        ),
    ];
    for (arguments, message) in cases {
        let done = Command::new(TRAIN)
            .args(arguments)
            .current_dir(&folder)
            .output()
            .unwrap();
        assert_eq!(done.status.success(), message.is_empty(), "{arguments:?}");
        let error = String::from_utf8(done.stderr).unwrap();
        assert!(error.starts_with(message), "{arguments:?}: {error}");
    }
    fs::remove_dir_all(folder).unwrap();
}
