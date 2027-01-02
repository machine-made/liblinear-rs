// SPDX-License-Identifier: BSD-3-Clause
//! Compare the calls around training with the saved C results.
//!
//! `reference/interface` holds the C output. `scripts/check_interface.py`
//! makes it again from the unchanged source.
#![expect(
    clippy::indexing_slicing,
    reason = "Tests read known JSON fields and saved rows"
)]
#![expect(
    clippy::unwrap_used,
    reason = "Tests read known files and saved results"
)]

use liblinear::{
    Error, Feature, Model, Parameter, ParameterSearch, Problem, SolverType, cross_validation,
    cross_validation_with_threads, find_parameters, find_parameters_with_threads, parse_libsvm,
    read_libsvm, read_problem, train,
};
use proptest::prelude::*;
use serde_json::Value;
use std::{
    collections::BTreeSet,
    fs,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    process::{Command, ExitCode, Output},
};

const EXPECTED_C_TRAIN_HELP: &str = "\
Usage: train [options] training_set_file [model_file]
options:
-s type : set type of solver (default 1)
  for multi-class classification
        0 -- L2-regularized logistic regression (primal)
        1 -- L2-regularized L2-loss support vector classification (dual)
        2 -- L2-regularized L2-loss support vector classification (primal)
        3 -- L2-regularized L1-loss support vector classification (dual)
        4 -- support vector classification by Crammer and Singer
        5 -- L1-regularized L2-loss support vector classification
        6 -- L1-regularized logistic regression
        7 -- L2-regularized logistic regression (dual)
  for regression
       11 -- L2-regularized L2-loss support vector regression (primal)
       12 -- L2-regularized L2-loss support vector regression (dual)
       13 -- L2-regularized L1-loss support vector regression (dual)
  for outlier detection
       21 -- one-class support vector machine (dual)
-c cost : set the parameter C (default 1)
-p epsilon : set the epsilon in loss function of SVR (default 0.1)
-n nu : set the parameter nu of one-class SVM (default 0.5)
-e epsilon : set tolerance of termination criterion
       -s 0 and 2
               |f'(w)|_2 <= eps*min(pos,neg)/l*|f'(w0)|_2,
               where f is the primal function and pos/neg are # of
               positive/negative data (default 0.01)
       -s 11
               |f'(w)|_2 <= eps*|f'(w0)|_2 (default 0.0001)
       -s 1, 3, 4, 7, and 21
               Dual maximal violation <= eps; similar to libsvm (default 0.1 except 0.01 for -s 21)
      -s 5 and 6
               |f'(w)|_1 <= eps*min(pos,neg)/l*|f'(w0)|_1,
               where f is the primal function (default 0.01)
       -s 12 and 13
               |f'(alpha)|_1 <= eps |f'(alpha0)|,
               where f is the dual function (default 0.1)
-B bias : if bias >= 0, instance x becomes [x; bias]; if < 0, no bias term added (default -1)
-R : not regularize the bias; must with -B 1 to have the bias; DON'T use this unless you know what it is
       (for -s 0, 2, 5, 6, 11)
-wi weight: weights adjust the parameter C of different classes (see README for details)
-v n: n-fold cross validation mode
-C : find parameters (C for -s 0, 2 and C, p for -s 11)
-q : quiet mode (no outputs)
";

const EXPECTED_C_PREDICT_HELP: &str = "\
Usage: predict [options] test_file model_file output_file
options:
-b probability_estimates: whether to output probability estimates, 0 or 1 (default 0); currently for logistic regression only
-q : quiet mode (no outputs)
";

fn saved(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("reference/interface")
        .join(name)
}

fn json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn bits(values: impl IntoIterator<Item = f64>) -> Vec<u64> {
    values.into_iter().map(f64::to_bits).collect()
}

fn saved_bits(value: &Value) -> Vec<u64> {
    bits(
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap()),
    )
}

/// One case and solver with the C results for it.
struct Run {
    name: String,
    problem: Problem,
    parameter: Parameter,
    expected: Value,
}

fn runs() -> Vec<Run> {
    let mut result = Vec::new();
    for entry in fs::read_dir(saved("corpus")).unwrap() {
        let path = entry.unwrap().path();
        let stem = path.file_stem().unwrap().to_str().unwrap().to_owned();
        let problem = read_problem(&path).unwrap();
        let expected = json(&saved(&format!("{stem}.json")));
        let expected = expected["runs"].as_array().unwrap();
        assert_eq!(expected.len(), problem.solvers.len(), "{stem}");
        for (&solver_type, expected) in problem.solvers.iter().zip(expected) {
            assert_eq!(expected["solver"], solver_type as i32, "{stem}");
            result.push(Run {
                name: format!("{stem} solver {}", solver_type as i32),
                problem: problem.clone(),
                parameter: Parameter {
                    solver_type,
                    ..problem.parameter.clone()
                },
                expected: expected.clone(),
            });
        }
    }
    assert_eq!(result.len(), 50);
    let solvers: BTreeSet<_> = result
        .iter()
        .map(|run| run.parameter.solver_type as i32)
        .collect();
    assert_eq!(solvers.len(), 12);
    result
}

#[test]
fn model_files_have_the_bytes_of_c() {
    let path = folder("model-bytes").join("model");
    for run in runs() {
        let model = train(&run.problem, &run.parameter).unwrap();
        let expected = run.expected["model"].as_str().unwrap();
        assert_eq!(model.to_text().unwrap(), expected, "{}", run.name);
        model.save(&path).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), expected, "{}", run.name);
        let loaded = Model::from_text(expected).unwrap();
        assert_eq!(
            bits(loaded.weights.iter().copied()),
            bits(model.weights.iter().copied()),
            "{}",
            run.name
        );
        assert_eq!(loaded.to_text().unwrap(), expected, "{}", run.name);
        assert_eq!(
            loaded.predict(&run.problem).unwrap(),
            model.predictions,
            "{}",
            run.name
        );
    }
}

#[test]
fn probabilities_and_weight_access_match_c() {
    for run in runs() {
        let model = train(&run.problem, &run.parameter).unwrap();
        let probabilities = model.predict_probability(&run.problem);
        if run.expected["probabilities"].is_null() {
            assert!(
                matches!(probabilities, Err(Error::NoProbability)),
                "{}",
                run.name
            );
        } else {
            assert_eq!(
                bits(probabilities.unwrap().into_iter().flatten()),
                saved_bits(&run.expected["probabilities"]),
                "{}",
                run.name
            );
        }
        // C returns zero where the Rust call returns None.
        let mut coefficients = Vec::new();
        for feature in 0..=run.problem.nr_feature + 1 {
            for class in 0..model.nr_class {
                let value = model.coefficient(feature, class);
                assert_eq!(
                    value.is_some(),
                    (1..=run.problem.nr_feature).contains(&feature)
                );
                coefficients.push(value.unwrap_or(0.0));
            }
        }
        assert_eq!(
            bits(coefficients),
            saved_bits(&run.expected["coefficients"]),
            "{}",
            run.name
        );
        let intercepts = (0..model.nr_class).filter_map(|class| model.intercept(class));
        assert_eq!(
            bits(intercepts),
            saved_bits(&run.expected["intercepts"]),
            "{}",
            run.name
        );
    }
}

#[test]
fn cross_validation_matches_c() {
    for run in runs() {
        for expected in run.expected["cross_validation"].as_array().unwrap() {
            let folds = usize::try_from(expected["folds"].as_u64().unwrap()).unwrap();
            let targets = cross_validation(&run.problem, &run.parameter, folds).unwrap();
            let threads = NonZeroUsize::new(4).unwrap();
            let shared =
                cross_validation_with_threads(&run.problem, &run.parameter, folds, threads)
                    .unwrap();
            assert_eq!(bits(shared), bits(targets.iter().copied()), "{}", run.name);
            assert_eq!(
                bits(targets),
                saved_bits(&expected["targets"]),
                "{} with {folds} folds",
                run.name
            );
        }
    }
}

fn compare_search(best: &ParameterSearch, expected: &Value, name: &str) {
    let number = |key: &str| expected[key].as_f64().unwrap();
    assert_eq!(best.c.to_bits(), number("C").to_bits(), "{name}");
    assert_eq!(
        best.p.unwrap_or(-1.0).to_bits(),
        number("p").to_bits(),
        "{name}"
    );
    assert_eq!(best.score.to_bits(), number("score").to_bits(), "{name}");
    // The C trace has one line per step, and one warning per path at the limit.
    let trace = expected["trace"].as_str().unwrap();
    let warnings = trace.lines().filter(|line| line.starts_with("WARNING"));
    let limits = best.paths.iter().filter(|path| path.reached_largest_c);
    assert_eq!(limits.count(), warnings.count(), "{name}");
    let steps: usize = best.paths.iter().map(|path| path.steps.len()).sum();
    let lines = trace.lines().filter(|line| line.starts_with("log2c="));
    assert_eq!(steps, lines.count(), "{name}");
}

#[test]
fn parameter_search_matches_c() {
    let mut count = 0;
    for run in runs() {
        for expected in run.expected["search"].as_array().unwrap() {
            let start = |key: &str| expected[key].as_f64().filter(|value| *value > 0.0);
            let best = find_parameters(
                &run.problem,
                &run.parameter,
                5,
                start("start_C"),
                start("start_p"),
            )
            .unwrap();
            compare_search(&best, expected, &run.name);
            for threads in [2, 3, 32] {
                let shared = find_parameters_with_threads(
                    &run.problem,
                    &run.parameter,
                    5,
                    start("start_C"),
                    start("start_p"),
                    NonZeroUsize::new(threads).unwrap(),
                )
                .unwrap();
                // The debug text shows each number with all its digits.
                assert_eq!(format!("{shared:?}"), format!("{best:?}"), "{}", run.name);
            }
            count += 1;
        }
    }
    assert_eq!(count, 29);
}

fn folder(name: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).unwrap();
    path
}

fn command(program: &str, folder: &Path, arguments: &[&str]) -> Output {
    Command::new(program)
        .args(arguments)
        .current_dir(folder)
        .output()
        .unwrap()
}

const TRAIN: &str = env!("CARGO_BIN_EXE_liblinear-train");
const PREDICT: &str = env!("CARGO_BIN_EXE_liblinear-predict");

fn data_file(name: &str, folder: &Path) {
    let text = if name == "heart_scale" {
        fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("vendor/liblinear/heart_scale"),
        )
        .unwrap()
    } else {
        let case = fs::read_to_string(saved("corpus").join(name)).unwrap();
        case.split_once("\ndata\n").unwrap().1.to_owned()
    };
    fs::write(folder.join(name), text).unwrap();
}

#[test]
fn commands_write_the_output_of_c() {
    let entries = json(&saved("commands.json"));
    let entries = entries.as_array().unwrap();
    assert_eq!(entries.len(), 18);
    for (i, entry) in entries.iter().enumerate() {
        let folder = folder(&format!("command-{i}"));
        let data = entry["data"].as_str().unwrap();
        data_file(data, &folder);
        let words = |key: &str| -> Vec<&str> {
            entry[key]
                .as_array()
                .unwrap()
                .iter()
                .map(|word| word.as_str().unwrap())
                .collect()
        };
        let mut arguments = words("train");
        arguments.extend([data, "model"]);
        let fit = command(TRAIN, &folder, &arguments);
        assert!(fit.status.success(), "{arguments:?}");
        assert_eq!(
            String::from_utf8(fit.stdout).unwrap(),
            entry["train_output"],
            "{arguments:?}"
        );
        assert_eq!(
            fs::read_to_string(folder.join("model")).ok().as_deref(),
            entry["model"].as_str(),
            "{arguments:?}"
        );
        if entry["predict"].is_null() {
            continue;
        }
        let mut arguments = words("predict");
        arguments.extend([data, "model", "output"]);
        let score = command(PREDICT, &folder, &arguments);
        assert!(score.status.success(), "{arguments:?}");
        assert_eq!(
            String::from_utf8(score.stdout).unwrap(),
            entry["predict_output"]
        );
        assert_eq!(
            fs::read_to_string(folder.join("output")).unwrap(),
            entry["output"]
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Keep the C and Rust-only command error cases with their JSON checks"
)]
fn commands_report_errors_and_json() {
    let folder = folder("command-errors");
    data_file("heart_scale", &folder);
    data_file("targets.txt", &folder);
    let text = |output: &[u8]| String::from_utf8(output.to_vec()).unwrap();
    for (program, arguments, stdout, stderr) in [
        (
            TRAIN,
            &["-x", "heart_scale"][..],
            "Usage: train",
            "unknown option: -x\n",
        ),
        (TRAIN, &["-s"], "Usage: train", ""),
        (
            TRAIN,
            &["--threads", "0", "heart_scale"],
            "",
            "ERROR: Set a number after --threads.\nRun liblinear-train --help for the options.\n",
        ),
        (
            TRAIN,
            &["-s", "8", "heart_scale"],
            "",
            "ERROR: unknown solver type\n",
        ),
        (TRAIN, &["-c", "0", "heart_scale"], "", "ERROR: C <= 0\n"),
        (
            TRAIN,
            &["-v", "1", "heart_scale"],
            "Usage: train",
            "n-fold cross validation: n must >= 2\n",
        ),
        (
            TRAIN,
            &["-C", "-s", "3", "heart_scale"],
            "Usage: train",
            "Warm-start parameter search only available for -s 0, -s 2 and -s 11\n",
        ),
        (TRAIN, &["none"], "", "can't open input file none\n"),
        (TRAIN, &[], "Usage: train", ""),
        (
            PREDICT,
            &["heart_scale", "none", "out"],
            "",
            "can't open model file none\n",
        ),
        (
            PREDICT,
            &["-b", "2", "a", "b", "c"],
            "",
            "can't open input file a\n",
        ),
        (PREDICT, &["a", "b"], "", "can't open input file a\n"),
    ] {
        let output = command(program, &folder, arguments);
        assert_eq!(output.status.code(), Some(1), "{arguments:?}");
        if stdout.is_empty() {
            assert!(
                output.stdout.is_empty(),
                "{arguments:?}: {:?}",
                text(&output.stdout)
            );
        } else {
            let expected = if program == TRAIN {
                EXPECTED_C_TRAIN_HELP
            } else {
                EXPECTED_C_PREDICT_HELP
            };
            assert_eq!(text(&output.stdout), expected, "{arguments:?}");
        }
        if stderr.is_empty() {
            assert!(
                output.stderr.is_empty(),
                "{arguments:?}: {:?}",
                text(&output.stderr)
            );
        } else {
            assert_eq!(text(&output.stderr), stderr, "{arguments:?}");
        }
    }
    for program in [TRAIN, PREDICT] {
        assert!(text(&command(program, &folder, &["--help"]).stdout).starts_with("Usage: "));
        let version = text(&command(program, &folder, &["--version"]).stdout);
        assert!(version.trim_end().ends_with(env!("CARGO_PKG_VERSION")));
    }

    let line = |program, arguments: &[&str]| -> Value {
        let output = command(program, &folder, arguments);
        assert!(output.status.success(), "{}", text(&output.stderr));
        serde_json::from_slice(&output.stdout).unwrap()
    };
    // The default model name is the data name with .model at the end.
    let fit = line(TRAIN, &["--json", "-w9", "2", "heart_scale"]);
    assert_eq!(fit["model"], "heart_scale.model");
    assert_eq!(fit["solver"], "L2R_L2LOSS_SVC_DUAL");
    let warning = command(TRAIN, &folder, &["-w9", "2", "heart_scale"]);
    assert!(text(&warning.stderr).contains("class label 9 specified in weight is not found"));
    let score = line(
        PREDICT,
        &["--json", "heart_scale", "heart_scale.model", "out"],
    );
    assert_eq!(
        (&score["correct"], &score["rows"]),
        (&228.into(), &270.into())
    );
    let folds = line(TRAIN, &["--json", "-v", "5", "heart_scale"]);
    assert!(folds["accuracy"].as_f64().unwrap() > 0.8);
    let folds = line(TRAIN, &["--json", "-s", "11", "-v", "5", "targets.txt"]);
    assert!(folds["squared_correlation"].as_f64().unwrap() > 0.9);
    let best = line(TRAIN, &["--json", "-C", "-s", "0", "heart_scale"]);
    assert!(best["p"].is_null() && best["accuracy"].as_f64().unwrap() > 0.8);
}

#[test]
fn commands_warn_only_when_needed() {
    let folder = folder("command-warnings");
    fs::write(folder.join("data"), "1 1:1\n-1 1:-1\n1 1:2\n-1 1:-2\n").unwrap();
    let errors = |arguments: &[&str]| -> String {
        let output = command(TRAIN, &folder, arguments);
        assert!(output.status.success(), "{arguments:?}");
        String::from_utf8(output.stderr).unwrap()
    };
    for arguments in [
        &["data"][..],
        &["-v", "2", "data"],
        &["-v", "4", "data"],
        &["-C", "-s", "0", "-v", "4", "data"],
        &["-w1", "2", "data"],
        // Regression and one-class models have no classes to weigh.
        &["-s", "11", "-w9", "2", "data"],
        &["-s", "21", "-w9", "2", "data"],
    ] {
        assert_eq!(errors(arguments), "", "{arguments:?}");
    }
    let folds = "WARNING: # folds > # data. Will use # folds = # data instead (i.e., leave-one-out cross validation)\n";
    assert_eq!(errors(&["-v", "5", "data"]), folds);
    assert_eq!(errors(&["-C", "-s", "0", "data"]), folds);
    assert!(errors(&["-C", "-v", "2", "data"]).contains("Using -s 2"));
}

#[test]
fn commands_follow_quiet_and_zero_options() {
    let folder = folder("command-options");
    fs::write(folder.join("data"), "1 1:1\n-1 1:-1\n1 1:2\n-1 1:-2\n").unwrap();
    let output = |program, arguments: &[&str]| -> String {
        let output = command(program, &folder, arguments);
        let errors = String::from_utf8(output.stderr).unwrap();
        assert!(output.status.success(), "{arguments:?}: {errors}");
        String::from_utf8(output.stdout).unwrap()
    };
    // After the first file name, each word is a file name.
    assert_eq!(output(TRAIN, &["-q", "data", "--help"]), "");
    assert_eq!(
        output(PREDICT, &["data", "--help", "--version"]),
        "Accuracy = 100% (4/4)\n"
    );
    assert!(folder.join("--version").exists());

    #[cfg(unix)]
    {
        let text = output(TRAIN, &["-s", "0", "-q", "data", "/dev/stdout"]);
        output(TRAIN, &["-s", "0", "-q", "data", "model"]);
        assert_eq!(text, fs::read_to_string(folder.join("model")).unwrap());
    }

    // C takes a start value of zero for p as "not given".
    let search = output(TRAIN, &["-C", "-s", "11", "-v", "2", "data"]);
    assert!(search.contains("Best p = "), "{search}");
    assert_eq!(
        output(TRAIN, &["-C", "-s", "11", "-p", "0", "-v", "2", "data"]),
        search
    );

    // More threads give the same text.
    for arguments in [
        &["-C", "-s", "11", "-v", "2", "data"][..],
        &["-C", "-s", "0", "-v", "2", "data"],
        &["-s", "2", "-v", "2", "data"],
    ] {
        assert_eq!(
            output(TRAIN, &[&["--threads", "3"], arguments].concat()),
            output(TRAIN, arguments)
        );
    }

    output(TRAIN, &["-s", "0", "-q", "data", "model"]);
    let files = ["data", "model", "output"];
    let predict = |options: &[&str]| {
        let text = output(PREDICT, &[options, &files].concat());
        (text, fs::read_to_string(folder.join("output")).unwrap())
    };
    let (score, labels) = predict(&[]);
    assert_eq!(score, "Accuracy = 100% (4/4)\n");
    assert_eq!(labels, "1\n-1\n1\n-1\n");
    assert_eq!(predict(&["-b", "0"]), (score, labels.clone()));
    assert!(predict(&["-b", "1"]).1.starts_with("labels 1 -1\n"));
    assert_eq!(predict(&["-q"]), (String::new(), labels));
    // --json asks for the score, so -q does not hide it.
    let json = predict(&["--json"]);
    assert!(json.0.starts_with('{'), "{}", json.0);
    assert_eq!(predict(&["-q", "--json"]), json);
}

/// An output that fails with one kind of error.
struct Broken(std::io::ErrorKind);

impl std::io::Write for Broken {
    fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
        Err(self.0.into())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn a_closed_pipe_gives_no_message() {
    use std::io::ErrorKind;
    for (kind, message) in [
        (ErrorKind::BrokenPipe, ""),
        (ErrorKind::StorageFull, "ERROR: Cannot write the output."),
    ] {
        let mut errors = Vec::new();
        let code = liblinear::cli::run_train(&["--help".into()], &mut Broken(kind), &mut errors);
        assert_eq!(format!("{code:?}"), format!("{:?}", ExitCode::FAILURE));
        let errors = String::from_utf8(errors).unwrap();
        assert!(errors.starts_with(message), "{errors}");
        assert_eq!(errors.is_empty(), message.is_empty());
    }
}

#[test]
fn the_reader_agrees_with_the_case_reader() {
    for run in runs() {
        let path = saved("corpus").join(format!("{}.txt", run.name.split_once(' ').unwrap().0));
        let text = fs::read_to_string(path).unwrap();
        let rows = text.split_once("\ndata\n").unwrap().1;
        let problem = parse_libsvm(rows, run.problem.bias).unwrap();
        assert_eq!(problem.labels, run.problem.labels);
        // Only a case header can give more features than the rows use.
        if problem.nr_feature == run.problem.nr_feature {
            assert_eq!(problem.rows, run.problem.rows);
        } else {
            assert_eq!(run.name.split_once(' ').unwrap().0, "pair_labels");
        }
    }
}

#[test]
fn the_reader_names_the_wrong_line() {
    for (text, line, message) in [
        ("1 1:1\n\n-1 1:2\n", 2, "Remove the empty line."),
        ("x 1:1\n", 1, "Set the row label"),
        ("1 1:1\n1 0:1\n", 2, "Use feature indices"),
        ("1 2:1 2:1\n", 1, "Use feature indices"),
        ("1 3:1 2:1\n", 1, "Use feature indices"),
        ("1 -1:1\n", 1, "Use feature indices"),
        ("1 1:\n", 1, "Replace the value"),
        ("1 1:1e999\n", 1, "The value is too large or too small"),
    ] {
        let error = parse_libsvm(text, -1.0).unwrap_err().to_string();
        assert!(
            error.starts_with(&format!("Line {line}: {message}")),
            "{text:?}: {error}"
        );
    }
    assert_eq!(parse_libsvm("", -1.0).unwrap().rows.len(), 0);
    assert!(
        parse_libsvm("1\n-1\n", -1.0)
            .unwrap()
            .rows
            .iter()
            .all(Vec::is_empty)
    );
    assert_eq!(parse_libsvm("1 1\n", -1.0).unwrap().rows[0].len(), 0);
    let nonfinite = parse_libsvm("nan 1:inf\n", f64::NAN).unwrap();
    assert!(nonfinite.labels[0].is_nan());
    assert!(nonfinite.rows[0][0].value.is_infinite());
    assert!(parse_libsvm("1 1:1\n", f64::NAN).is_ok());
    assert_eq!(
        parse_libsvm("1 2147483647:1\n", -1.0).unwrap().nr_feature,
        i32::MAX as usize
    );
    // Windows line ends, tabs and a last line without an end are valid.
    let problem = parse_libsvm("1\t1:1 \r\n-1 2:-0\r\n+2.5", 0.0).unwrap();
    assert_eq!(problem.labels, [1.0, -1.0, 2.5]);
    assert_eq!(
        problem.rows[2],
        [Feature {
            index: 3,
            value: 0.0
        }]
    );
    let path = folder("bytes").join("data");
    fs::write(&path, [0xff, 0xfe]).unwrap();
    // train.c:432-434 rejects this label when strtod consumes no number.
    assert!(matches!(
        read_libsvm(path, -1.0),
        Err(Error::InvalidInput {
            line: 1,
            message: "Set the row label to a number."
        })
    ));
}

#[test]
fn a_test_file_can_have_more_features_than_the_model() {
    let data = parse_libsvm("1 1:1\n-1 1:-1\n", 1.0).unwrap();
    let model = train(&data, &Parameter::new(SolverType::L2rLr)).unwrap();
    // Index 2 is the bias of the model. A data feature must not take its place.
    let known = model.parse_libsvm("1 1:0.5\n").unwrap();
    let wider = model.parse_libsvm("1 1:0.5 2:100 7:3\n").unwrap();
    assert_eq!(known.rows, wider.rows);
}

#[test]
fn a_model_without_features_scores_any_class_count() {
    let text = "solver_type MCSVM_CS\nnr_class 2\nlabel 1 -1\nnr_feature 0\nbias -1\nw\n";
    let mut model = Model::from_text(text).unwrap();
    let mut problem = parse_libsvm("1 1:1\n", -1.0).unwrap();
    assert_eq!(model.decision_values(&problem).unwrap(), [[0.0, 0.0]]);
    model.nr_class = usize::MAX;
    let error = model.decision_values(&problem).unwrap_err();
    assert_eq!(error.to_string(), Error::Overflow.to_string());
    let error = model.predict(&problem).unwrap_err();
    assert_eq!(error.to_string(), Error::Overflow.to_string());
    problem.rows.clear();
    problem.labels.clear();
    assert_eq!(model.decision_values(&problem).unwrap().len(), 0);
    assert_eq!(model.predict(&problem).unwrap().len(), 0);
}

#[test]
fn damaged_model_files_return_errors() {
    let good = "solver_type L2R_LR\nnr_class 2\nlabel 1 -1\nnr_feature 2\nbias 1\nw\n1 \n2 \n3 \n";
    assert!(Model::from_text(good).is_ok());
    for (from, to) in [
        ("L2R_LR", "OTHER"),
        ("nr_class 2\n", ""),
        ("nr_class 2", "nr_class 3"),
        ("nr_class 2", "nr_class -2"),
        ("nr_class 2", "nr_class 18446744073709551615"),
        ("nr_feature 2", "nr_feature 18446744073709551615"),
        ("nr_feature 2\n", ""),
        ("label 1 -1\n", ""),
        ("label 1 -1", "label 1 x"),
        ("bias 1\n", ""),
        ("bias 1", "bias 1\nextra 2"),
        ("w\n", ""),
        ("3 \n", ""),
        ("L2R_LR", "ONECLASS_SVM"),
        ("L2R_LR", "MCSVM_CS"),
    ] {
        assert!(good.contains(from));
        assert!(
            Model::from_text(&good.replacen(from, to, 1)).is_err(),
            "{from:?} to {to:?}"
        );
    }
    // C keeps the last header key, accepts nonfinite bias, and stops reading
    // after the expected number of weights.
    for (from, to) in [
        ("nr_feature 2", "nr_feature 2\nnr_feature 2"),
        ("bias 1", "bias nan"),
        ("bias 1", "bias -1"),
        ("bias 1", "bias 1\nrho 2"),
        ("3 \n", "3 \n4 \n"),
        ("3 \n", "3x \n"),
        ("L2R_LR", "L2R_L2LOSS_SVR"),
    ] {
        assert!(
            Model::from_text(&good.replacen(from, to, 1)).is_ok(),
            "{to}"
        );
    }
    let mut model = Model::from_text(good).unwrap();
    model.labels = Some(vec![1]);
    let error = model.to_text().unwrap_err().to_string();
    assert!(error.contains("Set one label for each class."), "{error}");
    model.labels = Some(vec![1, -1]);
    model.weights.pop();
    assert!(model.to_text().is_err());
}

#[cfg(unix)]
#[test]
fn a_saved_model_keeps_the_access_and_the_links_of_the_file() {
    use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
    let folder = folder("save-in-place");
    let model = |text| {
        train(
            &parse_libsvm(text, -1.0).unwrap(),
            &Parameter::new(SolverType::L2rLr),
        )
    };
    let first = model("1 1:1\n-1 1:-1\n").unwrap();
    let second = model("1 1:1\n-1 1:-2\n").unwrap();
    let [path, name, link] = ["model", "name", "link"].map(|name| folder.join(name));
    first.save(&path).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o640)).unwrap();
    fs::hard_link(&path, &name).unwrap();
    symlink(&path, &link).unwrap();
    let old = fs::metadata(&path).unwrap();
    for (target, model) in [(&path, &second), (&link, &first)] {
        model.save(target).unwrap();
        // The same file number means the same owner, group and access list.
        let new = fs::metadata(&path).unwrap();
        assert_eq!((new.ino(), new.mode()), (old.ino(), old.mode()));
        assert_eq!(fs::read_to_string(&name).unwrap(), model.to_text().unwrap());
        assert!(fs::symlink_metadata(&link).unwrap().is_symlink());
        assert_eq!(fs::read_dir(&folder).unwrap().count(), 3);
    }
}

#[test]
fn a_model_that_cannot_be_written_is_an_error() {
    let folder = folder("save-errors");
    let data = parse_libsvm("1 1:1\n-1 1:-1\n", -1.0).unwrap();
    let mut model = train(&data, &Parameter::new(SolverType::L2rLr)).unwrap();
    for path in [folder.clone(), folder.join("none").join("model")] {
        let error = model.save(path).unwrap_err().to_string();
        assert!(error.starts_with("Cannot write the model file."), "{error}");
    }
    // The small model stays in the buffer, so only the last write can fail.
    #[cfg(target_os = "linux")]
    {
        let error = model.save("/dev/full").unwrap_err().to_string();
        assert!(error.starts_with("Cannot write the model file."), "{error}");
    }
    // A model without its weights does not touch the old file.
    let path = folder.join("model");
    model.save(&path).unwrap();
    let old = fs::read_to_string(&path).unwrap();
    model.weights.clear();
    assert!(model.save(&path).is_err());
    assert_eq!(fs::read_to_string(&path).unwrap(), old);
}

#[test]
fn a_search_that_ends_at_the_largest_c_has_no_warning() {
    let data = parse_libsvm("1 1:1\n-1 1:-1\n1 1:2\n-1 1:-2\n", -1.0).unwrap();
    // With this tolerance the weights never change, so the search has five steps.
    let parameter = Parameter {
        eps: 10.0,
        ..Parameter::new(SolverType::L2rLr)
    };
    // The C command prints "maximum C reached" for 65 and not for 64.
    for (start, steps, reached) in [(64.0, 5, false), (65.0, 4, true)] {
        let best = find_parameters(&data, &parameter, 2, Some(start), None).unwrap();
        assert_eq!(best.paths[0].steps.len(), steps);
        assert_eq!(best.paths[0].reached_largest_c, reached);
    }
}

#[test]
fn a_search_without_loss_starts_at_the_largest_c() {
    // The square of the second target is zero, but the square of the sum is not.
    for target in ["0", "1.2e-162"] {
        let text = format!("{target} 1:1\n-{target} 1:-1\n{target} 1:2\n-{target} 1:-2\n");
        let data = parse_libsvm(&text, -1.0).unwrap();
        let parameter = Parameter::new(SolverType::L2rL2lossSvr);
        let best = find_parameters(&data, &parameter, 2, None, None).unwrap();
        // The C command prints log2c=20.00 once for each of the 20 values of p.
        assert_eq!(bits([best.c, best.score]), bits([1_048_576.0, 0.0]));
        assert_eq!(best.paths.len(), 20);
        for path in &best.paths {
            assert_eq!(path.steps.len(), 1);
            assert!(path.reached_largest_c);
        }
    }
}

#[test]
fn an_intercept_needs_a_class_of_the_model() {
    for bias in [-1.0, 1.0] {
        let data = parse_libsvm("1 1:1\n-1 1:-1\n1 1:2\n-1 1:-2\n", bias).unwrap();
        let model = |solver| train(&data, &Parameter::new(solver)).unwrap();
        let classifier = model(SolverType::L2rLr);
        assert!(classifier.intercept(1).is_some());
        assert_eq!(classifier.intercept(2), None);
        // A regression model has the same value for each class.
        let regression = model(SolverType::L2rL2lossSvr);
        assert!(regression.intercept(0).is_some());
        assert_eq!(regression.intercept(2), regression.intercept(0));
    }
}

#[test]
fn very_small_probabilities_follow_c_zero_division() {
    let text = "solver_type L2R_LR\nnr_class 3\nlabel 1 2 3\nnr_feature 1\nbias -1\nw\n-1000 -1001 -2000 \n";
    let model = Model::from_text(text).unwrap();
    // C writes "nan" here, because 1 / (1 + exp(1000)) is 0 for each class.
    let far = model.predict_probability(&parse_libsvm("1 1:1\n", -1.0).unwrap());
    assert!(far.unwrap()[0].iter().all(|value| value.is_nan()));
    // C divides each zero probability by a zero sum, also for one class.
    let one = "solver_type L2R_LR\nnr_class 1\nlabel 1\nnr_feature 1\nbias -1\nw\n-1000 \n";
    for model in [model, Model::from_text(one).unwrap()] {
        let endless = model.predict_probability(&parse_libsvm("1 1:1e306\n", -1.0).unwrap());
        assert!(endless.unwrap()[0].iter().all(|value| value.is_nan()));
    }
}

#[test]
fn a_parameter_search_ignores_initial_weights() {
    let data = parse_libsvm("1 1:1\n-1 1:-1\n1 1:2\n-1 1:-2\n", -1.0).unwrap();
    let plain = Parameter::new(SolverType::L2rLr);
    // The length is wrong for this problem, so a fit that uses it fails.
    let initial = Parameter {
        init_sol: Some(vec![5.0; 3]),
        ..plain.clone()
    };
    assert_eq!(
        find_parameters(&data, &initial, 2, None, None).unwrap(),
        find_parameters(&data, &plain, 2, None, None).unwrap()
    );
}

#[test]
fn selection_rejects_inputs_that_c_leaves_undefined() {
    let data = parse_libsvm("1 1:1\n-1 1:-1\n", -1.0).unwrap();
    let logistic = Parameter::new(SolverType::L2rLr);
    let too_few = |result: Result<Vec<f64>, liblinear::Error>| {
        let error = result.unwrap_err().to_string();
        assert!(
            error.contains("Use at least two folds and two data rows."),
            "{error}"
        );
    };
    too_few(cross_validation(&data, &logistic, 0));
    too_few(cross_validation(&data, &logistic, 1));
    // Two rows are enough: each fit has one row and so one class.
    assert_eq!(cross_validation(&data, &logistic, 2).unwrap(), [-1.0, 1.0]);
    assert!(find_parameters(&data, &logistic, 1, None, None).is_err());
    // C treats zero as "not given" and caps infinity at its largest C.
    assert_eq!(
        find_parameters(&data, &logistic, 2, Some(0.0), None).unwrap(),
        find_parameters(&data, &logistic, 2, None, None).unwrap()
    );
    assert!(find_parameters(&data, &logistic, 2, Some(f64::INFINITY), None).is_ok());
    let dual = Parameter::new(SolverType::L2rLrDual);
    assert!(find_parameters(&data, &dual, 2, None, None).is_err());
    let one = parse_libsvm("1 1:1\n", -1.0).unwrap();
    too_few(cross_validation(&one, &logistic, 2));
    // C starts from C = 0 here; keep the resulting search path.
    let huge = parse_libsvm("1 1:1e200\n-1 1:-1e200\n", -1.0).unwrap();
    assert!(find_parameters(&huge, &logistic, 2, None, None).is_ok());
}

proptest! {
    #[test]
    fn saved_weights_load_with_the_same_bits(
        weights in prop::collection::vec(any::<f64>().prop_filter("NaN has no text form", |v| !v.is_nan()), 1..20),
        rho in any::<f64>().prop_filter("NaN has no text form", |v| !v.is_nan()),
    ) {
        let model = Model {
            parameter: Parameter::new(SolverType::OneclassSvm),
            nr_class: 2,
            nr_feature: weights.len(),
            bias: -1.0,
            rho: Some(rho),
            labels: None,
            weights,
            decision_values: Vec::new(),
            predictions: Vec::new(),
        };
        let loaded = Model::from_text(&model.to_text().unwrap()).unwrap();
        prop_assert_eq!(bits(loaded.weights), bits(model.weights));
        prop_assert_eq!(bits(loaded.rho), bits(model.rho));
    }

    #[test]
    fn readers_do_not_panic(text in "[ -~\n\t]{0,200}", tail in "([-+0-9.:e \n]|w|label|bias|rho|nr_class){0,60}") {
        let _ = parse_libsvm(&text, 1.0);
        let _ = parse_libsvm(&tail, -1.0);
        let _ = Model::from_text(&text);
        let _ = Model::from_text(&format!("solver_type L2R_LR nr_class 2 label 1 2 nr_feature 1 {tail}"));
    }

    #[test]
    fn each_row_adds_up_to_one(values in prop::collection::vec(-50.0_f64..50.0, 3..12), classes in 2_i32..5) {
        let rows: Vec<_> = values
            .iter()
            .zip((0..classes).cycle())
            .map(|(value, label)| format!("{label} 1:{value}"))
            .collect();
        let text = rows.join("\n");
        let problem = parse_libsvm(&text, 1.0).unwrap();
        let model = train(&problem, &Parameter::new(SolverType::L2rLr)).unwrap();
        for row in model.predict_probability(&problem).unwrap() {
            prop_assert_eq!(row.len(), model.nr_class);
            prop_assert!(row.iter().all(|p| (0.0..=1.0).contains(p)));
            // At most 5 values with a rounding error of about 1e-16 each.
            prop_assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        }
    }
}
