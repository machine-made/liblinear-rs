// SPDX-License-Identifier: BSD-3-Clause
//! The commands `liblinear-train` and `liblinear-predict`.
//!
//! They take the options of the C commands `train` and `predict` and write
//! the same model files, prediction files and result lines. This module is
//! not part of the library interface.

use std::{
    ffi::{OsStr, OsString},
    fmt::Write as _,
    fs::{self, File},
    io::{self, BufWriter, Write},
    num::NonZeroUsize,
    path::{Path, PathBuf},
    process::ExitCode,
};

use crate::{
    Error, Message, Model, Parameter, Problem, SolverType,
    cnum::{Scanner, atof, atoi},
    cross_validation_with_row_weights, cross_validation_with_threads, find_parameters_with_threads,
    format::general,
    libsvm::read_row_weights,
    read_libsvm,
    select::matches,
    set_message_handler,
    train::{train_rows, train_without_scores, validate},
};

const TRAIN_HELP: &str = "\
Usage: liblinear-train [options] training_set_file [model_file]

Train a model on a LIBSVM data file. Without model_file, the model goes to the
data file name with .model at the end, in the current folder.

Options:
  -s type      solver (default 1)
                 classification
                  0  L2-regularized logistic regression (primal)
                  1  L2-regularized L2-loss support vector classification (dual)
                  2  L2-regularized L2-loss support vector classification (primal)
                  3  L2-regularized L1-loss support vector classification (dual)
                  4  support vector classification by Crammer and Singer
                  5  L1-regularized L2-loss support vector classification
                  6  L1-regularized logistic regression
                  7  L2-regularized logistic regression (dual)
                 regression
                 11  L2-regularized L2-loss support vector regression (primal)
                 12  L2-regularized L2-loss support vector regression (dual)
                 13  L2-regularized L1-loss support vector regression (dual)
                 outlier detection
                 21  one-class support vector machine (dual)
  -c cost      parameter C (default 1)
  -p epsilon   loss width of support vector regression (default 0.1)
  -n nu        parameter nu of the one-class solver (default 0.5)
  -e epsilon   stop limit (default 0.01 for 0, 2, 5, 6 and 21; 0.0001 for 11;
               0.1 for 1, 3, 4, 7, 12 and 13)
  -B bias      add a feature with this value if it is not negative (default -1)
  -R           do not regularize the bias; needs -B 1 and solver 0, 2, 5, 6 or 11
  -wi weight   multiply C by weight for class i
  -W file      multiply C for each data row by the number on the same line of
               file; not for solver 21 or -C
  -v n         print the result of n-fold cross-validation; write no model
  -C           search the best C for solver 0 or 2, or C and p for solver 11;
               write no model
  -q           do not print the progress of the training and the search
  --threads n  use n threads for -v and -C with solver 0, 2 or 11 (default 1);
               the results are the same for any n
  --json       print the result as one JSON line
  -h, --help   print this text
  --version    print the version

Examples:
  liblinear-train -s 0 -c 4 -B 1 heart_scale heart.model
  liblinear-train -s 2 -v 5 heart_scale
  liblinear-train -C -s 0 heart_scale
";

const PREDICT_HELP: &str = "\
Usage: liblinear-predict [options] test_file model_file output_file

Predict each row of a LIBSVM data file and compare with its label.

Options:
  -b 0|1       write probabilities; logistic regression only (default 0)
  -q           do not print the result
  --json       print the result as one JSON line
  -h, --help   print this text
  --version    print the version

Example:
  liblinear-predict -b 1 heart_scale heart.model heart.out
";

const C_TRAIN_HELP: &str = "\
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

const C_PREDICT_HELP: &str = "\
Usage: predict [options] test_file model_file output_file
options:
-b probability_estimates: whether to output probability estimates, 0 or 1 (default 0); currently for logistic regression only
-q : quiet mode (no outputs)
";

/// Why a command stopped.
enum Stop {
    Help,
    Version,
    Usage(String),
    /// An option error where C prints its usage text to standard output.
    CUsage(Option<Vec<u8>>),
    /// The text that C prints.
    AsC(String),
    AsCBytes(Vec<u8>),
    Failed(Error),
    Output(io::Error),
}

impl From<Error> for Stop {
    fn from(error: Error) -> Self {
        Self::Failed(error)
    }
}

impl From<io::Error> for Stop {
    fn from(error: io::Error) -> Self {
        Self::Output(error)
    }
}

type Command = fn(&[OsString], &mut dyn Write, &mut dyn Write) -> Result<(), Stop>;

/// Run `liblinear-train`. Pass the arguments without the program name.
///
/// Returns 0 on success and 1 on an error, as the C command does.
pub fn run_train(arguments: &[OsString], out: &mut dyn Write, err: &mut dyn Write) -> ExitCode {
    run(
        "liblinear-train",
        TRAIN_HELP,
        C_TRAIN_HELP,
        train_command,
        arguments,
        out,
        err,
    )
}

/// Run `liblinear-predict`. Pass the arguments without the program name.
///
/// Returns 0 on success and 1 on an error, as the C command does.
pub fn run_predict(arguments: &[OsString], out: &mut dyn Write, err: &mut dyn Write) -> ExitCode {
    run(
        "liblinear-predict",
        PREDICT_HELP,
        C_PREDICT_HELP,
        predict_command,
        arguments,
        out,
        err,
    )
}

fn run(
    name: &str,
    help: &str,
    c_help: &str,
    command: Command,
    arguments: &[OsString],
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> ExitCode {
    let result = command(arguments, out, err);
    set_message_handler(None);
    let mut fail = |message: &str| {
        // No channel is left if the error stream fails.
        let _ = writeln!(err, "ERROR: {message}");
        ExitCode::FAILURE
    };
    let written = match result {
        Ok(()) => Ok(()),
        Err(Stop::Help) => out.write_all(help.as_bytes()),
        Err(Stop::Version) => writeln!(out, "{name} {}", env!("CARGO_PKG_VERSION")),
        Err(Stop::Output(error)) => Err(error),
        Err(Stop::Usage(message)) => {
            return fail(&format!("{message}\nRun {name} --help for the options."));
        }
        Err(Stop::CUsage(line)) => {
            if let Some(line) = line {
                let _ = err.write_all(&line);
                let _ = writeln!(err);
            }
            let _ = out.write_all(c_help.as_bytes());
            let _ = out.flush();
            return ExitCode::FAILURE;
        }
        Err(Stop::Failed(error)) => return fail(&error.to_string()),
        Err(Stop::AsC(text)) => {
            // No channel is left if the error stream fails.
            let _ = writeln!(err, "{text}");
            // C writes the results before the wrong line too.
            let _ = out.flush();
            return ExitCode::FAILURE;
        }
        Err(Stop::AsCBytes(text)) => {
            let _ = err.write_all(&text);
            let _ = err.write_all(b"\n");
            let _ = out.flush();
            return ExitCode::FAILURE;
        }
    };
    match written.and_then(|()| out.flush()) {
        Ok(()) => ExitCode::SUCCESS,
        // The reader of a pipe can stop early. That is not a failure to report.
        Err(error) if error.kind() == io::ErrorKind::BrokenPipe => ExitCode::FAILURE,
        Err(error) => fail(&format!("Cannot write the output. ({error})")),
    }
}

/// Send the progress of the library to the streams that C uses.
fn show_all(message: Message<'_>) {
    // The result of the command does not depend on these texts.
    let _ = match message {
        Message::Progress(text) => io::stdout().write_all(text.as_bytes()),
        Message::Warning(text) => io::stderr().write_all(text.as_bytes()),
    };
}

fn show_warnings(message: Message<'_>) {
    if matches!(message, Message::Warning(_)) {
        show_all(message);
    }
}

/// Explain an error in a data file after the line that C prints.
fn data_error(path: &OsStr, error: Error) -> Stop {
    if matches!(error, Error::File { .. }) {
        return Stop::AsCBytes(cannot_open_bytes("input", path));
    }
    let text = match &error {
        Error::InvalidInput { line: 1.., .. } => match &error {
            Error::InvalidInput { line, .. } => format!("Wrong input format at line {line}"),
            _ => String::new(),
        },
        _ => return Stop::Failed(error),
    };
    Stop::AsC(text)
}

fn cannot_open_bytes(kind: &str, path: &OsStr) -> Vec<u8> {
    let mut text = format!("can't open {kind} file ").into_bytes();
    text.extend_from_slice(path.as_encoded_bytes());
    text
}

/// C prints a model parse error before `predict` reports that it could not
/// open the model. Keep that order for files whose contents are malformed.
fn model_error_line(path: &Path, error: &Error) -> Option<Vec<u8>> {
    let Error::InvalidInput { message, .. } = error else {
        return None;
    };
    if *message == "Use a solver_type name of LIBLINEAR in the model file." {
        return Some(b"unknown solver type.\n".to_vec());
    }
    if (*message == "Remove the unknown key from the model file header."
        || *message == "Put nr_class before label in the model file.")
        && let Ok(text) = fs::read(path)
    {
        let mut input = Scanner::new(&text);
        let mut classes = 0;
        while let Some(word) = input.word() {
            match word.split(|&b| b == 0).next().unwrap_or_default() {
                b"solver_type" => {
                    input.word()?;
                }
                b"nr_class" => classes = input.int()?,
                b"nr_feature" => {
                    input.int()?;
                }
                b"bias" | b"rho" => {
                    input.double()?;
                }
                b"label" => {
                    for _ in 0..classes.max(0) {
                        input.int()?;
                    }
                }
                b"w" => break,
                other => {
                    let mut line = b"unknown text in model file: [".to_vec();
                    line.extend_from_slice(other.split(|&b| b == 0).next().unwrap_or_default());
                    line.extend_from_slice(b"]\n");
                    return Some(line);
                }
            }
        }
    }
    Some(b"ERROR: fscanf failed to read the model\n".to_vec())
}

/// Walk through options. The first word without a dash ends them.
struct Options<'a> {
    rest: &'a [OsString],
}

impl<'a> Options<'a> {
    fn next(&mut self) -> Option<&'a OsStr> {
        let (first, rest) = self.rest.split_first()?;
        if !first.as_encoded_bytes().starts_with(b"-") {
            return None;
        }
        self.rest = rest;
        Some(first)
    }

    fn path(&mut self, option: &str) -> Result<&'a OsString, Stop> {
        let (first, rest) = self
            .rest
            .split_first()
            .ok_or_else(|| Stop::Usage(format!("Name a file after {option}.")))?;
        self.rest = rest;
        Ok(first)
    }

    /// Return the text of the next number.
    fn value(&mut self, option: &OsStr) -> Result<&'a [u8], Stop> {
        let (first, rest) = self.rest.split_first().ok_or_else(|| {
            Stop::Usage(format!("Set a number after {}.", option.to_string_lossy()))
        })?;
        self.rest = rest;
        Ok(first.as_encoded_bytes())
    }

    /// Read a number as C does: text that is not a number counts as 0.
    fn real(&mut self, option: &OsStr) -> Result<f64, Stop> {
        self.value(option).map(atof)
    }

    fn whole(&mut self, option: &OsStr) -> Result<i32, Stop> {
        self.value(option).map(atoi)
    }
}

/// C looks at one letter only, so `-solver 2` is `-s 2`.
fn letter(option: &OsStr) -> u8 {
    option.as_encoded_bytes().get(1).copied().unwrap_or(0)
}

fn unknown(option: &OsStr) -> Stop {
    let mut line = b"unknown option: -".to_vec();
    line.push(letter(option));
    Stop::CUsage(Some(line))
}

struct TrainOptions {
    solver: Option<i32>,
    parameter: Parameter,
    eps: Option<f64>,
    c: Option<f64>,
    p: Option<f64>,
    bias: f64,
    row_weights: Option<PathBuf>,
    folds: Option<usize>,
    search: bool,
    quiet: bool,
    json: bool,
    threads: NonZeroUsize,
    data: PathBuf,
    model: PathBuf,
}

fn train_options(arguments: &[OsString]) -> Result<TrainOptions, Stop> {
    let mut options = Options { rest: arguments };
    let mut result = TrainOptions {
        solver: None,
        parameter: Parameter::new(SolverType::L2rL2lossSvcDual),
        eps: None,
        c: None,
        p: None,
        bias: -1.0,
        row_weights: None,
        folds: None,
        search: false,
        quiet: false,
        json: false,
        threads: NonZeroUsize::MIN,
        data: PathBuf::new(),
        model: PathBuf::new(),
    };
    while let Some(option) = options.next() {
        match option.to_str() {
            Some("-W") => result.row_weights = Some(options.path("-W")?.into()),
            Some("--threads") => {
                let threads = std::str::from_utf8(options.value(option)?);
                result.threads = threads
                    .ok()
                    .and_then(|text| text.parse().ok())
                    .ok_or_else(|| Stop::Usage("Set a number after --threads.".to_owned()))?;
            }
            Some("-h" | "--help") => return Err(Stop::Help),
            Some("--version") => return Err(Stop::Version),
            Some("--json") => result.json = true,
            _ if options.rest.is_empty() => return Err(Stop::CUsage(None)),
            _ => match letter(option) {
                b's' => result.solver = Some(options.whole(option)?),
                b'c' => result.c = Some(options.real(option)?),
                b'p' => result.p = Some(options.real(option)?),
                b'n' => result.parameter.nu = options.real(option)?,
                b'e' => result.eps = Some(options.real(option)?),
                b'B' => result.bias = options.real(option)?,
                b'w' => {
                    let label = option.as_encoded_bytes().get(2..).unwrap_or_default();
                    let weight = options.real(option)?;
                    result.parameter.class_weights.push((atoi(label), weight));
                }
                b'v' => {
                    let folds = options.whole(option)?;
                    let folds = usize::try_from(folds).ok().filter(|folds| *folds >= 2);
                    result.folds = Some(folds.ok_or_else(|| {
                        Stop::CUsage(Some(b"n-fold cross validation: n must >= 2".to_vec()))
                    })?);
                }
                b'C' => result.search = true,
                b'R' => result.parameter.regularize_bias = false,
                b'q' => result.quiet = true,
                _ => return Err(unknown(option)),
            },
        }
    }
    let (data, model) = match options.rest {
        [data] => {
            let mut model = Path::new(data).file_name().unwrap_or(data).to_owned();
            model.push(".model");
            (data, model)
        }
        // C ignores words after the model file.
        [data, model, ..] => (data, model.clone()),
        [] => return Err(Stop::CUsage(None)),
    };
    result.data = data.into();
    result.model = model.into();
    if result.search && result.row_weights.is_some() {
        return Err(Stop::Usage(
            "The search -C does not take row weights. Remove -W or -C.".to_owned(),
        ));
    }
    Ok(result)
}

#[expect(
    clippy::float_cmp,
    reason = "LIBLINEAR checks whether bias is exactly 1.0"
)]
fn unknown_solver_error(parameter: &Parameter, problem: &Problem) -> Stop {
    let message = if parameter.eps <= 0.0 {
        "eps <= 0"
    } else if parameter.c <= 0.0 {
        "C <= 0"
    } else if !parameter.regularize_bias && problem.bias != 1.0 {
        "To not regularize bias, must specify -B 1 along with -R"
    } else if !parameter.regularize_bias {
        "-R option supported only for solver L2R_LR, L2R_L2LOSS_SVC, L1R_L2LOSS_SVC, L1R_LR, and L2R_L2LOSS_SVR"
    } else {
        "unknown solver type"
    };
    Stop::AsC(format!("ERROR: {message}"))
}

fn train_command(
    arguments: &[OsString],
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> Result<(), Stop> {
    let mut options = train_options(arguments)?;
    let mut unknown_solver = false;
    let solver = match options.solver {
        Some(number) => {
            let solver = SolverType::try_from(number).ok();
            if options.search
                && !matches!(
                    solver,
                    Some(SolverType::L2rLr | SolverType::L2rL2lossSvc | SolverType::L2rL2lossSvr)
                )
            {
                return Err(Stop::CUsage(Some(
                    b"Warm-start parameter search only available for -s 0, -s 2 and -s 11".to_vec(),
                )));
            }
            if solver.is_none() {
                unknown_solver = true;
            }
            solver.unwrap_or(SolverType::L2rL2lossSvcDual)
        }
        None if options.search => {
            writeln!(err, "Solver not specified. Using -s 2")?;
            SolverType::L2rL2lossSvc
        }
        None => SolverType::L2rL2lossSvcDual,
    };
    // Standard output holds only the result with --json.
    set_message_handler(Some(if options.quiet || options.json {
        show_warnings
    } else {
        show_all
    }));
    let default = Parameter::new(solver);
    options.parameter = Parameter {
        solver_type: solver,
        // C marks "not given" with infinity.
        eps: options
            .eps
            .filter(|eps| *eps != f64::INFINITY)
            .unwrap_or(default.eps),
        c: options.c.unwrap_or(default.c),
        p: options.p.unwrap_or(default.p),
        ..options.parameter
    };
    let problem = read_libsvm(&options.data, options.bias)
        .map_err(|error| data_error(options.data.as_os_str(), error))?;
    if unknown_solver {
        return Err(unknown_solver_error(&options.parameter, &problem));
    }
    validate(&problem, &options.parameter).map_err(|error| match &error {
        Error::InvalidInput { line: 0, message } => {
            let c_message = message.split(". ").next().unwrap_or(message);
            Stop::AsC(format!("ERROR: {c_message}"))
        }
        _ => Stop::Failed(error),
    })?;
    let row_weights = options
        .row_weights
        .as_deref()
        .map(read_row_weights)
        .transpose()?;
    let folds = options.folds.unwrap_or(5);
    if options.search {
        return search(&problem, &options, folds, out);
    }
    if options.folds.is_some() {
        let (parameter, threads) = (&options.parameter, options.threads);
        let targets = match &row_weights {
            Some(all) => {
                cross_validation_with_row_weights(&problem, parameter, all, folds, threads)?
            }
            None => cross_validation_with_threads(&problem, parameter, folds, threads)?,
        };
        return report_folds(&problem, &options, &targets, out);
    }
    let model = match &row_weights {
        Some(all) => train_rows(&problem, &options.parameter, all)?,
        None => train_without_scores(&problem, &options.parameter)?,
    };
    model.save(&options.model).map_err(|_error| {
        let name = options.model.to_string_lossy();
        Stop::AsC(format!("can't save model to file {name}"))
    })?;
    if options.json {
        writeln!(
            out,
            "{{\"model\":{},\"solver\":\"{}\",\"nr_class\":{},\"nr_feature\":{}}}",
            quote(&options.model.to_string_lossy()),
            solver.name(),
            model.nr_class,
            model.nr_feature
        )?;
    }
    Ok(())
}

fn search(
    problem: &Problem,
    options: &TrainOptions,
    folds: usize,
    out: &mut dyn Write,
) -> Result<(), Stop> {
    if !options.json {
        writeln!(
            out,
            "Doing parameter search with {folds}-fold cross validation."
        )?;
        // The steps follow on the same stream.
        out.flush()?;
    }
    let best = find_parameters_with_threads(
        problem,
        &options.parameter,
        folds,
        options.c,
        options.p,
        options.threads,
    )?;
    if options.json {
        writeln!(
            out,
            "{{\"folds\":{folds},\"C\":{},\"p\":{},\"{}\":{}}}",
            json_number(best.c),
            best.p.map_or_else(|| "null".to_owned(), json_number),
            if best.p.is_some() {
                "mean_squared_error"
            } else {
                "accuracy"
            },
            json_number(best.score)
        )?;
        return Ok(());
    }
    let c = general(best.c, 6);
    if let Some(p) = best.p {
        writeln!(
            out,
            "Best C = {c} Best p = {}  CV MSE = {}",
            general(p, 6),
            general(best.score, 6)
        )?;
    } else {
        writeln!(
            out,
            "Best C = {c}  CV accuracy = {}%",
            general(100.0 * best.score, 6)
        )?;
    }
    Ok(())
}

fn report_folds(
    problem: &Problem,
    options: &TrainOptions,
    targets: &[f64],
    out: &mut dyn Write,
) -> Result<(), Stop> {
    let count = real(targets.len());
    if options.parameter.solver_type.is_regression() {
        let (error, correlation) = regression_error(targets, &problem.labels);
        if options.json {
            write_regression_json(out, error, correlation, targets.len())?;
        } else {
            writeln!(
                out,
                "Cross Validation Mean squared error = {}\n\
                 Cross Validation Squared correlation coefficient = {}",
                general(error, 6),
                general(correlation, 6)
            )?;
        }
        return Ok(());
    }
    let correct = matches(targets, &problem.labels);
    if options.json {
        write_accuracy_json(out, correct, targets.len())?;
    } else {
        writeln!(
            out,
            "Cross Validation Accuracy = {}%",
            general(100.0 * f64::from(correct) / count, 6)
        )?;
    }
    Ok(())
}

fn predict_command(
    arguments: &[OsString],
    out: &mut dyn Write,
    _: &mut dyn Write,
) -> Result<(), Stop> {
    let mut options = Options { rest: arguments };
    let (mut probability, mut quiet, mut json) = (false, false, false);
    while let Some(option) = options.next() {
        match option.to_str() {
            Some("-h" | "--help") => return Err(Stop::Help),
            Some("--version") => return Err(Stop::Version),
            Some("--json") => json = true,
            _ => match letter(option) {
                b'b' => probability = options.whole(option)? != 0,
                b'q' => quiet = true,
                _ => return Err(unknown(option)),
            },
        }
    }
    if options.rest.is_empty() {
        return Err(Stop::CUsage(None));
    }
    // C ignores words after the output file.
    let data = options.rest.first().ok_or(Stop::CUsage(None))?;
    // C opens the files in this order, so a missing model leaves an empty output.
    let not_read = |source| {
        let action = "read the data file";
        data_error(data, Error::File { action, source })
    };
    let not_written = |source| Error::File {
        action: "write the output file",
        source,
    };
    let input = File::open(data).map_err(not_read)?;
    let [_, model_path, output, ..] = options.rest else {
        return Err(Stop::AsC("missing model or output file".to_owned()));
    };
    let file =
        File::create(output).map_err(|_| Stop::AsCBytes(cannot_open_bytes("output", output)))?;
    let model = Model::load(model_path).map_err(|error| {
        let line = model_error_line(Path::new(model_path), &error).unwrap_or_default();
        let mut text = line;
        text.extend_from_slice(&cannot_open_bytes("model", model_path));
        Stop::AsCBytes(text)
    })?;
    if probability && !model.parameter.solver_type.has_probability() {
        return Err(Stop::AsC(
            "probability output is only supported for logistic regression".to_owned(),
        ));
    }
    let (problem, stop) = model.read_until_error(input)?;
    let predictions = model.predict(&problem)?;
    let probabilities = if probability {
        Some(model.predict_probability(&problem)?)
    } else {
        None
    };
    write_predictions(file, &model, &predictions, probabilities.as_deref()).map_err(not_written)?;
    if let Some(error) = stop {
        return Err(data_error(data, error));
    }
    if quiet && !json {
        return Ok(());
    }
    let count = predictions.len();
    if model.parameter.solver_type.is_regression() {
        let (error, correlation) = regression_error(&predictions, &problem.labels);
        if json {
            return write_regression_json(out, error, correlation, count);
        }
        writeln!(
            out,
            "Mean squared error = {} (regression)\n\
             Squared correlation coefficient = {} (regression)",
            general(error, 6),
            general(correlation, 6)
        )?;
        return Ok(());
    }
    let correct = matches(&predictions, &problem.labels);
    if json {
        return write_accuracy_json(out, correct, count);
    }
    writeln!(
        out,
        "Accuracy = {}% ({correct}/{count})",
        general(f64::from(correct) / real(count) * 100.0, 6)
    )?;
    Ok(())
}

fn write_predictions(
    file: File,
    model: &Model,
    predictions: &[f64],
    probabilities: Option<&[Vec<f64>]>,
) -> io::Result<()> {
    let mut file = BufWriter::new(file);
    if let Some(rows) = probabilities {
        write!(file, "labels")?;
        for label in model.labels.iter().flatten().take(model.nr_class) {
            write!(file, " {label}")?;
        }
        writeln!(file)?;
        for (prediction, row) in predictions.iter().zip(rows) {
            write!(file, "{}", general(*prediction, 6))?;
            for value in row {
                write!(file, " {}", general(*value, 6))?;
            }
            writeln!(file)?;
        }
    } else {
        for prediction in predictions {
            writeln!(file, "{}", general(*prediction, 17))?;
        }
    }
    file.flush()
}

/// Return the mean squared error and the squared correlation coefficient.
fn regression_error(predictions: &[f64], targets: &[f64]) -> (f64, f64) {
    let count = real(predictions.len());
    let (mut error, mut sum_v, mut sum_y) = (0.0, 0.0, 0.0);
    let (mut squares_v, mut squares_y, mut products) = (0.0, 0.0, 0.0);
    for (&v, &y) in predictions.iter().zip(targets) {
        error += (v - y) * (v - y);
        sum_v += v;
        sum_y += y;
        squares_v += v * v;
        squares_y += y * y;
        products += v * y;
    }
    let cross = count * products - sum_v * sum_y;
    let spread = (count * squares_v - sum_v * sum_v) * (count * squares_y - sum_y * sum_y);
    (error / count, cross * cross / spread)
}

fn write_regression_json(
    out: &mut dyn Write,
    error: f64,
    correlation: f64,
    count: usize,
) -> Result<(), Stop> {
    writeln!(
        out,
        "{{\"rows\":{count},\"mean_squared_error\":{},\"squared_correlation\":{}}}",
        json_number(error),
        json_number(correlation)
    )?;
    Ok(())
}

fn write_accuracy_json(out: &mut dyn Write, correct: u32, count: usize) -> Result<(), Stop> {
    writeln!(
        out,
        "{{\"rows\":{count},\"correct\":{correct},\"accuracy\":{}}}",
        json_number(f64::from(correct) / real(count))
    )?;
    Ok(())
}

// The row count fits 32 bits: training checks it, and `matches` counts so.
fn real(count: usize) -> f64 {
    f64::from(u32::try_from(count).unwrap_or(u32::MAX))
}

fn json_number(value: f64) -> String {
    if value.is_finite() {
        general(value, 17)
    } else {
        "null".to_owned()
    }
}

fn quote(text: &str) -> String {
    let mut quoted = String::from("\"");
    for character in text.chars() {
        match character {
            '"' => quoted.push_str("\\\""),
            '\\' => quoted.push_str("\\\\"),
            _ if character.is_control() => {
                let _ = write!(quoted, "\\u{:04x}", u32::from(character));
            }
            _ => quoted.push(character),
        }
    }
    quoted.push('"');
    quoted
}

#[cfg(test)]
mod tests {
    use super::{quote, run_train};

    #[cfg(unix)]
    #[test]
    fn missing_file_name_keeps_raw_bytes() {
        use std::{ffi::OsString, os::unix::ffi::OsStringExt};

        let path = OsString::from_vec(vec![0xff]);
        let mut out = Vec::new();
        let mut err = Vec::new();
        let status = run_train(&[path], &mut out, &mut err);
        assert_eq!(status, std::process::ExitCode::FAILURE);
        assert_eq!(err, b"can't open input file \xff\n");
    }

    #[test]
    #[expect(clippy::unwrap_used, reason = "The test reads its own text")]
    fn quoted_text_is_json() {
        for text in [
            "plain",
            "a \"b\" c",
            "C:\\new\\table",
            "a\n\t\u{1}\u{7f}",
            "é",
        ] {
            let quoted = quote(text);
            assert_eq!(serde_json::from_str::<String>(&quoted).unwrap(), text);
        }
        assert_eq!(quote("a é"), "\"a é\"");
        assert_eq!(quote("\n"), "\"\\u000a\"");
    }
}
