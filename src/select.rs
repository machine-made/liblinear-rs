// SPDX-License-Identifier: BSD-3-Clause
//! Cross-validation and parameter search from `linear.cpp`.
//!
//! ```
//! use liblinear::{Parameter, SolverType, find_parameters, parse_libsvm};
//! let data = parse_libsvm("+1 1:1\n-1 1:-1\n+1 1:2\n-1 1:-2\n", -1.0)?;
//! let parameter = Parameter::new(SolverType::L2rLr);
//! let best = find_parameters(&data, &parameter, 2, None, None)?;
//! assert_eq!(best.score, 1.0);
//! # Ok::<(), liblinear::Error>(())
//! ```

use crate::{
    Error, Feature, Model, Parameter, Problem, SolverType,
    rand::GlibcRand,
    train::{Data, fit, validate},
};

const LARGEST_C_CLASSIFICATION: f64 = 1024.0;
const LARGEST_C_REGRESSION: f64 = 1_048_576.0;
const P_STEPS: u32 = 20;
/// The search stops after this many steps in a row without a change of weights.
const UNCHANGED_STEPS: u32 = 5;

/// Predict each row with a model that was trained without it.
///
/// The rows go into `folds` groups by a random order from seed 1.
/// The result holds one label or target per row, in row order.
/// With more folds than rows, each row is its own fold.
///
/// One random stream serves the order and all fits, as in one run of the C
/// `train` command.
///
/// # Errors
///
/// Returns an error for fewer than two folds or two rows.
/// Returns the same input errors as [`train`](crate::train()).
///
/// ```
/// use liblinear::{Parameter, SolverType, cross_validation, parse_libsvm};
/// let data = parse_libsvm("+1 1:1\n-1 1:-1\n+1 1:2\n-1 1:-2\n", -1.0)?;
/// let predicted = cross_validation(&data, &Parameter::new(SolverType::L2rLr), 4)?;
/// assert_eq!(predicted, data.labels);
/// # Ok::<(), liblinear::Error>(())
/// ```
pub fn cross_validation(
    problem: &Problem,
    parameter: &Parameter,
    folds: usize,
) -> Result<Vec<f64>, Error> {
    validate(problem, parameter)?;
    let mut stream = GlibcRand::new(1)?;
    let folds = split(problem, folds, &mut stream)?;
    let mut targets = vec![0.0; problem.rows.len()];
    for fold in &folds {
        let model = fit(&fold.data(problem), parameter, &mut || stream.next_u31())?;
        fold.predict(&model, &mut targets)?;
    }
    Ok(targets)
}

/// The best parameters and all steps of a search.
///
/// ```
/// # use liblinear::{Parameter, SolverType, find_parameters, parse_libsvm};
/// # let data = parse_libsvm("+1 1:1\n-1 1:-1\n+1 1:2\n-1 1:-2\n", -1.0)?;
/// let best = find_parameters(&data, &Parameter::new(SolverType::L2rLr), 2, None, None)?;
/// assert!(best.paths[0].steps.iter().any(|step| step.c == best.c));
/// # Ok::<(), liblinear::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ParameterSearch {
    /// The best C.
    pub c: f64,
    /// The best p. Set only for solver 11.
    pub p: Option<f64>,
    /// The best result: the fraction of correct labels for solvers 0 and 2,
    /// the mean squared error for solver 11.
    pub score: f64,
    /// One path of C values for solvers 0 and 2, one per value of p for solver 11.
    pub paths: Vec<SearchPath>,
}

/// The steps of a search at one value of p.
///
/// ```
/// # use liblinear::{Parameter, SolverType, find_parameters, parse_libsvm};
/// # let data = parse_libsvm("+1 1:1\n-1 1:-1\n+1 1:2\n-1 1:-2\n", -1.0)?;
/// let best = find_parameters(&data, &Parameter::new(SolverType::L2rLr), 2, None, None)?;
/// assert_eq!(best.paths[0].p, None);
/// # Ok::<(), liblinear::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct SearchPath {
    /// The loss width. Set only for solver 11.
    pub p: Option<f64>,
    /// One entry per C, in increasing order.
    pub steps: Vec<SearchStep>,
    /// True if the path ended at the largest C, and not because the weights
    /// stopped changing.
    pub reached_largest_c: bool,
}

/// The cross-validation result for one C.
///
/// ```
/// # use liblinear::{Parameter, SolverType, find_parameters, parse_libsvm};
/// # let data = parse_libsvm("+1 1:1\n-1 1:-1\n+1 1:2\n-1 1:-2\n", -1.0)?;
/// let best = find_parameters(&data, &Parameter::new(SolverType::L2rLr), 2, None, None)?;
/// let steps = &best.paths[0].steps;
/// assert_eq!(steps[1].c, 2.0 * steps[0].c);
/// # Ok::<(), liblinear::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct SearchStep {
    /// The value of C.
    pub c: f64,
    /// The result, in the same unit as [`ParameterSearch::score`].
    pub score: f64,
}

/// Find the best C for solvers 0 and 2, or the best C and p for solver 11.
///
/// The search doubles C from a small value and scores each step with
/// cross-validation. Each fit starts from the weights of the step before.
/// `start_c` and `start_p` replace the start values that the data gives.
/// Solvers 0 and 2 do not use `start_p`.
///
/// # Errors
///
/// Returns an error for another solver, for a start value that is not a
/// positive finite number, and for fewer than two folds or two rows.
/// Returns an error if the size of the features leaves no usable start value,
/// or if no step of solver 11 has a finite error.
/// Returns the same input errors as [`train`](crate::train()).
///
/// ```
/// use liblinear::{Parameter, SolverType, find_parameters, parse_libsvm, train};
/// let data = parse_libsvm("+1 1:1\n-1 1:-1\n+1 1:2\n-1 1:-2\n", -1.0)?;
/// let parameter = Parameter::new(SolverType::L2rL2lossSvc);
/// let best = find_parameters(&data, &parameter, 2, None, None)?;
/// let model = train(&data, &Parameter { c: best.c, ..parameter })?;
/// assert_eq!(model.predictions, data.labels);
/// # Ok::<(), liblinear::Error>(())
/// ```
pub fn find_parameters(
    problem: &Problem,
    parameter: &Parameter,
    folds: usize,
    start_c: Option<f64>,
    start_p: Option<f64>,
) -> Result<ParameterSearch, Error> {
    let regression = match parameter.solver_type {
        SolverType::L2rLr | SolverType::L2rL2lossSvc => false,
        SolverType::L2rL2lossSvr => true,
        _ => {
            return Err(Error::input(
                0,
                "Use solver 0, 2 or 11 for the parameter search.",
            ));
        }
    };
    if [start_c, start_p]
        .iter()
        .flatten()
        .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(Error::input(
            0,
            "Set each start value to a finite number greater than zero.",
        ));
    }
    // The search supplies the initial weights.
    let mut trial = Parameter {
        init_sol: None,
        ..parameter.clone()
    };
    validate(problem, &trial)?;
    let mut stream = GlibcRand::new(1)?;
    let folds = split(problem, folds, &mut stream)?;
    if !regression {
        let start = start_c.unwrap_or_else(|| smallest_c(problem, &trial));
        let path = search_c(problem, &mut trial, &folds, start, LARGEST_C_CLASSIFICATION)?;
        // C keeps the first C with a score of zero if no label is correct.
        let mut best = SearchStep {
            c: path.steps.first().map_or(start, |step| step.c),
            score: 0.0,
        };
        for step in &path.steps {
            if step.score > best.score {
                best = *step;
            }
        }
        return Ok(ParameterSearch {
            c: best.c,
            p: None,
            score: best.score,
            paths: vec![path],
        });
    }
    let largest_p = problem
        .labels
        .iter()
        .fold(0.0_f64, |largest, label| largest.max(label.abs()));
    let mut best: Option<(f64, SearchStep)> = None;
    let mut paths = Vec::new();
    for i in (0..=first_p_step(start_p, largest_p)).rev() {
        let p = f64::from(i) * largest_p / f64::from(P_STEPS);
        trial.p = p;
        let start = start_c.unwrap_or_else(|| smallest_c(problem, &trial));
        let mut path = search_c(problem, &mut trial, &folds, start, LARGEST_C_REGRESSION)?;
        path.p = Some(p);
        for step in &path.steps {
            if step.score < best.map_or(f64::INFINITY, |(_, best)| best.score) {
                best = Some((p, *step));
            }
        }
        paths.push(path);
    }
    let (p, step) = best.ok_or_else(|| {
        Error::input(
            0,
            "No step has a finite error. Scale the targets to a smaller range.",
        )
    })?;
    Ok(ParameterSearch {
        c: step.c,
        p: Some(p),
        score: step.score,
        paths,
    })
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "The C code truncates this positive ratio, and the cast keeps a large one at the limit"
)]
fn first_p_step(start_p: Option<f64>, largest_p: f64) -> u32 {
    let last = P_STEPS.saturating_sub(1);
    start_p.map_or(last, |start| {
        ((start / (largest_p / f64::from(P_STEPS))) as u32).min(last)
    })
}

/// One group of held-out rows and the rows to train on.
struct Fold<'a> {
    labels: Vec<f64>,
    rows: Vec<&'a [Feature]>,
    held_out: Vec<usize>,
    held_out_rows: Vec<&'a [Feature]>,
}

impl<'a> Fold<'a> {
    fn data(&'a self, problem: &Problem) -> Data<'a> {
        Data {
            nr_feature: problem.nr_feature,
            bias: problem.bias,
            labels: &self.labels,
            rows: &self.rows,
        }
    }

    /// Put the prediction for each held-out row at the place of that row.
    fn predict(&self, model: &Model, targets: &mut [f64]) -> Result<(), Error> {
        let predictions = model.predict_rows(self.held_out_rows.iter().copied())?;
        let length = targets.len();
        for (&row, prediction) in self.held_out.iter().zip(predictions) {
            *targets
                .get_mut(row)
                .ok_or_else(|| Error::index(row, length))? = prediction;
        }
        Ok(())
    }
}

fn split<'a>(
    problem: &'a Problem,
    folds: usize,
    stream: &mut GlibcRand,
) -> Result<Vec<Fold<'a>>, Error> {
    let count = problem.rows.len();
    if folds < 2 || count < 2 {
        return Err(Error::input(0, "Use at least two folds and two data rows."));
    }
    let folds = folds.min(count);
    let mut order: Vec<usize> = (0..count).collect();
    for i in 0..count {
        let left = count.checked_sub(i).ok_or_else(Error::overflow)?;
        let step = (stream.next_u31() as usize)
            .checked_rem(left)
            .ok_or_else(Error::overflow)?;
        order.swap(i, i.checked_add(step).ok_or_else(Error::overflow)?);
    }
    let start = |i: usize| {
        i.checked_mul(count)
            .and_then(|product| product.checked_div(folds))
            .ok_or_else(Error::overflow)
    };
    (0..folds)
        .map(|i| {
            let (begin, end) = (start(i)?, start(i.saturating_add(1))?);
            let mut fold = Fold {
                labels: Vec::with_capacity(count),
                rows: Vec::with_capacity(count),
                held_out: Vec::new(),
                held_out_rows: Vec::new(),
            };
            for (place, &index) in order.iter().enumerate() {
                let row = problem
                    .rows
                    .get(index)
                    .ok_or_else(|| Error::index(index, count))?;
                if (begin..end).contains(&place) {
                    fold.held_out.push(index);
                    fold.held_out_rows.push(row);
                } else {
                    fold.rows.push(row);
                    fold.labels.push(
                        *problem
                            .labels
                            .get(index)
                            .ok_or_else(|| Error::index(index, count))?,
                    );
                }
            }
            Ok(fold)
        })
        .collect()
}

/// `calc_start_C`: the largest power of two below a C that is surely small.
fn smallest_c(problem: &Problem, parameter: &Parameter) -> f64 {
    let mut largest = 0.0_f64;
    for row in &problem.rows {
        let mut norm = 0.0;
        for feature in row {
            norm += feature.value * feature.value;
        }
        largest = largest.max(norm);
    }
    // Validation keeps the row count inside the C int range.
    let count = f64::from(u32::try_from(problem.rows.len()).unwrap_or(u32::MAX));
    let c = match parameter.solver_type {
        SolverType::L2rLr => 1.0 / (count * largest),
        SolverType::L2rL2lossSvc => 1.0 / (2.0 * count * largest),
        _ => {
            let mut sum = 0.0;
            let mut loss = 0.0;
            for label in &problem.labels {
                let size = label.abs();
                sum += size;
                loss += (size - parameter.p).max(0.0) * (size - parameter.p).max(0.0);
            }
            if loss > 0.0 {
                0.1 * 0.1 * loss / (8.0 * sum * sum * largest)
            } else {
                f64::INFINITY
            }
        }
    };
    2.0_f64.powf((c.ln() / 2.0_f64.ln()).floor())
}

/// `find_parameter_C`: double C until the weights stop changing.
fn search_c(
    problem: &Problem,
    trial: &mut Parameter,
    folds: &[Fold<'_>],
    start: f64,
    largest: f64,
) -> Result<SearchPath, Error> {
    let mut c = start.min(largest);
    if c.is_nan() || c <= 0.0 {
        return Err(Error::input(
            0,
            "The features are too large to choose a start value for C. Scale the features.",
        ));
    }
    let mut targets = vec![0.0; problem.rows.len()];
    let mut previous: Vec<Option<Vec<f64>>> = vec![None; folds.len()];
    let mut unchanged = 0_u32;
    let mut steps = Vec::new();
    while c <= largest {
        trial.c = c;
        let mut changed = false;
        for (fold, weights) in folds.iter().zip(&mut previous) {
            trial.init_sol = weights.take();
            // The primal solvers of the search do not draw random numbers.
            let model = fit(&fold.data(problem), trial, &mut || 0)?;
            fold.predict(&model, &mut targets)?;
            if let Some(old) = &trial.init_sol {
                let mut difference = 0.0;
                for (new, old) in model.weights.iter().zip(old) {
                    difference += (new - old) * (new - old);
                }
                changed |= difference.sqrt() > 1e-15;
            }
            *weights = Some(model.weights);
        }
        steps.push(SearchStep {
            c,
            score: score(trial.solver_type, &targets, &problem.labels),
        });
        // C counts the first step as unchanged too, because it has no old weights.
        unchanged = if changed {
            0
        } else {
            unchanged.saturating_add(1)
        };
        if unchanged == UNCHANGED_STEPS {
            break;
        }
        c *= 2.0;
    }
    trial.init_sol = None;
    Ok(SearchPath {
        p: None,
        steps,
        reached_largest_c: c > largest,
    })
}

fn score(solver: SolverType, targets: &[f64], labels: &[f64]) -> f64 {
    let count = f64::from(u32::try_from(labels.len()).unwrap_or(u32::MAX));
    if solver.is_regression() {
        let mut error = 0.0;
        for (target, label) in targets.iter().zip(labels) {
            error += (target - label) * (target - label);
        }
        return error / count;
    }
    f64::from(matches(targets, labels)) / count
}

/// Count the predictions that are equal to the label.
#[expect(clippy::float_cmp, reason = "Class labels are integers in both arrays")]
pub(crate) fn matches(predictions: &[f64], labels: &[f64]) -> u32 {
    predictions
        .iter()
        .zip(labels)
        .fold(0, |count: u32, (prediction, label)| {
            count.saturating_add(u32::from(prediction == label))
        })
}
