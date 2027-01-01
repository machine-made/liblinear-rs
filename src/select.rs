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

use std::{
    num::NonZeroUsize,
    sync::{Mutex, PoisonError},
};

use crate::{
    Error, Feature, Model, Parameter, Problem, SolverType,
    format::general,
    messages::{Fixed, jobs_in_order, progress, quietly, warning},
    rand::GlibcRand,
    train::{Data, Kept, fit, validate, validate_row_weights},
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
    cross_validation_with_threads(problem, parameter, folds, NonZeroUsize::MIN)
}

/// Do [`cross_validation`] on up to `threads` threads, with the same result bits.
///
/// Solvers 0, 2 and 11 draw no random numbers, so their folds are independent.
/// The other solvers continue one random stream from fold to fold. They run
/// on one thread, because another order would change the results.
///
/// # Errors
///
/// Returns the same errors as [`cross_validation`].
///
/// ```
/// use liblinear::{
///     Parameter, SolverType, cross_validation, cross_validation_with_threads, parse_libsvm,
/// };
/// let data = parse_libsvm("+1 1:1\n-1 1:-1\n+1 1:2\n-1 1:-2\n", -1.0)?;
/// let parameter = Parameter::new(SolverType::L2rLr);
/// let threads = std::thread::available_parallelism()?;
/// assert_eq!(
///     cross_validation_with_threads(&data, &parameter, 4, threads)?,
///     cross_validation(&data, &parameter, 4)?
/// );
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn cross_validation_with_threads(
    problem: &Problem,
    parameter: &Parameter,
    folds: usize,
    threads: NonZeroUsize,
) -> Result<Vec<f64>, Error> {
    validate(problem, parameter)?;
    predict_folds(problem, parameter, None, folds, threads)
}

/// Do [`cross_validation_with_threads`] with one training weight for each row.
///
/// The weights have the meaning that [`train_with_row_weights`] gives them.
/// They change only the training in each fold. All rows get a prediction,
/// also a row with weight 0. If all weights are 1, the result has the same
/// bits as without weights.
///
/// # Errors
///
/// Returns the same errors as [`cross_validation`] and
/// [`train_with_row_weights`], also if the training rows of one fold all have
/// weight 0.
///
/// [`train_with_row_weights`]: crate::train_with_row_weights
///
/// ```
/// use liblinear::{Parameter, SolverType, cross_validation_with_row_weights, parse_libsvm};
/// let data = parse_libsvm("+1 1:1\n-1 1:-1\n+1 1:2\n-1 1:-2\n", -1.0)?;
/// let predicted = cross_validation_with_row_weights(
///     &data,
///     &Parameter::new(SolverType::L2rLr),
///     &[1.0, 2.0, 0.5, 1.0],
///     4,
///     std::num::NonZeroUsize::MIN,
/// )?;
/// assert_eq!(predicted, data.labels);
/// # Ok::<(), liblinear::Error>(())
/// ```
pub fn cross_validation_with_row_weights(
    problem: &Problem,
    parameter: &Parameter,
    row_weights: &[f64],
    folds: usize,
    threads: NonZeroUsize,
) -> Result<Vec<f64>, Error> {
    validate(problem, parameter)?;
    validate_row_weights(problem, parameter, row_weights)?;
    predict_folds(problem, parameter, Some(row_weights), folds, threads)
}

fn predict_folds(
    problem: &Problem,
    parameter: &Parameter,
    row_weights: Option<&[f64]>,
    folds: usize,
    threads: NonZeroUsize,
) -> Result<Vec<f64>, Error> {
    check_row_count(problem, parameter.solver_type)?;
    let mut stream = GlibcRand::new(1)?;
    let order = random_order(problem.rows.len(), folds, &mut stream)?;
    let folds = split(problem, row_weights, &order, folds)?;
    let mut targets = vec![0.0; problem.rows.len()];
    if draws_no_random_numbers(parameter.solver_type) {
        let predictions = jobs_in_order(threads, folds.len(), |i| {
            let fold = folds.get(i).ok_or_else(|| Error::index(i, folds.len()))?;
            fold.predict(&fold.fit(parameter, &mut || 0)?)
        })?;
        for (fold, predictions) in folds.iter().zip(predictions) {
            fold.store(predictions, &mut targets)?;
        }
        return Ok(targets);
    }
    for fold in &folds {
        let model = fold.fit(parameter, &mut || stream.next_u31())?;
        fold.store(fold.predict(&model)?, &mut targets)?;
    }
    Ok(targets)
}

fn draws_no_random_numbers(solver: SolverType) -> bool {
    matches!(
        solver,
        SolverType::L2rLr | SolverType::L2rL2lossSvc | SolverType::L2rL2lossSvr
    )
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
/// A start value of zero or less counts as `None`, as in C.
/// Solvers 0 and 2 do not use `start_p`.
///
/// # Errors
///
/// Returns an error for another solver and for fewer than two folds or two rows.
/// Returns an error if no step of solver 11 has a finite error.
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
    find_parameters_with_threads(
        problem,
        parameter,
        folds,
        start_c,
        start_p,
        NonZeroUsize::MIN,
    )
}

/// Do [`find_parameters`] on up to `threads` threads, with the same result bits.
///
/// Solvers 0 and 2 share the folds of each step, so more threads than folds
/// do not help. Solver 11 shares its values of p, at most 20.
///
/// # Errors
///
/// Returns the same errors as [`find_parameters`].
///
/// ```
/// use liblinear::{
///     Parameter, SolverType, find_parameters, find_parameters_with_threads, parse_libsvm,
/// };
/// let data = parse_libsvm("+1 1:1\n-1 1:-1\n+1 1:2\n-1 1:-2\n", -1.0)?;
/// let parameter = Parameter::new(SolverType::L2rLr);
/// let threads = std::thread::available_parallelism()?;
/// assert_eq!(
///     find_parameters_with_threads(&data, &parameter, 2, None, None, threads)?,
///     find_parameters(&data, &parameter, 2, None, None)?
/// );
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn find_parameters_with_threads(
    problem: &Problem,
    parameter: &Parameter,
    folds: usize,
    start_c: Option<f64>,
    start_p: Option<f64>,
    threads: NonZeroUsize,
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
    // C takes a start value of zero or less as "not given".
    let given = |value: Option<f64>| value.filter(|value| value.is_nan() || *value > 0.0);
    let (start_c, start_p) = (given(start_c), given(start_p));
    // The search supplies the initial weights.
    let trial = Parameter {
        init_sol: None,
        ..parameter.clone()
    };
    validate(problem, &trial)?;
    check_row_count(problem, parameter.solver_type)?;
    let mut stream = GlibcRand::new(1)?;
    let order = random_order(problem.rows.len(), folds, &mut stream)?;
    let folds = split(problem, None, &order, folds)?;
    if !regression {
        let start = start_c.unwrap_or_else(|| smallest_c(problem, &trial));
        let path = search_c(
            problem,
            &trial,
            &folds,
            start,
            LARGEST_C_CLASSIFICATION,
            threads,
        )?;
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
    let largest_p = problem.labels.iter().fold(0.0_f64, |largest, label| {
        // The C comparison, which also decides for a target that is NaN.
        let size = label.abs();
        if largest > size { largest } else { size }
    });
    let mut best: Option<(f64, SearchStep)> = None;
    let widths: Vec<f64> = (0..=first_p_step(start_p, largest_p))
        .rev()
        .map(|i| f64::from(i) * largest_p / f64::from(P_STEPS))
        .collect();
    let paths = jobs_in_order(threads, widths.len(), |i| {
        let p = *widths.get(i).ok_or_else(|| Error::index(i, widths.len()))?;
        let trial = Parameter { p, ..trial.clone() };
        let start = start_c.unwrap_or_else(|| smallest_c(problem, &trial));
        let one = NonZeroUsize::MIN;
        let mut path = search_c(problem, &trial, &folds, start, LARGEST_C_REGRESSION, one)?;
        path.p = Some(p);
        Ok(path)
    })?;
    for (path, &p) in paths.iter().zip(&widths) {
        for step in &path.steps {
            if step.score < best.map_or(f64::INFINITY, |(_, best)| best.score) {
                best = Some((p, *step));
            }
        }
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

/// One group of held-out rows. All other rows train the model.
///
/// It holds places in the problem and not copies, so many folds need little memory.
pub(crate) struct Fold<'a> {
    pub(crate) problem: &'a Problem,
    pub(crate) row_weights: Option<&'a [f64]>,
    pub(crate) before: &'a [usize],
    pub(crate) held_out: &'a [usize],
    pub(crate) after: &'a [usize],
}

impl Fold<'_> {
    pub(crate) fn fit(
        &self,
        parameter: &Parameter,
        next: &mut dyn FnMut() -> u32,
    ) -> Result<Model, Error> {
        let mut labels = Vec::with_capacity(self.problem.rows.len());
        let mut rows = Vec::with_capacity(self.problem.rows.len());
        for &index in self.before.iter().chain(self.after) {
            labels.push(*get(&self.problem.labels, index)?);
            rows.push(get(&self.problem.rows, index)?.as_slice());
        }
        if let Some(all) = self.row_weights {
            let weights = self.before.iter().chain(self.after);
            let weights = weights
                .map(|&index| get(all, index).copied())
                .collect::<Result<Vec<_>, Error>>()?;
            let kept = Kept::new(labels, rows, weights);
            return fit(&kept.data(self.problem)?, parameter, next);
        }
        let data = Data {
            nr_feature: self.problem.nr_feature,
            bias: self.problem.bias,
            labels: &labels,
            rows: &rows,
            row_weights: None,
        };
        fit(&data, parameter, next)
    }

    fn held_out_rows(&self) -> Result<Vec<&[Feature]>, Error> {
        self.held_out
            .iter()
            .map(|&index| Ok(get(&self.problem.rows, index)?.as_slice()))
            .collect()
    }

    fn predict(&self, model: &Model) -> Result<Vec<f64>, Error> {
        model.predict_rows(self.held_out_rows()?.into_iter())
    }

    /// Return the decision values of the held-out rows.
    pub(crate) fn scores(&self, model: &Model) -> Result<Vec<Vec<f64>>, Error> {
        model.scores(self.held_out_rows()?.into_iter())
    }

    /// Put the prediction for each held-out row at the place of that row.
    fn store(&self, predictions: Vec<f64>, targets: &mut [f64]) -> Result<(), Error> {
        let length = targets.len();
        for (&row, prediction) in self.held_out.iter().zip(predictions) {
            *targets
                .get_mut(row)
                .ok_or_else(|| Error::index(row, length))? = prediction;
        }
        Ok(())
    }
}

fn get<T>(items: &[T], index: usize) -> Result<&T, Error> {
    items
        .get(index)
        .ok_or_else(|| Error::index(index, items.len()))
}

fn too_few() -> Error {
    Error::input(0, "Use at least two folds and two data rows.")
}

/// A classifier needs a row to train on in each fold. C fits a regression or
/// one-class model without rows.
fn check_row_count(problem: &Problem, solver: SolverType) -> Result<(), Error> {
    let without_rows = solver.is_regression() || solver == SolverType::OneclassSvm;
    if problem.rows.len() < 2 && !without_rows {
        return Err(too_few());
    }
    Ok(())
}

/// Return the row places in the random order of C.
pub(crate) fn random_order(
    count: usize,
    folds: usize,
    stream: &mut GlibcRand,
) -> Result<Vec<usize>, Error> {
    if folds < 2 || count == 0 {
        return Err(too_few());
    }
    let mut order: Vec<usize> = (0..count).collect();
    for i in 0..count {
        let left = count.checked_sub(i).ok_or_else(Error::overflow)?;
        let step = (stream.next_u31() as usize)
            .checked_rem(left)
            .ok_or_else(Error::overflow)?;
        order.swap(i, i.checked_add(step).ok_or_else(Error::overflow)?);
    }
    Ok(order)
}

fn split<'a>(
    problem: &'a Problem,
    row_weights: Option<&'a [f64]>,
    order: &'a [usize],
    folds: usize,
) -> Result<Vec<Fold<'a>>, Error> {
    let count = order.len();
    if folds > count {
        warning(format_args!(
            "WARNING: # folds > # data. Will use # folds = # data instead (i.e., leave-one-out cross validation)\n"
        ));
    }
    let folds = folds.min(count);
    let start = |i: usize| {
        i.checked_mul(count)
            .and_then(|product| product.checked_div(folds))
            .ok_or_else(Error::overflow)
    };
    (0..folds)
        .map(|i| {
            let (begin, end) = (start(i)?, start(i.saturating_add(1))?);
            let outside = || Error::index(end, count);
            let (front, after) = order.split_at_checked(end).ok_or_else(outside)?;
            let (before, held_out) = front.split_at_checked(begin).ok_or_else(outside)?;
            Ok(Fold {
                problem,
                row_weights,
                before,
                held_out,
                after,
            })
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
    parameter: &Parameter,
    folds: &[Fold<'_>],
    start: f64,
    largest: f64,
    threads: NonZeroUsize,
) -> Result<SearchPath, Error> {
    // `min` takes the limit for a start that is not a number, as in C.
    let mut c = start.min(largest);
    let regression = parameter.solver_type.is_regression();
    let mut targets = vec![0.0; problem.rows.len()];
    // One job uses each entry, so no thread waits for a lock.
    let previous: Vec<Mutex<Option<Vec<f64>>>> = folds.iter().map(|_| Mutex::default()).collect();
    let mut unchanged = 0_u32;
    let mut steps = Vec::new();
    while c <= largest {
        let fits = jobs_in_order(threads, folds.len(), |i| {
            let (Some(fold), Some(weights)) = (folds.get(i), previous.get(i)) else {
                return Err(Error::index(i, folds.len()));
            };
            let mut weights = weights.lock().unwrap_or_else(PoisonError::into_inner);
            let trial = Parameter {
                c,
                init_sol: weights.take(),
                ..parameter.clone()
            };
            // The primal solvers of the search do not draw random numbers.
            let model = quietly(|| fold.fit(&trial, &mut || 0))?;
            let predictions = fold.predict(&model)?;
            let changed = trial.init_sol.is_some_and(|old| {
                let mut difference = 0.0;
                for (new, old) in model.weights.iter().zip(&old) {
                    difference += (new - old) * (new - old);
                }
                difference.sqrt() > 1e-15
            });
            *weights = Some(model.weights);
            Ok((predictions, changed))
        })?;
        let mut changed = false;
        for (fold, (predictions, fold_changed)) in folds.iter().zip(fits) {
            fold.store(predictions, &mut targets)?;
            changed |= fold_changed;
        }
        let step = SearchStep {
            c,
            score: score(parameter.solver_type, &targets, &problem.labels),
        };
        steps.push(step);
        let exponent = Fixed(c.ln() / 2.0_f64.ln(), 2);
        if regression {
            progress(format_args!(
                "log2c={exponent:7}\tp={:7}\tMean squared error={}\n",
                Fixed(parameter.p, 2),
                general(step.score, 6)
            ));
        } else {
            progress(format_args!(
                "log2c={exponent:7}\trate={}\n",
                general(100.0 * step.score, 6)
            ));
        }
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
    if c > largest {
        progress(format_args!("WARNING: maximum C reached.\n"));
    }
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
