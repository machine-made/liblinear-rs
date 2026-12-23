// SPDX-License-Identifier: BSD-3-Clause
//! Probabilities from the scores of any classifier.
//!
//! LIBLINEAR gives probabilities only for logistic regression. This module
//! fits one logistic curve per score column to scores of rows that the model
//! did not see. `fit_curve` ports `sigmoid_train` of LIBSVM.
//!
//! ```
//! use liblinear::{Parameter, SolverType, calibrate, parse_libsvm, train};
//! let data = parse_libsvm("+1 1:3\n-1 1:-2\n+1 1:-1\n-1 1:1\n+1 1:2\n-1 1:-3\n", 1.0)?;
//! let parameter = Parameter::new(SolverType::L2rL2lossSvcDual);
//! let model = train(&data, &parameter)?;
//! let calibration = calibrate(&data, &parameter, 3, std::num::NonZeroUsize::MIN)?;
//! let probabilities = calibration.predict_probability(&model, &data)?;
//! assert!((probabilities[0][0] + probabilities[0][1] - 1.0).abs() < 1e-15);
//! # Ok::<(), liblinear::Error>(())
//! ```

use std::num::NonZeroUsize;

use crate::{
    Error, Model, Parameter, Problem, SolverType,
    parallel::in_order,
    rand::GlibcRand,
    select::{Fold, random_order},
    train::{group_classes, validate, whole},
};

/// One logistic curve for each score column of a classifier.
///
/// The probability of a score `f` is `1 / (1 + exp(slope * f + offset))`.
/// Two classes share one curve, which gives the probability of the first
/// label. Solver 4 always has one curve per class.
///
/// ```
/// use liblinear::Calibration;
/// let calibration = Calibration::new(vec![1, -1], vec![-2.0], vec![0.5])?;
/// assert_eq!(calibration.labels(), [1, -1]);
/// # Ok::<(), liblinear::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Calibration {
    labels: Vec<i32>,
    slopes: Vec<f64>,
    offsets: Vec<f64>,
}

impl Calibration {
    /// Make a calibration from saved numbers.
    ///
    /// # Errors
    ///
    /// Returns an error for fewer than two labels, for a number that is not
    /// finite, and if the slopes and offsets are not one per label. Two labels
    /// can also have a single slope and offset.
    ///
    /// ```
    /// use liblinear::Calibration;
    /// assert!(Calibration::new(vec![1, 2, 3], vec![-1.0; 3], vec![0.0; 3]).is_ok());
    /// assert!(Calibration::new(vec![1, 2, 3], vec![-1.0], vec![0.0]).is_err());
    /// ```
    pub fn new(labels: Vec<i32>, slopes: Vec<f64>, offsets: Vec<f64>) -> Result<Self, Error> {
        let curves = slopes.len();
        if labels.len() < 2
            || offsets.len() != curves
            || (curves != labels.len() && (curves, labels.len()) != (1, 2))
        {
            return Err(Error::input(
                0,
                "Set one slope and one offset for each of two or more labels, or one of each for two labels.",
            ));
        }
        if slopes.iter().chain(&offsets).any(|v| !v.is_finite()) {
            return Err(Error::input(
                0,
                "Set each slope and offset to a finite number.",
            ));
        }
        Ok(Self {
            labels,
            slopes,
            offsets,
        })
    }

    /// Return the labels in the order of the probabilities.
    ///
    /// ```
    /// # use liblinear::Calibration;
    /// let calibration = Calibration::new(vec![3, 5], vec![-1.0], vec![0.0])?;
    /// assert_eq!(calibration.labels(), [3, 5]);
    /// # Ok::<(), liblinear::Error>(())
    /// ```
    #[must_use]
    pub fn labels(&self) -> &[i32] {
        &self.labels
    }

    /// Return the slope of each curve. A useful curve has a negative slope.
    ///
    /// ```
    /// # use liblinear::Calibration;
    /// let calibration = Calibration::new(vec![3, 5], vec![-1.0], vec![0.0])?;
    /// assert_eq!(calibration.slopes(), [-1.0]);
    /// # Ok::<(), liblinear::Error>(())
    /// ```
    #[must_use]
    pub fn slopes(&self) -> &[f64] {
        &self.slopes
    }

    /// Return the offset of each curve.
    ///
    /// ```
    /// # use liblinear::Calibration;
    /// let calibration = Calibration::new(vec![3, 5], vec![-1.0], vec![0.25])?;
    /// assert_eq!(calibration.offsets(), [0.25]);
    /// # Ok::<(), liblinear::Error>(())
    /// ```
    #[must_use]
    pub fn offsets(&self) -> &[f64] {
        &self.offsets
    }

    /// Return one probability per class for each input row.
    ///
    /// Classes follow the order of `labels`. Each row adds up to 1. With one
    /// curve per class, the values are the curves divided by their sum.
    /// The class with the largest probability can differ from
    /// [`Model::predict`], which uses the scores alone.
    ///
    /// # Errors
    ///
    /// Returns an error if the model has other labels or another number of
    /// score columns, or if a score is not finite.
    /// Returns the same row errors as [`Model::decision_values`].
    ///
    /// ```
    /// use liblinear::{Calibration, Parameter, SolverType, parse_libsvm, train};
    /// let data = parse_libsvm("+1 1:1\n-1 1:-1\n", -1.0)?;
    /// let model = train(&data, &Parameter::new(SolverType::L2rL1lossSvcDual))?;
    /// let calibration = Calibration::new(vec![1, -1], vec![-2.0], vec![0.0])?;
    /// let probabilities = calibration.predict_probability(&model, &data)?;
    /// assert!(probabilities[0][0] > 0.8 && probabilities[1][1] > 0.8);
    /// # Ok::<(), liblinear::Error>(())
    /// ```
    pub fn predict_probability(
        &self,
        model: &Model,
        problem: &Problem,
    ) -> Result<Vec<Vec<f64>>, Error> {
        if model.labels.as_ref() != Some(&self.labels) || model.columns() != self.slopes.len() {
            return Err(Error::input(
                0,
                "The model has other classes than the calibration. Calibrate with the data and the solver of the model.",
            ));
        }
        let mut rows = model.decision_values(problem)?;
        for row in &mut rows {
            for (value, (slope, offset)) in
                row.iter_mut().zip(self.slopes.iter().zip(&self.offsets))
            {
                *value = *value * slope + offset;
                if !value.is_finite() {
                    return Err(Error::input(
                        0,
                        "A score is not finite. Scale the features or the weights.",
                    ));
                }
            }
            if let [exponent] = row.as_slice() {
                let exponent = *exponent;
                *row = vec![curve(exponent), curve(-exponent)];
            } else {
                share(row);
            }
        }
        Ok(rows)
    }
}

/// `sigmoid_predict`: 1 / (1 + exp(x)) without a loss of digits.
fn curve(exponent: f64) -> f64 {
    if exponent >= 0.0 {
        (-exponent).exp() / (1.0 + (-exponent).exp())
    } else {
        1.0 / (1.0 + exponent.exp())
    }
}

/// Divide the curves of one row by their sum.
///
/// The logarithms keep the true ratios of very small values.
fn share(exponents: &mut [f64]) {
    for value in exponents.iter_mut() {
        *value = -(value.max(0.0) + (-value.abs()).exp().ln_1p());
    }
    let largest = exponents.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.0;
    for value in exponents.iter_mut() {
        *value = (*value - largest).exp();
        sum += *value;
    }
    for value in exponents {
        *value /= sum;
    }
}

/// Fit probabilities for a classifier with cross-validation.
///
/// Each of `folds` groups of rows gets scores from a model that was trained
/// without it. The rows of each class are spread over the groups, so every
/// model knows every class. Then one logistic curve is fitted to the scores of
/// each column. Use the result with the model that [`train`](crate::train())
/// makes from the same data and parameter.
///
/// The result has the same bits for any number of threads. Each fold starts the
/// random stream at seed 1, as `train` does.
///
/// LIBLINEAR has no such call. The fit is the one of LIBSVM for two classes.
///
/// # Errors
///
/// Returns an error for a regression or one-class solver, for fewer than two
/// folds or two classes, and for a class with a single row.
/// Returns the same input errors as [`train`](crate::train()).
///
/// ```
/// use liblinear::{Parameter, SolverType, calibrate, parse_libsvm};
/// let data = parse_libsvm("+1 1:3\n-1 1:-2\n+1 1:-1\n-1 1:1\n+1 1:2\n-1 1:-3\n", 1.0)?;
/// let parameter = Parameter::new(SolverType::L2rL1lossSvcDual);
/// let threads = std::thread::available_parallelism()?;
/// let calibration = calibrate(&data, &parameter, 3, threads)?;
/// assert_eq!(calibration.slopes().len(), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn calibrate(
    problem: &Problem,
    parameter: &Parameter,
    folds: usize,
    threads: NonZeroUsize,
) -> Result<Calibration, Error> {
    let solver = parameter.solver_type;
    if solver.is_regression() || solver == SolverType::OneclassSvm {
        return Err(Error::input(
            0,
            "Use a classification solver, 0 to 7, for the calibration.",
        ));
    }
    validate(problem, parameter)?;
    if folds < 2 {
        return Err(Error::input(0, "Use at least two folds."));
    }
    let rows: Vec<_> = problem.rows.iter().map(Vec::as_slice).collect();
    let (labels, classes) = group_classes(&whole(problem, &rows))?;
    if labels.len() < 2 || classes.iter().any(|class| class.len() < 2) {
        return Err(Error::input(
            0,
            "The calibration needs at least two classes with two rows each.",
        ));
    }
    let groups = spread(&classes, folds.min(rows.len()))?;
    let shared = labels.len() == 2 && solver != SolverType::McsvmCs;
    let columns = if shared { 1 } else { labels.len() };
    let scores = in_order(threads, groups.len(), |i| {
        let outside = || Error::index(i, groups.len());
        let (before, rest) = groups.split_at_checked(i).ok_or_else(outside)?;
        let (held_out, after) = rest.split_first().ok_or_else(outside)?;
        let (before, after) = (before.concat(), after.concat());
        let fold = Fold {
            problem,
            row_weights: None,
            before: &before,
            held_out,
            after: &after,
        };
        let mut stream = GlibcRand::new(1)?;
        let model = fold.fit(parameter, &mut || stream.next_u31())?;
        in_label_order(&model, fold.scores(&model)?, &labels)
    })?;
    let order: Vec<usize> = groups.concat();
    let scores: Vec<Vec<f64>> = scores.concat();
    let (mut slopes, mut offsets) = (Vec::new(), Vec::new());
    for (column, &label) in labels.iter().enumerate().take(columns) {
        let mut points = Vec::with_capacity(order.len());
        for (&row, values) in order.iter().zip(&scores) {
            let score = *values
                .get(column)
                .ok_or_else(|| Error::index(column, values.len()))?;
            let own = problem
                .labels
                .get(row)
                .ok_or_else(|| Error::index(row, problem.labels.len()))?;
            points.push((score, own.to_bits() == f64::from(label).to_bits()));
        }
        let (slope, offset) = fit_curve(&points);
        slopes.push(slope);
        offsets.push(offset);
    }
    Calibration::new(labels, slopes, offsets)
}

/// Deal the shuffled rows of each class to the folds in turn.
///
/// A class with two rows or more is then in at least two folds.
fn spread(classes: &[Vec<usize>], folds: usize) -> Result<Vec<Vec<usize>>, Error> {
    let mut stream = GlibcRand::new(1)?;
    let mut groups = vec![Vec::new(); folds];
    let mut turn = (0..folds).cycle();
    for class in classes {
        for place in random_order(class.len(), folds, &mut stream)? {
            let row = class
                .get(place)
                .ok_or_else(|| Error::index(place, class.len()))?;
            let fold = turn.next().ok_or_else(Error::overflow)?;
            groups
                .get_mut(fold)
                .ok_or_else(|| Error::index(fold, folds))?
                .push(*row);
        }
    }
    Ok(groups)
}

/// Put the score columns of a fold in the label order of the whole problem.
///
/// The first rows of a fold decide the order of its labels. Rows of the first
/// class always come first, so two classes keep their order.
fn in_label_order(
    model: &Model,
    mut scores: Vec<Vec<f64>>,
    labels: &[i32],
) -> Result<Vec<Vec<f64>>, Error> {
    let own = model.labels.as_deref().unwrap_or_default();
    if own == labels {
        return Ok(scores);
    }
    let places = labels
        .iter()
        .map(|label| own.iter().position(|other| other == label))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| Error::index(own.len(), labels.len()))?;
    for row in &mut scores {
        *row = places
            .iter()
            .map(|&place| row.get(place).copied())
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| Error::index(labels.len(), row.len()))?;
    }
    Ok(scores)
}

/// `sigmoid_train` of LIBSVM: fit the slope and the offset of one curve.
///
/// Each point is a score and whether its row has the label of the curve. The
/// order of the sums and the limits are the ones of the C source.
fn fit_curve(points: &[(f64, bool)]) -> (f64, f64) {
    let (mut inside, mut outside) = (0.0, 0.0);
    for &(_, own) in points {
        if own {
            inside += 1.0;
        } else {
            outside += 1.0;
        }
    }
    let high = (inside + 1.0) / (inside + 2.0);
    let low = 1.0 / (outside + 2.0);
    let target = |own: bool| if own { high } else { low };
    let loss = |slope: f64, offset: f64| {
        let mut sum = 0.0;
        for &(score, own) in points {
            let x = score * slope + offset;
            sum += if x >= 0.0 {
                target(own) * x + (1.0 + (-x).exp()).ln()
            } else {
                (target(own) - 1.0) * x + (1.0 + x.exp()).ln()
            };
        }
        sum
    };
    let (mut slope, mut offset) = (0.0, ((outside + 1.0) / (inside + 1.0)).ln());
    let mut value = loss(slope, offset);
    for _ in 0..100 {
        // The small start values keep the matrix positive definite.
        let (mut h11, mut h22) = (1e-12, 1e-12);
        let (mut h21, mut g1, mut g2) = (0.0, 0.0, 0.0);
        for &(score, own) in points {
            let x = score * slope + offset;
            let (p, q) = if x >= 0.0 {
                ((-x).exp() / (1.0 + (-x).exp()), 1.0 / (1.0 + (-x).exp()))
            } else {
                (1.0 / (1.0 + x.exp()), x.exp() / (1.0 + x.exp()))
            };
            let d2 = p * q;
            h11 += score * score * d2;
            h22 += d2;
            h21 += score * d2;
            let d1 = target(own) - p;
            g1 += score * d1;
            g2 += d1;
        }
        if g1.abs() < 1e-5 && g2.abs() < 1e-5 {
            break;
        }
        let det = h11 * h22 - h21 * h21;
        let slope_step = -(h22 * g1 - h21 * g2) / det;
        let offset_step = -(-h21 * g1 + h11 * g2) / det;
        let descent = g1 * slope_step + g2 * offset_step;
        let mut size = 1.0;
        let mut moved = false;
        while size >= 1e-10 {
            let new_slope = slope + size * slope_step;
            let new_offset = offset + size * offset_step;
            let new_value = loss(new_slope, new_offset);
            if new_value < value + 0.0001 * size * descent {
                (slope, offset, value) = (new_slope, new_offset, new_value);
                moved = true;
                break;
            }
            size /= 2.0;
        }
        if !moved {
            break;
        }
    }
    (slope, offset)
}

#[cfg(test)]
mod tests {
    use super::{curve, fit_curve};

    #[test]
    fn far_scores_give_a_probability() {
        for (exponent, expected) in [(-1000.0, 1.0), (0.0, 0.5), (1000.0, 0.0)] {
            assert_eq!(curve(exponent), expected);
        }
        // 1 - p loses this value.
        assert!((curve(100.0) / (-100.0_f64).exp() - 1.0).abs() < 1e-12);
    }

    #[test]
    #[expect(clippy::unwrap_used, reason = "The test reads a saved table")]
    fn curves_have_the_bits_of_c() {
        let table = include_str!("../tests/fixtures/sigmoid_table.json");
        let table: Vec<serde_json::Value> = serde_json::from_str(table).unwrap();
        assert_eq!(table.len(), 200);
        for (i, entry) in table.iter().enumerate() {
            let list = |key| entry.get(key).unwrap().as_array().unwrap();
            let number = |key| entry.get(key).unwrap().as_f64().unwrap();
            let own = list("own").iter().map(|flag| flag.as_u64() == Some(1));
            let points: Vec<_> = list("scores")
                .iter()
                .map(|score| score.as_f64().unwrap())
                .zip(own)
                .collect();
            let (slope, offset) = fit_curve(&points);
            assert_eq!(slope.to_bits(), number("slope").to_bits(), "curve {i}");
            assert_eq!(offset.to_bits(), number("offset").to_bits(), "curve {i}");
        }
    }
}
