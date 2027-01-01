// SPDX-License-Identifier: BSD-3-Clause
//! Fitted model, scores and predictions.
//!
//! ```
//! use liblinear::{Feature, Parameter, Problem, SolverType, train};
//! let parameter = Parameter {
//!     solver_type: SolverType::L2rL2lossSvc,
//!     eps: 0.1,
//!     c: 1.0,
//!     class_weights: Vec::new(),
//!     p: 0.1,
//!     nu: 0.5,
//!     init_sol: None,
//!     regularize_bias: true,
//!     w_recalc: false,
//! };
//! let problem = Problem {
//!     solvers: vec![SolverType::L2rL2lossSvc],
//!     parameter: parameter.clone(),
//!     nr_feature: 1,
//!     bias: -1.0,
//!     labels: vec![1.0],
//!     rows: vec![vec![Feature { index: 1, value: 1.0 }]],
//! };
//! let model = train(&problem, &parameter)?;
//! assert_eq!(model.nr_feature, 1);
//! # Ok::<(), liblinear::Error>(())
//! ```

use crate::{Error, Feature, Parameter, Problem, SolverType, l2r_l2_svc::at};

/// A fitted model and its outputs for the input rows.
///
/// Weights use feature order, then class order. The last feature holds the
/// bias weight when bias is nonnegative. See `CONTRACT.md` for array sizes.
///
/// ```
/// use liblinear::{Feature, Parameter, Problem, SolverType, train};
/// let parameter = Parameter {
///     solver_type: SolverType::L2rL2lossSvc,
///     eps: 0.1,
///     c: 1.0,
///     class_weights: Vec::new(),
///     p: 0.1,
///     nu: 0.5,
///     init_sol: None,
///     regularize_bias: true,
///     w_recalc: false,
/// };
/// let problem = Problem {
///     solvers: vec![SolverType::L2rL2lossSvc],
///     parameter: parameter.clone(),
///     nr_feature: 1,
///     bias: -1.0,
///     labels: vec![1.0],
///     rows: vec![vec![Feature { index: 1, value: 1.0 }]],
/// };
/// let model = train(&problem, &parameter)?;
/// assert_eq!(model.weights.len(), 1);
/// # Ok::<(), liblinear::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    /// Holds the solver number, C and eps saved in each result.
    ///
    /// ```
    /// # use liblinear::{Feature, Parameter, Problem, SolverType, train};
    /// # let parameter = Parameter { solver_type: SolverType::L2rL2lossSvc, eps: 0.1, c: 1.0, class_weights: Vec::new(), p: 0.1, nu: 0.5, init_sol: None, regularize_bias: true, w_recalc: false };
    /// # let problem = Problem { solvers: vec![SolverType::L2rL2lossSvc], parameter: parameter.clone(), nr_feature: 1, bias: -1.0, labels: vec![1.0], rows: vec![vec![Feature { index: 1, value: 1.0 }]] };
    /// # let model = train(&problem, &parameter)?;
    /// assert_eq!(model.parameter.c.to_bits(), 1.0_f64.to_bits());
    /// # Ok::<(), liblinear::Error>(())
    /// ```
    pub parameter: Parameter,
    /// Class count. Regression and one-class models use 2.
    ///
    /// ```
    /// # use liblinear::{Feature, Parameter, Problem, SolverType, train};
    /// # let parameter = Parameter { solver_type: SolverType::L2rL2lossSvc, eps: 0.1, c: 1.0, class_weights: Vec::new(), p: 0.1, nu: 0.5, init_sol: None, regularize_bias: true, w_recalc: false };
    /// # let problem = Problem { solvers: vec![SolverType::L2rL2lossSvc], parameter: parameter.clone(), nr_feature: 1, bias: -1.0, labels: vec![1.0], rows: vec![vec![Feature { index: 1, value: 1.0 }]] };
    /// # let model = train(&problem, &parameter)?;
    /// assert_eq!(model.nr_class, 1);
    /// # Ok::<(), liblinear::Error>(())
    /// ```
    pub nr_class: usize,
    /// Feature count before the bias feature.
    ///
    /// ```
    /// # use liblinear::{Feature, Parameter, Problem, SolverType, train};
    /// # let parameter = Parameter { solver_type: SolverType::L2rL2lossSvc, eps: 0.1, c: 1.0, class_weights: Vec::new(), p: 0.1, nu: 0.5, init_sol: None, regularize_bias: true, w_recalc: false };
    /// # let problem = Problem { solvers: vec![SolverType::L2rL2lossSvc], parameter: parameter.clone(), nr_feature: 1, bias: -1.0, labels: vec![1.0], rows: vec![vec![Feature { index: 1, value: 1.0 }]] };
    /// # let model = train(&problem, &parameter)?;
    /// assert_eq!(model.nr_feature, 1);
    /// # Ok::<(), liblinear::Error>(())
    /// ```
    pub nr_feature: usize,
    /// Copy of the input bias.
    ///
    /// ```
    /// # use liblinear::{Feature, Parameter, Problem, SolverType, train};
    /// # let parameter = Parameter { solver_type: SolverType::L2rL2lossSvc, eps: 0.1, c: 1.0, class_weights: Vec::new(), p: 0.1, nu: 0.5, init_sol: None, regularize_bias: true, w_recalc: false };
    /// # let problem = Problem { solvers: vec![SolverType::L2rL2lossSvc], parameter: parameter.clone(), nr_feature: 1, bias: -1.0, labels: vec![1.0], rows: vec![vec![Feature { index: 1, value: 1.0 }]] };
    /// # let model = train(&problem, &parameter)?;
    /// assert!(model.bias < 0.0);
    /// # Ok::<(), liblinear::Error>(())
    /// ```
    pub bias: f64,
    /// Set only for solver 21.
    ///
    /// ```
    /// # use liblinear::{Feature, Parameter, Problem, SolverType, train};
    /// # let parameter = Parameter { solver_type: SolverType::L2rL2lossSvc, eps: 0.1, c: 1.0, class_weights: Vec::new(), p: 0.1, nu: 0.5, init_sol: None, regularize_bias: true, w_recalc: false };
    /// # let problem = Problem { solvers: vec![SolverType::L2rL2lossSvc], parameter: parameter.clone(), nr_feature: 1, bias: -1.0, labels: vec![1.0], rows: vec![vec![Feature { index: 1, value: 1.0 }]] };
    /// # let model = train(&problem, &parameter)?;
    /// assert!(model.rho.is_none());
    /// # Ok::<(), liblinear::Error>(())
    /// ```
    pub rho: Option<f64>,
    /// None for regression and one-class models.
    ///
    /// ```
    /// # use liblinear::{Feature, Parameter, Problem, SolverType, train};
    /// # let parameter = Parameter { solver_type: SolverType::L2rL2lossSvc, eps: 0.1, c: 1.0, class_weights: Vec::new(), p: 0.1, nu: 0.5, init_sol: None, regularize_bias: true, w_recalc: false };
    /// # let problem = Problem { solvers: vec![SolverType::L2rL2lossSvc], parameter: parameter.clone(), nr_feature: 1, bias: -1.0, labels: vec![1.0], rows: vec![vec![Feature { index: 1, value: 1.0 }]] };
    /// # let model = train(&problem, &parameter)?;
    /// assert_eq!(model.labels.as_deref(), Some(&[1][..]));
    /// # Ok::<(), liblinear::Error>(())
    /// ```
    pub labels: Option<Vec<i32>>,
    /// Weights in feature order, then class order.
    ///
    /// ```
    /// # use liblinear::{Feature, Parameter, Problem, SolverType, train};
    /// # let parameter = Parameter { solver_type: SolverType::L2rL2lossSvc, eps: 0.1, c: 1.0, class_weights: Vec::new(), p: 0.1, nu: 0.5, init_sol: None, regularize_bias: true, w_recalc: false };
    /// # let problem = Problem { solvers: vec![SolverType::L2rL2lossSvc], parameter: parameter.clone(), nr_feature: 1, bias: -1.0, labels: vec![1.0], rows: vec![vec![Feature { index: 1, value: 1.0 }]] };
    /// # let model = train(&problem, &parameter)?;
    /// assert_eq!(model.weights.len(), 1);
    /// # Ok::<(), liblinear::Error>(())
    /// ```
    pub weights: Vec<f64>,
    /// One score row for each input row.
    ///
    /// ```
    /// # use liblinear::{Feature, Parameter, Problem, SolverType, train};
    /// # let parameter = Parameter { solver_type: SolverType::L2rL2lossSvc, eps: 0.1, c: 1.0, class_weights: Vec::new(), p: 0.1, nu: 0.5, init_sol: None, regularize_bias: true, w_recalc: false };
    /// # let problem = Problem { solvers: vec![SolverType::L2rL2lossSvc], parameter: parameter.clone(), nr_feature: 1, bias: -1.0, labels: vec![1.0], rows: vec![vec![Feature { index: 1, value: 1.0 }]] };
    /// # let model = train(&problem, &parameter)?;
    /// assert_eq!(model.decision_values.len(), 1);
    /// # Ok::<(), liblinear::Error>(())
    /// ```
    pub decision_values: Vec<Vec<f64>>,
    /// One label or target for each input row.
    ///
    /// ```
    /// # use liblinear::{Feature, Parameter, Problem, SolverType, train};
    /// # let parameter = Parameter { solver_type: SolverType::L2rL2lossSvc, eps: 0.1, c: 1.0, class_weights: Vec::new(), p: 0.1, nu: 0.5, init_sol: None, regularize_bias: true, w_recalc: false };
    /// # let problem = Problem { solvers: vec![SolverType::L2rL2lossSvc], parameter: parameter.clone(), nr_feature: 1, bias: -1.0, labels: vec![1.0], rows: vec![vec![Feature { index: 1, value: 1.0 }]] };
    /// # let model = train(&problem, &parameter)?;
    /// assert_eq!(model.predictions.len(), 1);
    /// # Ok::<(), liblinear::Error>(())
    /// ```
    pub predictions: Vec<f64>,
}

impl Model {
    /// Return one score row for each input row.
    ///
    /// Scores use feature order, then class order.
    /// The caller supplies the bias feature when the model uses bias.
    /// The scorer leaves out a feature index above the model size.
    ///
    /// # Errors
    ///
    /// Returns an error when a one-class model has no rho.
    /// Returns an error when a feature index is zero.
    /// Returns an error when the weight vector does not hold that feature.
    /// Returns an error when the feature count overflows.
    /// Returns [`Error::Overflow`] when the scores of one row do not fit in memory.
    ///
    /// ```
    /// use liblinear::{Feature, Parameter, Problem, SolverType, train};
    /// let parameter = Parameter {
    ///     solver_type: SolverType::L2rL2lossSvc,
    ///     eps: 0.1,
    ///     c: 1.0,
    ///     class_weights: Vec::new(),
    ///     p: 0.1,
    ///     nu: 0.5,
    ///     init_sol: None,
    ///     regularize_bias: true,
    ///     w_recalc: false,
    /// };
    /// let problem = Problem {
    ///     solvers: vec![SolverType::L2rL2lossSvc],
    ///     parameter: parameter.clone(),
    ///     nr_feature: 1,
    ///     bias: -1.0,
    ///     labels: vec![1.0],
    ///     rows: vec![vec![Feature { index: 1, value: 1.0 }]],
    /// };
    /// let model = train(&problem, &parameter)?;
    /// assert_eq!(model.decision_values(&problem)?.len(), 1);
    /// # Ok::<(), liblinear::Error>(())
    /// ```
    pub fn decision_values(&self, problem: &Problem) -> Result<Vec<Vec<f64>>, Error> {
        self.scores(problem.rows.iter().map(Vec::as_slice))
    }

    /// Return the number of score columns. Two classes share one column,
    /// except for solver 4.
    pub(crate) fn columns(&self) -> usize {
        if self.nr_class == 2 && self.parameter.solver_type != SolverType::McsvmCs {
            1
        } else {
            self.nr_class
        }
    }

    pub(crate) fn scores<'a>(
        &self,
        rows: impl ExactSizeIterator<Item = &'a [Feature]>,
    ) -> Result<Vec<Vec<f64>>, Error> {
        let mut result = Vec::with_capacity(rows.len());
        self.each_row_of_scores(rows, |values| {
            result.push(values.to_vec());
            Ok(())
        })?;
        Ok(result)
    }

    /// Call `use_row` with the scores of each row. All rows share one buffer.
    fn each_row_of_scores<'a>(
        &self,
        rows: impl Iterator<Item = &'a [Feature]>,
        mut use_row: impl FnMut(&[f64]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let n = self
            .nr_feature
            .checked_add(usize::from(self.bias >= 0.0))
            .ok_or_else(Error::overflow)?;
        let columns = self.columns();
        let rho = if self.parameter.solver_type == SolverType::OneclassSvm {
            Some(self.rho.ok_or(Error::MissingRho)?)
        } else {
            None
        };
        // One length check covers every feature row below.
        let width = n.checked_mul(columns).ok_or_else(Error::overflow)?;
        let weights = self
            .weights
            .get(..width)
            .ok_or_else(|| Error::range(width, self.weights.len()))?;
        let mut rows = rows.peekable();
        if rows.peek().is_none() {
            return Ok(());
        }
        // A model without features needs no weights, so `columns` can be any number here.
        let mut values = Vec::new();
        values
            .try_reserve_exact(columns)
            .map_err(|_| Error::overflow())?;
        values.resize(columns, 0.0);
        for row in rows {
            values.fill(0.0);
            if columns != 0 {
                for feature in row {
                    if feature.index == 0 {
                        return Err(Error::input(
                            0,
                            "Feature index 0 is not valid. Start feature indices at 1.",
                        ));
                    }
                    if feature.index <= n {
                        let start = feature.index.wrapping_sub(1).wrapping_mul(columns);
                        let end = start.wrapping_add(columns);
                        #[expect(
                            clippy::indexing_slicing,
                            reason = "decision_values checks that weights holds n times columns entries and the feature index is in 1..=n"
                        )]
                        let row_weights = &weights[start..end];
                        for (value, &weight) in values.iter_mut().zip(row_weights) {
                            *value += weight * feature.value;
                        }
                    }
                }
            }
            if let Some(rho) = rho {
                let length = values.len();
                let score = values.first_mut().ok_or_else(|| Error::index(0, length))?;
                *score -= rho;
            }
            use_row(&values)?;
        }
        Ok(())
    }

    /// Return one label or target per row from a model made by `train`.
    ///
    /// A tie selects the first class.
    /// A binary score of zero selects the second class.
    ///
    /// # Errors
    ///
    /// Returns an error when a one-class model has no rho.
    /// Returns an error when a classification model has no labels.
    /// Returns an error when a score or a label index is outside its array.
    /// Returns [`Error::Overflow`] when the scores of one row do not fit in memory.
    ///
    /// ```
    /// use liblinear::{Feature, Parameter, Problem, SolverType, train};
    /// let parameter = Parameter {
    ///     solver_type: SolverType::L2rL2lossSvc,
    ///     eps: 0.1,
    ///     c: 1.0,
    ///     class_weights: Vec::new(),
    ///     p: 0.1,
    ///     nu: 0.5,
    ///     init_sol: None,
    ///     regularize_bias: true,
    ///     w_recalc: false,
    /// };
    /// let problem = Problem {
    ///     solvers: vec![SolverType::L2rL2lossSvc],
    ///     parameter: parameter.clone(),
    ///     nr_feature: 1,
    ///     bias: -1.0,
    ///     labels: vec![1.0],
    ///     rows: vec![vec![Feature { index: 1, value: 1.0 }]],
    /// };
    /// let model = train(&problem, &parameter)?;
    /// assert_eq!(model.predict(&problem)?.len(), 1);
    /// # Ok::<(), liblinear::Error>(())
    /// ```
    pub fn predict(&self, problem: &Problem) -> Result<Vec<f64>, Error> {
        self.predict_rows(problem.rows.iter().map(Vec::as_slice))
    }

    pub(crate) fn predict_rows<'a>(
        &self,
        rows: impl ExactSizeIterator<Item = &'a [Feature]>,
    ) -> Result<Vec<f64>, Error> {
        let kind = self.parameter.solver_type;
        if self.labels.is_none() && !kind.is_regression() && kind != SolverType::OneclassSvm {
            return Err(Error::MissingLabels);
        }
        let mut predictions = Vec::with_capacity(rows.len());
        self.each_row_of_scores(rows, |values| {
            predictions.push(self.prediction(values)?);
            Ok(())
        })?;
        Ok(predictions)
    }

    /// Return the prediction for each row of scores from `decision_values`.
    pub(crate) fn predict_scores(&self, scores: &[Vec<f64>]) -> Result<Vec<f64>, Error> {
        scores.iter().map(|row| self.prediction(row)).collect()
    }

    /// Return the prediction for the scores of one row.
    #[expect(
        clippy::bool_to_int_with_if,
        reason = "The C branch also selects class 1 for NaN"
    )]
    fn prediction(&self, values: &[f64]) -> Result<f64, Error> {
        let mut best_score = first_score(values)?;
        if self.parameter.solver_type.is_regression() {
            return Ok(best_score);
        }
        if self.parameter.solver_type == SolverType::OneclassSvm {
            return Ok(if best_score > 0.0 { 1.0 } else { -1.0 });
        }
        let labels = self.labels.as_ref().ok_or(Error::MissingLabels)?;
        let class = if self.nr_class == 2 {
            if best_score > 0.0 { 0 } else { 1 }
        } else {
            let mut best = 0usize;
            for class in 1..self.nr_class {
                let score = *at(values, class)?;
                if score > best_score {
                    best = class;
                    best_score = score;
                }
            }
            best
        };
        at(labels, class).map(|&label| f64::from(label))
    }

    /// Return one probability per class for each input row.
    ///
    /// Classes follow the order of `labels`. Each row adds up to 1.
    /// Only the logistic regression solvers 0, 6 and 7 give probabilities.
    /// Unless the model has two classes, the values are the scaled
    /// one-class-against-rest probabilities, as in C `predict_probability`. If all
    /// of them are too small for a number, C returns NaN. This method returns
    /// their true ratios.
    ///
    /// # Errors
    ///
    /// Returns an error for a model of another solver.
    /// Returns an error if a model with one label, or with more than two, gives
    /// minus infinity for all scores of a row, because the ratios are then unknown.
    /// Returns the same row errors as [`Model::decision_values`].
    ///
    /// ```
    /// use liblinear::{Parameter, SolverType, parse_libsvm, train};
    /// let data = parse_libsvm("+1 1:1\n-1 1:-1\n", -1.0)?;
    /// let model = train(&data, &Parameter::new(SolverType::L2rLr))?;
    /// let probabilities = model.predict_probability(&data)?;
    /// assert!(probabilities[0][0] > 0.5);
    /// assert!((probabilities[0][0] + probabilities[0][1] - 1.0).abs() < 1e-15);
    /// # Ok::<(), liblinear::Error>(())
    /// ```
    pub fn predict_probability(&self, problem: &Problem) -> Result<Vec<Vec<f64>>, Error> {
        if !self.parameter.solver_type.has_probability() {
            return Err(Error::NoProbability);
        }
        let mut result = self.decision_values(problem)?;
        for values in &mut result {
            let scores = if self.nr_class == 2 {
                Vec::new()
            } else {
                values.clone()
            };
            for value in values.iter_mut() {
                *value = 1.0 / (1.0 + (-*value).exp());
            }
            if self.nr_class == 2 {
                let first = first_score(values)?;
                values.push(1.0 - first);
            } else {
                let mut sum = add_up(values);
                if sum == 0.0 {
                    // Far below zero, the logistic function is the exponential.
                    // The largest score as unit keeps one value at 1.
                    let largest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    if largest == f64::NEG_INFINITY {
                        return Err(Error::input(
                            0,
                            "All scores of a row are minus infinity. Scale the features or the weights.",
                        ));
                    }
                    for (value, score) in values.iter_mut().zip(&scores) {
                        *value = (score - largest).exp();
                    }
                    sum = add_up(values);
                }
                for value in values {
                    *value /= sum;
                }
            }
        }
        Ok(result)
    }

    /// Return the weight of one feature in the score of one class.
    ///
    /// `feature` starts at 1. `class` is a position in `labels`.
    /// The second class of a two-class model has the weights of the first
    /// class with the other sign. Regression and one-class models have one
    /// set of weights, for each `class`.
    /// Returns `None` for a feature or a class that the model does not have.
    ///
    /// ```
    /// use liblinear::{Parameter, SolverType, parse_libsvm, train};
    /// let data = parse_libsvm("+1 1:1\n-1 1:-1\n", -1.0)?;
    /// let model = train(&data, &Parameter::new(SolverType::L2rLr))?;
    /// assert_eq!(model.coefficient(1, 0), Some(model.weights[0]));
    /// assert_eq!(model.coefficient(1, 1), Some(-model.weights[0]));
    /// assert_eq!(model.coefficient(2, 0), None);
    /// # Ok::<(), liblinear::Error>(())
    /// ```
    #[must_use]
    pub fn coefficient(&self, feature: usize, class: usize) -> Option<f64> {
        if feature > self.nr_feature {
            return None;
        }
        self.weight(feature.checked_sub(1)?, class)
    }

    /// Return the constant part of the score of one class.
    ///
    /// This is the bias times its weight, or zero without a bias.
    /// Returns `None` for a one-class model, which has `rho` instead, and for
    /// a class that the model does not have.
    ///
    /// ```
    /// use liblinear::{Parameter, SolverType, parse_libsvm, train};
    /// let data = parse_libsvm("+1 1:1\n-1 1:-1\n", -1.0)?;
    /// let model = train(&data, &Parameter::new(SolverType::L2rLr))?;
    /// assert_eq!(model.intercept(0), Some(0.0));
    /// # Ok::<(), liblinear::Error>(())
    /// ```
    #[must_use]
    pub fn intercept(&self, class: usize) -> Option<f64> {
        let solver = self.parameter.solver_type;
        if solver == SolverType::OneclassSvm || !solver.is_regression() && class >= self.nr_class {
            return None;
        }
        if self.bias > 0.0 {
            return Some(self.bias * self.weight(self.nr_feature, class)?);
        }
        Some(0.0)
    }

    fn weight(&self, index: usize, class: usize) -> Option<f64> {
        let solver = self.parameter.solver_type;
        if solver.is_regression() || solver == SolverType::OneclassSvm {
            return self.weights.get(index).copied();
        }
        if class >= self.nr_class {
            return None;
        }
        let columns = self.columns();
        if columns == 1 {
            let value = self.weights.get(index).copied()?;
            return Some(if class == 0 { value } else { -value });
        }
        let start = index.checked_mul(columns)?;
        self.weights.get(start.checked_add(class)?).copied()
    }
}

// C adds from the first value to the last.
fn add_up(values: &[f64]) -> f64 {
    let mut sum = 0.0;
    for &value in values {
        sum += value;
    }
    sum
}

fn first_score(values: &[f64]) -> Result<f64, Error> {
    values
        .first()
        .copied()
        .ok_or_else(|| Error::index(0, values.len()))
}

#[cfg(kani)]
mod kani_proofs {
    use crate::{Feature, Parameter, Problem, SolverType};

    fn base_parameter(solver: SolverType) -> Parameter {
        Parameter {
            solver_type: solver,
            eps: 0.1,
            c: 1.0,
            class_weights: Vec::new(),
            p: 0.1,
            nu: 0.5,
            init_sol: None,
            regularize_bias: true,
            w_recalc: false,
        }
    }

    fn bare_model(nr_feature: usize, nr_class: usize, weights: Vec<f64>) -> super::Model {
        super::Model {
            parameter: base_parameter(SolverType::McsvmCs),
            nr_class,
            nr_feature,
            bias: -1.0,
            rho: None,
            labels: None,
            weights,
            decision_values: Vec::new(),
            predictions: Vec::new(),
        }
    }

    fn bare_problem(rows: Vec<Vec<Feature>>) -> Problem {
        let n = rows.len();
        Problem {
            solvers: vec![SolverType::McsvmCs],
            parameter: base_parameter(SolverType::McsvmCs),
            nr_feature: 1,
            bias: -1.0,
            labels: vec![1.0; n],
            rows,
        }
    }

    fn zeros(width: usize) -> Vec<f64> {
        let mut weights = Vec::new();
        let mut i = 0usize;
        while i < width {
            weights.push(0.0);
            i = match i.checked_add(1) {
                Some(next) => next,
                None => break,
            };
        }
        weights
    }

    // Empty rows stop before the feature loop. The product check still runs.
    // Solver 4 uses one column per class.
    #[kani::proof]
    #[kani::unwind(4)]
    fn prove_weight_product_errors_on_overflow() {
        let nr_feature: usize = kani::any();
        let nr_class: usize = kani::any();
        let model = bare_model(nr_feature, nr_class, Vec::new());
        let got = model.decision_values(&bare_problem(Vec::new()));
        match nr_feature.checked_mul(nr_class) {
            None => assert!(got.is_err()),
            Some(0) => assert!(got.is_ok()),
            Some(_) => assert!(got.is_err()),
        }
    }

    // These are the index expressions in `decision_values`.
    // A product that fits keeps the slice inside it.
    // With a symbolic column count the solver does not finish on the CI
    // runner (40 min at 64 bits, over 20 min at 16 bits), so CI proves the
    // fixed column counts below instead. Run this one with `--cfg kani_slow`.
    #[cfg(kani_slow)]
    #[kani::proof]
    #[kani::unwind(2)]
    fn prove_weight_slice_stays_inside() {
        let n: usize = kani::any();
        let columns: usize = kani::any();
        let index: usize = kani::any();
        kani::assume(index >= 1);
        kani::assume(index <= n);
        let Some(width) = n.checked_mul(columns) else {
            return;
        };
        let start = index.wrapping_sub(1).wrapping_mul(columns);
        let end = start.wrapping_add(columns);
        assert_eq!(
            index
                .checked_sub(1)
                .and_then(|base| base.checked_mul(columns)),
            Some(start)
        );
        assert_eq!(
            index
                .checked_sub(1)
                .and_then(|base| base.checked_mul(columns))
                .and_then(|base| base.checked_add(columns)),
            Some(end)
        );
        assert!(start <= end);
        assert!(end <= width);
    }

    // The slice stays inside for any n and index at a fixed column count.
    fn check_slice(columns: usize) {
        let n: usize = kani::any();
        let index: usize = kani::any();
        kani::assume(index >= 1);
        kani::assume(index <= n);
        let Some(width) = n.checked_mul(columns) else {
            return;
        };
        let start = index.wrapping_sub(1).wrapping_mul(columns);
        let end = start.wrapping_add(columns);
        assert_eq!(
            index
                .checked_sub(1)
                .and_then(|base| base.checked_mul(columns)),
            Some(start)
        );
        assert_eq!(
            index
                .checked_sub(1)
                .and_then(|base| base.checked_mul(columns))
                .and_then(|base| base.checked_add(columns)),
            Some(end)
        );
        assert!(start <= end);
        assert!(end <= width);
    }

    #[kani::proof]
    fn prove_weight_slice_stays_inside_1_columns() {
        check_slice(1);
    }

    #[kani::proof]
    fn prove_weight_slice_stays_inside_2_columns() {
        check_slice(2);
    }

    #[kani::proof]
    fn prove_weight_slice_stays_inside_3_columns() {
        check_slice(3);
    }

    #[kani::proof]
    fn prove_weight_slice_stays_inside_4_columns() {
        check_slice(4);
    }

    #[kani::proof]
    fn prove_weight_slice_stays_inside_5_columns() {
        check_slice(5);
    }

    #[kani::proof]
    fn prove_weight_slice_stays_inside_6_columns() {
        check_slice(6);
    }

    #[kani::proof]
    fn prove_weight_slice_stays_inside_7_columns() {
        check_slice(7);
    }

    #[kani::proof]
    fn prove_weight_slice_stays_inside_8_columns() {
        check_slice(8);
    }

    // One row at a fixed shape: any valid index gives decision values.
    // A symbolic shape ran the CI runner out of resources, so each of the
    // nine shapes with 1 to 3 features and 1 to 3 columns has its own proof.
    fn check_decision_values(n: usize, columns: usize) {
        let index: u8 = kani::any();
        kani::assume(index >= 1 && usize::from(index) <= n);
        let model = bare_model(n, columns, zeros(n * columns));
        let row = vec![Feature {
            index: usize::from(index),
            value: 1.0,
        }];
        let got = model.decision_values(&bare_problem(vec![row]));
        assert!(got.is_ok());
    }

    #[kani::proof]
    #[kani::unwind(12)]
    fn prove_decision_values_accepts_an_index_1_by_1() {
        check_decision_values(1, 1);
    }

    #[kani::proof]
    #[kani::unwind(12)]
    fn prove_decision_values_accepts_an_index_1_by_2() {
        check_decision_values(1, 2);
    }

    #[kani::proof]
    #[kani::unwind(12)]
    fn prove_decision_values_accepts_an_index_1_by_3() {
        check_decision_values(1, 3);
    }

    #[kani::proof]
    #[kani::unwind(12)]
    fn prove_decision_values_accepts_an_index_2_by_1() {
        check_decision_values(2, 1);
    }

    #[kani::proof]
    #[kani::unwind(12)]
    fn prove_decision_values_accepts_an_index_2_by_2() {
        check_decision_values(2, 2);
    }

    #[kani::proof]
    #[kani::unwind(12)]
    fn prove_decision_values_accepts_an_index_2_by_3() {
        check_decision_values(2, 3);
    }

    #[kani::proof]
    #[kani::unwind(12)]
    fn prove_decision_values_accepts_an_index_3_by_1() {
        check_decision_values(3, 1);
    }

    #[kani::proof]
    #[kani::unwind(12)]
    fn prove_decision_values_accepts_an_index_3_by_2() {
        check_decision_values(3, 2);
    }

    #[kani::proof]
    #[kani::unwind(12)]
    fn prove_decision_values_accepts_an_index_3_by_3() {
        check_decision_values(3, 3);
    }
}
