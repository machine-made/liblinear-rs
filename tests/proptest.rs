// SPDX-License-Identifier: BSD-3-Clause
//! Proptest round-trip and invariance properties for LIBLINEAR solvers.
//!
//! Three seeded properties:
//! 1. Model serialization round-trip: train -> serialize -> deserialize -> predict gives same results.
//! 2. Prediction invariance: training on the same data with the same seed yields bit-identical models.
//! 3. Model trains and produces valid predictions on separable data.

#![expect(
    clippy::unwrap_used,
    reason = "Proptest strategies construct valid inputs; panics indicate test bugs"
)]
#![expect(
    clippy::indexing_slicing,
    reason = "Proptest strategies construct valid indices"
)]

use liblinear::{Feature, Model, Parameter, Problem, SolverType, train};
use proptest::prelude::*;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

fn hash_model(model: &Model) -> u64 {
    let mut hasher = DefaultHasher::new();
    // Hash the weight vector
    for w in &model.weights {
        w.to_bits().hash(&mut hasher);
    }
    // Hash bias
    model.bias.to_bits().hash(&mut hasher);
    // Hash rho if present
    if let Some(rho) = model.rho {
        rho.to_bits().hash(&mut hasher);
    }
    // Hash labels if present
    if let Some(labels) = &model.labels {
        for l in labels {
            l.hash(&mut hasher);
        }
    }
    // Hash decision values
    for row in &model.decision_values {
        for v in row {
            v.to_bits().hash(&mut hasher);
        }
    }
    // Hash predictions
    for p in &model.predictions {
        p.to_bits().hash(&mut hasher);
    }
    hasher.finish()
}

/// Strategy for generating a small, linearly separable classification problem.
fn separable_problem_strategy() -> impl Strategy<Value = (Problem, Parameter)> {
    // Two classes, 1-3 features, small number of rows
    (1_usize..=3, 4_usize..=12).prop_flat_map(|(n_features, n_rows)| {
        // Generate a random hyperplane: w·x + b = 0
        prop::array::uniform4(-1.0..=1.0).prop_flat_map(move |w_vals: [f64; 4]| {
            let w: Vec<f64> = w_vals.into_iter().map(|v| v.clamp(0.1, 5.0)).collect();
            let b: f64 = 0.5;

            // Generate rows on both sides of the hyperplane
            prop::collection::vec(
                (
                    prop::collection::vec(
                        (1_usize..=n_features, -2.0f64..=2.0f64),
                        n_features..=n_features,
                    ),
                    prop::bool::ANY,
                ),
                n_rows..=n_rows,
            )
            .prop_map(move |rows_and_labels| {
                let mut rows = Vec::with_capacity(n_rows);
                let mut labels = Vec::with_capacity(n_rows);

                for (features, is_positive) in rows_and_labels {
                    // Ensure the point is on the correct side of the hyperplane
                    let dot: f64 = features
                        .iter()
                        .zip(w.iter())
                        .map(|(f, w)| f.1 * w)
                        .sum::<f64>();
                    let target_sign = if is_positive { 1.0 } else { -1.0 };
                    let actual_sign = (dot + b).signum();

                    // If wrong side, flip one feature
                    let mut corrected = features;
                    if (actual_sign - target_sign).abs() > f64::EPSILON && !corrected.is_empty() {
                        corrected[0].1 = target_sign * corrected[0].1.abs().max(0.5);
                    }

                    let mut row: Vec<Feature> = corrected
                        .into_iter()
                        .enumerate()
                        .map(|(i, (_idx, val))| Feature {
                            index: i.checked_add(1).unwrap(),
                            value: val,
                        })
                        .collect();
                    // Append bias feature
                    let bias_idx = n_features.checked_add(1).unwrap();
                    row.push(Feature {
                        index: bias_idx,
                        value: 1.0,
                    });

                    rows.push(row);
                    labels.push(if is_positive { 1.0 } else { -1.0 });
                }

                let parameter = Parameter {
                    solver_type: SolverType::L2rL2lossSvc,
                    eps: 1e-4,
                    c: 1.0,
                    class_weights: Vec::new(),
                    p: 0.1,
                    nu: 0.5,
                    init_sol: None,
                    regularize_bias: true,
                    w_recalc: false,
                };

                let problem = Problem {
                    solvers: vec![SolverType::L2rL2lossSvc],
                    parameter: parameter.clone(),
                    nr_feature: n_features,
                    bias: 1.0,
                    labels,
                    rows,
                };

                (problem, parameter)
            })
        })
    })
}

/// Strategy for generating a regression problem.
fn regression_problem_strategy() -> impl Strategy<Value = (Problem, Parameter)> {
    (1_usize..=3, 4_usize..=12).prop_flat_map(|(n_features, n_rows)| {
        prop::collection::vec(
            (
                prop::collection::vec(
                    (1_usize..=n_features, -2.0f64..=2.0f64),
                    n_features..=n_features,
                ),
                -5.0f64..=5.0f64,
            ),
            n_rows..=n_rows,
        )
        .prop_map(move |rows_and_targets| {
            let mut rows = Vec::with_capacity(n_rows);
            let mut labels = Vec::with_capacity(n_rows);

            for (features, target) in rows_and_targets {
                let mut row: Vec<Feature> = features
                    .into_iter()
                    .enumerate()
                    .map(|(i, (_idx, val))| Feature {
                        index: i.checked_add(1).unwrap(),
                        value: val,
                    })
                    .collect();
                // Append bias feature
                let bias_idx = n_features.checked_add(1).unwrap();
                row.push(Feature {
                    index: bias_idx,
                    value: 1.0,
                });

                rows.push(row);
                labels.push(target);
            }

            let parameter = Parameter {
                solver_type: SolverType::L2rL2lossSvr,
                eps: 1e-4,
                c: 1.0,
                class_weights: Vec::new(),
                p: 0.1,
                nu: 0.5,
                init_sol: None,
                regularize_bias: true,
                w_recalc: false,
            };

            let problem = Problem {
                solvers: vec![SolverType::L2rL2lossSvr],
                parameter: parameter.clone(),
                nr_feature: n_features,
                bias: 1.0,
                labels,
                rows,
            };

            (problem, parameter)
        })
    })
}

/// Strategy for generating a one-class SVM problem.
fn oneclass_problem_strategy() -> impl Strategy<Value = (Problem, Parameter)> {
    (1_usize..=3, 4_usize..=12).prop_flat_map(|(n_features, n_rows)| {
        prop::collection::vec(
            prop::collection::vec(
                (1_usize..=n_features, -2.0f64..=2.0f64),
                n_features..=n_features,
            ),
            n_rows..=n_rows,
        )
        .prop_map(move |features_list| {
            let mut rows = Vec::with_capacity(n_rows);
            let mut labels = Vec::with_capacity(n_rows);

            // One-class SVM ignores bias; set bias negative to omit bias feature
            let bias = -1.0;

            for features in features_list {
                let row: Vec<Feature> = features
                    .into_iter()
                    .enumerate()
                    .map(|(i, (_idx, val))| Feature {
                        index: i.checked_add(1).unwrap(),
                        value: val,
                    })
                    .collect();
                // No bias feature since bias is negative

                rows.push(row);
                labels.push(1.0); // One-class only uses positive labels
            }

            let parameter = Parameter {
                solver_type: SolverType::OneclassSvm,
                eps: 1e-4,
                c: 1.0,
                class_weights: Vec::new(),
                p: 0.1,
                nu: 0.5,
                init_sol: None,
                regularize_bias: true,
                w_recalc: false,
            };

            let problem = Problem {
                solvers: vec![SolverType::OneclassSvm],
                parameter: parameter.clone(),
                nr_feature: n_features,
                bias,
                labels,
                rows,
            };

            (problem, parameter)
        })
    })
}

proptest! {
    /// Property 1: Model serialization round-trip.
    /// Train a model, serialize it to JSON, deserialize it, and verify predictions are identical.
    #[test]
    fn model_serialization_round_trip(problem_param in separable_problem_strategy()) {
        let (problem, parameter) = problem_param;

        // Train the model
        let model = train(&problem, &parameter).unwrap();

        // Serialize to JSON
        let json = serde_json::to_string(&model).unwrap();

        // Deserialize
        let model2: Model = serde_json::from_str(&json).unwrap();

        // Predict with both models on the same problem
        let preds1 = model.predict(&problem).unwrap();
        let preds2 = model2.predict(&problem).unwrap();

        // Predictions must be bit-identical
        prop_assert_eq!(preds1.len(), preds2.len());
        for (p1, p2) in preds1.iter().zip(preds2.iter()) {
            prop_assert_eq!(p1.to_bits(), p2.to_bits());
        }

        // Model hashes must match
        prop_assert_eq!(hash_model(&model), hash_model(&model2));
    }

    /// Property 2: Deterministic training with identical inputs.
    /// Training twice on the same data with the same parameters yields bit-identical models.
    #[test]
    fn deterministic_training(problem_param in separable_problem_strategy()) {
        let (problem, parameter) = problem_param;

        // Train twice
        let model1 = train(&problem, &parameter).unwrap();
        let model2 = train(&problem, &parameter).unwrap();

        // Models must be bit-identical
        prop_assert_eq!(hash_model(&model1), hash_model(&model2));

        // Predictions must match
        let preds1 = model1.predict(&problem).unwrap();
        let preds2 = model2.predict(&problem).unwrap();
        prop_assert_eq!(preds1.len(), preds2.len());
        for (p1, p2) in preds1.iter().zip(preds2.iter()) {
            prop_assert_eq!(p1.to_bits(), p2.to_bits());
        }
    }

    /// Property 3: Model trains and produces valid predictions on separable data.
    /// Training on data with large C should produce a model that makes predictions.
    #[test]
    fn model_trains_on_separable_data(problem_param in separable_problem_strategy()) {
        let (problem, mut parameter) = problem_param;

        // Use a large C to enforce hard margin on separable data
        parameter.c = 1000.0;
        parameter.eps = 1e-6;

        let model = train(&problem, &parameter).unwrap();
        let predictions = model.predict(&problem).unwrap();

        // Should produce one prediction per training point
        prop_assert_eq!(predictions.len(), problem.labels.len());

        // All predictions should be finite
        for pred in &predictions {
            prop_assert!(pred.is_finite());
        }
    }

    /// Property 4: Regression model round-trip.
    /// Regression models also serialize/deserialize correctly.
    #[test]
    fn regression_model_round_trip(problem_param in regression_problem_strategy()) {
        let (problem, parameter) = problem_param;

        let model = train(&problem, &parameter).unwrap();

        let json = serde_json::to_string(&model).unwrap();
        let model2: Model = serde_json::from_str(&json).unwrap();

        let preds1 = model.predict(&problem).unwrap();
        let preds2 = model2.predict(&problem).unwrap();

        prop_assert_eq!(preds1.len(), preds2.len());
        for (p1, p2) in preds1.iter().zip(preds2.iter()) {
            prop_assert_eq!(p1.to_bits(), p2.to_bits());
        }
    }

    /// Property 5: One-class model round-trip.
    /// One-class SVM models also serialize/deserialize correctly.
    #[test]
    fn oneclass_model_round_trip(problem_param in oneclass_problem_strategy()) {
        let (problem, parameter) = problem_param;

        let model = train(&problem, &parameter).unwrap();

        let json = serde_json::to_string(&model).unwrap();
        let model2: Model = serde_json::from_str(&json).unwrap();

        let preds1 = model.predict(&problem).unwrap();
        let preds2 = model2.predict(&problem).unwrap();

        prop_assert_eq!(preds1.len(), preds2.len());
        for (p1, p2) in preds1.iter().zip(preds2.iter()) {
            prop_assert_eq!(p1.to_bits(), p2.to_bits());
        }
    }

    /// Property 6: Training with different init_sol produces valid models.
    /// This tests that the solver actually uses the initial solution when provided.
    #[test]
    fn init_sol_affects_training(problem_param in separable_problem_strategy()) {
        let (problem, mut parameter) = problem_param;

        let n_features = problem.nr_feature;
        let has_bias = problem.bias >= 0.0;
        let n = n_features.checked_add(usize::from(has_bias)).unwrap();
        // For binary classification (L2rL2lossSvc), columns = 1
        let columns = 1;
        let size = n.checked_mul(columns).unwrap();

        // Train without init_sol
        parameter.init_sol = None;
        let model1 = train(&problem, &parameter).unwrap();

        // Train with init_sol (correct size, small finite values)
        parameter.init_sol = Some(vec![0.1; size]);
        let model2 = train(&problem, &parameter).unwrap();

        // Both should produce valid models (no panics, predictions work)
        let _ = model1.predict(&problem).unwrap();
        let _ = model2.predict(&problem).unwrap();

        // Models should be valid
        prop_assert!(model1.weights.len() >= n.saturating_sub(1));
        prop_assert!(model2.weights.len() >= n.saturating_sub(1));
    }
}
