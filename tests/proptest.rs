// SPDX-License-Identifier: BSD-3-Clause
//! Seeded properties: case and model round trips and solver invariances.

#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    reason = "test code: a panic is a test failure, and all sizes are at most 16"
)]

use std::fmt::Write;

use liblinear::{Feature, Model, Parameter, Problem, SolverType, read_problem, train};
use proptest::{prelude::*, test_runner::RngSeed};

const BINARY: [SolverType; 7] = [
    SolverType::L2rLr,
    SolverType::L2rL2lossSvcDual,
    SolverType::L2rL2lossSvc,
    SolverType::L2rL1lossSvcDual,
    SolverType::L1rL2lossSvc,
    SolverType::L1rLr,
    SolverType::L2rLrDual,
];

/// The binary solvers with an L2 penalty. Their optimum is unique, and they
/// visit rows, not features, in random order.
const BINARY_L2: [SolverType; 5] = [
    SolverType::L2rLr,
    SolverType::L2rL2lossSvcDual,
    SolverType::L2rL2lossSvc,
    SolverType::L2rL1lossSvcDual,
    SolverType::L2rLrDual,
];

const REGRESSION: [SolverType; 3] = [
    SolverType::L2rL2lossSvr,
    SolverType::L2rL2lossSvrDual,
    SolverType::L2rL1lossSvrDual,
];

const BIAS: f64 = 1.0;

/// Feature values (4 to 12 rows of 1 to 3 values) and one number per row.
fn table() -> impl Strategy<Value = (Vec<Vec<f64>>, Vec<f64>)> {
    (1_usize..=3, 4_usize..=12).prop_flat_map(|(width, count)| {
        (
            prop::collection::vec(prop::collection::vec(-2.0_f64..=2.0, width), count),
            prop::collection::vec(-5.0_f64..=5.0, count),
        )
    })
}

fn problem(solver: SolverType, values: &[Vec<f64>], labels: Vec<f64>, bias: f64) -> Problem {
    let width = values[0].len();
    let rows = values
        .iter()
        .map(|row| {
            let mut features: Vec<Feature> = (1..)
                .zip(row)
                .map(|(index, &value)| Feature { index, value })
                .collect();
            if bias >= 0.0 {
                features.push(Feature {
                    index: width + 1,
                    value: bias,
                });
            }
            features
        })
        .collect();
    Problem {
        solvers: vec![solver],
        parameter: Parameter {
            solver_type: solver,
            eps: 0.01,
            c: 1.0,
            class_weights: Vec::new(),
            p: 0.1,
            nu: 0.5,
            init_sol: None,
            regularize_bias: true,
            w_recalc: false,
        },
        nr_feature: width,
        bias,
        labels,
        rows,
    }
}

/// Labels of +1 and -1 by the sign of each number. Both classes occur.
fn two_classes(numbers: &[f64]) -> Vec<f64> {
    let mut labels: Vec<f64> = numbers.iter().map(|n| n.signum()).collect();
    labels[0] = 1.0;
    labels[1] = -1.0;
    labels
}

/// One problem for each solver family.
fn every_solver(values: &[Vec<f64>], numbers: &[f64]) -> Vec<Problem> {
    let classes = two_classes(numbers);
    let mut problems: Vec<Problem> = BINARY
        .iter()
        .chain(&[SolverType::McsvmCs])
        .map(|&solver| problem(solver, values, classes.clone(), BIAS))
        .collect();
    problems.extend(
        REGRESSION
            .iter()
            .map(|&solver| problem(solver, values, numbers.to_vec(), BIAS)),
    );
    problems.push(problem(
        SolverType::OneclassSvm,
        values,
        vec![1.0; numbers.len()],
        -1.0,
    ));
    problems
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn fit(problem: &Problem) -> Model {
    train(problem, &problem.parameter).unwrap()
}

fn case_file(problem: &Problem) -> String {
    let parameter = &problem.parameter;
    let mut text = format!(
        "solvers {}\nC {}\neps {}\nbias {}\np {}\nnu {}\nregularize_bias {}\nweights {}",
        parameter.solver_type as i32,
        parameter.c,
        parameter.eps,
        problem.bias,
        parameter.p,
        parameter.nu,
        u8::from(parameter.regularize_bias),
        parameter.class_weights.len(),
    );
    for (label, weight) in &parameter.class_weights {
        write!(text, " {label} {weight}").unwrap();
    }
    write!(
        text,
        "\nfeatures {}\nrows {}\ndata\n",
        problem.nr_feature,
        problem.rows.len()
    )
    .unwrap();
    for (label, row) in problem.labels.iter().zip(&problem.rows) {
        write!(text, "{label}").unwrap();
        // The reader appends the bias feature itself.
        for feature in row.iter().filter(|f| f.index <= problem.nr_feature) {
            write!(text, " {}:{}", feature.index, feature.value).unwrap();
        }
        text.push('\n');
    }
    text
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 32,
        rng_seed: RngSeed::Fixed(0x4c49_4e45_4152),
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    /// A problem written in the case format reads back unchanged.
    #[test]
    fn case_file_round_trip(
        (values, numbers) in table(),
        c in 0.001_f64..1000.0,
        weight in 0.001_f64..1000.0,
        bias in prop_oneof![Just(-1.0), 0.0_f64..10.0],
        regularize_bias in any::<bool>(),
    ) {
        let mut expected = problem(SolverType::L2rLr, &values, numbers, bias);
        expected.parameter.c = c;
        expected.parameter.class_weights = vec![(1, weight)];
        expected.parameter.regularize_bias = regularize_bias;
        let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("proptest_case.txt");
        std::fs::write(&path, case_file(&expected)).unwrap();
        prop_assert_eq!(read_problem(&path).unwrap(), expected);
    }

    /// Two runs on the same input give the same bits, for every solver.
    #[test]
    fn training_is_deterministic((values, numbers) in table()) {
        for problem in every_solver(&values, &numbers) {
            let first = fit(&problem);
            let second = fit(&problem);
            prop_assert_eq!(bits(&first.weights), bits(&second.weights));
            prop_assert_eq!(first.rho.map(f64::to_bits), second.rho.map(f64::to_bits));
            prop_assert_eq!(
                bits(&first.predict(&problem).unwrap()),
                bits(&second.predict(&problem).unwrap()),
            );
        }
    }

    /// A saved model retains its weights, scores and predictions for every solver.
    #[test]
    fn model_text_round_trip((values, numbers) in table()) {
        for problem in every_solver(&values, &numbers) {
            let model = fit(&problem);
            let restored = Model::from_text(&model.to_text().unwrap()).unwrap();
            let solver = problem.parameter.solver_type;
            let scores = |m: &Model| {
                m.decision_values(&problem).unwrap().iter().map(|row| bits(row)).collect::<Vec<_>>()
            };
            prop_assert_eq!(bits(&restored.weights), bits(&model.weights), "{:?}", solver);
            prop_assert_eq!(restored.rho.map(f64::to_bits), model.rho.map(f64::to_bits), "{:?}", solver);
            prop_assert_eq!(scores(&restored), scores(&model), "{:?}", solver);
            prop_assert_eq!(
                bits(&restored.predict(&problem).unwrap()),
                bits(&model.predict(&problem).unwrap()),
                "{:?}", solver,
            );
        }
    }

    /// A feature that no row uses gets weight zero and changes no other weight.
    /// The L1 solvers are left out: they visit features in random order, so one
    /// more feature changes their path.
    #[test]
    fn unused_feature_changes_nothing((values, numbers) in table()) {
        let classes = two_classes(&numbers);
        for (solver, labels) in BINARY_L2
            .iter()
            .map(|&s| (s, &classes))
            .chain(REGRESSION.iter().map(|&s| (s, &numbers)))
        {
            let narrow = problem(solver, &values, labels.clone(), -1.0);
            let mut wide = narrow.clone();
            wide.nr_feature += 1;
            let mut expected = fit(&narrow).weights;
            expected.push(0.0);
            // `==` on purpose: a zero weight may carry either sign.
            prop_assert_eq!(fit(&wide).weights, expected, "{:?}", solver);
        }
    }

    /// Swapping the two classes negates every weight. The solver puts the rows
    /// of one class first, so the swap also changes the row order, and the two
    /// runs agree only as closely as each one reaches the optimum. At eps 1e-8
    /// that is far inside 1e-3.
    #[test]
    fn swapping_classes_negates_weights((values, numbers) in table()) {
        let labels = two_classes(&numbers);
        let swapped: Vec<f64> = labels.iter().map(|y| -y).collect();
        for solver in BINARY_L2 {
            let weights = |labels: &[f64]| {
                let mut problem = problem(solver, &values, labels.to_vec(), BIAS);
                problem.parameter.eps = 1e-8;
                fit(&problem).weights
            };
            for (a, b) in weights(&labels).iter().zip(weights(&swapped)) {
                prop_assert!((a + b).abs() <= 1e-3, "{:?}: {} and {}", solver, a, b);
            }
        }
    }

    /// Data with a margin of at least 0.5 about a known plane is classified
    /// without error at large C. The known plane then costs at most 25, and one
    /// wrong row would cost at least C = 1000.
    #[test]
    fn separable_data_is_classified(
        (mut values, numbers) in table(),
        plane in prop::collection::vec(0.5_f64..=2.0, 3),
        margins in prop::collection::vec(0.5_f64..=2.0, 12),
    ) {
        let labels = two_classes(&numbers);
        for ((row, &label), &margin) in values.iter_mut().zip(&labels).zip(&margins) {
            let rest: f64 = row.iter().zip(&plane).skip(1).map(|(x, w)| x * w).sum();
            // Solve the first value so that label * (w.x + 0.5) = margin.
            row[0] = (label * margin - 0.5 - rest) / plane[0];
        }
        let mut problem = problem(SolverType::L2rL2lossSvc, &values, labels, BIAS);
        problem.parameter.c = 1000.0;
        problem.parameter.eps = 1e-6;
        prop_assert_eq!(fit(&problem).predict(&problem).unwrap(), problem.labels);
    }

    /// With a loose stopping tolerance the primal solvers take no step, so the
    /// model holds the initial solution that the caller gave.
    #[test]
    fn initial_solution_is_the_start(
        (values, numbers) in table(),
        start in prop::collection::vec(-0.01_f64..=0.01, 4),
    ) {
        let classes = two_classes(&numbers);
        for (solver, labels) in [
            (SolverType::L2rLr, &classes),
            (SolverType::L2rL2lossSvc, &classes),
            (SolverType::L2rL2lossSvr, &numbers),
        ] {
            let mut problem = problem(solver, &values, labels.clone(), BIAS);
            let start = start[..=values[0].len()].to_vec();
            problem.parameter.eps = 1e30;
            problem.parameter.init_sol = Some(start.clone());
            prop_assert_eq!(bits(&fit(&problem).weights), bits(&start), "{:?}", solver);
        }
    }
}
