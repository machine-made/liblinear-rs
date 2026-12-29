// SPDX-License-Identifier: BSD-3-Clause
use crate::parity_common::*;
use crate::{Feature, SolverType, read_problem, train, train_with_log};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    io::{self, Write},
};

fn corpus(solver: SolverType, mutated: bool, write_report: bool) -> Result<usize, String> {
    let root = root();
    let config = root.join("tolerances.json");
    let rules = load(&config);
    let mut paths: Vec<_> = fs::read_dir(root.join("corpus"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    paths.sort();
    let mut cases = Vec::new();
    let mut counts = BTreeMap::new();
    for path in paths {
        let problem = read_problem(&path).unwrap();
        if !problem.solvers.contains(&solver) {
            continue;
        }
        let name = path.file_stem().unwrap().to_str().unwrap();
        let mut parameter = problem.parameter.clone();
        parameter.solver_type = solver;
        let model = if mutated {
            train_with_log(&problem, &parameter, |x| x.log2() * std::f64::consts::LN_2)
        } else {
            train(&problem, &parameter)
        }
        .unwrap();
        assert_eq!(
            model.decision_values,
            model.decision_values(&problem).unwrap()
        );
        assert_eq!(model.predictions, model.predict(&problem).unwrap());
        let golden_path = root.join("golden/O2").join(format!("{name}.json"));
        let golden = load(&golden_path);
        let expected = golden["runs"]
            .as_array()
            .unwrap()
            .iter()
            .find(|run| run["solver"] == solver as i32)
            .unwrap();
        let actual = run_json(&model);
        let mut count = 0;
        let comparison = compare(
            &actual,
            expected,
            "runs[0]",
            "runs[]",
            &rules["fields"],
            &mut count,
        );
        if let Err(error) = comparison {
            return Err(format!("{name}: {error}"));
        }
        if write_report {
            field_counts(&actual, "runs[]", &mut counts);
            cases.push(json!({"case": name, "status": "pass", "values": count, "failures": 0,
                "max_absolute": 0.0, "max_relative": 0.0, "max_ulp": 0,
                "inputs": {"corpus": {"path": format!("reference/corpus/{name}.txt"), "sha256": sha256(&path)},
                    "reference": {"path": format!("reference/golden/O2/{name}.json"), "sha256": sha256(&golden_path)}},
                "candidate_sha256": candidate_sha256(&actual)}));
        } else {
            cases.push(Value::Null);
        }
    }
    if write_report {
        let outputs: BTreeMap<_, _> = counts
            .into_iter()
            .map(|(name, count)| {
                (
                    name,
                    json!({"count": count,
            "failures": 0, "max_absolute": 0.0, "max_relative": 0.0, "max_ulp": 0}),
                )
            })
            .collect();
        let report = json!({"solver": solver as i32, "status": "pass", "case_count": cases.len(), "worst_ulp": 0,
            "tolerances": {"path": "reference/tolerances.json", "sha256": sha256(&config)}, "cases": cases, "outputs": outputs});
        let folder = root.join("parity");
        fs::create_dir_all(&folder).unwrap();
        fs::write(
            folder.join(format!("solver{}.json", solver as i32)),
            format!("{}\n", serde_json::to_string_pretty(&report).unwrap()),
        )
        .unwrap();
    }
    Ok(cases.len())
}

#[test]
fn solver07_matches_every_frozen_case() {
    for (solver, expected_count) in [(SolverType::L2rLr, 14), (SolverType::L2rLrDual, 13)] {
        let n = corpus(solver, false, true).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(n, expected_count);
        writeln!(
            io::stdout().lock(),
            "solver {}: {n} of {n} cases equal, worst 0 ULP",
            solver as i32
        )
        .unwrap();
    }
}

#[test]
fn different_logarithm_is_rejected() {
    for solver in [SolverType::L2rLr, SolverType::L2rLrDual] {
        let error =
            corpus(solver, true, false).expect_err("The changed logarithm must fail parity.");
        writeln!(
            io::stdout().lock(),
            "logarithm mutation rejected for solver {}: {error}",
            solver as i32
        )
        .unwrap();
    }
}

#[test]
#[ignore = "This check must fail. Run it alone to show the mutation failure."]
fn different_logarithm_matches_reference() {
    corpus(SolverType::L2rLr, true, false).unwrap_or_else(|error| panic!("{error}"));
}

#[test]
fn one_row_and_zero_feature_cases() {
    let rules = load(&root().join("tolerances.json"));
    for number in [0, 7] {
        for kind in ["one_row", "zero_feature"] {
            let name = format!("s{number:02}_{kind}");
            let problem = read_problem(root().join(format!("corpus/{name}.txt"))).unwrap();
            let model = train(&problem, &problem.parameter).unwrap();
            let golden = load(&root().join(format!("golden/O2/{name}.json")));
            compare(
                &run_json(&model),
                &golden["runs"][0],
                &name,
                "runs[]",
                &rules["fields"],
                &mut 0,
            )
            .unwrap();
            if kind == "one_row" {
                assert_eq!(model.nr_class, 1);
                assert_eq!(model.predictions.len(), 1);
                assert_eq!(model.predictions[0].to_bits(), problem.labels[0].to_bits());
            }
        }
    }
}

#[test]
fn extra_c_cases_and_initial_weights() {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let rules = load(&root().join("tolerances.json"));
    for (name, initial) in [
        ("lr_multiclass", false),
        ("lr_fallback", false),
        ("lr_binary_labels", false),
        ("lr_free_bias", false),
        ("lr_free_bias", true),
    ] {
        let problem = read_problem(fixtures.join(format!("{name}.txt"))).unwrap();
        let suffix = if initial { "_initial" } else { "" };
        let reference = load(&fixtures.join(format!("{name}{suffix}.json")));
        for (i, &solver) in problem.solvers.iter().enumerate() {
            let mut parameter = problem.parameter.clone();
            parameter.solver_type = solver;
            if initial {
                parameter.init_sol = Some((0..12).map(|j| f64::from(j) / 100.0).collect());
            }
            let model = train(&problem, &parameter).unwrap();
            compare(
                &run_json(&model),
                &reference["runs"][i],
                name,
                "runs[]",
                &rules["fields"],
                &mut 0,
            )
            .unwrap();
            let repeated = train(&problem, &parameter).unwrap();
            compare(
                &run_json(&repeated),
                &reference["runs"][i],
                name,
                "runs[]",
                &rules["fields"],
                &mut 0,
            )
            .unwrap();
            assert_eq!(
                model.labels,
                Some(if name == "lr_binary_labels" {
                    vec![1, -1]
                } else {
                    vec![7, -4, 3]
                })
            );
        }
    }
}

#[test]
fn logistic_parameter_rules() {
    let problem = read_problem(root().join("corpus/s00_bias_on.txt")).unwrap();
    for solver in [SolverType::L2rLr, SolverType::L2rLrDual] {
        let mut parameter = problem.parameter.clone();
        parameter.solver_type = solver;
        parameter.w_recalc = true;
        assert!(
            train(&problem, &parameter)
                .unwrap_err()
                .to_string()
                .contains("Recalculating w")
        );
    }
    let mut parameter = problem.parameter.clone();
    parameter.solver_type = SolverType::L2rLrDual;
    parameter.regularize_bias = false;
    assert!(
        train(&problem, &parameter)
            .unwrap_err()
            .to_string()
            .contains("-R option supported only")
    );
    parameter.regularize_bias = true;
    parameter.init_sol = Some(vec![0.0; problem.nr_feature + 1]);
    assert!(
        train(&problem, &parameter)
            .unwrap_err()
            .to_string()
            .contains("Initial-solution specification supported only")
    );
}

/// A dense three-row problem with two features and a bias feature.
fn dense_logistic_case() -> (Vec<Vec<Feature>>, Vec<f64>, Vec<f64>) {
    let rows = [[1.0, 0.5], [0.5, -1.0], [-1.0, 2.0]]
        .into_iter()
        .map(|values| {
            vec![
                Feature {
                    index: 1,
                    value: values[0],
                },
                Feature {
                    index: 2,
                    value: values[1],
                },
                Feature {
                    index: 3,
                    value: 1.0,
                },
            ]
        })
        .collect();
    (rows, vec![1.0, -1.0, 1.0], vec![2.0, 0.75, 1.5])
}

#[expect(
    clippy::arithmetic_side_effects,
    reason = "Tests evaluate the objective formula directly"
)]
fn direct_wx(rows: &[Vec<Feature>], w: &[f64]) -> Vec<f64> {
    rows.iter()
        .map(|row| {
            row.iter()
                .map(|feature| w[feature.index - 1] * feature.value)
                .sum()
        })
        .collect()
}

fn direct_loss(label: f64, cost: f64, value: f64) -> f64 {
    let product = value * label;
    if product >= 0.0 {
        cost * (1.0 + (-product).exp()).ln()
    } else {
        cost * (-product + (1.0 + product.exp()).ln())
    }
}

#[expect(
    clippy::arithmetic_side_effects,
    reason = "Tests evaluate the objective formula directly"
)]
fn direct_objective(
    rows: &[Vec<Feature>],
    y: &[f64],
    c: &[f64],
    w: &[f64],
    regularize_bias: bool,
) -> f64 {
    let wx = direct_wx(rows, w);
    let mut wtw = 0.0;
    for &value in w {
        wtw += value * value;
    }
    if !regularize_bias {
        let last = w[w.len() - 1];
        wtw -= last * last;
    }
    let mut f = 0.0;
    for ((&wx, &y), &c) in wx.iter().zip(y).zip(c) {
        f += direct_loss(y, c, wx);
    }
    f + 0.5 * wtw
}

#[expect(
    clippy::arithmetic_side_effects,
    reason = "Tests evaluate the objective formula directly"
)]
fn direct_gradient(
    rows: &[Vec<Feature>],
    y: &[f64],
    c: &[f64],
    w: &[f64],
    regularize_bias: bool,
) -> Vec<f64> {
    let wx = direct_wx(rows, w);
    let mut g = w.to_vec();
    for ((row, (&y, &c)), &wx) in rows.iter().zip(y.iter().zip(c)).zip(&wx) {
        let sigmoid = 1.0 / (1.0 + (-y * wx).exp());
        let weight = c * (sigmoid - 1.0) * y;
        for feature in row {
            g[feature.index - 1] += weight * feature.value;
        }
    }
    if !regularize_bias {
        let last = g.len() - 1;
        g[last] -= w[last];
    }
    g
}

#[expect(
    clippy::arithmetic_side_effects,
    reason = "Tests evaluate the objective formula directly"
)]
fn direct_hessian_vector(
    rows: &[Vec<Feature>],
    labels: &[f64],
    costs: &[f64],
    weights: &[f64],
    direction: &[f64],
    regularize_bias: bool,
) -> Vec<f64> {
    let wx = direct_wx(rows, weights);
    let mut product = direction.to_vec();
    for ((row, (&label, &cost)), &wx) in rows.iter().zip(labels.iter().zip(costs)).zip(&wx) {
        let sigmoid = 1.0 / (1.0 + (-label * wx).exp());
        let curvature = sigmoid * (1.0 - sigmoid);
        let projection: f64 = row
            .iter()
            .map(|feature| direction[feature.index - 1] * feature.value)
            .sum();
        let weight = cost * curvature * projection;
        for feature in row {
            product[feature.index - 1] += weight * feature.value;
        }
    }
    if !regularize_bias {
        let last = product.len() - 1;
        product[last] -= direction[last];
    }
    product
}

#[expect(
    clippy::arithmetic_side_effects,
    reason = "Tests evaluate the line-search formula directly"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "Tests pass the objective inputs and state explicitly"
)]
#[expect(clippy::manual_midpoint, reason = "Keep the C sum and division order")]
fn direct_linesearch(
    rows: &[Vec<Feature>],
    labels: &[f64],
    costs: &[f64],
    weights: &[f64],
    direction: &[f64],
    current: f64,
    gradient: &[f64],
    regularize_bias: bool,
) -> (f64, f64, Vec<f64>) {
    let wx = direct_wx(rows, weights);
    let steps = direct_wx(rows, direction);
    let mut wtw = 0.0;
    for &value in weights {
        wtw += value * value;
    }
    let mut sts = 0.0;
    let mut wts = 0.0;
    let mut gts = 0.0;
    for ((&si, &wi), &gi) in direction.iter().zip(weights).zip(gradient) {
        sts += si * si;
        wts += si * wi;
        gts += si * gi;
    }
    if !regularize_bias {
        let step = direction[direction.len() - 1];
        let weight = weights[weights.len() - 1];
        wtw -= weight * weight;
        sts -= step * step;
        wts -= step * weight;
    }
    let fold = current;
    let mut alpha = 1.0;
    for _ in 0..20 {
        let mut loss = 0.0;
        for ((&step, &wx), (&label, &cost)) in steps.iter().zip(&wx).zip(labels.iter().zip(costs)) {
            let inner_product = step * alpha + wx;
            loss += direct_loss(label, cost, inner_product);
        }
        let trial = loss + (alpha * alpha * sts + wtw) / 2.0 + alpha * wts;
        if trial - fold <= 0.01 * alpha * gts {
            let new_w = weights
                .iter()
                .zip(direction)
                .map(|(&wi, &si)| wi + alpha * si)
                .collect();
            return (trial, alpha, new_w);
        }
        alpha *= 0.5;
    }
    (current, 0.0, weights.to_vec())
}

fn assert_close(actual: f64, expected: f64, label: &str) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= 1.0e-12 * scale,
        "{label}: got {actual}, expected {expected}"
    );
}

#[test]
fn objective_gradient_and_hessian_match_the_formula() {
    use crate::{l2r_lr, tron::Objective};

    let (rows, labels, costs) = dense_logistic_case();
    let row_slices: Vec<&[Feature]> = rows.iter().map(Vec::as_slice).collect();
    let weights = [0.3, -0.7, 1.5];
    let direction = [0.4, -0.6, 0.9];
    for regularize_bias in [true, false] {
        let mut objective =
            l2r_lr::Objective::new(&row_slices, &labels, &costs, regularize_bias, f64::ln).unwrap();
        let expected_f = direct_objective(&rows, &labels, &costs, &weights, regularize_bias);
        let actual_f = objective.fun(&weights);
        assert_close(actual_f, expected_f, "fun");
        let mut gradient = [0.0; 3];
        objective.grad(&weights, &mut gradient);
        let expected_gradient = direct_gradient(&rows, &labels, &costs, &weights, regularize_bias);
        for (actual, expected) in gradient.iter().zip(&expected_gradient) {
            assert_close(*actual, *expected, "grad");
        }
        let mut hessian = [0.0; 3];
        objective.hv(&direction, &mut hessian);
        let expected_hessian = direct_hessian_vector(
            &rows,
            &labels,
            &costs,
            &weights,
            &direction,
            regularize_bias,
        );
        for (actual, expected) in hessian.iter().zip(&expected_hessian) {
            assert_close(*actual, *expected, "hv");
        }
    }
}

#[test]
fn line_search_matches_the_formula() {
    use crate::{l2r_lr, tron::Objective};

    let (rows, labels, costs) = dense_logistic_case();
    let row_slices: Vec<&[Feature]> = rows.iter().map(Vec::as_slice).collect();
    let initial_weights = [0.3, -0.7, 1.5];
    let direction = [10.0, 10.0, 10.0];
    for regularize_bias in [true, false] {
        let mut objective =
            l2r_lr::Objective::new(&row_slices, &labels, &costs, regularize_bias, f64::ln).unwrap();
        let mut value = objective.fun(&initial_weights);
        let mut gradient = [0.0; 3];
        objective.grad(&initial_weights, &mut gradient);
        let expected_gradient =
            direct_gradient(&rows, &labels, &costs, &initial_weights, regularize_bias);
        for (actual, expected) in gradient.iter().zip(&expected_gradient) {
            assert_close(*actual, *expected, "grad before line search");
        }
        let mut weights = initial_weights;
        let alpha =
            objective.linesearch_and_update(&mut weights, &direction, &mut value, &gradient);
        let (expected_f, expected_alpha, expected_w) = direct_linesearch(
            &rows,
            &labels,
            &costs,
            &initial_weights,
            &direction,
            direct_objective(&rows, &labels, &costs, &initial_weights, regularize_bias),
            &gradient,
            regularize_bias,
        );
        assert_close(alpha, expected_alpha, "alpha");
        assert!(alpha > 0.0 && alpha < 1.0, "line search must halve {alpha}");
        assert_close(value, expected_f, "f");
        for (actual, expected) in weights.iter().zip(&expected_w) {
            assert_close(*actual, *expected, "w");
        }

        objective.grad(&weights, &mut gradient);
        let second_step: Vec<f64> = gradient.iter().map(|value| -0.01 * value).collect();
        let mut weights_after = weights;
        let second_alpha = objective.linesearch_and_update(
            &mut weights_after,
            &second_step,
            &mut value,
            &gradient,
        );
        let expected_after =
            direct_objective(&rows, &labels, &costs, &weights_after, regularize_bias);
        assert_close(second_alpha, 1.0, "second alpha");
        assert_close(value, expected_after, "stored wtw");
    }
}
