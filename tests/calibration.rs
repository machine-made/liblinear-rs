// SPDX-License-Identifier: BSD-3-Clause
//! Check the probabilities that `calibrate` fits to the scores of a classifier.
//!
//! A unit test in `src/calibration.rs` compares each curve with LIBSVM by bits.
#![expect(
    clippy::indexing_slicing,
    reason = "Tests read rows and classes that they made"
)]
#![expect(clippy::unwrap_used, reason = "Tests use valid data and numbers")]

use liblinear::{
    Calibration, Feature, Parameter, Problem, SolverType, calibrate, parse_libsvm, train,
};
use std::num::NonZeroUsize;

const ONE: NonZeroUsize = NonZeroUsize::MIN;

fn classifiers() -> impl Iterator<Item = SolverType> {
    (0..8).map(|number| SolverType::try_from(number).unwrap())
}

/// A small random generator, so that the data is the same in each run.
struct Random(u64);

impl Random {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        f64::from(u32::try_from(self.0 >> 32).unwrap()) / 4_294_967_296.0
    }
}

/// Rows with labels drawn from known probabilities, and these probabilities.
fn draw(random: &mut Random, classes: usize, count: usize) -> (Problem, Vec<Vec<f64>>) {
    const DIRECTIONS: [[f64; 3]; 3] = [[1.5, -1.0, 0.5], [-1.0, 1.5, 0.0], [0.0, -0.5, -1.5]];
    let (mut rows, mut labels, mut truth) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..count {
        let x = [0; 3].map(|_| 2.0 * random.next() - 1.0);
        let sizes: Vec<f64> = DIRECTIONS[..classes]
            .iter()
            .map(|d| (d[0] * x[0] + d[1] * x[1] + d[2] * x[2]).exp())
            .collect();
        let sum: f64 = sizes.iter().sum();
        let chances: Vec<f64> = sizes.iter().map(|size| size / sum).collect();
        let mut left = random.next();
        let class = chances
            .iter()
            .position(|chance| {
                left -= chance;
                left < 0.0
            })
            .unwrap_or(0);
        rows.push(
            x.iter()
                .zip(1..)
                .map(|(&value, index)| Feature { index, value })
                .collect(),
        );
        labels.push(f64::from(u32::try_from(class).unwrap()));
        truth.push(chances);
    }
    (Problem::new(labels, rows, 1.0).unwrap(), truth)
}

#[test]
fn probabilities_are_near_the_true_ones() {
    let mut random = Random(7);
    for classes in [2, 3] {
        let (known, _) = draw(&mut random, classes, 1500);
        let (new, truth) = draw(&mut random, classes, 1000);
        for solver in classifiers() {
            let parameter = Parameter::new(solver);
            let model = train(&known, &parameter).unwrap();
            let calibration = calibrate(&known, &parameter, 5, ONE).unwrap();
            assert_eq!(Some(calibration.labels()), model.labels.as_deref());
            assert!(calibration.slopes().iter().all(|slope| *slope < 0.0));
            let found = calibration.predict_probability(&model, &new).unwrap();
            let mut distance = 0.0;
            for (found, truth) in found.iter().zip(&truth) {
                assert_eq!(found.len(), classes);
                assert!((found.iter().sum::<f64>() - 1.0).abs() < 1e-12);
                for (value, &label) in found.iter().zip(calibration.labels()) {
                    distance += (value - truth[usize::try_from(label).unwrap()]).abs();
                }
            }
            let cells = f64::from(u32::try_from(classes).unwrap()) * 1000.0;
            // The one-against-rest scores of solver 3 hold little for three classes.
            let limit = match (solver as i32, classes) {
                (3, 3) => 0.15,
                (4, 3) => 0.08,
                _ => 0.05,
            };
            let mean = distance / cells;
            assert!(mean < limit, "{solver:?}, {classes} classes: {mean}");
        }
    }
}

#[test]
fn the_thread_count_changes_no_bit() {
    let (problem, _) = draw(&mut Random(3), 3, 90);
    for solver in classifiers() {
        let parameter = Parameter::new(solver);
        let one = calibrate(&problem, &parameter, 4, ONE).unwrap();
        for threads in [2, 7] {
            let threads = NonZeroUsize::new(threads).unwrap();
            let many = calibrate(&problem, &parameter, 4, threads).unwrap();
            assert_eq!(many, one);
        }
    }
}

#[test]
fn the_order_of_labels_in_a_fold_does_not_matter() {
    // Each class has two rows, so most folds start with another label than the data.
    let mut random = Random(11);
    for classes in [2_i32, 3, 5] {
        let lines: Vec<String> = (0..classes * 2)
            .map(|i| {
                let label = i % classes;
                let away = 0.1 * random.next();
                format!("{label} {}:{}", label + 1, 5.0 + away)
            })
            .collect();
        let problem = parse_libsvm(&lines.join("\n"), -1.0).unwrap();
        for solver in classifiers() {
            let parameter = Parameter {
                c: 10.0,
                ..Parameter::new(solver)
            };
            // More folds than rows: each row is its own fold.
            for folds in [2, 3, 100] {
                let calibration = calibrate(&problem, &parameter, folds, ONE).unwrap();
                // With a wrong sign or column, a slope would be positive.
                assert!(
                    calibration.slopes().iter().all(|slope| *slope < 0.0),
                    "{solver:?} {folds} {calibration:?}"
                );
                let model = train(&problem, &parameter).unwrap();
                let rows = calibration.predict_probability(&model, &problem).unwrap();
                for (row, label) in rows.iter().zip(&problem.labels) {
                    let own = calibration
                        .labels()
                        .iter()
                        .position(|other| f64::from(*other).to_bits() == label.to_bits())
                        .unwrap();
                    assert!(row.iter().all(|value| *value <= row[own]), "{row:?}");
                }
            }
        }
    }
}

#[test]
fn values_follow_the_curves() {
    let problem = parse_libsvm("1 1:1\n2 1:-1\n1 1:900\n2 1:-900\n", -1.0).unwrap();
    let mut model = train(&problem, &Parameter::new(SolverType::L2rL2lossSvc)).unwrap();
    model.weights = vec![1.0];
    let two = Calibration::new(vec![1, 2], vec![-1.0], vec![0.5]).unwrap();
    let rows = two.predict_probability(&model, &problem).unwrap();
    for (row, x) in rows.iter().zip([1.0_f64, -1.0]) {
        assert!((row[0] - 1.0 / (1.0 + (0.5 - x).exp())).abs() < 1e-15);
        assert!((row[1] - 1.0 / (1.0 + (x - 0.5).exp())).abs() < 1e-15);
    }
    // The small side keeps its digits and does not become zero.
    let far = 2.0_f64.powi(-1000);
    let near = parse_libsvm("1 1:693.147180559945\n", -1.0).unwrap();
    let row = &Calibration::new(vec![1, 2], vec![-1.0], vec![0.0])
        .unwrap()
        .predict_probability(&model, &near)
        .unwrap()[0];
    assert!((row[1] / far - 1.0).abs() < 1e-9, "{row:?}");

    // Three curves: all far below zero, so only their ratios are left.
    let three = parse_libsvm("1 1:1\n2 2:1\n3 3:1\n", -1.0).unwrap();
    let mut model = train(&three, &Parameter::new(SolverType::L2rL2lossSvc)).unwrap();
    model.weights = vec![-1000.0, -1001.0, -1002.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0];
    let curves = Calibration::new(vec![1, 2, 3], vec![-1.0; 3], vec![0.0; 3]).unwrap();
    let rows = curves.predict_probability(&model, &three).unwrap();
    let sum = 1.0 + (-1.0_f64).exp() + (-2.0_f64).exp();
    for (value, place) in rows[0].iter().zip([0.0_f64, -1.0, -2.0]) {
        assert!((value - place.exp() / sum).abs() < 1e-12, "{:?}", rows[0]);
    }
    for value in &rows[1] {
        assert!((value - 1.0 / 3.0).abs() < 1e-15);
    }
    let sizes = [0.0_f64, 1.0, 2.0].map(|x| 1.0 / (1.0 + (-x).exp()));
    for (value, size) in rows[2].iter().zip(sizes) {
        assert!((value - size / sizes.iter().sum::<f64>()).abs() < 1e-12);
    }
}

#[test]
fn two_classes_keep_their_order_in_each_fold() {
    // C puts label 1 first when -1 is the first label of the data.
    for (first, second) in [("-1", "1"), ("1", "-1"), ("4", "2")] {
        let mut lines = vec![format!("{first} 1:5"), format!("{first} 1:4")];
        lines.extend((1..=20).map(|i| format!("{second} 1:-{i}")));
        let problem = parse_libsvm(&lines.join("\n"), -1.0).unwrap();
        for solver in classifiers() {
            let parameter = Parameter::new(solver);
            let model = train(&problem, &parameter).unwrap();
            for folds in [2, 5, 22] {
                let calibration = calibrate(&problem, &parameter, folds, ONE).unwrap();
                assert_eq!(Some(calibration.labels()), model.labels.as_deref());
                assert!(calibration.slopes().iter().all(|slope| *slope < 0.0));
            }
        }
    }
}

#[test]
fn a_saved_calibration_is_the_same() {
    let (problem, _) = draw(&mut Random(5), 3, 60);
    let parameter = Parameter::new(SolverType::L2rL2lossSvc);
    let first = calibrate(&problem, &parameter, 5, ONE).unwrap();
    let copy = Calibration::new(
        first.labels().to_vec(),
        first.slopes().to_vec(),
        first.offsets().to_vec(),
    );
    assert_eq!(copy.unwrap(), first);
}

#[test]
fn wrong_inputs_are_errors() {
    let data = parse_libsvm("1 1:1\n2 1:-1\n1 1:2\n2 1:-2\n", -1.0).unwrap();
    let parameter = Parameter::new(SolverType::L2rL2lossSvc);
    let message = |problem: &Problem, parameter: &Parameter, folds| {
        calibrate(problem, parameter, folds, ONE)
            .unwrap_err()
            .to_string()
    };
    for solver in [
        SolverType::OneclassSvm,
        SolverType::L2rL2lossSvr,
        SolverType::L2rL2lossSvrDual,
    ] {
        let text = message(&data, &Parameter::new(solver), 2);
        assert!(text.starts_with("Use a classification solver"), "{text}");
    }
    assert!(message(&data, &parameter, 1).starts_with("Use at least two folds"));
    let bad = Parameter {
        c: -1.0,
        ..parameter.clone()
    };
    assert!(message(&data, &bad, 2).starts_with("C <= 0"));
    for text in ["1 1:1\n1 1:2\n", "1 1:1\n1 1:2\n2 1:3\n"] {
        let few = parse_libsvm(text, -1.0).unwrap();
        assert!(message(&few, &parameter, 2).starts_with("The calibration needs"));
    }

    let model = train(&data, &parameter).unwrap();
    let use_it = |calibration: &Calibration, problem: &Problem| {
        calibration
            .predict_probability(&model, problem)
            .unwrap_err()
            .to_string()
    };
    let other = Calibration::new(vec![2, 1], vec![-1.0], vec![0.0]).unwrap();
    assert!(use_it(&other, &data).starts_with("The model has other classes"));
    let columns = Calibration::new(vec![1, 2], vec![-1.0; 2], vec![0.0; 2]).unwrap();
    assert!(use_it(&columns, &data).starts_with("The model has other classes"));
    let steep = Calibration::new(vec![1, 2], vec![-1e308], vec![0.0]).unwrap();
    let large = parse_libsvm("1 1:1e10\n", -1.0).unwrap();
    assert!(use_it(&steep, &large).starts_with("A score is not finite"));

    for (labels, slopes, offsets) in [
        (vec![1], vec![-1.0], vec![0.0]),
        (vec![], vec![], vec![]),
        (vec![1, 2], vec![-1.0], vec![]),
        (vec![1, 2], vec![-1.0, -1.0], vec![0.0]),
        (vec![1, 2, 3], vec![-1.0], vec![0.0]),
        (vec![1, 2], vec![f64::NAN], vec![0.0]),
        (vec![1, 2], vec![-1.0], vec![f64::INFINITY]),
    ] {
        assert!(Calibration::new(labels, slopes, offsets).is_err());
    }
}
