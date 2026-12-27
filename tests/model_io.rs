// SPDX-License-Identifier: BSD-3-Clause
//! Compare model files with those of C for every case of the reference corpus.
//!
//! `reference/models` holds the C files, joined into one file for each solver.
//! `scripts/freeze_models.sh` makes them from the unchanged source. The test writes `reference/parity/model_io.json`.
#![expect(
    clippy::indexing_slicing,
    reason = "Tests read known JSON fields and saved rows"
)]
#![expect(
    clippy::unwrap_used,
    reason = "Tests read known files and saved results"
)]

use liblinear::{Model, Parameter, read_problem, train};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn reference() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("reference")
}

fn files(folder: &str) -> Vec<PathBuf> {
    let mut paths: Vec<_> = fs::read_dir(reference().join(folder))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    paths.sort();
    paths
}

/// The C model files by name. A line `== NAME` stands before the bytes of each.
fn c_models() -> BTreeMap<String, String> {
    let mut models = BTreeMap::new();
    for path in files("models") {
        let mut name = String::new();
        for line in fs::read_to_string(path).unwrap().split_inclusive('\n') {
            if let Some(next) = line.strip_prefix("== ") {
                next.trim_end().clone_into(&mut name);
                let earlier = models.insert(name.clone(), String::new());
                assert!(earlier.is_none(), "{name}");
            } else {
                models.get_mut(&name).unwrap().push_str(line);
            }
        }
    }
    models
}

fn sha256(path: &Path) -> String {
    let output = Command::new("sha256sum").arg(path).output().unwrap();
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    text.split_whitespace().next().unwrap().to_owned()
}

fn bits(values: impl IntoIterator<Item = f64>) -> Vec<u64> {
    values.into_iter().map(f64::to_bits).collect()
}

/// The bits of all numbers in `value`, in order.
fn saved_bits(value: &Value) -> Vec<u64> {
    match value {
        Value::Array(values) => values.iter().flat_map(saved_bits).collect(),
        value => vec![value.as_f64().unwrap().to_bits()],
    }
}

/// Compare the model that Rust read from the C file with the C result.
fn compare_loaded(loaded: &Model, run: &Value, name: &str) {
    assert_eq!(loaded.parameter.solver_type as i32, run["solver"], "{name}");
    assert_eq!(loaded.nr_class, run["nr_class"], "{name}");
    assert_eq!(loaded.nr_feature, run["nr_feature"], "{name}");
    assert_eq!(json!(loaded.labels), run["labels"], "{name}");
    assert_eq!(bits([loaded.bias]), saved_bits(&run["bias"]), "{name}");
    assert_eq!(
        loaded.rho.map(f64::to_bits),
        run["rho"].as_f64().map(f64::to_bits),
        "{name}"
    );
    assert_eq!(
        bits(loaded.weights.iter().copied()),
        saved_bits(&run["weights"]),
        "{name}"
    );
}

#[test]
fn model_files_match_c_for_every_reference_case() {
    let scratch = Path::new(env!("CARGO_TARGET_TMPDIR")).join("model-io");
    fs::create_dir_all(&scratch).unwrap();
    let c_path = scratch.join("c-model");
    let scratch = scratch.join("model");
    let mut c_models = c_models();
    let mut solvers = BTreeMap::new();
    let mut runs = Vec::new();
    let cases = files("corpus");
    for case in &cases {
        let stem = case.file_stem().unwrap().to_str().unwrap();
        let problem = read_problem(case).unwrap();
        let golden = fs::read(reference().join(format!("golden/O2/{stem}.json"))).unwrap();
        let golden: Value = serde_json::from_slice(&golden).unwrap();
        let golden = golden["runs"].as_array().unwrap();
        assert_eq!(golden.len(), problem.solvers.len(), "{stem}");
        for (&solver_type, run) in problem.solvers.iter().zip(golden) {
            let solver = solver_type as i32;
            let name = format!("{stem}.solver{solver}.model");
            let c_file = c_models.remove(&name).unwrap();
            fs::write(&c_path, &c_file).unwrap();
            let parameter = Parameter {
                solver_type,
                ..problem.parameter.clone()
            };

            // Rust writes the bytes of C.
            let model = train(&problem, &parameter).unwrap();
            assert_eq!(model.to_text().unwrap(), c_file, "{name}");
            model.save(&scratch).unwrap();
            assert_eq!(fs::read_to_string(&scratch).unwrap(), c_file, "{name}");

            // Rust reads the file of C.
            let loaded = Model::load(&c_path).unwrap();
            compare_loaded(&loaded, run, &name);
            assert_eq!(loaded.to_text().unwrap(), c_file, "{name}");
            assert_eq!(
                bits(
                    loaded
                        .decision_values(&problem)
                        .unwrap()
                        .into_iter()
                        .flatten()
                ),
                saved_bits(&run["decision_values"]),
                "{name}"
            );
            assert_eq!(
                bits(loaded.predict(&problem).unwrap()),
                saved_bits(&run["predictions"]),
                "{name}"
            );

            *solvers.entry(solver).or_insert(0) += 1;
            runs.push(
                json!({"case": stem, "solver": solver, "bytes": c_file.len(),
                "sha256": sha256(&c_path), "equal": true}),
            );
        }
    }
    assert_eq!(cases.len(), 158);
    assert_eq!(runs.len(), 159);
    assert_eq!(solvers.len(), 12);
    assert!(c_models.is_empty(), "no case for {:?}", c_models.keys());

    // One line for each run keeps a change easy to read.
    let lines: Vec<_> = runs.iter().map(|run| format!("    {run}")).collect();
    let report = format!(
        "{{\n  \"status\": \"pass\",\n  \"tolerance\": \"equal bytes\",\n  \"case_count\": {},\n  \
         \"run_count\": {},\n  \"equal_count\": {},\n  \"runs_by_solver\": {},\n  \"runs\": [\n{}\n  ]\n}}\n",
        cases.len(),
        runs.len(),
        runs.len(),
        json!(solvers),
        lines.join(",\n")
    );
    fs::write(reference().join("parity/model_io.json"), report).unwrap();
}
