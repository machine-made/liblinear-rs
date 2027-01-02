![liblinear-rs banner](https://raw.githubusercontent.com/machine-made/liblinear-rs/main/assets/readme-banner-v3.jpg)

[![CI](https://github.com/machine-made/liblinear-rs/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/machine-made/liblinear-rs/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/rust-liblinear.svg)](https://crates.io/crates/rust-liblinear)
[![docs.rs](https://img.shields.io/docsrs/rust-liblinear)](https://docs.rs/rust-liblinear)
[![Rust](https://img.shields.io/badge/Rust-1.101%2B-blue.svg)](Cargo.toml)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](LICENSE)

`liblinear-rs` is a pure Rust port of [LIBLINEAR](https://www.csie.ntu.edu.tw/~cjlin/liblinear/)
2.50, the library for linear classification, regression and one-class
detection on large sparse data. There is no C code, no unsafe code and no
optional feature.

The port follows the original algorithm and its floating-point operation
order. On 158 saved test cases, every output field matches the original C
program bit for bit. On 20 pairs of four real datasets and a solver, up to 32561
rows and 47236 features, the weights and predictions also match bit for bit on
Linux with glibc 2.39; see `docs/PARITY.md`.

> **Status.** Version 0.1.0, the first release. All 12 solvers train and
> predict. The API can still change before 1.0. The checks below cover the
> saved cases only; they do not prove a match on every input.

It covers the whole C interface: the 12 solvers, the LIBSVM data format, model
files, probabilities, cross-validation, parameter search and the two commands.
[CONTRACT.md](CONTRACT.md) lists each C function with its Rust call, and the
inputs for which C has no defined result and the remaining differences.

**Live demo:** [Every word is a push](https://every-word-is-a-push.vercel.app)
trains this crate in your browser on up to 54,000 research papers and sorts
your text into 18 fields of science.

## What it solves

| Solver | Name in LIBLINEAR | Task |
| --- | --- | --- |
| 0 | `L2R_LR` | Logistic regression, L2 penalty, primal |
| 7 | `L2R_LR_DUAL` | Logistic regression, L2 penalty, dual |
| 6 | `L1R_LR` | Logistic regression, L1 penalty |
| 2 | `L2R_L2LOSS_SVC` | Support vector classification, L2 loss, primal |
| 1 | `L2R_L2LOSS_SVC_DUAL` | Support vector classification, L2 loss, dual |
| 3 | `L2R_L1LOSS_SVC_DUAL` | Support vector classification, L1 loss, dual |
| 5 | `L1R_L2LOSS_SVC` | Support vector classification, L1 penalty |
| 4 | `MCSVM_CS` | Multiclass support vector classification (Crammer and Singer) |
| 11 | `L2R_L2LOSS_SVR` | Support vector regression, L2 loss, primal |
| 12 | `L2R_L2LOSS_SVR_DUAL` | Support vector regression, L2 loss, dual |
| 13 | `L2R_L1LOSS_SVR_DUAL` | Support vector regression, L1 loss, dual |
| 21 | `ONECLASS_SVM` | One-class support vector machine |

Solvers 0 to 7 handle two or more classes. The solver numbers are those of
LIBLINEAR, so a parameter file for the C library keeps its meaning.

## Use it

The crate is called `rust-liblinear`, because another crate has the name
`liblinear`. In your code it is `liblinear`:

```toml
[dependencies]
rust-liblinear = "0.1"
```

Read a LIBSVM data file, train, save the model and predict:

```rust,no_run
use liblinear::{Model, Parameter, SolverType, read_libsvm, train};

let data = read_libsvm("heart_scale", 1.0)?; // 1.0 adds a bias feature
let parameter = Parameter { c: 4.0, ..Parameter::new(SolverType::L2rLr) };
let model = train(&data, &parameter)?;
model.save("heart.model")?;

let model = Model::load("heart.model")?;
let test = model.read_libsvm("heart_scale.test")?;
let labels = model.predict(&test)?;
let probabilities = model.predict_probability(&test)?;
# Ok::<(), liblinear::Error>(())
```

`Problem::new` takes rows from memory. `Parameter::new` gives the defaults of
the C `train` command for each solver.

Choose C by cross-validation:

```rust
use liblinear::{Parameter, SolverType, cross_validation, find_parameters, parse_libsvm};

let data = parse_libsvm("+1 1:1\n-1 1:-1\n+1 1:2\n-1 1:-2\n", -1.0)?;
let parameter = Parameter::new(SolverType::L2rLr);
let best = find_parameters(&data, &parameter, 2, None, None)?;
let predicted = cross_validation(&data, &Parameter { c: best.c, ..parameter }, 2)?;
assert_eq!(predicted, data.labels);
# Ok::<(), liblinear::Error>(())
```

`find_parameters_with_threads` does the same search on many threads and
returns the same bits as the C search. Solvers 0 and 2 share the folds, and
solver 11 shares its values of p, at most 20.

Give each training row its own weight. This is not in the C library:

```rust
use liblinear::{Parameter, SolverType, parse_libsvm, train_with_row_weights};

let data = parse_libsvm("+1 1:1\n-1 1:1\n", -1.0)?;
let parameter = Parameter::new(SolverType::L2rLr);
let model = train_with_row_weights(&data, &parameter, &[1.0, 3.0])?;
assert_eq!(model.predictions, [-1.0, -1.0]);
# Ok::<(), liblinear::Error>(())
```

A weight multiplies C for its row. With all weights at 1, the result has the
same bits as `train`. `cross_validation_with_row_weights` and the option
`-W file` of `liblinear-train` take the same weights.

Get probabilities from a support vector solver. This is not in the C library,
which gives them only for logistic regression:

```rust
use liblinear::{Parameter, SolverType, calibrate, parse_libsvm, train};

let data = parse_libsvm("+1 1:3\n-1 1:-2\n+1 1:-1\n-1 1:1\n+1 1:2\n-1 1:-3\n", 1.0)?;
let parameter = Parameter::new(SolverType::L2rL2lossSvcDual);
let model = train(&data, &parameter)?;
let calibration = calibrate(&data, &parameter, 3, std::num::NonZeroUsize::MIN)?;
let probabilities = calibration.predict_probability(&model, &data)?;
assert_eq!(probabilities.len(), 6);
# Ok::<(), liblinear::Error>(())
```

`calibrate` trains one more model for each fold. Solvers 1, 2 and 5 give good
values. With three classes or more, solver 3 gives poor ones: see
[CONTRACT.md](CONTRACT.md).

### Commands

`liblinear-train` and `liblinear-predict` take the options of the C commands
`train` and `predict`, and write the same model and prediction files:

```sh
cargo install rust-liblinear
liblinear-train -s 0 -c 4 -B 1 heart_scale heart.model
liblinear-predict -b 1 heart_scale.test heart.model heart.out
liblinear-train -C -s 0 heart_scale   # search the best C
```

`--json` prints the result as one JSON line. `--help` lists all options.

Things to know:

- Feature indices start at 1 and increase within each row.
- Set `bias` to a nonnegative number to add a bias feature to each row.
- `train` borrows its inputs and returns an owned `Model`. Use
  `set_message_handler` to receive the solver's progress and warnings as C
  prints them. Each call starts the random stream at
  seed 1, as the C library does.
- `Model` holds the weights, `rho` for one-class models, the labels, and the
  decision values and predictions for the training rows. `Model::predict` and
  `Model::decision_values` score another `Problem`.
- `train_without_scores` gives the same model without those decision values
  and predictions, as the C library does. It saves one pass over the rows.
- `Error` names the failed check and the correction.
- Results are the same on every run and every thread count on one CPU type.
  Only `cross_validation_with_threads`, `cross_validation_with_row_weights`,
  `find_parameters_with_threads` and `calibrate` start threads.

[CONTRACT.md](CONTRACT.md) lists the units, shapes, error rules and the
source map for every solver.

## How the match is checked

1. **Frozen reference.** `vendor/liblinear/` holds the unchanged LIBLINEAR 2.50
   source and its BLAS files. `reference/` holds 158 input cases, covering all 12 solvers, and the results of the C program for each case, built with g++ at `-O0` and `-O2`. The two builds agree exactly.
2. **Exact comparison.** The tests require equal floating-point bits for every
   output field: weights, decision values, predictions, labels and `rho`.
   [reference/tolerances.json](reference/tolerances.json) states the rule for
   each field.
3. **The calls around training.** `reference/interface/` holds the C results
   for model files, probabilities, weight access, cross-validation, parameter
   search and 18 command lines. Model files, prediction files and result lines
   must have equal bytes; all other values must have equal bits.
4. **Edge cases.** Cases cover `C` from 1e-6 to 1e6, `eps` from 1e-1 to 1e-8,
   class weights, bias on, off and free, zero columns, copied rows, one-row
   problems, and the iteration-limit exits.
5. **Mutation checks.** A changed log, sum order, random generator, sort,
   shrinking rule or threshold must fail the comparison. Each has an ignored
   test that shows the failure.

Per-solver counts and the commands to reproduce them are in
[docs/PARITY.md](docs/PARITY.md).

### What is not proven

- Bit equality holds on the saved cases. It does not prove other inputs.
- The `exp` and `log` tables match glibc 2.39. Another C library needs the same
  table test before claiming the same result.
- Nonfinite inputs have no solver result. A `nu` of 1 has no finite one-class
  result.

## Measured speed and memory

On 20 dataset and solver pairs, this crate trained faster than C LIBLINEAR in 15
and C in 5, all five on a9a. Prediction is faster in 13; in the other 7, C is
ahead by about 1 percent or less. Each value divides the median of Rust by the
median of C, so lower is better for Rust:

| | Lowest | Geometric mean | Highest | C is better in |
| --- | ---: | ---: | ---: | ---: |
| Training time, `train_without_scores` | 0.613 | 0.824 | 1.047 | 5 of 20 |
| Training time, `train` | 0.654 | 0.908 | 1.290 | 7 of 20 |
| Prediction time | 0.792 | 0.947 | 1.007 | 7 of 20 |
| Peak memory | 0.653 | 0.795 | 1.004 | 1 of 20 |

`train` also scores the training rows, which C `train` does not do. Until the
last report, only `train` was timed. `train_without_scores` does the same work
as C. The memory gain since the last report is in the reader of the test cases,
not in the solvers.

The CPU was an AMD Ryzen 9 9900X. Builds used rustc 1.101.0 in release mode and
g++ 16.2.1 at `-O2`. See [docs/PERFORMANCE.md](docs/PERFORMANCE.md) for each
pair, the method and the limits.

## Build and test

Use the latest stable Rust, now 1.101. Edition 2024.

```sh
cargo fmt --all -- --check
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo nextest run --locked --all-features
cargo test --locked --doc --all-features
cargo deny check
```

To check the saved reference against its source, use Python 3.12, Bash and g++. No Python package and no network are needed.
These commands require a repository checkout (the script and reference data
are not in the published crate):

```sh
python3 scripts/check_reference.py
python3 scripts/check_reference.py --self-test
python3 scripts/check_interface.py
bash scripts/freeze_models.sh --check
```

`check_interface.py` and `freeze_models.sh` also need g++. Each builds the C
source three times, once with the address and undefined-behaviour sanitizers.

`python3 scripts/compare_commands.py --seed 1` compares the Rust commands with
the C commands on 400 new random data sets. Another seed makes other data.

`bash scripts/freeze_reference.sh` replaces the saved reference files. See
[reference/BUILD.md](reference/BUILD.md) for the build record and
[vendor/liblinear/PROVENANCE.md](vendor/liblinear/PROVENANCE.md) for the
source record. We start proofs and Miri (workflow `heavy.yml`) and fuzzing and
mutation runs ([docs/HEAVY_CHECKS.md](docs/HEAVY_CHECKS.md)) by hand; see
"Hand-run checks" in [CONTRACT.md](CONTRACT.md).

## Contributing and security

Send changes as pull requests; [CONTRIBUTING.md](CONTRIBUTING.md) lists the
gates. Report a vulnerability privately, as described in
[SECURITY.md](SECURITY.md).

## Other Rust ports

[`minuit2-rs`](https://github.com/machine-made/minuit2-rs) (function minimization), [`libsvm-rs`](https://github.com/machine-made/libsvm-rs) (support vector machines), [`osqp-rs`](https://github.com/machine-made/osqp-rs) (convex quadratic programs).

## Licence

BSD-3-Clause, the licence of the original LIBLINEAR. See [LICENSE](LICENSE)
and [NOTICE](NOTICE). The upstream terms are copied unchanged in
[THIRD-PARTY-NOTICES](THIRD-PARTY-NOTICES).
