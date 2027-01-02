# Changelog

## Unreleased

- Matched C's handling of malformed numeric tokens, NUL bytes in data and model files, negative model feature counts, and raw bytes in command errors
- Matched the C commands' progress and warning output, numeric parsing, file opening order, and handling of NaN and infinity. The library exposes `set_message_handler` for progress and warnings
- Fixed a panic in `Model::decision_values` and `Model::predict`. It came from a hand-made model without features. Its class count did not fit in memory. Both functions return an error now, or an empty list if the data has no rows. Version 0.1.0 has this fault. Models from `train` or from a file cannot reach it
- Raised the minimum Rust version from 1.88 to 1.101. The crate supports only the latest stable Rust from now on, and the minimum rises with each new stable release. Cargo refuses to build this version with an older Rust. Version 0.1.0 still builds with Rust 1.88

## 0.1.0

The first release on crates.io.

- The crate is now called `rust-liblinear`, because another crate has the name `liblinear`. The library keeps the name `liblinear`, so `use liblinear::...` stays the same
- Added a reader for LIBSVM data files: `read_libsvm`, `parse_libsvm`, and `Model::read_libsvm` for rows to score with a model
- Added model files with the same bytes as C LIBLINEAR 2.50: `Model::save`, `Model::load`, `Model::to_text` and `Model::from_text`
- Added `Model::predict_probability` for the logistic regression solvers 0, 6 and 7; a row with very small probabilities gets their ratios, where C returns NaN
- Added `cross_validation` and `find_parameters` with the row order, the warm starts and the results of C
- Added `cross_validation_with_threads`, `find_parameters_with_threads` and the option `--threads`: the results have the same bits for any thread count
- Added `Model::coefficient`, `Model::intercept`, `Problem::new`, `Parameter::new`, `SolverType::name` and `SolverType::from_name`
- Added the commands `liblinear-train` and `liblinear-predict` with the options and output files of the C commands, and `--json`
- Added `train_with_row_weights` and `cross_validation_with_row_weights`: one weight for each row multiplies C. With all weights at 1 the result bits do not change
- Added the option `-W file` of `liblinear-train` for row weights
- Added `calibrate` and `Calibration`: probabilities for the solvers 0 to 7, also for support vector classification. The curve fit is the one of LIBSVM, with the same bits
- `train`, cross-validation and the search return an error if a model weight is infinite or NaN. C saves such a model
- Reduced the work of `train`. The result bits stay the same
- `train` scores the training rows once instead of twice
- Solvers 5 and 6 keep their columns in one block. They need less memory
- Solver 4 looks up the weights of one feature once
- Solvers 1, 3, 7, 12 and 13 keep the values of a row together and train faster. The result bits stay the same
- Solver 4 keeps the sums of up to four classes in registers and trains faster. The result bits stay the same
- Added `train_without_scores`: the same model as `train`, without the decision values and predictions of the training rows. C leaves them out too. `liblinear-train` uses it
- Training is faster on rows without gaps, such as those of a dense table: one check covers the whole row instead of one for each feature. The result bits stay the same
- `Model::predict` keeps the scores of one row at a time in memory, not those of all rows. The result bits stay the same
- `read_problem` reads a case file line by line and asks for less spare space in the rows. It needs less memory. The solvers need the same as before
- Lowered the minimum Rust version from 1.99.1 to 1.88
- Added saved C results for all these calls in `reference/interface`, and a script that makes them again with three builds, one with sanitizers
- Added the C model files for all 159 case and solver pairs of the reference corpus, with a script that makes them again and a test that requires equal bytes in both directions
- Added 35 small edge cases with their C model files, and tests for the rules of the training input
- Added a comparison of training time, prediction time and peak memory with LIBLINEAR 2.50 on 20 real dataset and solver pairs, measured again on 2026-12-27
- Added `scripts/speed_commits.py`: it times commits against each other and against C
- Fixed the reference check for the finished port; limited the crate package to library sources, benches, examples and release documents, excluding reference data and tests

## 0.0.1

- Added a pure Rust port of LIBLINEAR 2.50 with no C code, no unsafe code and no optional feature
- Added the 12 solvers 0 to 7, 11 to 13 and 21: logistic regression, support vector classification, multiclass classification, support vector regression and one-class detection
- Added the types `Problem`, `Parameter`, `Model`, `Feature`, `SolverType` and `Error`, the `train` call, `Model::predict` and `Model::decision_values`, and `read_problem` for case files
- Added errors that name the failed check and the correction, and index and overflow checks that return an error instead of a panic
- Added exact-bit results against the unchanged LIBLINEAR 2.50 source on 158 saved cases, built with g++ at `-O0` and `-O2`, and a script that checks the saved reference
- Added checks that the `exp` and `log` results, the random stream, the sort order and the BLAS sums match the C library by bits
- Added bit-identical results across runs and thread counts on one CPU type
- Added mutation checks that fail when a log, a sum order, the random generator, a sort, a shrinking rule or a threshold changes
- Added fuzz targets for the case reader, training and prediction, proof harnesses for index bounds, and Miri runs, started by hand in one workflow
- Added `CONTRACT.md` with units, shapes, error rules and a source map for every solver, and `docs/PARITY.md` with the result for each solver
- Added train and predict timings for five solvers; the crate makes no speed claim
