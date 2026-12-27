# Reference files

`corpus/` holds the inputs. `golden/O0/` and `golden/O2/` hold one JSON file for
each input. `MANIFEST.sha256` checks all input and result files, the driver,
`BUILD.md`, `spread.json` and `real_data_manifest.json`. File paths in the
manifest start at this folder.
The checker also checks the upstream hashes in `vendor/liblinear/PROVENANCE.md`.

## Input format

Each case is a text file. The header has these fields:

| Field | Value |
| --- | --- |
| solvers | One or more solver numbers from `linear.h` |
| C | Cost parameter |
| eps | Stop limit |
| bias | Negative to omit the bias feature; otherwise its value |
| p | Regression loss width |
| nu | One-class parameter |
| regularize_bias | 1 to apply the penalty to the bias, 0 to omit it |
| weights | Count, then pairs of class label and class weight |
| features | Feature count, before the bias feature |
| rows | Row count |
| data | End of the header |

Rows after `data` use LIBSVM text: a label, then ordered `index:value` pairs.
The driver adds the bias feature and the end marker. An explicit feature count
keeps the size of a feature that is zero in all rows.

The generator uses `random.Random(0xC0FFEE)`. Each solver gets `heart_scale`, a
dense case with 200 rows and 20 features, and a sparse case with 500 rows and
300 features. The sparse case has six nonzero entries per row, or 2 percent.
The `heart_scale` rows are copied as given, also for regression. Solver 21
ignores row labels; the seeded one-class cases use label 1.

Small cases cover C of `1e-6` and `1e6`, eps of `1e-1` and `1e-8`, bias of -1
and 1, a class weight of 10, a zero feature, a copied row and a single row.
Class weights apply to solvers 0 through 7. Solver 21 rejects a bias feature,
so it has no bias-on case. The free-bias cases use only the five solvers that
accept this option: 0, 2, 5, 6 and 11. Solver 4 also has a three-class case.

The analytic case runs solvers 1 and 2 on two rows: `1 1:1` and `-1 1:-1`.
It uses C of 1000, eps of `1e-8` and no bias. Its objective is
`0.5*w*w + C*sum(max(0, 1-y*w*x)^2)`. The minimum has
`w = 4*C/(1+4*C) = 4000/4001`. The checker uses an absolute limit of `1e-4`.
The freeze stops if this check fails.

## Result format

Each JSON file has a `runs` array, with one entry per solver in the input.
Each entry holds the solver, C, eps, bias, feature and class counts, class
labels, model weights, decision values and predictions for all input rows.
The `rho` value is set only for solver 21; it is null for all other solvers.
Class labels are null for regression and one-class models, as in the original.

Weights use the upstream layout: feature first, then class. A bias weight,
if present, is the last feature. A two-class model has one weight per feature,
except solver 4, which has one per class. Other models have one per class.
Each row of `decision_values` has the same number of columns. All model
doubles use 17 significant digits. The driver calls `srand(1)` before each fit.

`spread.json` groups numeric leaves by output field. Array indices share one
field. Each field records the count and the largest absolute and relative
difference. The relative difference is `abs(O2-O0)/max(abs(O0),abs(O2))`, or
zero when both values are zero. Both total and per-case measurements are saved.
The checker makes this report again and requires an exact match.

The self-test changes one byte of a result in a temporary copy and checks for
exit 1. It then removes solver 21, rebuilds the manifest and spread in that
copy, and checks for exit 1 from the solver check. It also checks the spread
function with known unequal values. The saved reference files are kept intact.

## The calls around training

`interface/` holds the C results for model files, probabilities, weight access,
cross-validation, parameter search and the two commands.
`scripts/check_interface.py` writes the cases in `interface/corpus/` with seed
`0xC0FFEE`, builds `driver/interface_driver.cpp` and the C commands with `-O0`,
with `-O2` and with sanitizers, and requires equal files from all three.
`numbers.json` holds 2500 doubles by their bits, with the C text for `%.17g`
and `%g`. `commands.json` holds command lines with their files and output.
The driver calls `srand(1)` before each call.

## Model files

`models/` holds the file that C `save_model` writes for each case and solver
of `corpus/`: 159 model files from 158 cases. They are joined into one file for
each solver, `solverN.txt`, so that a change to them stays small enough to
review. A line `== CASE.solverN.model` stands before the unchanged bytes of each.
`bash scripts/freeze_models.sh` writes them with `driver/model_driver.cpp`, only
if the folder does not exist. With `--check`, the script makes them again and
compares the bytes with the saved files. Both modes require equal files from
builds with `-O0`, with `-O2` and with sanitizers. The driver also loads each
file in C. The loaded model must give the same decision values by bits and the
same file when it is saved again.

`small/` holds 35 small data sets in the format of `corpus/`. We made them with
a random generator and kept those that make a planted error in a solver visible.
A file `CASE.init` holds the start weights of that case, one on each line. The
C model files are in `small_models/`, from the same script and driver, and are
joined in the same way.
