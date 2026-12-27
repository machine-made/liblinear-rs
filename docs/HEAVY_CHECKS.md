<!-- SPDX-License-Identifier: BSD-3-Clause -->
# Heavy checks

Fuzzing and the mutation checks take hours, so we run them by hand on our own
machine. Run them from the repository root, in a clean clone:

```sh
bash scripts/heavy_x3.sh fuzz 300   # seconds for each target
bash scripts/heavy_x3.sh mutants    # all eight shards; "mutants 3" runs one
bash scripts/heavy_x3.sh all        # both, one after the other
```

Run one check at a time on a machine. The checks share `fuzz/`, `mutants.out/`
and the installed tools. They build and run the code of the clone under your
account, so check out only code that you trust.

`--dry-run` prints the commands. It installs nothing and runs no check. It asks
`cargo fuzz list` for the names of the targets. If `cargo-fuzz` is not installed,
it prints the commands once, with `TARGET` in place of the names.

## Fuzzing

The script runs each target that `cargo fuzz list` names, one after the other.
It needs `rustup`. It installs `cargo-fuzz` and the nightly compiler named in
`.github/workflows/heavy.yml` if they are missing, and removes at the end what
it installed.

`RESULT: OK` means that all targets passed and that `fuzz/artifacts/` holds no
file.

The fuzzer adds its new inputs to `fuzz/corpus/`. Do not commit them by accident.

## Mutation checks

The script needs `cargo-mutants` and `cargo-nextest`. Each mutant gets 300
seconds. Each shard prints the count of caught, missed, unviable and timed-out
mutants and the names of the missed ones.

`RESULT: DONE` means that every selected shard finished: `mutants 3` says
nothing about the other seven. Missed mutants and timeouts are findings to
review, so `mutants` still exits with 0. `all` exits with 1 if one of the two
checks failed, also after a `RESULT: DONE`.

### Mutants that the tests still miss

A full run on 2026-12-27 missed 286 of 2,859 mutants. 74 of them were in the
Kani proofs, which `.cargo/mutants.toml` now leaves out. New tests catch 96 of
the other 212. We read the code of the remaining 116. They stay in the count,
because a rule by name would also hide mutants that a test can catch.

| Kind of mutant | Why the tests miss it |
|---|---|
| `>` to `>=` where the code picks the larger or smaller of two numbers | At a tie both numbers are the same |
| `<` to `<=` before a step that a tie makes zero, such as a loss of `c * 0 * 0` | The result is the same |
| `*` to `/` with a label | The label is 1 or -1 |
| The sums over the start weights in solvers 5 and 6 | These solvers start from zero |
| The start value -1 of `gnorm1_init` | The first pass replaces it |
| Checks of lengths, `idx < n` and `f < -1e32` | Input that passes `validate` never fails them |
| `load_early`, `reject_row_length`, `draws_no_random_numbers` | They change the speed, not the result |
| The `mutated` branches of `shrink`, `dual_svr` and `oneclass_svm` | Only the tests that must fail use them |
| `sort`: the branch for `a < b` | Rust asks only if one number comes before the other |
| `at_bound` always true | The gradient test beside it already needs a value on its bound |
| `sum += size` to `-=`, and the start weights in the parameter search | The code squares the sum, and it replaces the start weights |
| `&&` to `\|\|` for the two limits in `pcg` | If only one limit holds, the next test stops the loop too |
| A strict limit such as `< 1e-12` to `<= 1e-12` | Needs a rounded sum with exactly this value. For the solvers, 40,000 to 400,000 random data sets had none. For `fit_curve` and `search_c` we did not search |

## Logs

The script prints the path of its log, a file in `target/heavy-checks/`.
`mutants.out/` holds the output of the last shard only; the log holds the
summary of each one. The checks run at low priority with two threads.

Kani and Miri stay in the workflow `heavy.yml`, which is also started by hand.
