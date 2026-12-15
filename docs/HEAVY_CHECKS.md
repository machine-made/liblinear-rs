<!-- SPDX-License-Identifier: BSD-3-Clause -->
# Heavy checks

Run from the repository root on x3, in a clean copy of the branch:

```sh
flock "${HEAVY_LOCK:-~/.heavy.lock}" bash scripts/heavy_x3.sh fuzz 300
flock "${HEAVY_LOCK:-~/.heavy.lock}" bash scripts/heavy_x3.sh mutants
```

The script prints the log path it uses. Fuzzing runs `read_problem`, `train`, and `predict` in sequence for 300 seconds each. `RESULT: OK` means all three passed and `fuzz/artifacts/` holds no files. The script removes the nightly toolchain and `cargo-fuzz` it installed when the run ends. Check `rustup toolchain list` for stable only after the run.

Mutation runs all eight shards in sequence with `--timeout 300`. Each shard prints counts for caught, missed, unviable, and timed-out mutants, followed by the missed mutant names. `RESULT: DONE` means every shard finished. The script exits 0 after that line; missed mutants and timeouts are findings to review, not a failed run. The final shard output remains in `mutants.out/`; all shard summaries remain in the log.

The script prints logs to the terminal and saves them in a timestamped directory. Use `mutants 0` through `mutants 7` to run one shard. Add `--dry-run` to see commands without installing tools or running checks. Cargo commands run under `jobscope` and `nice`, with `OMP_NUM_THREADS=2`, `RAYON_NUM_THREADS=2`, and `CARGO_BUILD_JOBS=2`.

Kani and Miri remain in `.github/workflows/heavy.yml` for manual Actions runs.