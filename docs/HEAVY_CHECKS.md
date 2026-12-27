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

## Logs

The script prints the path of its log, a file in `target/heavy-checks/`.
`mutants.out/` holds the output of the last shard only; the log holds the
summary of each one. The checks run at low priority with two threads.

Kani and Miri stay in the workflow `heavy.yml`, which is also started by hand.
