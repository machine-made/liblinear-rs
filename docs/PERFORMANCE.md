# Performance against LIBLINEAR 2.50

These stage A measurements compare the faithful port with the unchanged C
library. They cover 20 dataset and solver pairs on 2026-12-07. A ratio below
1 means Rust uses less time or memory. Each ratio divides the Rust median
by the C median. The first run supplies the table; the rerun stays separate.

The CPU was an Intel Xeon E5-2620 v3 at 2.40 GHz, x86_64. The kernel was
Linux 7.0.0-44-generic. Rust used rustc 1.99.1 (2026-10-13) in release mode.
C used g++ 15.2.0.

| Dataset | Solver | Train Rust/C | Predict Rust/C | Peak RSS Rust/C |
| --- | ---: | ---: | ---: | ---: |
| a9a | 0 | 1.216 | 1.539 | 1.058 |
| a9a | 1 | 1.061 | 1.540 | 1.073 |
| a9a | 2 | 1.344 | 1.544 | 1.068 |
| a9a | 3 | 1.092 | 1.539 | 1.073 |
| a9a | 5 | 1.025 | 1.505 | 1.012 |
| a9a | 6 | 1.218 | 1.500 | 1.011 |
| a9a | 7 | 1.176 | 1.538 | 1.054 |
| rcv1_train.binary | 0 | 1.001 | 1.143 | 1.608 |
| rcv1_train.binary | 1 | 1.206 | 1.171 | 1.721 |
| rcv1_train.binary | 2 | 1.068 | 1.157 | 1.619 |
| rcv1_train.binary | 3 | 1.091 | 1.173 | 1.720 |
| rcv1_train.binary | 5 | 1.095 | 1.034 | 1.082 |
| rcv1_train.binary | 6 | 1.389 | 1.096 | 1.079 |
| rcv1_train.binary | 7 | 1.243 | 1.167 | 1.704 |
| satimage.scale | 4 | 1.730 | 1.189 | 0.982 |
| satimage.scale | 2 | 1.099 | 1.190 | 0.995 |
| cpusmall_scale | 11 | 1.722 | 1.843 | 0.916 |
| cpusmall_scale | 12 | 1.053 | 1.837 | 0.911 |
| cpusmall_scale | 13 | 1.194 | 1.835 | 0.911 |
| a9a | 21 | 1.555 | 1.408 | 1.077 |

The training ratio range is **1.001 to 1.730**. The prediction
ratio range is **1.034 to 1.843**. The peak resident memory
ratio range is **0.911 to 1.721**.

1. Use all 20 pairs from the passing real-data parity report, with its parameters. Check the pinned download and text hashes. Keep the data outside the repository.
2. Build the unchanged C sources with `g++ -std=c++11 -O2`, as in `reference/BUILD.md`. Reuse the reference case reader. Build the Rust example with `cargo build --locked --release --example speed_vs_c`.
3. Warm up each program once per pair. Run ten C/Rust pairs in that order, one thread per process, at nice 19 under `jobscope`.
4. Use a monotonic clock inside each process around train and predict calls only. Leave file reads, startup and output outside the clocks.
5. Record the median, minimum and maximum of each time. Use GNU time `%M` for each process peak RSS in KiB. Report its median and range, plus the Rust/C ratios.

Rust's public `train` also validates the inputs and scores the training rows.
The C `train` call does not score them. Rust's `predict` allocates its result;
the C driver fills a result vector allocated before the clock starts. Both
predict on the training rows. Peak RSS covers the whole process, including
its case reader and retained model. It does not isolate solver workspace.
The driver checksum checks the prediction count and sum. It does not replace
the bit comparisons in [PARITY.md](PARITY.md).

The same-binary self-test gave **0.99938**, inside 0.97 to
1.03. In the final rerun, all 40 time ratios stayed within 10 percent of the
first run. The largest training change was **0.578%**
(`rcv1_train.binary`, solver 7). The largest prediction change was **0.591%**
(`rcv1_train.binary`, solver 5). No results from different runs are averaged.

The 13 Nov report, kept outside this repository, recorded a **12.67%**
prediction-ratio change for `rcv1_train.binary`, solver 0. This JSON does not
include that run. Its repeatability note still uses the script's fixed
sentence about WSL2 scheduling. This run's kernel is Linux 7.0.0-44-generic.

Five pairs exceed the memory follow-up limit of 1.5 times C. No pair exceeds
2 times C for training or prediction. The next work is to measure these memory
costs before changing the port:

- Measure and reduce peak memory for `rcv1_train.binary`, solver 0: 1.608 times C
- Measure and reduce peak memory for `rcv1_train.binary`, solver 1: 1.721 times C
- Measure and reduce peak memory for `rcv1_train.binary`, solver 2: 1.619 times C
- Measure and reduce peak memory for `rcv1_train.binary`, solver 3: 1.720 times C
- Measure and reduce peak memory for `rcv1_train.binary`, solver 7: 1.704 times C

These numbers do not show performance on other machines, other datasets or
other parameters. They do not test multiple threads. Different case readers
can affect peak RSS. The timing differences do not isolate algorithm cost.
The JSON contains both runs, all samples, compiler versions, the source commit,
and hashes of the data, cases, harness and binaries:
[reference/perf/speed_vs_c.json](../reference/perf/speed_vs_c.json).

Run the following from any directory. Replace both absolute paths. A new
baseline run refuses to overwrite a saved report: first move that report to
the external cache to preserve it. `--rerun` keeps the baseline and requires
the same machine, compilers, inputs, harness and binaries. A later commit is
allowed when those hashes stay the same. The script records each run's commit.

```sh
export RAYON_NUM_THREADS=2 CARGO_BUILD_JOBS=2
export LIBLINEAR_REAL_DATA_CACHE=/absolute/cache
jobscope python3 -I /absolute/repo/scripts/speed_vs_c.py --self-test
jobscope python3 -I /absolute/repo/scripts/speed_vs_c.py
jobscope python3 -I /absolute/repo/scripts/speed_vs_c.py --rerun
```
