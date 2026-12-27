# Performance against LIBLINEAR 2.50

These measurements compare this crate with the unchanged C library on 20
dataset and solver pairs. The date is 2026-12-27 and the commit is `eb25477`.
A ratio below 1 means Rust uses less time or memory. Each ratio divides the
Rust median by the C median. The first run supplies the table; the rerun stays
separate.

The CPU was an AMD Ryzen 9 9900X, x86_64, with one thread per process. The
kernel was Linux 7.3.10-5-omarchy. Rust used rustc 1.101.0 (2026-12-22) in
release mode. C used g++ 16.2.1 at `-O2`.

- **Training:** C is faster in 11 of the 20 pairs. The ratios range from
  **0.682 to 1.231**. Their geometric mean is **0.971**.
- **Prediction:** C is faster in 6 of the 20 pairs. The ratios range from
  **0.762 to 1.037**. Their geometric mean is **0.930**.
  These times favor Rust, because its `train` call scores the same rows just
  before; see the method below.
- **Peak memory:** C needs less in 15 of the 20 pairs. The ratios range from
  **0.869 to 1.728**. Their geometric mean is **1.133**.

| Dataset | Solver | Train Rust/C | Predict Rust/C | Peak RSS Rust/C |
| --- | ---: | ---: | ---: | ---: |
| a9a | 0 | 1.020 | 0.935 | 1.042 |
| a9a | 1 | 0.682 | 0.833 | 1.027 |
| a9a | 2 | 1.096 | 0.916 | 1.054 |
| a9a | 3 | 0.739 | 0.827 | 1.036 |
| a9a | 5 | 0.997 | 0.762 | 0.869 |
| a9a | 6 | 1.089 | 0.768 | 0.874 |
| a9a | 7 | 1.007 | 0.801 | 1.011 |
| rcv1_train.binary | 0 | 0.949 | 1.021 | 1.613 |
| rcv1_train.binary | 1 | 0.981 | 1.037 | 1.718 |
| rcv1_train.binary | 2 | 1.019 | 1.019 | 1.621 |
| rcv1_train.binary | 3 | 0.900 | 1.033 | 1.728 |
| rcv1_train.binary | 5 | 1.014 | 0.934 | 1.079 |
| rcv1_train.binary | 6 | 1.061 | 0.951 | 1.053 |
| rcv1_train.binary | 7 | 1.153 | 1.025 | 1.705 |
| satimage.scale | 4 | 0.699 | 0.898 | 1.009 |
| satimage.scale | 2 | 1.149 | 0.982 | 1.004 |
| cpusmall_scale | 11 | 1.231 | 0.972 | 0.936 |
| cpusmall_scale | 12 | 0.825 | 0.990 | 0.944 |
| cpusmall_scale | 13 | 0.907 | 0.985 | 0.939 |
| a9a | 21 | 1.145 | 1.008 | 1.063 |

The largest training ratios are solver 11 on cpusmall_scale (1.231), solver 7
on rcv1_train.binary (1.153), solver 2 on satimage.scale (1.149) and solver 21
on a9a (1.145).

## Method

1. Use all 20 pairs from the passing real-data parity report, with its parameters. Check the pinned download and text hashes. Keep the data outside the repository.
2. Build the unchanged C sources with `g++ -std=c++11 -O2`, as in `reference/BUILD.md`. Reuse the reference case reader. Build the Rust example with `cargo build --locked --release --example speed_vs_c`.
3. Warm up each program once per pair. Run ten C/Rust pairs in that order, one thread per process, at nice 19 under `jobscope`.
4. Use a monotonic clock inside each process around train and predict calls only. Leave file reads, startup and output outside the clocks.
5. Record the median, minimum and maximum of each time. Use GNU time `%M` for each process peak RSS in KiB. Report its median and range, plus the Rust/C ratios.

Rust's public `train` also validates the inputs and scores the training rows.
The C `train` call does not score them. Rust's `predict` allocates its result;
the C driver fills a result vector allocated before the clock starts. Both
predict on the training rows. The prediction times favor Rust: its `train` call
scored the same rows just before in the same process, so memory for the scores
was already in use. The first prediction in a new process can take longer, and
this report doesn't measure it. Peak RSS covers the whole process, including
its case reader and retained model. It does not isolate solver workspace.
The driver checksum checks the prediction count and sum. It does not replace
the bit comparisons in [PARITY.md](PARITY.md).

In the self-test, the same C program ran against itself. The ratio was
**1.02098**, inside the limits 0.97 and 1.03. In the rerun, all 40 time ratios
stayed within 10 percent of the first run. The largest change was **3.360%**.
Two training ratios on a9a are too close to 1 to call: solver 5 gave 0.997 and
then 1.004, and solver 7 gave 1.007 and then 0.986. No results from different
runs are averaged. Other programs used up to about one core for short times
during the run.

Five pairs exceed the memory follow-up limit of 1.5 times C: solvers 0, 1, 2,
3 and 7 on rcv1_train.binary. No pair exceeds 2 times C for training or
prediction.

These numbers do not show performance on other machines, other datasets or
other parameters. They do not test multiple threads. Different case readers
can affect peak RSS. The timing differences do not isolate algorithm cost.
The JSON contains both runs, all samples, compiler versions, the source commit,
and hashes of the data, cases, harness and binaries:
[reference/perf/speed_vs_c.json](../reference/perf/speed_vs_c.json).

An earlier version of this page showed measurements of 2026-12-07. They used an
Intel Xeon E5-2620 v3, rustc 1.99.1 and g++ 15.2.0. The machine, the compilers
and the code are all different now. So the difference between the two tables is
not the effect of any one change.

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

## Two versions against each other

`scripts/speed_commits.py` times commits of this repository against each other
and against C, on the same machine in the same rounds. This run compares
`eb25477`, which made solvers 1, 3, 4, 7, 12 and 13 faster, with `f550aa5`, the
commit before it. Each value divides medians of 15 rounds.

| Dataset | Solver | New/old | Old/C | New/C |
| --- | ---: | ---: | ---: | ---: |
| a9a | 1 | 0.667 | 1.035 | 0.691 |
| a9a | 3 | 0.686 | 1.083 | 0.743 |
| a9a | 4 | 0.677 | 1.155 | 0.782 |
| a9a | 7 | 0.873 | 1.151 | 1.005 |
| rcv1_train.binary | 1 | 0.860 | 1.119 | 0.963 |
| rcv1_train.binary | 3 | 0.831 | 1.074 | 0.893 |
| rcv1_train.binary | 4 | 0.577 | 1.256 | 0.724 |
| rcv1_train.binary | 7 | 0.974 | 1.196 | 1.165 |
| satimage.scale | 1 | 0.908 | 1.093 | 0.992 |
| satimage.scale | 3 | 0.904 | 1.080 | 0.977 |
| satimage.scale | 4 | 0.574 | 1.215 | 0.697 |
| satimage.scale | 7 | 0.896 | 1.219 | 1.093 |
| cpusmall_scale | 12 | 0.747 | 1.100 | 0.821 |
| cpusmall_scale | 13 | 0.798 | 1.152 | 0.919 |

The geometric mean over these 14 pairs is **0.773** for new against old and
**0.878** for new against C. C is still faster with solver 7 on
rcv1_train.binary and satimage.scale. On a9a with solver 7 the two are equal
within the noise. The old program ran a second time in each round; its median
stayed within 0.8 percent of the first. For all 14 pairs the model files of both
commits equal those of the C program, byte for byte. All samples are in
[reference/perf/speed_commits.json](../reference/perf/speed_commits.json).

```sh
export LIBLINEAR_REAL_DATA_CACHE=/absolute/cache
python3 -I /absolute/repo/scripts/speed_commits.py /absolute/new-folder f550aa5 eb25477
```
