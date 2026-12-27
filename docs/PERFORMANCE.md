# Performance against LIBLINEAR 2.50

These measurements compare this crate with the unchanged C library on 20
dataset and solver pairs. The date is 2026-12-27 and the commit is `4b3a92b`.
A ratio below 1 means Rust uses less time or memory. Each ratio divides the
Rust median by the C median. The first run supplies the table; the rerun stays
separate.

**The timed training call has changed.** C `train` does not score the training
rows, but `train` in this crate does. Since this report the training column
times the new call `train_without_scores`, which does the same work as C `train`
and gives the same model. The next column shows `train`, the call of the earlier
reports.

The CPU was an AMD Ryzen 9 9900X, x86_64, with one thread per process. The
kernel was Linux 7.3.10-5-omarchy. Rust used rustc 1.101.0 (2026-12-22) in
release mode. C used g++ 16.2.1 at `-O2`.

- **Training:** C is faster in 5 of the 20 pairs, all on a9a, by 0.4 to 4.7
  percent, and by up to 8.4 percent in the rerun. The ratios range from **0.613 to 1.047**. Their geometric mean is
  **0.824**.
- **`train`, which also scores the training rows:** C is faster in 7 of the 20
  pairs. The ratios range from **0.654 to 1.290**. Their geometric mean is
  **0.908**.
- **Prediction:** C is faster in 7 of the 20 pairs, all on a9a, by less than 1
  percent. The ratios range from **0.792 to 1.007**. Their geometric mean is
  **0.947**.
- **Peak memory:** C needs less in 1 of the 20 pairs. The ratios range from
  **0.653 to 1.004**. Their geometric mean is **0.795**. The gain over the
  earlier report is in the reader of the test cases, not in the solvers; see
  below.

| Dataset | Solver | Train Rust/C | `train` with scores Rust/C | Predict Rust/C | Peak RSS Rust/C |
| --- | ---: | ---: | ---: | ---: | ---: |
| a9a | 0 | 1.012 | 1.112 | 1.007 | 0.937 |
| a9a | 1 | 0.665 | 0.681 | 1.007 | 0.985 |
| a9a | 2 | 1.038 | 1.216 | 1.004 | 0.929 |
| a9a | 3 | 0.696 | 0.737 | 1.007 | 0.984 |
| a9a | 5 | 1.004 | 1.019 | 1.005 | 0.858 |
| a9a | 6 | 1.047 | 1.172 | 1.005 | 0.872 |
| a9a | 7 | 0.983 | 1.015 | 1.006 | 1.004 |
| rcv1_train.binary | 0 | 0.613 | 0.654 | 0.936 | 0.714 |
| rcv1_train.binary | 1 | 0.663 | 0.782 | 0.936 | 0.709 |
| rcv1_train.binary | 2 | 0.708 | 0.775 | 0.929 | 0.712 |
| rcv1_train.binary | 3 | 0.750 | 0.789 | 0.930 | 0.707 |
| rcv1_train.binary | 5 | 0.964 | 0.997 | 0.792 | 0.706 |
| rcv1_train.binary | 6 | 0.865 | 0.971 | 0.814 | 0.715 |
| rcv1_train.binary | 7 | 0.740 | 0.839 | 0.939 | 0.705 |
| satimage.scale | 4 | 0.678 | 0.693 | 0.870 | 0.680 |
| satimage.scale | 2 | 0.788 | 0.807 | 0.867 | 0.653 |
| cpusmall_scale | 11 | 0.913 | 1.285 | 0.958 | 0.742 |
| cpusmall_scale | 12 | 0.793 | 0.818 | 0.989 | 0.789 |
| cpusmall_scale | 13 | 0.796 | 0.914 | 0.988 | 0.785 |
| a9a | 21 | 1.013 | 1.290 | 0.992 | 0.876 |

The largest training ratios are solver 6 (1.047) and solver 2 (1.038), both on
a9a. With `train` they are solver 21 on a9a (1.290) and solver 11 on
cpusmall_scale (1.285). These two train in a few milliseconds or less, so the
extra pass over the rows weighs most there.

## Method

1. Use all 20 pairs from the passing real-data parity report, with its parameters. Check the pinned download and text hashes. Keep the data outside the repository.
2. Build the unchanged C sources with `g++ -std=c++11 -O2`, as in `reference/BUILD.md`. Reuse the reference case reader. Build the Rust example with `cargo build --locked --release --example speed_vs_c`.
3. Warm up each program once per pair. Run ten rounds of C, `train_without_scores` and `train` in that order, one thread per process, at nice 19 under `jobscope`.
4. Use a monotonic clock inside each process around train and predict calls only. Leave file reads, startup and output outside the clocks.
5. Record the median, minimum and maximum of each time. Use GNU time `%M` for each process peak RSS in KiB. Report its median and range, plus the Rust/C ratios.

`train_without_scores` also validates the inputs, which C `train` does not do.
Rust's `predict` allocates its result; the C driver fills a result vector
allocated before the clock starts. Both predict on the training rows. The
prediction column is measured after `train_without_scores`, so neither program
has scored the rows before. In the earlier reports, `train` had scored the same
rows just before, and that made the prediction of this crate look faster than it
was.

Peak RSS covers the whole process, including its case reader and retained model.
It does not isolate solver workspace. The earlier report showed up to 1.73 times
the memory of C on rcv1_train.binary. That memory was in `read_problem`, which
reads the test cases for this comparison: it held the whole text of a file and
spare room in each row. Now it reads line by line. The solvers need as much
memory as before.
The driver checksum checks the prediction count and sum. It does not replace
the bit comparisons in [PARITY.md](PARITY.md).

In the self-test, the same C program ran against itself. The ratio was
**0.99551**, inside the limits 0.97 and 1.03. In the rerun, all 60 time ratios
stayed within 10 percent of the first run. The largest change was **4.421%**.
C was faster in the same 5 training pairs and the same 7 prediction pairs in
both runs. Two of them, solvers 0 and 21 on
a9a, are too close to call: this crate was faster in 2 to 5 of 10 rounds. No
results from different runs are averaged. Other programs used up to about one
core for short times during the run.

No pair exceeds the memory follow-up limit of 1.5 times C. No pair exceeds 2
times C for training or prediction.

These numbers do not show performance on other machines, other datasets or
other parameters. They do not test multiple threads. Different case readers
can affect peak RSS. The timing differences do not isolate algorithm cost.
The JSON contains both runs, all samples, compiler versions, the source commit,
and hashes of the data, cases, harness and binaries:
[reference/perf/speed_vs_c.json](../reference/perf/speed_vs_c.json).

Earlier versions of this page showed measurements of 2026-12-07 on another
machine and of `eb25477` on this machine.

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
`4b3a92b` with `eb25477`, the commit of the report before. Each value divides
medians of 15 rounds. "New/old" compares `train_without_scores` with the old
`train`. "Both `train`" compares the same call in both commits, so it shows the
effect of the faster code alone.

| Dataset | Solver | New/old | New/old, both `train` | Old/C | New/C |
| --- | ---: | ---: | ---: | ---: | ---: |
| a9a | 1 | 0.977 | 1.001 | 0.682 | 0.666 |
| a9a | 2 | 0.944 | 1.093 | 1.085 | 1.025 |
| a9a | 3 | 0.963 | 1.022 | 0.728 | 0.702 |
| a9a | 4 | 0.996 | 1.005 | 0.780 | 0.777 |
| a9a | 7 | 0.972 | 1.013 | 1.003 | 0.975 |
| rcv1_train.binary | 1 | 0.672 | 0.777 | 1.000 | 0.672 |
| rcv1_train.binary | 2 | 0.684 | 0.747 | 1.022 | 0.699 |
| rcv1_train.binary | 3 | 0.840 | 0.895 | 0.894 | 0.751 |
| rcv1_train.binary | 4 | 0.925 | 0.934 | 0.733 | 0.678 |
| rcv1_train.binary | 7 | 0.654 | 0.741 | 1.180 | 0.772 |
| satimage.scale | 1 | 0.885 | 0.891 | 0.910 | 0.805 |
| satimage.scale | 2 | 0.682 | 0.700 | 1.133 | 0.773 |
| satimage.scale | 3 | 0.906 | 0.936 | 0.866 | 0.784 |
| satimage.scale | 4 | 0.980 | 0.999 | 0.695 | 0.681 |
| satimage.scale | 7 | 0.848 | 0.857 | 1.096 | 0.929 |
| cpusmall_scale | 11 | 0.735 | 1.020 | 1.237 | 0.909 |
| cpusmall_scale | 12 | 0.984 | 1.005 | 0.809 | 0.795 |
| cpusmall_scale | 13 | 0.880 | 1.008 | 0.905 | 0.796 |

The geometric means over these 18 pairs are **0.854** for new against old,
**0.917** for the same call in both, and **0.782** for new against C. `train`
itself takes up to 30 percent less time on satimage.scale and rcv1_train.binary.
On a9a and cpusmall_scale it did not become faster, and on a9a with solver 2 it
takes 9 percent more. The new reader explains this: the old one left free memory
behind, and `train` used it for the scores. With the old reader put back into
the new code, `train` was not slower than before in a separate test. The old program ran a second time in each
round; its median stayed within 1.2 percent of the first, except for solver 7 on
rcv1_train.binary with 4.5 percent. For all 18 pairs the model files of both
commits equal those of the C program, byte for byte. All samples are in
[reference/perf/speed_commits.json](../reference/perf/speed_commits.json).

```sh
export LIBLINEAR_REAL_DATA_CACHE=/absolute/cache
PAIRS="a9a:1 a9a:2 a9a:3 a9a:4 a9a:7 rcv1_train.binary:1 rcv1_train.binary:2 \
  rcv1_train.binary:3 rcv1_train.binary:4 rcv1_train.binary:7 satimage.scale:1 \
  satimage.scale:2 satimage.scale:3 satimage.scale:4 satimage.scale:7 \
  cpusmall_scale:11 cpusmall_scale:12 cpusmall_scale:13" \
  python3 -I /absolute/repo/scripts/speed_commits.py /absolute/new-folder eb25477 4b3a92b
```
