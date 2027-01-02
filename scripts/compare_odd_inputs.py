# SPDX-License-Identifier: BSD-3-Clause
"""Compare the commands with C on odd files and options.

Usage: python3 scripts/compare_odd_inputs.py [--large GB] C_FOLDER RUST_FOLDER
C folder: train and predict, built with `make` from LIBLINEAR 2.50.
Rust folder: target/debug or target/release, built with `cargo build --bins`.
It prints each difference and, at the end, the number of equal cases.
Every program call gets a hard memory limit of 2 GB. A call in which C or Rust asks for more is
printed as MEMORY-LIMIT. It is never equal, and it is not counted as a difference or a crash.
An unlisted memory limit or difference fails the comparison, as do Rust crashes and timeouts.
The cases in LARGE need the memory limit in GB that is given there. `--large GB` sets the limit and
runs the large cases that fit into it, and no others. Use it only in a Slurm job with enough memory.
A case that needs a higher limit is listed as NOT-RUN and never counts as equal.
This needs Linux with glibc and a C compiler.
"""

import argparse, hashlib, os, random, resource, subprocess, sys, tempfile


def outcome(c, rust, memory_hits):
    """Classify termination before comparing bytes or exit codes."""
    if any(isinstance(x, int) and x < 0 for x in rust):
        return "RUST-CRASH"
    if "timeout" in c or "timeout" in rust:
        return "TIMEOUT"
    if memory_hits:
        return "MEMORY-LIMIT"
    if any(isinstance(x, int) and x < 0 for x in c):
        return "C-CRASH"
    return "EQUAL" if c == rust else "DIFF"


def compared(c, rust, c_errors, rust_errors, memory_hits):
    result = outcome(c, rust, memory_hits)
    return "DIFF" if result == "EQUAL" and c_errors != rust_errors else result


# Only C undefined behavior or a crash may be accepted here. Each entry names
# one case, so a changed result must be inspected instead of silently ignored.
KNOWN = {
    "cnt nolabel nr_class +2 L1R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class +2 L2R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class +2 MCSVM_CS": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class -1 L1R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class -1 L2R_L2LOSS_SVR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class -1 L2R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class -1 MCSVM_CS": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class -1 ONECLASS_SVM": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class -2 L1R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class -2 L2R_L2LOSS_SVR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class -2 L2R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class -2 MCSVM_CS": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class -2 ONECLASS_SVM": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class -2147483648 L1R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class -2147483648 L2R_L2LOSS_SVR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class -2147483648 L2R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class -2147483648 MCSVM_CS": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class -2147483648 ONECLASS_SVM": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 0 L1R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 0 L2R_L2LOSS_SVR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 0 L2R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 0 MCSVM_CS": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 0 ONECLASS_SVM": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 02 L1R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 02 L2R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 02 MCSVM_CS": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 1 L1R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 1 L2R_L2LOSS_SVR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 1 L2R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 1 MCSVM_CS": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 1 ONECLASS_SVM": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 2 L1R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 2 L2R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 2 MCSVM_CS": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 2147483648 L1R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 2147483648 L2R_L2LOSS_SVR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 2147483648 L2R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 2147483648 MCSVM_CS": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 2147483648 ONECLASS_SVM": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 3 L1R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 3 L2R_L2LOSS_SVR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 3 L2R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 3 MCSVM_CS": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 3 ONECLASS_SVM": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 4294967298 L1R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 4294967298 L2R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 4294967298 MCSVM_CS": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 99999999999999999999 L1R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 99999999999999999999 L2R_L2LOSS_SVR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 99999999999999999999 L2R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 99999999999999999999 MCSVM_CS": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_class 99999999999999999999 ONECLASS_SVM": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature +2 L1R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature +2 L2R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature +2 MCSVM_CS": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature -1 L1R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature -1 L2R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature -1 MCSVM_CS": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature -2 L1R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature -2 L2R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature -2 MCSVM_CS": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature -2147483648 L1R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature -2147483648 L2R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature -2147483648 MCSVM_CS": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature 0 L1R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature 0 L2R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature 0 MCSVM_CS": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature 02 L1R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature 02 L2R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature 02 MCSVM_CS": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature 1 L1R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature 1 L2R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature 1 MCSVM_CS": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature 2 L1R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature 2 L2R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature 2 MCSVM_CS": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature 2147483648 L1R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature 2147483648 L2R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature 2147483648 MCSVM_CS": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature 3 L1R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature 3 L2R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature 3 MCSVM_CS": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature 4294967298 L1R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature 4294967298 L2R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature 4294967298 MCSVM_CS": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature 99999999999999999999 L1R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature 99999999999999999999 L2R_LR": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "cnt nolabel nr_feature 99999999999999999999 MCSVM_CS": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "empty file": ("DIFF", "C writes start[0] in a zero-length class array"),
    "model b nolabel": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "model nofeature ['-b', '1']": ("DIFF", "C uses a model header field it never set"),
    "model nofeature []": ("DIFF", "C uses a model header field it never set"),
    "model nolabel": (
        "C-CRASH",
        "C crashes while predicting with a missing label list or invalid model storage",
    ),
    "model norho ['-b', '1']": ("DIFF", "C uses a model header field it never set"),
    "model norho []": ("DIFF", "C uses a model header field it never set"),
    "model nosolver ['-b', '1']": ("DIFF", "C uses a model header field it never set"),
    "model nosolver []": ("DIFF", "C uses a model header field it never set"),
    "num label +inf": (
        "DIFF",
        "C casts a NaN, infinite or out-of-range class label to int (undefined)",
    ),
    "num label +nan": (
        "DIFF",
        "C casts a NaN, infinite or out-of-range class label to int (undefined)",
    ),
    "num label -1e400": (
        "DIFF",
        "C casts a NaN, infinite or out-of-range class label to int (undefined)",
    ),
    "num label -inf": (
        "DIFF",
        "C casts a NaN, infinite or out-of-range class label to int (undefined)",
    ),
    "num label -nan": (
        "DIFF",
        "C casts a NaN, infinite or out-of-range class label to int (undefined)",
    ),
    "num label -nan(1)": (
        "DIFF",
        "C casts a NaN, infinite or out-of-range class label to int (undefined)",
    ),
    "num label 0x1.fffffffffffff8p1023": (
        "DIFF",
        "C casts a NaN, infinite or out-of-range class label to int (undefined)",
    ),
    "num label 0x1p1024": (
        "DIFF",
        "C casts a NaN, infinite or out-of-range class label to int (undefined)",
    ),
    "num label 0x1p99999999999999999999": (
        "DIFF",
        "C casts a NaN, infinite or out-of-range class label to int (undefined)",
    ),
    "num label 100000000000000000000000000000": (
        "DIFF",
        "C casts a NaN, infinite or out-of-range class label to int (undefined)",
    ),
    "num label 1e400": (
        "DIFF",
        "C casts a NaN, infinite or out-of-range class label to int (undefined)",
    ),
    "num label 1e99999999999999999999": (
        "DIFF",
        "C casts a NaN, infinite or out-of-range class label to int (undefined)",
    ),
    "num label 9007199254740993": (
        "DIFF",
        "C casts a NaN, infinite or out-of-range class label to int (undefined)",
    ),
    "num label infinity": (
        "DIFF",
        "C casts a NaN, infinite or out-of-range class label to int (undefined)",
    ),
    "num label nan(0x8)": (
        "DIFF",
        "C casts a NaN, infinite or out-of-range class label to int (undefined)",
    ),
    "num label nan(1)": (
        "DIFF",
        "C casts a NaN, infinite or out-of-range class label to int (undefined)",
    ),
    "num n +inf": ("C-CRASH", "C crashes with an invalid nu value"),
    "num n +nan": ("C-CRASH", "C crashes with an invalid nu value"),
    "num n -1e-": ("C-CRASH", "C crashes with an invalid nu value"),
    "num n -1e400": ("C-CRASH", "C crashes with an invalid nu value"),
    "num n -inf": ("C-CRASH", "C crashes with an invalid nu value"),
    "num n -infinityx": ("C-CRASH", "C crashes with an invalid nu value"),
    "num n -nan": ("C-CRASH", "C crashes with an invalid nu value"),
    "num n -nan(1)": ("C-CRASH", "C crashes with an invalid nu value"),
    "num n 0x1.fffffffffffff8p1023": ("C-CRASH", "C crashes with an invalid nu value"),
    "num n 0x1p1024": ("C-CRASH", "C crashes with an invalid nu value"),
    "num n 0x1p99999999999999999999": ("C-CRASH", "C crashes with an invalid nu value"),
    "num n 100000000000000000000000000000": (
        "C-CRASH",
        "C crashes with an invalid nu value",
    ),
    "num n 1e400": ("C-CRASH", "C crashes with an invalid nu value"),
    "num n 1e99999999999999999999": ("C-CRASH", "C crashes with an invalid nu value"),
    "num n 9007199254740993": ("C-CRASH", "C crashes with an invalid nu value"),
    "num n infinit": ("C-CRASH", "C crashes with an invalid nu value"),
    "num n infinity": ("C-CRASH", "C crashes with an invalid nu value"),
    "num n nan(": ("C-CRASH", "C crashes with an invalid nu value"),
    "num n nan(0x8)": ("C-CRASH", "C crashes with an invalid nu value"),
    "num n nan(1)": ("C-CRASH", "C crashes with an invalid nu value"),
    "opt -n 2 -s 21": ("C-CRASH", "C crashes with an invalid nu value"),
    "train data nanlabel": (
        "DIFF",
        "C casts a NaN, infinite or out-of-range class label to int (undefined)",
    ),
    **{
        "later class -1 feature %s solver ONECLASS_SVM prob False" % feature: (
            "C-CRASH",
            "C accesses a decision value outside its empty array",
        )
        for feature in ("-1", "0", "2")
    },
    **{
        "later class 0 feature %s solver ONECLASS_SVM prob False" % feature: (
            "DIFF",
            "C accesses a decision value outside its empty array",
        )
        for feature in ("-1", "0", "2")
    },
}


def verdict(name, result, known=KNOWN):
    if result == "NOT-RUN":
        return "NOT-RUN"
    if result in ("RUST-CRASH", "TIMEOUT"):
        return "FAIL"
    if result == "EQUAL":
        return "STALE" if name in known else "EQUAL"
    return "KNOWN" if name in known and result == known[name][0] else "FAIL"


if "--test-counting" in sys.argv:
    for name, c, rust, expected in [
        ("both same signal", [-11, b""], [-11, b""], "RUST-CRASH"),
        ("both timeout", ["timeout", b"partial"], ["timeout", b"partial"], "TIMEOUT"),
        ("Rust alone signal", [0, b""], [-11, b""], "RUST-CRASH"),
        ("C signal, Rust timeout", [-11, b""], ["timeout", b"partial"], "TIMEOUT"),
        ("C signal, Rust normal", [-11, b""], [0, b""], "C-CRASH"),
        ("C timeout, Rust normal", ["timeout", b"partial"], [0, b""], "TIMEOUT"),
    ]:
        actual = outcome(c, rust, set())
        assert actual == expected, (name, actual)
        print(name + ": " + actual + ", not equal")
    sys.exit(0)

if "--test-new-difference" in sys.argv:
    sys.exit(1 if verdict("new", "DIFF") == "FAIL" else 0)

if "--test-rules" in sys.argv:
    known = {
        "c crash": ("C-CRASH", "C crashes"),
        "undefined": ("DIFF", "C reads an unset value"),
    }
    for name, result, expected in [
        ("new", "DIFF", "FAIL"),
        ("c crash", "C-CRASH", "KNOWN"),
        ("undefined", "DIFF", "KNOWN"),
        ("c crash", "EQUAL", "STALE"),
        ("new", "EQUAL", "EQUAL"),
        ("c crash", "RUST-CRASH", "FAIL"),
        ("c crash", "TIMEOUT", "FAIL"),
        ("new", "MEMORY-LIMIT", "FAIL"),
        ("c crash", "MEMORY-LIMIT", "FAIL"),
        ("c crash", "DIFF", "FAIL"),
        ("undefined", "C-CRASH", "FAIL"),
        ("new", "NOT-RUN", "NOT-RUN"),
        ("c crash", "NOT-RUN", "NOT-RUN"),
    ]:
        assert verdict(name, result, known) == expected, name
    assert (
        compared([0, b"same", b"file"], [0, b"same", b"file"], [b"C"], [b"Rust"], set())
        == "DIFF"
    )
    assert (
        compared([0, b"same", b"file"], [0, b"same", b"other"], [], [], set()) == "DIFF"
    )
    assert compared([0, b"same"], [1, b"same"], [], [], set()) == "DIFF"
    new_difference = subprocess.run(
        [sys.executable, __file__, "--test-new-difference"], check=False
    )
    assert new_difference.returncode == 1
    print("comparison rules: 16 pass; new difference exits 1")
    sys.exit(0)

cli = argparse.ArgumentParser()
cli.add_argument("c_folder")
cli.add_argument("rust_folder")
cli.add_argument("--case", help="run one exact case name")
cli.add_argument(
    "--large",
    type=float,
    metavar="GB",
    help="run only the large cases, with this memory limit per call",
)
args = cli.parse_args()
if args.large is not None and not 2 < args.large < 4096:
    cli.error("--large takes a limit in GB above 2")
LIMIT = int((args.large or 2) * 2**30)
SECONDS = 60 if args.large is None else 1800
LARGE = {"train data far550m": 12, "train data far": 40}
C, R = (os.path.abspath(x) + "/" for x in (args.c_folder, args.rust_folder))
good = "1 1:0.5 2:1\n-1 1:-1 2:0.3\n1 1:0.9 2:2\n-1 1:-0.4 2:-1\n1 1:0.2\n-1 2:-2\n"
M = "solver_type L2R_LR\nnr_class 2\nlabel 1 -1\nnr_feature 2\nbias -1\nw\n0.5 \n0.25 \n"
T = []


def t(n, text=good, o=[], m=None, p=[], scale=None, pt=good):
    T.append((n, text, o, m, p, scale, pt))


for n, l in dict(
    words="1 1:0.5 more words",
    space="1 1: 0.5",
    hex="1 1:0x1p-1",
    inf="1 1:inf",
    nan="1 1:nan",
    over="1 1:1e999",
    under="1 1:1e-310",
    crlf="1 1:1\r",
    labelcr="1\r",
    badval="1 1:2x",
    badidx="1 x:2",
    desc="1 2:1 1:1",
    neg="1 -1:1",
    zero="1 0:1",
    colon="1 1:2:3",
    wrap="1 4294967299:1",
    empty="",
    blank="  ",
    float="1.5 1:1",
    dupe="1 1:1 1:2",
    big="1 99999999999999999999:1",
    hexlabel="0x1 1:1",
    nanlabel="nan 1:1",
    nonutf="1 1:1 \xff",
    far="1 2000000000:1",
    far20m="1 20000000:1",
).items():
    t("train data " + n, good + l + "\n")
    t("predict data " + n, pt=good + l + "\n")

t("train data far550m", good + "1 550000000:1\n")
for name, opts in [
    ("train unknown solver missing file", ["-s", "8", "missing_file"]),
    ("train unknown solver zero C", ["-s", "8", "-c", "0", "d"]),
    ("train unknown solver zero eps", ["-s", "8", "-e", "0", "d"]),
    ("predict missing input one word", ["a"]),
    ("predict missing input two words", ["a", "b"]),
]:
    t(name, o=opts)
t("empty file", "")
t("only labels", "1\n-1\n")
t("predict empty", pt="")
t("svr equal", o=["-s", "11"], pt="1 1:1\n1 1:2\n")
t("no end of line", good + "1 1:1")
t("fraction labels", "1.5 1:1\n1.2 1:2\n-3.7 1:4\n")
SP = {
    "nbsp": "\xc2\xa0",
    "nel": "\xc2\x85",
    "ideo": "\xe3\x80\x80",
    "ensp": "\xe2\x80\x82",
    "latin nbsp": "\xa0",
    "fs": "\x1c",
    "us": "\x1f",
    "vt": "\x0b",
    "ff": "\x0c",
    "cr": "\r",
    "nul": "\x00",
}
for n, z in SP.items():
    for k, l in dict(
        between="1 1:0.5" + z + "2:1",
        before=z + "1 1:0.5",
        alone=z,
        afterlabel="1" + z + "1:0.5",
        aftervalue="1 1:0.5" + z,
        aftercolon="1 1:" + z + "0.5",
        beforecolon="1 1" + z + ":0.5",
    ).items():
        t("sp train %s %s" % (n, k), good + l + "\n")
        t("sp predict %s %s" % (n, k), pt=good + l + "\n")
    t("sp model header " + n, m=M.replace("nr_class 2", "nr_class" + z + "2"))
    t("sp model solver " + n, m=M.replace("type L2R", "type" + z + "L2R"))
    t("sp model label " + n, m=M.replace("1 -1", "1" + z + "-1"))
    t("sp model weight " + n, m=M.replace("0.5 \n", "0.5" + z + "\n"))
    t("sp model front " + n, m=z + M)
NUM = [
    "-x",
    "-",
    "+",
    "+x",
    "-0",
    "-0.0",
    "-0x",
    "-0xg",
    "0x",
    "0x.",
    "0x.8",
    "-0x.p1",
    "0x1p",
    "1e",
    "1e+",
    "-1e-",
    ".",
    "-.",
    ".e1",
    "-nan",
    "+nan",
    "nan(",
    "nan(1)",
    "-nan(1)",
    "nan(0x8)",
    "-inf",
    "+inf",
    "infinit",
    "infinity",
    "-infinityx",
    "1d3",
    "1,5",
    "1_0",
    "0b1",
    "--1",
    "+-1",
    "1e400",
    "-1e400",
    "1e-400",
    "-1e-400",
    "4.9e-324",
    "2.4e-324",
    "-2.4e-324",
    "2.5e-324",
    "1e-310",
    "0x1p-1074",
    "0x1p-1075",
    "0x1.8p-1075",
    "0x1p1024",
    "0x1.fffffffffffff8p1023",
    "0x1.00000000000008p0",
    "0x1.000000000000080001p0",
    "9007199254740993",
    "1e99999999999999999999",
    "0e99999999999999999999",
    "1e-99999999999999999999",
    "0x1p99999999999999999999",
    "0.1e1.5",
    "1" + "0" * 400,
    "0." + "0" * 400 + "1",
]
for v in NUM:
    t("num value " + v[:30], good + "1 1:" + v + "\n")
    t("num label " + v[:30], good + v + " 1:1\n")
    t("num pvalue " + v[:30], pt=good + "1 1:" + v + "\n")
    t("num plabel " + v[:30], pt=good + v + " 1:1\n")
    t("num B " + v[:30], o=["-B", v])
    t("num c " + v[:30], o=["-c", v])
    t("num e " + v[:30], o=["-e", v, "-s", "1"])
    t("num p " + v[:30], o=["-p", v, "-s", "13"])
    t("num n " + v[:30], o=["-n", v, "-s", "21"])
    t("num w1 " + v[:30], o=["-w1", v])
    t("num wkey " + v[:30], o=["-w" + v, "2"])
    t("num s " + v[:30], o=["-s", v])
    t("num v " + v[:30], o=["-v", v])
    t("num b " + v[:30], p=["-b", v])
    t("num mbias " + v[:30], m=M.replace("bias -1", "bias " + v))
    t("num mbiasw " + v[:30], m=M.replace("bias -1", "bias " + v) + "0.125 \n")
    t("num mweight " + v[:30], m=M.replace("0.25", v))
    t("num mrho " + v[:30], m=M.replace("bias", "rho " + v + "\nbias"))
    t(
        "num moneclass " + v[:30],
        m=M.replace("L2R_LR", "ONECLASS_SVM").replace("bias", "rho " + v + "\nbias"),
    )
    t("num mlabel " + v[:30], m=M.replace("1 -1", "1 " + v))
for v in [
    "-1",
    "0",
    "1",
    "2",
    "3",
    "-2",
    "2147483648",
    "-2147483648",
    "4294967298",
    "99999999999999999999",
    "1.5",
    "+2",
    "02",
    "0x2",
]:
    for k in ("nr_class", "nr_feature"):
        for s in ("L2R_LR", "MCSVM_CS", "L2R_L2LOSS_SVR", "ONECLASS_SVM", "L1R_LR"):
            m = M.replace("L2R_LR", s).replace(k + " 2", k + " " + v)
            if s == "ONECLASS_SVM":
                m = m.replace("bias", "rho 0.1\nbias")
            t("cnt %s %s %s" % (k, v, s), m=m)
            t(
                "cnt many %s %s %s" % (k, v, s),
                m=m.replace("label 1 -1", "label 1 -1 3 4 5") + "1 2 3 4 5 6 7 8 9 \n",
            )
            t(
                "cnt nolabel %s %s %s" % (k, v, s),
                m=m.replace("label 1 -1\n", "") + "1 2 3 4 5 6 7 8 9 \n",
            )
    t("mlabel " + v, m=M.replace("1 -1", "1 " + v))
for v in ["0", "1", "1e300", "-5", "1e-300", "-1e-320"]:
    for s in ("L2R_LR", "MCSVM_CS", "L2R_L2LOSS_SVR", "ONECLASS_SVM"):
        t(
            "bias %s %s" % (v, s),
            m=M.replace("L2R_LR", s).replace("bias -1", "rho 0.1\nbias " + v)
            + "0.125 1 1 1 \n",
        )
for k, m in dict(
    empty="",
    onlyw="w\n",
    now=M.split("w\n")[0],
    short=M.replace("0.25 \n", ""),
    dupsolver="solver_type MCSVM_CS\n" + M,
    nosolver=M.split("\n", 1)[1],
    nofeature=M.replace("nr_feature 2\n", ""),
    noclass=M.replace("nr_class 2\n", ""),
    norho=M.replace("L2R_LR", "ONECLASS_SVM"),
    twolabels=M.replace("nr_feature", "label 5 6\nnr_feature"),
    oneline=M.replace("\n", " "),
    laterclass=M.replace("nr_feature", "nr_class 1\nnr_feature"),
    longkey="x" * 90 + " 1\n" + M,
    caps=M.replace("bias", "BIAS"),
    solvernum=M.replace("L2R_LR", "0"),
).items():
    for p in ([], ["-b", "1"]):
        t("model %s %s" % (k, p), m=m, p=p)
for o in [
    "-c x",
    "-c 1x",
    "-c 0",
    "-c inf",
    "-c nan",
    "-e x",
    "-e 0",
    "-e -1",
    "-s 8",
    "-s x",
    "-s 99",
    "-B x",
    "-B -2",
    "-B 1",
    "-v 1",
    "-v x",
    "-v 100",
    "-v 2",
    "-C",
    "-C -s 11",
    "-C -s 0 -c 0",
    "-C -v 3 -s 2",
    "-q",
    "-c",
    "-solver 1",
    "-w1 0",
    "-w1 -1",
    "-wx 2",
    "-w 2",
    "-z 1",
    "-p -1 -s 11",
    "-p x -s 11",
    "-n x -s 21",
    "-n 2 -s 21",
    "-n 0.5 -s 21",
    "-R",
    "-R -s 0",
    "-R -s 0 -B 1",
    "-c 0x10",
    "-e 1e-400",
] + ["-s %d" % k for k in (0, 1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 21)]:
    t("opt " + o, o=o.split())
for p in ["-b 2", "-b x", "-b 1", "-z 1", "-q", "-bar 0"]:
    t("popt " + p, p=p.split())
for n, a, b in [
    ("inf", "0.25", "inf"),
    ("nan", "0.25", "nan"),
    ("hex", "0.25", "0x1p-3"),
    ("word", "0.25", "abc"),
    ("extrakey", "w\n", "foo 1\nw\n"),
    ("rep", "nr_feature 2", "nr_feature 9\nnr_feature 2"),
    ("trail", "0.25 \n", "0.25 \n7 7\n"),
    ("nolabel", "label 1 -1\n", ""),
    ("kern", "L2R_LR", "foo"),
    ("floatcls", "nr_class 2", "nr_class 2.0"),
    ("biasx", "bias -1", "bias x"),
    ("order", "bias -1\n", ""),
    ("cr", "\n", "\r\n"),
    ("svc", "L2R_LR", "MCSVM_CS"),
    ("svr", "L2R_LR", "L2R_L2LOSS_SVR"),
]:
    t("model " + n, m=M.replace(a, b, 1 if n != "cr" else -1))
    t("model b " + n, m=M.replace(a, b, 1 if n != "cr" else -1), p=["-b", "1"])
t("model raw key", m="\xff 1\n" + M)
t("model nul w suffix", m=M.replace("w\n", "w\x00junk\n"))
t("model nul solver suffix", m=M.replace("L2R_LR", "L2R_LR\x00junk"))
t("model nul unknown key", m="unknown\x00junk 1\n" + M)
NUL_LINES = {
    "missing feature value": "2 2:1\n1 1:\x00\n2 2:1\n",
    "joined feature": "2 2:1\n1 1:1\x00\n 2:1\n1 1:2\n",
    "hidden junk": "1 1:1 \x00junk\n2 2:5\n1 1:1\n2 2:1\n",
    "last line": good + "1 1:1\x00junk",
    "several in one line": good + "1 1:1\x00junk\x00more\n2 2:1\n",
    "first byte": good + "\x00junk\n2 2:1\n",
    "two lines": good + "1 1:1\x00junk\n2 2:1\x00junk\n1 1:2\n",
    "crlf": good + "1 1:1\x00\r\n2 2:1\r\n",
}
for position in (1022, 1024, 2046, 2048):
    prefix = "1 1:1 "
    NUL_LINES["long %d" % position] = (
        good + prefix + " " * (position - len(prefix)) + "\x00junk\n2 2:1\n"
    )
for name, data in NUL_LINES.items():
    t("nul train " + name, text=data)
    t("nul predict " + name, pt=data)
for length in (1500, 2500, 3000, 5000):
    prefix = "1 1:1" + " " * (100 - len("1 1:1")) + "\x00"
    long_line = prefix + " " * (length - len(prefix) - len(" 2:5\n")) + " 2:5\n"
    for last_newline in (False, True):
        name = "nul train eof buffer %d %s" % (
            length,
            "newline" if last_newline else "no newline",
        )
        t(
            name,
            text="2 2:1\n"
            + long_line
            + "1 3:4\n2 2:7\n1 1:2"
            + ("\n" if last_newline else ""),
        )
for n in range(600):
    rng = random.Random(695000 + n)
    length = rng.randint(100, 4100)
    prefix = "1 1:1 " + " " * rng.randint(0, 30)
    prefix += "\x00" + " " * (length - len(prefix) - len(" 2:5\n") - 1)
    data = "2 2:1\n" + prefix + " 2:5\n1 3:4\n2 2:7\n1 1:2"
    t("random nul train %03d" % n, text=data + ("\n" if n % 2 else ""), o=["-s", "2"])
replay = random.Random(1)
for n in range(600):
    lines = []
    for _ in range(replay.randint(2, 6)):
        label = replay.choice((b"1", b"2", b"-1"))
        features = b" ".join(
            b"%d:%d" % (j + 1, replay.randint(1, 9))
            for j in range(replay.randint(0, 3))
        )
        line = label + b" " + features
        if replay.random() < 0.5:
            target = replay.choice(
                (100, 1000, 1022, 1023, 1024, 1025, 2046, 2047, 2048, 2049, 2500, 4100)
            )
            line += b" " * max(0, target - len(line) - 8)
            line += b" %d:5" % replay.randint(1, 3)
        if replay.random() < 0.6:
            position = replay.randint(0, len(line))
            line = line[:position] + b"\0" + line[position:]
        lines.append(line + (b"\r\n" if replay.random() < 0.1 else b"\n"))
    data = b"".join(lines)
    if replay.random() < 0.4:
        data = data.rstrip(b"\r\n")
    if n == 153:
        replay_153 = data
    t("review random train %03d" % n, text=data.decode("latin1"), o=["-s", "2", "-q"])
for name, suffix in (
    ("empty last row", b"\n\n"),
    ("wrong last label", b"\noops\n"),
    ("more missing rows", replay_153 + b"\n"),
):
    t(
        "review train " + name,
        text=(replay_153 + suffix).decode("latin1"),
        o=["-s", "2", "-q"],
    )
for n in range(1500):
    rng = random.Random(695000 + n)
    before = [
        "solver_type " + rng.choice(("L2R_LR", "MCSVM_CS", "L1R_LR")),
        "nr_feature " + str(rng.choice((1, 2, 3))),
        "bias " + str(rng.choice((-1, 0, 1))),
        "nr_class 2",
    ]
    rng.shuffle(before)
    lines = before + ["label 1 -1"]
    if n % 3 == 0:
        lines.append("nr_class " + str(rng.choice((-1, 2))))
    if n % 4 == 0 and n % 3 != 0:
        lines.append("label 3 4")
    if n % 5 == 0:
        lines.append("solver_type L2R_LR")
    lines.extend(["nr_feature 2", "bias -1", "w", "0.5", "0.25"])
    t("random model header %04d" % n, m="\n".join(lines) + "\n")
for n in range(1500):
    rng = random.Random(695300 + n)
    solver = rng.choice(
        (
            "L2R_LR",
            "L2R_LR_DUAL",
            "L1R_LR",
            "L2R_L2LOSS_SVC_DUAL",
            "MCSVM_CS",
            "L2R_L2LOSS_SVR",
            "ONECLASS_SVM",
        )
    )
    first = rng.randint(-5, 4)
    later = rng.randint(-5, 4)
    feature = rng.choice((-1, 0, 2)) if later <= 2 else 0
    bias = rng.choice((-1, 0, 1)) if later <= 0 else -1
    if feature < 0 and later > 0:
        bias = -1
    probability = rng.choice((False, True))
    if later > 2:
        probability = False
    if solver == "ONECLASS_SVM" and later <= 0:
        probability = True
    header = [
        "solver_type " + solver,
        "nr_class " + str(first),
        "nr_class 2",
        "label 1 -1",
        "nr_class " + str(later),
        "nr_feature " + str(feature),
        "bias " + str(bias),
    ]
    if solver == "ONECLASS_SVM":
        header.append("rho 0.3")
    header.extend(("w",) + ("0",) * 12)
    t(
        "random wide header %04d" % n,
        m="\n".join(header) + "\n",
        p=["-b", "1"] if probability else [],
    )
t("model second negative class", m=M.replace("w\n", "nr_class -1\nw\n"))
for count in ("-1", "0"):
    for feature in ("-1", "0", "2"):
        for solver in (
            "L2R_LR",
            "L2R_L2LOSS_SVC_DUAL",
            "MCSVM_CS",
            "L2R_L2LOSS_SVR",
            "ONECLASS_SVM",
            "L1R_LR",
            "L2R_LR_DUAL",
        ):
            header = (
                M.replace("L2R_LR", solver)
                .replace("nr_feature 2", "nr_feature " + feature)
                .replace("w\n", "nr_class " + count + "\nw\n")
            )
            if solver == "ONECLASS_SVM":
                header = header.replace("bias -1", "rho 0.3\nbias -1")
            for probability in (False, True):
                t(
                    "later class %s feature %s solver %s prob %s"
                    % (count, feature, solver, probability),
                    m=header,
                    p=["-b", "1"] if probability else [],
                )
t(
    "later larger class no weights",
    m=M.replace("nr_feature 2", "nr_feature 0").replace("w\n", "nr_class 3\nw\n"),
)
t(
    "later negative no labels probability",
    m=M.replace("L2R_LR", "L2R_L2LOSS_SVC_DUAL")
    .replace("label 1 -1\n", "")
    .replace("nr_class 2", "nr_class -1"),
    p=["-b", "1"],
)
t(
    "model second negative class regression",
    m=M.replace("L2R_LR", "L2R_L2LOSS_SVR").replace("w\n", "nr_class -1\nw\n"),
)
t(
    "model second negative class repeated label",
    m=M.replace("nr_feature", "label 3 4\nnr_feature").replace(
        "w\n", "nr_class -1\nw\n"
    ),
)
t("num mbias nan(010)", m=M.replace("bias -1", "bias nan(010)"))
for payload in (
    "99999999999999999999",
    "0x1ffffffffffffffff",
    "02000000000000000000000",
):
    t(
        "num mbias oversized nan " + payload,
        m=M.replace("bias -1", "bias nan(" + payload + ")"),
    )
# The exit code can't tell a failed request for memory from a crash. So a small library in front of
# malloc writes to the file MEMORY_LOG when a request fails. It changes no result. A request above
# 2^46 bytes is left out: it is an error of the program and fails with any limit.
WATCH = r"""
#include <errno.h>
#include <fcntl.h>
#include <stddef.h>
#include <stdlib.h>
#include <unistd.h>
void *__libc_malloc(size_t); void *__libc_calloc(size_t,size_t);
void *__libc_realloc(void*,size_t); void *__libc_memalign(size_t,size_t);
static int log_file=-1;
__attribute__((constructor)) static void start(void){
  const char *name=getenv("MEMORY_LOG");
  if(name) log_file=open(name,O_WRONLY|O_CREAT|O_APPEND|O_CLOEXEC,0600);
  if(log_file>=0&&write(log_file,"S",1)!=1) _exit(99);
}
static void *check(void *p,size_t n,size_t m){
  size_t all;
  if(!p&&n&&m&&!__builtin_mul_overflow(n,m,&all)&&all<=((size_t)1<<46)){ int e=errno; if(log_file>=0&&write(log_file,"F",1)!=1) _exit(99); errno=e; }
  return p;
}
void *malloc(size_t n){ return check(__libc_malloc(n),n,1); }
void *calloc(size_t n,size_t m){ return check(__libc_calloc(n,m),n,m); }
void *realloc(void *p,size_t n){ return check(__libc_realloc(p,n),n,1); }
void *memalign(size_t a,size_t n){ return check(__libc_memalign(a,n),n,1); }
void *aligned_alloc(size_t a,size_t n){ return check(__libc_memalign(a,n),n,1); }
int posix_memalign(void **out,size_t a,size_t n){
  if(a%sizeof(void*)||!a||(a&(a-1))) return EINVAL;
  void *p=check(__libc_memalign(a,n),n,1); if(!p) return ENOMEM; *out=p; return 0;
}
"""
tools = tempfile.TemporaryDirectory()
watch = tools.name + "/watch.so"
log = tools.name + "/log"
subprocess.run(
    ["cc", "-shared", "-fPIC", "-O1", "-fno-builtin", "-x", "c", "-", "-o", watch],
    input=WATCH.encode(),
    check=True,
)
# One arena: otherwise each thread of a program reserves 64 MB that it does not use.
ENV = {**os.environ, "LD_PRELOAD": watch, "MEMORY_LOG": log, "MALLOC_ARENA_MAX": "1"}


# Child processes inherit the limit. No core files: they could fill the disk.
def limit():
    resource.setrlimit(resource.RLIMIT_AS, (LIMIT, LIMIT))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


hits = set()


def run(d, cmd):
    if os.path.exists(log):
        os.remove(log)
    try:
        r = subprocess.run(
            cmd, cwd=d, capture_output=True, timeout=SECONDS, env=ENV, preexec_fn=limit
        )
        r = r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired as expired:
        r = "timeout", expired.stdout or b"", expired.stderr or b""
    seen = open(log, "rb").read() if os.path.exists(log) else b""
    if not seen.startswith(b"S"):
        sys.exit("the memory check did not start in " + cmd[0])
    if b"F" in seen:
        hits.add("C" if cmd[0].startswith(C) else "Rust")
    return r


class Big:
    """A file above 16 MB, kept as its size, its SHA-256 and its first bytes."""

    def __init__(self, name):
        with open(name, "rb") as f:
            self.head = f.read(200)
            f.seek(0)
            self.key = (
                os.path.getsize(name),
                hashlib.file_digest(f, "sha256").hexdigest(),
            )

    def __eq__(self, other):
        return isinstance(other, Big) and self.key == other.key

    def __repr__(self):
        return "%d bytes, sha256 %s, %r" % (*self.key, self.head)


def read(name):
    return Big(name) if os.path.getsize(name) > 2**24 else open(name, "rb").read()


def one(kind, c, d):
    n, text, o, m, p, scale, pt = c
    ex = (lambda x: C + x) if kind == "c" else (lambda x: R + "liblinear-" + x)
    W = lambda f, s: open(d + "/" + f, "wb").write(s.encode("latin1"))
    out = []
    err = []
    if scale is not None:
        so, sd = scale if isinstance(scale, tuple) else ([], scale)
        W("d", sd)
        r = run(d, [ex("scale"), *so, "d"])
        return [r[0], r[1]], [r[2]]
    W("d", text)
    W("p", pt)
    if n.startswith("train unknown solver "):
        r = run(d, [ex("train"), *o])
        return [r[0], r[1], None], [r[2]]
    if n.startswith("predict missing input "):
        r = run(d, [ex("predict"), *o])
        return [r[0], r[1], None], [r[2]]
    if m is None:
        r = run(d, [ex("train"), *o, "d", "m"])
        out += [r[0], r[1]]
        err.append(r[2])
    else:
        W("m", m)
    rd = lambda f: read(d + "/" + f) if os.path.exists(d + "/" + f) else None
    out.append(rd("m"))
    if out[-1] is not None and "-v" not in o:
        r = run(d, [ex("predict"), *p, "p", "m", "o"])
        out += [r[0], r[1], rd("o")]
        err.append(r[2])
    return out, err


# Each case leaves its files only until it is compared: the far ones are large.
def both(c):
    with tempfile.TemporaryDirectory() as x, tempfile.TemporaryDirectory() as y:
        return *one("c", c, x), *one("r", c, y)


same = diff = crashes = rust_crashes = timeouts = failures = 0
known_seen = {}
over = []
left = []
assert set(LARGE) <= {c[0] for c in T}
assert len({c[0] for c in T}) == len(T), "case names must be unique"
assert set(KNOWN) <= {c[0] for c in T}, "known difference without a case"
if args.case is not None:
    assert args.case in {c[0] for c in T}, "case not found"
for c in T:
    if args.case is not None and c[0] != args.case:
        continue
    if c[0] not in LARGE:
        if args.large is not None:
            continue
    elif (args.large or 0) < LARGE[c[0]]:
        left.append("%s (%d GB)" % (c[0], LARGE[c[0]]))
        print("NOT-RUN", c[0], "| needs --large", LARGE[c[0]], "or more")
        continue
    hits.clear()
    a, ea, b, eb = both(c)
    result = compared(a, b, ea, eb, hits)
    check = verdict(c[0], result)
    if check in ("FAIL", "STALE"):
        failures += 1
    if check == "KNOWN":
        reason = KNOWN[c[0]][1]
        known_seen[reason] = known_seen.get(reason, 0) + 1
    if result == "MEMORY-LIMIT":
        over.append(c[0] + " (" + " and ".join(sorted(hits)) + ")")
    elif result == "EQUAL":
        same += 1
        if check != "STALE":
            continue
    elif result == "RUST-CRASH":
        rust_crashes += 1
    elif result == "C-CRASH":
        crashes += 1
    elif result == "TIMEOUT":
        timeouts += 1
    else:
        diff += 1
    i = [
        k
        for k in range(max(len(a), len(b)))
        if k >= len(a) or k >= len(b) or a[k] != b[k]
    ] or [0]
    print(
        "MEMORY-LIMIT " + " and ".join(sorted(hits))
        if hits
        else result
        if result in ("C-CRASH", "RUST-CRASH", "TIMEOUT")
        else "DIFF"
        if check != "STALE"
        else "STALE",
        c[0],
        "| C",
        [x for x in a if isinstance(x, (int, str))],
        repr((a[i[0]] if i[0] < len(a) else None))[:110],
        "| R",
        [x for x in b if isinstance(x, (int, str))],
        repr((b[i[0]] if i[0] < len(b) else None))[:90],
        eb[-1][:90],
        "| ERR C",
        ea[-1][:90],
        "same out" if a == b else "",
    )
print(
    same,
    "of",
    len(T) if args.large is None else len(LARGE),
    "equal,",
    diff,
    "different,",
    crashes,
    "crashes of C,",
    len(over),
    "at the memory limit,",
    len(left),
    "not run",
)
if rust_crashes or timeouts:
    print(rust_crashes, "Rust crashes,", timeouts, "timeouts")
if over:
    print("at the memory limit of %g GB:" % (LIMIT / 2**30), ", ".join(over))
if left:
    print("not run, needs a higher limit with --large:", ", ".join(left))
print("known differences by reason:", known_seen, "failures:", failures)
if failures:
    sys.exit(1)
