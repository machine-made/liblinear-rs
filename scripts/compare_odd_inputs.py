# SPDX-License-Identifier: BSD-3-Clause
"""Compare the commands with C on odd files and options.

Usage: python3 scripts/compare_odd_inputs.py C_FOLDER RUST_FOLDER
C folder: train and predict, built with `make` from LIBLINEAR 2.50.
Rust folder: target/debug or target/release, built with `cargo build --bins`.
It prints each difference and, at the end, the number of equal cases.
"""

import subprocess, os, tempfile, sys

if len(sys.argv) != 3:
    sys.exit("usage: python3 scripts/compare_odd_inputs.py C_FOLDER RUST_FOLDER")
C, R = (os.path.abspath(x) + "/" for x in sys.argv[1:3])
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
).items():
    t("train data " + n, good + l + "\n")
    t("predict data " + n, pt=good + l + "\n")

t("empty file", "")
t("only labels", "1\n-1\n")
t("predict empty", pt="")
t("svr equal", o=["-s", "11"], pt="1 1:1\n1 1:2\n")
t("no end of line", good + "1 1:1")
t("fraction labels", "1.5 1:1\n1.2 1:2\n-3.7 1:4\n")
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


def run(d, cmd):
    try:
        r = subprocess.run(cmd, cwd=d, capture_output=True, timeout=20)
        return r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired:
        return "timeout", b"", b""


def one(kind, c):
    n, text, o, m, p, scale, pt = c
    d = tempfile.mkdtemp()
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
    if m is None:
        r = run(d, [ex("train"), *o, "d", "m"])
        out += [r[0], r[1]]
        err.append(r[2])
    else:
        W("m", m)
    rd = lambda f: (
        open(d + "/" + f, "rb").read() if os.path.exists(d + "/" + f) else None
    )
    out.append(rd("m"))
    if out[-1] is not None and "-v" not in o:
        r = run(d, [ex("predict"), *p, "p", "m", "o"])
        out += [r[0], r[1], rd("o")]
        err.append(r[2])
    return out, err


same = 0
for c in T:
    a, ea = one("c", c)
    b, eb = one("r", c)
    crash = any(isinstance(x, int) and x < 0 for x in a)
    if a == b and ea == eb:
        same += 1
        continue
    i = [
        k
        for k in range(max(len(a), len(b)))
        if k >= len(a) or k >= len(b) or a[k] != b[k]
    ] or [0]
    print(
        "C-CRASH" if crash else "DIFF",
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
print(same, "of", len(T), "equal")
