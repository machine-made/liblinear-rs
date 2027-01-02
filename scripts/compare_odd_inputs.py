# SPDX-License-Identifier: BSD-3-Clause
"""Compare the commands with C on odd files and options.

Usage: python3 scripts/compare_odd_inputs.py [--large GB] C_FOLDER RUST_FOLDER
C folder: train and predict, built with `make` from LIBLINEAR 2.50.
Rust folder: target/debug or target/release, built with `cargo build --bins`.
It prints each difference and, at the end, the number of equal cases.
Every program call gets a hard memory limit of 2 GB. A call in which C or Rust asks for more is
printed as MEMORY-LIMIT. It is never equal, and it is not counted as a difference or a crash.
The cases in LARGE need the memory limit in GB that is given there. `--large GB` sets the limit and
runs the large cases that fit into it, and no others. Use it only in a Slurm job with enough memory.
A case that needs a higher limit is listed as NOT-RUN and never counts as equal.
This needs Linux with glibc and a C compiler.
"""

import argparse, hashlib, os, resource, subprocess, sys, tempfile


def outcome(c, rust, memory_hits):
    """Classify termination before comparing bytes or exit codes."""
    if memory_hits:
        return "MEMORY-LIMIT"
    if any(isinstance(x, int) and x < 0 for x in rust):
        return "RUST-CRASH"
    if "timeout" in c or "timeout" in rust:
        return "TIMEOUT"
    if any(isinstance(x, int) and x < 0 for x in c):
        return "C-CRASH"
    return "EQUAL" if c == rust else "DIFF"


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

cli = argparse.ArgumentParser()
cli.add_argument("c_folder")
cli.add_argument("rust_folder")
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


same = diff = crashes = rust_crashes = timeouts = 0
over = []
left = []
assert set(LARGE) <= {c[0] for c in T}
for c in T:
    if c[0] not in LARGE:
        if args.large is not None:
            continue
    elif (args.large or 0) < LARGE[c[0]]:
        left.append("%s (%d GB)" % (c[0], LARGE[c[0]]))
        print("NOT-RUN", c[0], "| needs --large", LARGE[c[0]], "or more")
        continue
    hits.clear()
    a, ea, b, eb = both(c)
    result = outcome(a, b, hits)
    if result == "MEMORY-LIMIT":
        over.append(c[0] + " (" + " and ".join(sorted(hits)) + ")")
    elif result == "EQUAL" and ea == eb:
        same += 1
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
        else "DIFF",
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
if rust_crashes or timeouts:
    sys.exit(1)
