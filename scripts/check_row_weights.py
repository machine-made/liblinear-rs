# SPDX-License-Identifier: BSD-3-Clause
"""Compare training with row weights with a changed copy of the C source.

LIBLINEAR 2.50 has no row weights, but comments in linear.cpp name the change:
"To support weights for instances, use GETI(i) (i)". This script makes that
change in a temporary copy and adds the option `-W file` to `train`. The
files in vendor/liblinear stay as they are.

With no option, the saved results in tests/fixtures/row_weights.json must have
equal bytes in three C builds, one with sanitizers. Then the Rust command must
write the same model files and output as C on new random data. Runs with all
weights at 1 must also equal the unchanged C source.
"""

import argparse
import json
import random
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import cast

from check_interface import CORE, ENV, ROOT, SANITIZE, VENDOR, build
from compare_commands import build_commands, make_run

SAVED = ROOT / "tests/fixtures/row_weights.json"
SAVED_SEED = 20261223
SAVED_COUNT = 40
SOLVERS = {0, 1, 2, 3, 4, 5, 6, 7, 11, 12, 13}
Entry = dict[str, object]
# Old text, new text, and how many times the old text is in the file.
Change = tuple[str, str, int]

PER_ROW_C = """double *C = new double[l];
	for(int i=0; i<l; i++)
		C[i] = prob_col->W[i]*(prob_col->y[i] > 0 ? Cp : Cn);"""

LINEAR_H: list[Change] = [("	double *y;\n", "	double *y;\n	double *W;\n", 1)]

LINEAR_CPP: list[Change] = [
    ("#define GETI(i) ((int) prob->y[i])", "#define GETI(i) (i)", 1),
    ("#define GETI(i) (y[i]+1)", "#define GETI(i) (i)", 4),
    ("#define GETI(i) (0)", "#define GETI(i) (i)", 1),
    (
        "	this->C = weighted_C;",
        """	this->C = new double[l];
	for(int i=0; i<l; i++)
		this->C[i] = prob->W[i]*weighted_C[(int) prob->y[i]];""",
        1,
    ),
    (
        "	delete[] B;\n	delete[] G;\n",
        "	delete[] B;\n	delete[] G;\n	delete[] C;\n",
        1,
    ),
    (
        """	double diag[3] = {0.5/Cn, 0, 0.5/Cp};
	double upper_bound[3] = {INF, 0, INF};
	if(solver_type == L2R_L1LOSS_SVC_DUAL)
	{
		diag[0] = 0;
		diag[2] = 0;
		upper_bound[0] = Cn;
		upper_bound[2] = Cp;
	}
""",
        """	double *diag = new double[l];
	double *upper_bound = new double[l];
	for(i=0; i<l; i++)
	{
		double cost = prob->W[i]*(prob->y[i] > 0 ? Cp : Cn);
		diag[i] = solver_type == L2R_L1LOSS_SVC_DUAL ? 0 : 0.5/cost;
		upper_bound[i] = solver_type == L2R_L1LOSS_SVC_DUAL ? cost : INF;
	}
""",
        1,
    ),
    (
        """	double lambda[1], upper_bound[1];
	lambda[0] = 0.5/C;
	upper_bound[0] = INF;

	if(solver_type == L2R_L1LOSS_SVR_DUAL)
	{
		lambda[0] = 0;
		upper_bound[0] = C;
	}
""",
        """	double *lambda = new double[l];
	double *upper_bound = new double[l];
	for(i=0; i<l; i++)
	{
		double cost = prob->W[i]*C;
		lambda[i] = solver_type == L2R_L1LOSS_SVR_DUAL ? 0 : 0.5/cost;
		upper_bound[i] = solver_type == L2R_L1LOSS_SVR_DUAL ? cost : INF;
	}
""",
        1,
    ),
    (
        "	double upper_bound[3] = {Cn, 0, Cp};",
        """	double *upper_bound = new double[l];
	for(i=0; i<l; i++)
		upper_bound[i] = prob->W[i]*(prob->y[i] > 0 ? Cp : Cn);""",
        1,
    ),
    ("double C[3] = {Cn,0,Cp};", PER_ROW_C, 2),
    ("	prob_col->n = n;\n", "	prob_col->n = n;\n	prob_col->W = prob->W;\n", 1),
    ("			C[i] = param->C;", "			C[i] = prob->W[i]*param->C;", 1),
    ("				C[i] = Cp;", "				C[i] = prob->W[i]*Cp;", 1),
    ("				C[i] = Cn;", "				C[i] = prob->W[i]*Cn;", 1),
    (
        "			x[i] = prob->x[perm[i]];",
        "		{\n			x[i] = prob->x[perm[i]];\n			row_weights[i] = prob->W[perm[i]];\n		}",
        1,
    ),
    (
        "		problem sub_prob;\n",
        "		problem sub_prob;\n		sub_prob.W = row_weights;\n",
        1,
    ),
    (
        "		feature_node **x = Malloc(feature_node *,l);\n",
        """		feature_node **x = Malloc(feature_node *,l);
		double *row_weights = Malloc(double,l);
""",
        1,
    ),
    # Leave out the rows with weight zero.
    (
        "model* train(const problem *prob, const parameter *param)\n{\n",
        """model* train(const problem *all, const parameter *param)
{
	problem kept = *all;
	kept.l = 0;
	kept.y = Malloc(double,all->l);
	kept.W = Malloc(double,all->l);
	kept.x = Malloc(feature_node *,all->l);
	for(int r=0; r<all->l; r++)
		if(all->W[r] > 0)
		{
			kept.y[kept.l] = all->y[r];
			kept.W[kept.l] = all->W[r];
			kept.x[kept.l++] = all->x[r];
		}
	const problem *prob = &kept;
""",
        1,
    ),
    (
        "		struct problem subprob;\n\n",
        "		struct problem subprob;\n		subprob.W = Malloc(double,l);\n\n",
        1,
    ),
    (
        "			subprob.y[k] = prob->y[perm[j]];\n",
        "			subprob.y[k] = prob->y[perm[j]];\n			subprob.W[k] = prob->W[perm[j]];\n",
        2,
    ),
]

TRAIN_C: list[Change] = [
    ("struct problem prob;\n", "struct problem prob;\nconst char *weight_file;\n", 1),
    (
        "			case 'v':\n",
        "			case 'W':\n				weight_file = argv[i];\n				break;\n\n			case 'v':\n",
        1,
    ),
    (
        "	read_problem(input_file_name);\n",
        """	read_problem(input_file_name);
	prob.W = Malloc(double,prob.l);
	FILE *weights = fopen(weight_file,"r");
	for(int r=0; r<prob.l; r++)
		if(fscanf(weights,"%lf",&prob.W[r]) != 1)
			exit_input_error(r+1);
	fclose(weights);
""",
        1,
    ),
]


def changed(name: str, changes: list[Change]) -> str:
    text = (VENDOR / name).read_text()
    for old, new, count in changes:
        if text.count(old) != count:
            sys.exit(f"{name} has another text than expected: {old!r}")
        text = text.replace(old, new)
    return text


def build_weighted(folder: Path, name: str, flags: list[str]) -> Path:
    """Build `train` with the option -W from a changed copy of the source."""
    source = folder / f"source-{name}"
    source.mkdir()
    (source / "linear.h").write_text(changed("linear.h", LINEAR_H))
    (source / "linear.cpp").write_text(changed("linear.cpp", LINEAR_CPP))
    (source / "train.c").write_text(changed("train.c", TRAIN_C))
    # A quoted include looks in the folder of its file first, so newton.cpp
    # comes along to take the changed header.
    for file in ("newton.cpp", "newton.h"):
        (source / file).write_bytes((VENDOR / file).read_bytes())
    program = folder / f"train-{name}"
    sources: list[str | Path] = [
        source / "linear.cpp",
        source / "newton.cpp",
        *CORE[2:],
    ]
    build(
        program,
        ["-x", "c++", source / "train.c", *sources],
        [f"-I{source}", *flags, "-w"],
    )
    return program


def make_entry(rng: random.Random) -> Entry:
    """Return data, weights and options for one run."""
    while True:
        data, options, _, kind = make_run(rng)
        solver = int(options[1])
        if solver in SOLVERS and kind != "search":
            break
    labels = [line.split(" ", 1)[0] for line in data.splitlines()]
    if solver < 8 and rng.random() < 0.3:
        options = ["-w1", f"{10 ** rng.uniform(-1, 1):.3g}", *options]
    unit_bias = "-B" in options and options[options.index("-B") + 1] == "1"
    if solver in (0, 2, 5, 6, 11) and unit_bias and rng.random() < 0.5:
        options = ["-R", *options]
    style = rng.choice(["ones", "mixed", "mixed", "zeros", "zeros", "wide"])
    weights: list[str] = []
    for _ in labels:
        value = 10 ** (
            rng.uniform(-3, 3) if style == "wide" else rng.uniform(-0.7, 0.7)
        )
        if style == "zeros" and rng.random() < 0.3:
            weights.append("0")
        else:
            weights.append("1" if style == "ones" else f"{value:.6g}")
    return {
        "solver": solver,
        "kind": kind,
        "style": style,
        "options": options,
        "data": data,
        "weights": "\n".join(weights) + "\n",
    }


def every_fold_trains(entry: Entry) -> bool:
    """Say if more rows count than one fold can hold out."""
    options = cast("list[str]", entry["options"])
    if "-v" not in options:
        return True
    weights = str(entry["weights"]).split()
    folds = int(options[options.index("-v") + 1])
    largest_fold = -(-len(weights) // folds)
    return sum(weight != "0" for weight in weights) > largest_fold


def largest_feature(entry: Entry) -> float:
    pairs = [pair for pair in str(entry["data"]).split() if ":" in pair]
    return max(abs(float(pair.split(":")[1])) for pair in pairs)


def run(folder: Path, program: Path, entry: Entry, weighted: bool = True) -> Entry:
    """Return the output and the model file of one run."""
    folder.mkdir()
    (folder / "data").write_text(str(entry["data"]))
    (folder / "weights").write_text(str(entry["weights"]))
    options = cast("list[str]", entry["options"])
    extra = ["-W", "weights"] if weighted else []
    # The changed copy does not free its new arrays.
    done = subprocess.run(
        [program, *extra, *options, "data", "model"],
        cwd=folder,
        env=ENV | {"ASAN_OPTIONS": "detect_leaks=0"},
        capture_output=True,
        check=False,
    )
    if done.returncode != 0:
        sys.exit(f"{program.name} refused {options}: {done.stderr.decode()}")
    model = folder / "model"
    # Text mode would hide a difference in line ends.
    return {
        "output": done.stdout.decode(),
        "model": model.read_bytes().decode() if model.exists() else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="write the saved results")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--count", type=int, default=400)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("set --count to 1 or more")
    if args.record and SAVED.exists():
        sys.exit(f"{SAVED} exists. Remove it by hand before a new freeze.")
    rng = random.Random(SAVED_SEED)
    entries: list[Entry] = []
    while len(entries) < SAVED_COUNT:
        entry = make_entry(rng)
        # Solver 4 can need 100000 steps for large features. That takes too
        # long in a test build without optimization.
        if entry["solver"] != 4 or largest_feature(entry) < 5:
            entries.append(entry)
    if {entry["solver"] for entry in entries} != SOLVERS:
        sys.exit("The saved runs do not use every solver.")
    rng = random.Random(args.seed)
    fresh: list[Entry] = []
    while len(fresh) < args.count:
        entry = make_entry(rng)
        # Rust refuses a fold without training rows. C trains on nothing.
        if every_fold_trains(entry):
            fresh.append(entry)
    rust = build_commands() / "liblinear-train"
    builds = {"O0": ["-O0"], "O2": ["-O2"], "sanitizer": SANITIZE}
    with tempfile.TemporaryDirectory() as name, ThreadPoolExecutor() as pool:
        folder = Path(name)
        jobs = {
            level: pool.submit(build_weighted, folder, level, flags)
            for level, flags in builds.items()
        }
        programs = {level: job.result() for level, job in jobs.items()}
        original = folder / "train"
        build(original, ["-x", "c++", VENDOR / "train.c", *CORE], ["-O2", "-w"])

        def results(level: str, program: Path, runs: list[Entry]) -> list[Entry]:
            places = [folder / f"{level}-{len(runs)}-{i}" for i in range(len(runs))]
            return list(pool.map(run, places, [program] * len(runs), runs))

        saved = {
            level: json.dumps(
                [
                    entry | found
                    for entry, found in zip(
                        entries, results(f"s{level}", program, entries)
                    )
                ],
                indent=1,
            )
            + "\n"
            for level, program in programs.items()
        }
        for level, text in saved.items():
            if text != saved["O0"]:
                sys.exit(f"The O0 and {level} builds differ.")
        if args.record:
            SAVED.write_text(saved["O2"])
        if SAVED.read_text() != saved["O2"]:
            sys.exit("The saved results differ from the C results.")
        print(f"{len(entries)} saved runs equal in builds {', '.join(builds)}")

        c = results("c", programs["O2"], fresh)
        equal = [left == right for left, right in zip(c, results("rust", rust, fresh))]
        for i, entry in enumerate(fresh):
            if entry["style"] == "ones":
                equal[i] &= (
                    run(folder / f"original-{i}", original, entry, weighted=False)
                    == c[i]
                )
            if not equal[i]:
                print(
                    f"Different: {entry['style']} {entry['options']}", file=sys.stderr
                )
    styles = ", ".join(
        f"{n} {style}"
        for style, n in sorted(Counter(e["style"] for e in fresh).items())
    )
    print(f"seed {args.seed}: {sum(equal)} of {len(fresh)} runs equal ({styles})")
    if not all(equal):
        sys.exit(1)


if __name__ == "__main__":
    main()
