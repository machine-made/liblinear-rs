# SPDX-License-Identifier: BSD-3-Clause
"""Freeze or check the C results for the calls around training.

The calls are model files, probabilities, weight access, cross-validation,
parameter search and the two commands. With no option, build the C source
again and require the saved files in reference/interface to have equal bytes.
"""

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAVED = ROOT / "reference/interface"
VENDOR = ROOT / "vendor/liblinear"
CORE: list[str | Path] = [
    VENDOR / "linear.cpp",
    VENDOR / "newton.cpp",
    *(VENDOR / f"blas/{name}.c" for name in ("daxpy", "ddot", "dnrm2", "dscal")),
]
ENV = dict(os.environ, LC_ALL="C")
SANITIZE = ["-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]

# Options for `train`, then for `predict`. The data file name follows them.
COMMANDS: list[tuple[str, list[str], list[str] | None]] = [
    ("heart_scale", [], []),
    ("heart_scale", ["-s", "0"], ["-b", "1"]),
    ("heart_scale", ["-s", "7", "-c", "4", "-B", "1", "-e", "0.01"], ["-b", "1"]),
    ("heart_scale", ["-s", "2", "-B", "1", "-R", "-w1", "2", "-w-1", "0.5"], []),
    ("heart_scale", ["-s", "4"], []),
    ("heart_scale", ["-s", "5", "-v", "5"], None),
    ("heart_scale", ["-s", "3", "-v", "3"], None),
    ("heart_scale", ["-C", "-s", "0"], None),
    ("heart_scale", ["-C", "-s", "2", "-v", "3", "-c", "0.3"], None),
    ("heart_scale", ["-C"], None),
    ("classes.txt", ["-s", "6", "-c", "2"], ["-b", "1"]),
    ("classes.txt", ["-s", "1", "-v", "4"], None),
    ("targets.txt", ["-s", "11"], []),
    ("targets.txt", ["-s", "12", "-p", "0.2", "-B", "1"], []),
    ("targets.txt", ["-s", "13", "-v", "5"], None),
    ("targets.txt", ["-C", "-s", "11"], None),
    ("targets.txt", ["-C", "-s", "11", "-p", "0.3", "-c", "0.5"], None),
    ("targets.txt", ["-s", "21", "-n", "0.2"], []),
]


def write_case(
    path: Path,
    solvers: list[int],
    rows: list[str],
    features: int,
    **options: float | str,
) -> None:
    header: dict[str, float | str] = {
        "C": 1,
        "eps": 0.01,
        "bias": -1,
        "p": 0.1,
        "nu": 0.5,
        "regularize_bias": 1,
        "weights": 0,
    } | options
    lines = ["solvers " + " ".join(map(str, solvers))]
    lines += [f"{key} {value}" for key, value in header.items()]
    lines += [f"features {features}", f"rows {len(rows)}", "data", *rows]
    path.write_text("\n".join(lines) + "\n")


def make_row(rng: random.Random, label: int, features: int) -> str:
    pairs = [
        f"{j}:{rng.gauss(0.4 * label * (j % 3 - 1), 1):.6g}"
        for j in range(1, features + 1)
        if rng.random() < 0.8
    ]
    return " ".join([f"{label}"] + pairs)


def write_corpus(folder: Path) -> None:
    rng = random.Random(0xC0FFEE)
    classifiers = list(range(8))
    pick = [3, -2, 7, 0]
    classes = [make_row(rng, pick[i * i % 7 % 4], 6) for i in range(60)]
    write_case(
        folder / "classes.txt",
        classifiers,
        classes,
        6,
        bias=1,
        weights="2 7 2.5 -2 0.5",
    )
    pairs = [make_row(rng, -1 if i % 3 else 1, 5) for i in range(40)]
    write_case(folder / "pairs.txt", classifiers, pairs, 5, C=3)
    named = [make_row(rng, 1 + i % 2, 5) for i in range(30)]
    write_case(folder / "pair_labels.txt", classifiers, named, 7, bias=0)
    # Values that end in zeros, and values far apart in scale.
    sizes = {1: 1e7, 2: 12345680.0, 3: 1e-7, 4: 1.0}
    scaled = [
        " ".join(
            [str(2 * (i % 2) - 1)]
            + [f"{j}:{size * (1 + rng.randrange(9)):.17g}" for j, size in sizes.items()]
        )
        for i in range(24)
    ]
    write_case(
        folder / "scaled.txt", [0, 1, 2, 3, 5, 6, 7], scaled, 4, C=1e-12, eps=0.1
    )
    write_case(
        folder / "free_bias.txt", [0, 2, 5, 6], pairs, 5, bias=1, regularize_bias=0
    )
    write_case(
        folder / "one_class_label.txt", classifiers, ["5 1:1 2:2", "5 1:2", "5 2:1"], 2
    )
    targets: list[str] = []
    for i in range(50):
        x = [rng.gauss(0, 1) for _ in range(5)]
        y = 1.5 * x[0] - 0.7 * x[2] + 0.25 * x[4] + rng.gauss(0, 0.3) + 0.5
        targets.append(
            f"{y:.6g} " + " ".join(f"{j + 1}:{v:.6g}" for j, v in enumerate(x))
        )
    write_case(folder / "targets.txt", [11, 12, 13], targets, 5, bias=1, eps=0.001)
    write_case(
        folder / "targets_free_bias.txt", [11], targets, 5, bias=1, regularize_bias=0
    )
    zeros = ["0 " + row.split(" ", 1)[1] for row in targets[:12]]
    write_case(folder / "zero_targets.txt", [11, 12], zeros, 5)
    write_case(folder / "outliers.txt", [21], targets, 5, nu=0.2)


def build(output: Path, sources: list[str | Path], flags: list[str]) -> None:
    subprocess.run(
        [
            "g++",
            "-std=c++11",
            *flags,
            f"-I{VENDOR}",
            *map(str, sources),
            "-o",
            str(output),
        ],
        check=True,
        env=ENV,
    )


def data_file(name: str, corpus: Path) -> str:
    if name == "heart_scale":
        return (VENDOR / name).read_text()
    return (corpus / name).read_text().split("\ndata\n", 1)[1]


def run_commands(
    train: Path, predict: Path, corpus: Path, folder: Path
) -> list[dict[str, object]]:
    """Run each command line and return its files and output."""
    results: list[dict[str, object]] = []
    for name, options, predict_options in COMMANDS:
        (folder / name).write_text(data_file(name, corpus))
        # Only the parameter search prints its steps; other output is progress.
        quiet = [] if "-C" in options else ["-q"]
        model = folder / "model"
        model.unlink(missing_ok=True)
        fit = subprocess.run(
            [train, *options, *quiet, name, "model"],
            cwd=folder,
            env=ENV,
            check=True,
            capture_output=True,
            text=True,
        )
        entry: dict[str, object] = {
            "data": name,
            "train": options + quiet,
            "train_output": fit.stdout,
            "model": model.read_text() if model.exists() else None,
            "predict": predict_options,
        }
        if predict_options is not None:
            score = subprocess.run(
                [predict, *predict_options, name, "model", "output"],
                cwd=folder,
                env=ENV,
                check=True,
                capture_output=True,
                text=True,
            )
            entry["predict_output"] = score.stdout
            entry["output"] = (folder / "output").read_text()
        results.append(entry)
    return results


def make(target: Path, work: Path, flags: list[str]) -> None:
    """Write the corpus and all C results for one set of compiler flags."""
    corpus = target / "corpus"
    corpus.mkdir(parents=True)
    write_corpus(corpus)
    work.mkdir()
    driver = ROOT / "reference/driver/interface_driver.cpp"
    build(work / "driver", [driver, *CORE], flags)
    for name in ("train", "predict"):
        build(work / name, ["-x", "c++", VENDOR / f"{name}.c", *CORE], [*flags, "-w"])
    for case in [*sorted(corpus.glob("*.txt")), Path("numbers")]:
        output = work / f"{case.stem}.json"
        subprocess.run([work / "driver", case, output], check=True, env=ENV)
        (target / output.name).write_bytes(output.read_bytes())
    files = work / "files"
    files.mkdir()
    commands = run_commands(work / "train", work / "predict", corpus, files)
    (target / "commands.json").write_text(json.dumps(commands, indent=1) + "\n")


def contents(folder: Path) -> dict[str, bytes]:
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def differences(left: dict[str, bytes], right: dict[str, bytes]) -> list[str]:
    return sorted(
        name for name in left.keys() | right.keys() if left.get(name) != right.get(name)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="write the saved files")
    args = parser.parse_args()
    if args.record and SAVED.exists():
        sys.exit("reference/interface exists. Remove it by hand before a new freeze.")
    with tempfile.TemporaryDirectory() as name:
        temporary = Path(name)
        builds = {"O0": ["-O0"], "O2": ["-O2"], "sanitizer": SANITIZE}
        with ThreadPoolExecutor() as pool:
            jobs = [
                pool.submit(make, temporary / level, temporary / f"work-{level}", flags)
                for level, flags in builds.items()
            ]
            for job in jobs:
                job.result()
        results = {level: contents(temporary / level) for level in builds}
        for level, files in results.items():
            changed = differences(results["O0"], files)
            if changed:
                sys.exit(f"The O0 and {level} builds differ: {', '.join(changed)}")
        if args.record:
            for file, data in results["O2"].items():
                path = SAVED / file
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
        changed = differences(contents(SAVED), results["O2"])
        if changed:
            sys.exit(f"The saved files differ from the C results: {', '.join(changed)}")
    print(
        f"{len(results['O2'])} files equal in builds {', '.join(builds)} and in reference/interface"
    )


if __name__ == "__main__":
    main()
