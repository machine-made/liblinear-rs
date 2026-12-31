# SPDX-License-Identifier: BSD-3-Clause
"""Compare the Rust commands with the C commands on new random data.

Build both, then give them the same data and options. The exit codes, the
standard output, the model files and the prediction files must have equal
bytes. The warnings and errors on standard error have other words, so this
script does not compare them.
The same seed makes the same runs. Another seed makes new ones.
"""

import argparse
import os
import random
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from check_interface import CORE, ENV, ROOT, VENDOR, build

REGRESSION = (11, 12, 13)
Run = tuple[str, list[str], list[str], str]


def build_commands() -> Path:
    """Build once in the target directory selected for this job."""
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "--bins"], cwd=ROOT, check=True
    )
    return ROOT / os.environ.get("CARGO_TARGET_DIR", "target") / "release"


def make_run(rng: random.Random) -> Run:
    """Return the data text, the options, the predict options and the kind."""
    solver = rng.choice([0, 1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 21])
    classes = rng.choice([2, 2, 3, 5])
    features = rng.randrange(1, 30)
    scales = [1.0] * features
    if rng.random() < 0.3:
        scales = [10 ** rng.uniform(-2, 2) for _ in scales]
    # The first row holds the last feature, so the data has the full width.
    lines: list[str] = []
    for row in range(rng.randrange(8, 150)):
        regression = solver in REGRESSION
        label = (
            repr(rng.gauss(0, 3)) if regression else str(rng.randrange(classes) * 2 - 1)
        )
        values = [
            f"{j}:{rng.gauss(0, 1) * scale:.8g}"
            for j, scale in enumerate(scales, 1)
            if rng.random() < 0.7
        ]
        lines.append(" ".join([label, *(values if row else [f"{features}:1"])]))
    options = ["-s", str(solver), "-c", f"{10 ** rng.uniform(-3, 2):.4g}"]
    if solver != 21 and rng.random() < 0.4:
        options += ["-B", rng.choice(["1", "0", "2.5"])]
    if solver in REGRESSION:
        options += ["-p", f"{rng.uniform(0, 1):.3g}"]
    kinds = ["fit", "fit", "folds"] + ["search"] * (solver in (0, 2, 11))
    kind = rng.choice(kinds)
    if kind == "folds":
        options += ["-v", str(rng.randrange(2, 12))]
    # Only the parameter search prints its steps; other output is progress.
    options.append("-C" if kind == "search" else "-q")
    probability = solver in (0, 6, 7) and rng.random() < 0.5
    return "\n".join(lines) + "\n", options, ["-b", "1"] if probability else [], kind


def results(
    folder: Path, train: Path, predict: Path, run: Run
) -> list[int | bytes | None]:
    text, options, predict_options, kind = run
    folder.mkdir()
    (folder / "data").write_text(text)
    commands: list[list[str | Path]] = [[train, *options, "data", "model"]]
    if kind == "fit":
        commands.append([predict, *predict_options, "data", "model", "output"])
    found: list[int | bytes | None] = []
    for command in commands:
        done = subprocess.run(command, cwd=folder, env=ENV, capture_output=True)
        found += [done.returncode, done.stdout]
    for name in ("model", "output"):
        path = folder / name
        found.append(path.read_bytes() if path.exists() else None)
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--count", type=int, default=400)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("set --count to 1 or more")
    rng = random.Random(args.seed)
    runs = [make_run(rng) for _ in range(args.count)]
    release = build_commands()
    rust = (release / "liblinear-train", release / "liblinear-predict")
    with tempfile.TemporaryDirectory() as name:
        temporary = Path(name)
        c = (temporary / "train", temporary / "predict")
        for program in c:
            source = VENDOR / f"{program.name}.c"
            build(program, ["-x", "c++", source, *CORE], ["-O2", "-w"])

        def compare(numbered: tuple[int, Run]) -> bool:
            number, run = numbered
            left = results(temporary / f"{number}-c", *c, run)
            right = results(temporary / f"{number}-rust", *rust, run)
            # A run that C refuses would prove little.
            accepted = all(code == 0 for code in left if isinstance(code, int))
            return left == right and accepted

        with ThreadPoolExecutor() as pool:
            equal = list(pool.map(compare, enumerate(runs)))
    for run, same in zip(runs, equal):
        if not same:
            print(f"Different or refused: {' '.join(run[1])}", file=sys.stderr)
    kinds = ", ".join(
        f"{count} {kind}" for kind, count in sorted(Counter(r[3] for r in runs).items())
    )
    print(f"seed {args.seed}: {sum(equal)} of {len(runs)} runs equal ({kinds})")
    if not all(equal):
        sys.exit(1)


if __name__ == "__main__":
    main()
