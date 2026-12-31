#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Time the training of several commits against each other and against C, on real data.

Use: python3 -I scripts/speed_commits.py OUT COMMIT...

OUT is a new folder outside the repository. LIBLINEAR_REAL_DATA_CACHE selects
the data cache of real_data_parity.py. The first commit is the base. It runs a
second time as "again": the difference between the two is the noise.

A commit whose example knows --with-scores runs twice: "COMMIT" times
train_without_scores, which does the work of C train. "COMMIT+s" times train,
which also scores the training rows. Older commits time train, so compare them
with "COMMIT+s".

Each model file and each file with the predictions for all rows must first equal
the one of the C program, byte for byte. Then every round runs all programs
once, and each round starts with another one.

ROUNDS sets the number of rounds (15). PAIRS selects pairs, for example
PAIRS="a9a:1 satimage.scale:4". ANY_DATA=1 accepts data without the pinned
hash, for a test of this script only. The samples then go to
samples-any-data.json instead of samples.json.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import median
from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent
MULTICLASS = ("a9a", "rcv1_train.binary", "satimage.scale")
PAIRS = [(name, solver) for name in MULTICLASS for solver in (1, 3, 4, 7)]
PAIRS += [("cpusmall_scale", solver) for solver in (12, 13)]


def run(*args: object, cwd: Path | None = None) -> None:
    env = dict(os.environ, LC_ALL="C", RAYON_NUM_THREADS="1")
    subprocess.run(
        [str(a) for a in args], check=True, env=env, cwd=cwd, stdout=subprocess.DEVNULL
    )


def load_harness() -> ModuleType:
    """Load speed_vs_c.py: its C driver, its measurement and its pinned data."""
    spec = importlib.util.spec_from_file_location(
        "speed_vs_c", ROOT / "scripts/speed_vs_c.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_rust(commit: str, out: Path) -> Path:
    """Build one commit in its own worktree. Return the folder of its programs."""
    tree, target = out / f"tree-{commit}", out / f"target-{commit}"
    run("git", "-C", ROOT, "worktree", "add", "--detach", "-q", tree, commit)
    try:
        run(
            "cargo",
            "build",
            "--locked",
            "--release",
            "--bins",
            "--example",
            "speed_vs_c",
            "--target-dir",
            target,
            cwd=tree,
        )
    finally:
        run("git", "-C", ROOT, "worktree", "remove", "--force", tree)
    return target / "release"


def build_c(harness: ModuleType, out: Path) -> None:
    parity = harness.parity
    driver = str(ROOT / "reference/driver/ref_driver.cpp")
    source = out / "speed_c.cpp"
    source.write_text(harness.C_DRIVER.replace("REFERENCE_DRIVER", driver))
    library = [parity.VENDOR / name for name in parity.SOURCES]
    compiler = ["g++", "-std=c++11", "-O2", f"-I{parity.VENDOR}"]
    run(*compiler, source, *library, "-o", out / "speed_c")
    for name in ("train", "predict"):
        run(
            *compiler,
            "-w",
            parity.VENDOR / f"{name}.c",
            *library,
            "-o",
            out / f"{name}_c",
        )


def as_text(report: dict[str, dict[str, list[dict[str, float]]]]) -> str:
    """JSON with one line for each case and program, so that a new report is a small change."""
    cases = []
    for case, samples in report.items():
        lines = [
            f"  {json.dumps(name)}: {json.dumps(runs)}"
            for name, runs in samples.items()
        ]
        cases.append(f" {json.dumps(case)}: {{\n" + ",\n".join(lines) + "\n }")
    return "{\n" + ",\n".join(cases) + "\n}\n"


def main() -> int:
    if len(sys.argv) < 3:
        raise SystemExit("Use: speed_commits.py OUT COMMIT...")
    out, commits = Path(sys.argv[1]).resolve(), sys.argv[2:]
    if out.is_relative_to(ROOT):
        raise SystemExit("OUT must be outside the repository")
    used = {"again", "C"} | {f"{commit}+s" for commit in commits}
    if used & set(commits) or len(set(commits)) != len(commits):
        raise SystemExit(
            "Name each commit once. The report uses the names again, C and COMMIT+s"
        )
    cache = Path(os.environ["LIBLINEAR_REAL_DATA_CACHE"]).resolve()
    rounds = int(os.environ.get("ROUNDS", "15"))
    if rounds < 1:
        raise SystemExit("ROUNDS must be 1 or more")
    pairs = PAIRS
    if "PAIRS" in os.environ:
        split = [pair.rsplit(":", 1) for pair in os.environ["PAIRS"].split()]
        pairs = [(name, int(solver)) for name, solver in split]
    if not pairs:
        raise SystemExit("PAIRS must name at least one pair, for example a9a:1")
    any_data = os.environ.get("ANY_DATA") == "1"
    out.mkdir()
    sys.dont_write_bytecode = True
    harness = load_harness()
    parity = harness.parity
    manifest = parity.load_manifest()
    datasets = {entry["name"]: entry for entry in manifest["datasets"]}
    p = manifest["parameters"]

    folders = {commit: build_rust(commit, out) for commit in commits}
    build_c(harness, out)
    programs = {
        commit: folder / "examples/speed_vs_c" for commit, folder in folders.items()
    }
    # Programs that get an option when they run.
    options: dict[str, list[str]] = {}
    for commit in commits:
        example = subprocess.run(
            ["git", "-C", str(ROOT), "show", f"{commit}:examples/speed_vs_c.rs"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        if 'option == "--with-scores"' in example:
            programs[f"{commit}+s"], options[f"{commit}+s"] = (
                programs[commit],
                ["--with-scores"],
            )
    programs["again"] = programs[commits[0]]
    programs["C"] = out / "speed_c"

    cases = {}
    for name, solver in pairs:
        # Copy the data first, so that the checked bytes are the ones used below.
        text = out / f"{name}.txt"
        shutil.copyfile(parity.text_path(cache, datasets[name]), text)
        found = hashlib.sha256(text.read_bytes()).hexdigest()
        if found != datasets[name]["text_sha256"] and not any_data:
            raise SystemExit(f"The cache does not hold the pinned data of {name}")
        cases[name, solver] = case = out / f"{name}-{solver}.case.txt"
        run(
            sys.executable,
            "-I",
            parity.CONVERTER,
            text,
            case,
            solver,
            p["C"],
            p["eps"],
            p["bias"],
            p["p"],
            p["nu"],
        )
        flags = [
            "-s",
            solver,
            "-c",
            p["C"],
            "-e",
            p["eps"],
            "-B",
            p["bias"],
            "-p",
            p["p"],
            "-q",
        ]
        run(out / "train_c", *flags, text, out / "c.model")
        run(out / "predict_c", text, out / "c.model", out / "c.labels")
        for commit, folder in folders.items():
            run(folder / "liblinear-train", *flags, text, out / "rust.model")
            if (out / "c.model").read_bytes() != (out / "rust.model").read_bytes():
                raise SystemExit(f"Different model: {name}, solver {solver}, {commit}")
            run(
                folder / "liblinear-predict",
                text,
                out / "rust.model",
                out / "rust.labels",
            )
            if (out / "c.labels").read_bytes() != (out / "rust.labels").read_bytes():
                raise SystemExit(
                    f"Different predictions: {name}, solver {solver}, {commit}"
                )
    print(
        f"{len(pairs)} of {len(pairs)} model files and prediction files equal C,"
        f" for each of {len(commits)} commits"
    )

    names = list(programs)
    report: dict[str, dict[str, list[dict[str, float]]]] = {}
    for (name, solver), case in cases.items():
        samples: dict[str, list[dict[str, float]]] = {n: [] for n in names}
        for n in names:  # one run each to warm up
            harness.measure(programs[n], case, out / "rss.txt", *options.get(n, []))
        for i in range(rounds):
            first = i % len(names)
            for n in names[first:] + names[:first]:
                samples[n].append(
                    harness.measure(
                        programs[n], case, out / "rss.txt", *options.get(n, [])
                    )
                )
        # The prediction files are equal by bytes. The sum checks each timed run.
        if len({s["checksum"] for runs in samples.values() for s in runs}) != 1:
            raise SystemExit(f"The predictions differ: {name}, solver {solver}")
        report[f"{name} solver {solver}"] = samples
        (out / ("samples-any-data.json" if any_data else "samples.json")).write_text(
            as_text(report)
        )
        time = {
            n: median(s["train_seconds"] for s in runs) for n, runs in samples.items()
        }
        memory = {
            n: median(s["peak_rss_kib"] for s in runs) for n, runs in samples.items()
        }
        print(
            f"\n{name}, solver {solver}: train ms, time / base, time / C, peak memory / base"
        )
        for n in names:
            print(
                f"  {n:12} {time[n] * 1e3:9.2f} {time[n] / time[commits[0]]:6.3f}"
                f" {time[n] / time['C']:6.3f} {memory[n] / memory[commits[0]]:6.3f}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
