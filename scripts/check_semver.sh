#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Compare the public interface with an older commit. A break stops the script.
# From the repo root: bash scripts/check_semver.sh [COMMIT]. The default is origin/main.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
commit=${1:-origin/main}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
git -C "$repo" archive "$commit" | tar -x -C "$work"
# Before version 0.1.0 the package had the name liblinear. cargo-semver-checks
# finds a package only by its name, so the old copy gets the new one. The code
# of the old copy does not change, and its library name stays liblinear.
if grep -qx 'name = "liblinear"' "$work/Cargo.toml" && ! grep -qx '\[lib\]' "$work/Cargo.toml"; then
    awk '!done && $0 == "name = \"liblinear\"" { $0 = "name = \"rust-liblinear\""; done = 1 }
        { print }
        END { print "\n[lib]\nname = \"liblinear\"" }' "$work/Cargo.toml" > "$work/renamed.toml"
    mv "$work/renamed.toml" "$work/Cargo.toml"
    echo "The older commit has the package name liblinear. Its copy is compared as rust-liblinear."
fi
cd "$repo"
cargo semver-checks --baseline-root "$work" --release-type minor
