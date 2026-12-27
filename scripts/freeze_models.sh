# SPDX-License-Identifier: BSD-3-Clause
# Run with bash. Save the C model file of each case and solver in
# reference/corpus. reference/models has one file for each solver. In it, the
# line "== NAME" stands before the unchanged bytes of the model file NAME.
#
#   bash scripts/freeze_models.sh           write the files, only if there are none
#   bash scripts/freeze_models.sh --check   make them again and compare the bytes
#
# Three builds of the unchanged C source must give equal files: -O0, -O2, and
# one with the address and undefined-behavior sanitizers.
set -euo pipefail

export LC_ALL=C
repo=$(realpath "$(dirname "${BASH_SOURCE[0]}")/..")
saved="$repo/reference/models"
mode="${1-}"
if [[ $# -gt 1 || ( -n "$mode" && "$mode" != --check ) ]]; then
    echo 'Use: bash scripts/freeze_models.sh [--check]' >&2
    exit 2
fi
if [[ -z "$mode" && -e "$saved" ]]; then
    echo 'reference/models exists. Remove it by hand before a new freeze.' >&2
    exit 1
fi
if [[ -z "$mode" && "$(g++ -dumpfullversion)" != 13.3.0 ]]; then
    echo 'Use g++ 13.3.0 to freeze the model files.' >&2
    exit 1
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

make_files() {
    local name=$1
    shift
    local case_file model solver
    mkdir "$work/$name" "$work/single_$name"
    g++ -std=c++11 "$@" -I"$repo/vendor/liblinear" \
        "$repo/reference/driver/model_driver.cpp" \
        "$repo/vendor/liblinear/linear.cpp" \
        "$repo/vendor/liblinear/newton.cpp" \
        "$repo/vendor/liblinear/blas/"{daxpy,ddot,dnrm2,dscal}.c \
        -o "$work/driver_$name"
    for case_file in "$repo"/reference/corpus/*.txt; do
        "$work/driver_$name" "$case_file" "$work/single_$name/$(basename "$case_file" .txt)"
    done
    for model in "$work/single_$name"/*.model; do
        solver=${model%.model}
        solver=${solver##*.solver}
        {
            echo "== $(basename "$model")"
            cat "$model"
        } >>"$work/$name/solver$solver.txt"
    done
}

make_files O0 -O0
make_files O2 -O2
make_files sanitizer -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all
diff -rq "$work/O0" "$work/O2"
diff -rq "$work/O0" "$work/sanitizer"
if [[ -z "$mode" ]]; then
    cp -r "$work/O2" "$saved"
fi
diff -rq "$saved" "$work/O2"
count=$(cat "$saved"/*.txt | grep -c '^== ')
echo "$count model files equal in builds O0, O2 and sanitizer and in reference/models"
