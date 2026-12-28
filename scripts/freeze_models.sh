# SPDX-License-Identifier: BSD-3-Clause
# Run with bash. Save the C model file of each case and solver. The files for
# reference/corpus go to reference/models, those for reference/small to
# reference/small_models. Both folders have one file for each solver. In it, the
# line "== NAME" stands before the unchanged bytes of the model file NAME.
#
#   bash scripts/freeze_models.sh           write a folder, only if it is missing
#   bash scripts/freeze_models.sh --check   make them again and compare the bytes
#
# Three builds of the unchanged C source must give equal files: -O0, -O2, and
# one with the address and undefined-behavior sanitizers.
set -euo pipefail

export LC_ALL=C
repo=$(realpath "$(dirname "${BASH_SOURCE[0]}")/..")
folders=(models small_models)
mode="${1-}"
if [[ $# -gt 1 || ( -n "$mode" && "$mode" != --check ) ]]; then
    echo 'Use: bash scripts/freeze_models.sh [--check]' >&2
    exit 2
fi
if [[ -z "$mode" && -e "$repo/reference/models" && -e "$repo/reference/small_models" ]]; then
    echo 'Both folders exist. Remove one by hand before a new freeze.' >&2
    exit 1
fi
if [[ -z "$mode" && "$(g++ -dumpfullversion)" != 13.3.0 ]]; then
    echo 'Use g++ 13.3.0 to freeze the model files.' >&2
    exit 1
fi
work=$(mktemp -d)
new=
trap 'rm -rf "$work" ${new:+"$new"}' EXIT

# make_folder BUILD CASES FOLDER
make_folder() {
    local single="$work/single_$1_$3" target="$work/$1/$3"
    local case_file model solver
    mkdir -p "$single" "$target"
    for case_file in "$repo/reference/$2"/*.txt; do
        "$work/driver_$1" "$case_file" "$single/$(basename "$case_file" .txt)"
    done
    for model in "$single"/*.model; do
        solver=${model%.model}
        solver=${solver##*.solver}
        {
            echo "== $(basename "$model")"
            cat "$model"
        } >>"$target/solver$solver.txt"
    done
}

make_files() {
    local name=$1
    shift
    g++ -std=c++11 "$@" -I"$repo/vendor/liblinear" \
        "$repo/reference/driver/model_driver.cpp" \
        "$repo/vendor/liblinear/linear.cpp" \
        "$repo/vendor/liblinear/newton.cpp" \
        "$repo/vendor/liblinear/blas/"{daxpy,ddot,dnrm2,dscal}.c \
        -o "$work/driver_$name"
    make_folder "$name" corpus models
    make_folder "$name" small small_models
}

make_files O0 -O0
make_files O2 -O2
make_files sanitizer -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all
diff -rq "$work/O0" "$work/O2"
diff -rq "$work/O0" "$work/sanitizer"
# Compare the folders that exist before a missing one is written. The second
# loop compares again, because another run can write a folder in between.
for folder in "${folders[@]}"; do
    saved="$repo/reference/$folder"
    if [[ -n "$mode" || -e "$saved" ]]; then
        diff -rq "$saved" "$work/O2/$folder"
    fi
done
for folder in "${folders[@]}"; do
    saved="$repo/reference/$folder"
    if [[ -z "$mode" && ! -e "$saved" ]]; then
        # Copy first and rename then, so that a stopped run leaves no half folder.
        # The rename fails if another run was faster.
        new=$(mktemp -d "$repo/reference/.new_models.XXXXXX")
        cp -r "$work/O2/$folder" "$new/$folder"
        mv -T "$new/$folder" "$saved"
        rmdir "$new"
        new=
    fi
    diff -rq "$saved" "$work/O2/$folder"
    count=$(cat "$work/O2/$folder"/*.txt | grep -c '^== ')
    echo "$count model files equal in builds O0, O2 and sanitizer and in reference/$folder"
done
