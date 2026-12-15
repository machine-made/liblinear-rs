#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Run fuzzing and mutation checks on x3, one cargo command at a time.
# From the repo root: bash scripts/heavy_x3.sh fuzz [SECONDS], mutants [SHARD], or all.
# Logs go to .jac/runs/liblinear-heavy-x3-UTC_DATE/ and the terminal.
# Add --dry-run to print commands without installing tools or running checks.
set -euo pipefail
set -E

repo_root=$(realpath -- "$(dirname -- "${BASH_SOURCE[0]}")/..")
if ! command -v jobscope >/dev/null 2>&1 && [[ -x $HOME/bin/jobscope ]]; then
    PATH="$HOME/bin:$PATH"
fi
if [[ $(pwd -P) != "$repo_root" || ! -f "$repo_root/Cargo.toml" ]]; then
    printf 'Run this script from the repository root.\n' >&2
    exit 1
fi

usage() {
    printf 'Usage: bash scripts/heavy_x3.sh [--dry-run] {fuzz [SECONDS]|mutants [SHARD]|all}\n' >&2
    exit 1
}

dry_run=false
args=()
for arg in "$@"; do
    if [[ $arg == --dry-run ]]; then
        dry_run=true
    else
        args+=("$arg")
    fi
done
set -- "${args[@]}"
mode=${1:-}
seconds=300
shards=(0 1 2 3 4 5 6 7)
case "$mode" in
    fuzz)
        [[ $# -le 2 ]] || usage
        seconds=${2:-300}
        [[ $seconds =~ ^[1-9][0-9]*$ ]] || usage
        ;;
    mutants)
        [[ $# -le 2 ]] || usage
        if [[ $# -eq 2 ]]; then
            [[ $2 =~ ^[0-7]$ ]] || usage
            shards=("$2")
        fi
        ;;
    all) [[ $# -eq 1 ]] || usage ;;
    *) usage ;;
esac

# Keep the compiler date in one place, shared with the workflow.
FUZZ_TOOLCHAIN=$(awk '$1 == "FUZZ_TOOLCHAIN:" {print $2}' "$repo_root/.github/workflows/heavy.yml")
if [[ ! $FUZZ_TOOLCHAIN =~ ^nightly-[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]; then
    printf 'The workflow must define one dated FUZZ_TOOLCHAIN.\n' >&2
    exit 1
fi

run() {
    printf '+ '
    printf '%q ' "$@"
    printf '\n'
    if [[ $dry_run == false ]]; then
        "$@"
    fi
}

cargo_command() {
    run nice -n 19 env OMP_NUM_THREADS=2 RAYON_NUM_THREADS=2 CARGO_BUILD_JOBS=2 jobscope cargo "$@"
}

check_tools() {
    local tool
    for tool in cargo rustup nice jobscope; do
        if ! command -v "$tool" >/dev/null 2>&1; then
            printf 'Missing required command: %s\n' "$tool" >&2
            [[ $dry_run == true ]] || return 1
        fi
    done
}

# Track installations owned by this run (fuzz nightly and cargo-fuzz only).
installed_toolchain=false
installed_cargo_fuzz=false

remove_one() {
    if [[ $dry_run == true ]]; then
        printf 'Remove after the run, only if this run installed it:\n'
    fi
    if ! run "$@"; then
        printf 'Removal failed: %s\n' "$*" >&2
        return 1
    fi
}

# Remove the nightly and cargo-fuzz only when this run installed them.
remove_fuzz_installs() {
    if [[ $dry_run == true || $installed_toolchain == true ]]; then
        remove_one rustup toolchain uninstall "$FUZZ_TOOLCHAIN"
    fi
    if [[ $dry_run == true || $installed_cargo_fuzz == true ]]; then
        remove_one cargo uninstall cargo-fuzz
    fi
}

# Cleanup handler registered on exit and signals.
cleanup_on_exit() {
    local exit_code=$?
    if [[ $dry_run == false ]]; then
        remove_fuzz_installs
        exit "$exit_code"
    fi
}

trap cleanup_on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

run_fuzz() {
    check_tools
    if [[ $dry_run == true ]]; then
        printf 'Check rustup toolchain list; install only if %s is missing:\n' "$FUZZ_TOOLCHAIN"
        run rustup toolchain install "$FUZZ_TOOLCHAIN" --profile minimal
    elif ! rustup toolchain list | awk -v wanted="$FUZZ_TOOLCHAIN" '
        $1 == wanted || index($1, wanted "-") == 1 {found = 1}
        END {exit !found}
    '; then
        installed_toolchain=true
        run rustup toolchain install "$FUZZ_TOOLCHAIN" --profile minimal || return 1
    fi
    if [[ $dry_run == true ]]; then
        if ! command -v cargo-fuzz >/dev/null 2>&1; then
            cargo_command install --locked cargo-fuzz
        fi
    elif ! command -v cargo-fuzz >/dev/null 2>&1; then
        installed_cargo_fuzz=true
        cargo_command install --locked cargo-fuzz || return 1
    fi
    local target status=0 code
    for target in read_problem train predict; do
        if cargo_command +"$FUZZ_TOOLCHAIN" fuzz run "$target" -- -max_total_time="$seconds"; then
            :
        else
            code=$?
            printf 'Fuzz target %s exited %s.\n' "$target" "$code"
            status=1
        fi
    done
    if [[ $dry_run == true ]]; then
        remove_fuzz_installs
        printf 'Check fuzz/artifacts/ for files; print RESULT: OK only when all targets pass and no files remain.\n'
        return
    fi
    if [[ -d "$repo_root/fuzz/artifacts" ]]; then
        local artifacts
        artifacts=$(find "$repo_root/fuzz/artifacts" -type f -print)
        if [[ -n $artifacts ]]; then
            printf 'Fuzz artifacts:\n%s\n' "$artifacts"
            status=1
        fi
    fi
    [[ $status -eq 0 ]] || return 1
    printf 'RESULT: OK\n'
}

run_mutants() {
    check_tools
    local shard code category count
    local counts=()
    for shard in "${shards[@]}"; do
        code=0
        cargo_command mutants --output "$repo_root" --shard "$shard/8" --timeout 300 || code=$?
        if [[ $dry_run == true ]]; then
            printf 'Read mutants.out/ for shard %s/8: caught, missed, unviable, timeout, and missed names.\n' "$shard"
            continue
        fi
        # Codes 2 and 3 report findings from a completed run. Other failures stop the run.
        case "$code" in
            0|2|3) ;;
            *) printf 'Mutation shard %s/8 exited %s.\n' "$shard" "$code"; return 1 ;;
        esac
        counts=()
        for category in caught missed unviable timeout; do
            count=$(wc -l < "$repo_root/mutants.out/$category.txt" 2>/dev/null || printf '0')
            counts+=("$count")
        done
        printf 'Shard %s/8: caught=%s missed=%s unviable=%s timeout=%s\n' "$shard" "${counts[@]}"
        printf 'Missed mutants for shard %s/8:\n' "$shard"
        cat "$repo_root/mutants.out/missed.txt" 2>/dev/null || printf '(none)\n'
    done
    if [[ $dry_run == false ]]; then
        printf 'RESULT: DONE\n'
    fi
}

run_logged() {
    local check=$1
    local log stamp log_status
    stamp="$(date -u +%Y-%m-%dT%H-%M-%S)"
    log="$repo_root/.jac/runs/liblinear-heavy-x3-$stamp/$check-$$.log"
    printf 'Log: %s\n' "$log"
    if [[ $dry_run == true ]]; then
        "run_$check"
        return 0
    fi
    mkdir -p -- "$(dirname -- "$log")"
    set +e
    "run_$check" > >(tee "$log") 2>&1
    log_status=$?
    set -e
    if [[ $log_status -ne 0 ]]; then
        printf 'RESULT: FAIL\n'
    fi
    return "$log_status"
}

case "$mode" in
    fuzz|mutants) run_logged "$mode" ;;
    all)
        fuzz_status=0
        mutants_status=0
        run_logged fuzz || fuzz_status=$?
        run_logged mutants || mutants_status=$?
        if [[ $fuzz_status -ne 0 || $mutants_status -ne 0 ]]; then
            exit 1
        fi
        ;;
esac