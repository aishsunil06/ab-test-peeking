#!/usr/bin/env bash
# Run the test suite 20 times and confirm every run produces identical results.
#
# A suite that passes once has been observed to pass once. The claim being made
# here is stronger: that the suite is deterministic, so a pass carries the same
# meaning on someone else's machine and in a month's time. Any test depending on
# an unseeded random draw, dictionary ordering, or wall-clock timing would show
# up as a differing hash even while every run still reported "passed".
#
# The hash covers the per-test verdict list, not the summary count. Two runs
# could agree on "337 passed" while disagreeing about which tests ran, so
# comparing counts alone would miss a real problem.
#
# Usage: bash scripts/repeat_tests.sh [n_runs]
set -u

cd "$(dirname "$0")/.." || exit 1
RUNS="${1:-20}"
LOG="results/repeat_runs.log"
mkdir -p results
: > "$LOG"

echo "Running the suite $RUNS times, logging to $LOG" | tee -a "$LOG"
first_hash=""
fail=0

for i in $(seq 1 "$RUNS"); do
    # -o addopts= is essential. pytest.ini sets addopts = -q, and -q cancels
    # out the -v here, leaving the default dot output with no per-test verdict
    # lines at all. The first version of this script did not override it, so
    # the grep below matched nothing, every run hashed the empty string, and
    # the script cheerfully reported 20 identical runs while comparing nothing.
    out="$(python -m pytest -o addopts= -v --no-header -p no:cacheprovider 2>&1)"
    # Keep only the per-test verdicts, and strip the trailing progress
    # percentage, which is layout rather than result.
    verdicts="$(printf '%s\n' "$out" | grep -E '(PASSED|FAILED|ERROR|SKIPPED)' \
                | sed 's/ *\[ *[0-9]*%\] *$//')"
    hash="$(printf '%s\n' "$verdicts" | md5sum | cut -d' ' -f1)"
    n_pass="$(printf '%s\n' "$verdicts" | grep -c PASSED)"
    n_fail="$(printf '%s\n' "$verdicts" | grep -cE 'FAILED|ERROR')"
    summary="$(printf '%s\n' "$out" | grep -E '[0-9]+ (passed|failed)' | tail -1)"

    # Guard against the failure this script already had once: if no verdict
    # lines were captured, the hash is the hash of nothing and comparing it
    # across runs proves nothing. Treat that as a failure rather than a pass.
    if [ "$n_pass" -eq 0 ]; then
        echo "run $i: captured no test verdicts, so there is nothing to compare" \
            | tee -a "$LOG"
        fail=1
    fi

    if [ -z "$first_hash" ]; then first_hash="$hash"; fi
    if [ "$hash" = "$first_hash" ]; then match="identical"; else match="DIFFERENT"; fail=1; fi
    if [ "$n_fail" -ne 0 ]; then fail=1; fi

    printf 'run %2d/%s  passed=%s failed=%s  hash=%s  %s  | %s\n' \
        "$i" "$RUNS" "$n_pass" "$n_fail" "$hash" "$match" "$summary" | tee -a "$LOG"
done

echo "------------------------------------------------------------" | tee -a "$LOG"
if [ "$fail" -eq 0 ]; then
    echo "RESULT: all $RUNS runs passed and were byte-identical (hash $first_hash)" | tee -a "$LOG"
else
    echo "RESULT: runs were NOT all identical or not all passing. See above." | tee -a "$LOG"
fi
exit "$fail"
