#!/usr/bin/env python3
"""Check that regenerated results still agree with the committed ones.

Run the five study scripts first, then this.

**Why not an exact comparison.** The simulations are seeded and deterministic:
two consecutive runs on one machine produce byte-identical JSON. Across
machines they do not, because NumPy and SciPy versions differ in their last
floating-point digits, and a Monte Carlo rate accumulated over 40,000
replications turns that into a difference in the fourth decimal. A byte
comparison would fail on every CI runner for reasons that have nothing to do
with the code being wrong.

**Why this comparison.** This project's own standard for "the same" is
`RateEstimate.within`: a value agrees with a target when it sits inside three
Monte Carlo standard errors. The same rule is applied here, between the
committed rate and the regenerated one. That is the honest test — it fails
when the simulation genuinely changed, and tolerates the noise that is a
property of the method rather than of the code.

What it does *not* cover: derived diagnostics such as
`gap_vs_analytical_in_se`, which are differences divided by a small number and
so swing wildly near zero even when both inputs agree. Those are reported as
context, never as failures.

    for s in power multiple sequential peeking srm; do
        python scripts/run_$s.py
    done
    python scripts/check_reproducible.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Iterator

RESULT_FILES = [
    "results/power.json",
    "results/multiple.json",
    "results/sequential.json",
    "results/peeking.json",
    "results/srm.json",
]

#: How many Monte Carlo standard errors of disagreement to tolerate. Matches
#: the default in `RateEstimate.within`, which the test suite also uses.
N_SE = 3.0

#: Keys that hold a simulated proportion.
RATE_KEYS = ("rate", "detection_rate")


def committed(path: str) -> dict | None:
    result = subprocess.run(
        ["git", "show", f"HEAD:{path}"], capture_output=True, text=True
    )
    if result.returncode != 0:
        return None
    return json.loads(result.stdout)


def rate_pairs(obj: object, path: str = "") -> Iterator[tuple[str, float, float]]:
    """Yield ``(path, rate, se)`` wherever an object carries both."""
    if isinstance(obj, dict):
        rate = next(
            (obj[k] for k in RATE_KEYS if isinstance(obj.get(k), (int, float))), None
        )
        se = obj.get("se")
        if rate is not None and isinstance(se, (int, float)):
            yield (path, float(rate), float(se))
        for key, value in obj.items():
            yield from rate_pairs(value, f"{path}.{key}")
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            yield from rate_pairs(value, f"{path}[{index}]")


def main() -> int:
    missing = [p for p in RESULT_FILES if not Path(p).exists()]
    if missing:
        print(f"missing result files (run the scripts first): {missing}", file=sys.stderr)
        return 1

    comparisons: list[tuple[float, str, float, float, float]] = []
    for path in RESULT_FILES:
        old = committed(path)
        if old is None:
            print(f"{path}: not committed, skipping", file=sys.stderr)
            continue
        new = json.loads(Path(path).read_text(encoding="utf-8"))

        old_pairs = {k: (r, s) for k, r, s in rate_pairs(old, path)}
        new_pairs = {k: (r, s) for k, r, s in rate_pairs(new, path)}

        only_old = sorted(set(old_pairs) - set(new_pairs))
        only_new = sorted(set(new_pairs) - set(old_pairs))
        if only_old or only_new:
            print(f"{path}: result structure changed")
            for key in (only_old + only_new)[:5]:
                print(f"  {key}")
            return 1

        for key in sorted(old_pairs):
            (old_rate, old_se), (new_rate, new_se) = old_pairs[key], new_pairs[key]
            # A rate of exactly 0 or 1 has zero plug-in SE; treat any movement
            # away from the boundary as a real change.
            se = max(old_se, new_se)
            if se == 0.0:
                z = 0.0 if old_rate == new_rate else float("inf")
            else:
                z = abs(old_rate - new_rate) / se
            comparisons.append((z, key, old_rate, new_rate, se))

    if not comparisons:
        print("nothing to compare", file=sys.stderr)
        return 1

    comparisons.sort(reverse=True)
    failures = [c for c in comparisons if c[0] > N_SE]

    print(f"{len(comparisons)} simulated rates compared against the committed results")
    print(f"tolerance: {N_SE:g} Monte Carlo standard errors\n")
    print("largest disagreements:")
    for z, key, old_rate, new_rate, se in comparisons[:5]:
        print(f"  z={z:5.2f}  {key}\n            {old_rate:.5f} -> {new_rate:.5f}  (SE {se:.5f})")

    if failures:
        print(f"\n{len(failures)} rate(s) moved by more than {N_SE:g} SE")
        return 1
    print(f"\nall rates agree within {N_SE:g} Monte Carlo SE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
