"""Monte Carlo error accounting.

Any rate reported in this project is an estimate from a finite number of
replications, so it carries its own uncertainty. Reporting the point estimate
alone invites reading noise as signal, which is the exact failure mode this
project is about. Every rate therefore travels with its standard error.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class RateEstimate:
    """A simulated proportion with its Monte Carlo standard error."""

    successes: int
    trials: int
    rate: float
    se: float
    ci_low: float
    ci_high: float

    def __str__(self) -> str:
        return f"{self.rate:.4f} +/- {self.se:.4f}"

    def within(self, target: float, n_se: float = 3.0) -> bool:
        """True if ``target`` lies inside ``n_se`` Monte Carlo standard errors.

        Used by the test suite instead of a hand-tuned absolute tolerance, so the
        tolerance scales correctly when the replication count changes.
        """
        # A zero or one estimate has zero plug-in SE, which would make this
        # trivially false. Fall back to the Wilson interval in that case.
        if self.se == 0.0:
            return self.ci_low <= target <= self.ci_high
        return abs(self.rate - target) <= n_se * self.se


def rate_estimate(successes: int | np.integer, trials: int | np.integer,
                  conf_level: float = 0.95) -> RateEstimate:
    """Estimate a rate from counts, with plug-in SE and a Wilson interval.

    The Wilson interval is used rather than the normal interval because the
    rates here can sit near zero (a well behaved sequential test under the null
    rejects rarely) where the normal interval leaves the unit interval.
    """
    trials = int(trials)
    successes = int(successes)
    if trials <= 0:
        raise ValueError("trials must be positive")
    if not 0 <= successes <= trials:
        raise ValueError("successes must lie in [0, trials]")

    p = successes / trials
    se = math.sqrt(p * (1.0 - p) / trials)
    z = float(stats.norm.ppf(0.5 + conf_level / 2.0))
    denom = 1.0 + z * z / trials
    centre = (p + z * z / (2.0 * trials)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / trials + z * z / (4.0 * trials * trials))
    low = max(0.0, centre - half)
    high = min(1.0, centre + half)
    # At a boundary count the Wilson endpoint is zero or one analytically, but
    # centre - half is a difference of two near-equal floats and can land a few
    # 1e-19 off. Pin the exact endpoints so `within` behaves at the boundary.
    if successes == 0:
        low = 0.0
    if successes == trials:
        high = 1.0
    return RateEstimate(successes, trials, p, se, low, high)


def rate_from_flags(flags: np.ndarray, conf_level: float = 0.95) -> RateEstimate:
    """Rate estimate from a boolean array of per-replication outcomes."""
    flags = np.asarray(flags)
    return rate_estimate(int(np.count_nonzero(flags)), flags.size, conf_level)


def mean_estimate(values: np.ndarray) -> tuple[float, float]:
    """Sample mean and its Monte Carlo standard error."""
    values = np.asarray(values, dtype=float)
    if values.size < 2:
        raise ValueError("need at least two values for a standard error")
    return float(values.mean()), float(values.std(ddof=1) / math.sqrt(values.size))


def reps_for_se(target_se: float, p_guess: float = 0.05) -> int:
    """Replications needed so a rate near ``p_guess`` has SE <= ``target_se``.

    Helper for choosing replication counts up front rather than after seeing
    whether the answer looked tidy.
    """
    if target_se <= 0:
        raise ValueError("target_se must be positive")
    if not 0.0 < p_guess < 1.0:
        raise ValueError("p_guess must lie strictly inside (0, 1)")
    return int(math.ceil(p_guess * (1.0 - p_guess) / target_se ** 2))
