"""Fixed-horizon hypothesis tests, written to be safe under vectorisation.

Everything here accepts either scalars or numpy arrays of per-replication
summary statistics. The study runs hundreds of thousands of replications across
twenty interim looks, so testing one experiment at a time in Python is not
practical. Working from sufficient statistics (counts, sums, sums of squares)
also means the peeking study never has to hold per-user data in memory.

Degenerate inputs are handled explicitly instead of being allowed to produce
nan. A nan p-value silently compares false against any threshold, which would
quietly bias a false positive rate downward.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

ArrayLike = np.ndarray | float | int


@dataclass(frozen=True)
class TestResult:
    """Outcome of a two-sample test, broadcast over replications."""

    estimate: np.ndarray
    se: np.ndarray
    statistic: np.ndarray
    pvalue: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray

    def significant(self, alpha: float = 0.05) -> np.ndarray:
        return np.asarray(self.pvalue) < alpha


def _as_float(x: ArrayLike) -> np.ndarray:
    return np.asarray(x, dtype=float)


def two_proportion_ztest(x_a: ArrayLike, n_a: ArrayLike,
                         x_b: ArrayLike, n_b: ArrayLike,
                         alpha: float = 0.05) -> TestResult:
    """Two-sided z-test for a difference in proportions (arm B minus arm A).

    The test statistic uses the pooled standard error, because under the null
    the two arms share one rate and pooling is the more powerful choice. The
    confidence interval uses the unpooled standard error, because away from the
    null the rates differ and pooling would misstate the width. Mixing the two
    this way is standard and is the reason a reported interval can exclude zero
    while the p-value sits just above alpha.
    """
    x_a, n_a, x_b, n_b = (_as_float(v) for v in (x_a, n_a, x_b, n_b))
    if np.any(n_a <= 0) or np.any(n_b <= 0):
        raise ValueError("both arms need at least one observation")
    if np.any(x_a < 0) or np.any(x_b < 0) or np.any(x_a > n_a) or np.any(x_b > n_b):
        raise ValueError("successes must lie in [0, n] for each arm")

    p_a = x_a / n_a
    p_b = x_b / n_b
    diff = p_b - p_a

    p_pool = (x_a + x_b) / (n_a + n_b)
    var_pool = p_pool * (1.0 - p_pool) * (1.0 / n_a + 1.0 / n_b)
    se_pool = np.sqrt(var_pool)

    # se_pool is exactly zero only when the pooled rate is 0 or 1, which forces
    # both arm rates equal and so diff == 0. Calling that z = 0, p = 1 is the
    # honest reading: with no variation there is no evidence of a difference.
    z = np.where(se_pool > 0, diff / np.where(se_pool > 0, se_pool, 1.0), 0.0)
    pvalue = 2.0 * stats.norm.sf(np.abs(z))

    se_unpooled = np.sqrt(p_a * (1.0 - p_a) / n_a + p_b * (1.0 - p_b) / n_b)
    half = float(stats.norm.ppf(1.0 - alpha / 2.0)) * se_unpooled
    return TestResult(diff, se_pool, z, pvalue, diff - half, diff + half)


def welch_ttest_from_moments(n_a: ArrayLike, sum_a: ArrayLike, sumsq_a: ArrayLike,
                             n_b: ArrayLike, sum_b: ArrayLike, sumsq_b: ArrayLike,
                             alpha: float = 0.05) -> TestResult:
    """Welch two-sample t-test built from counts, sums and sums of squares.

    Welch rather than Student because revenue-style outcomes routinely differ in
    variance between arms, and the equal-variance test is not robust to that.

    Variances are computed as (sumsq - n * mean^2) / (n - 1). That form loses
    precision when the mean is large relative to the spread, so the caller is
    expected to pass float64 accumulators; for the revenue outcomes used here
    (mean of order 10, spread of the same order) the loss is far below the
    Monte Carlo noise floor.
    """
    n_a, sum_a, sumsq_a = (_as_float(v) for v in (n_a, sum_a, sumsq_a))
    n_b, sum_b, sumsq_b = (_as_float(v) for v in (n_b, sum_b, sumsq_b))
    if np.any(n_a < 2) or np.any(n_b < 2):
        raise ValueError("Welch's t-test needs at least two observations per arm")

    mean_a = sum_a / n_a
    mean_b = sum_b / n_b
    var_a = np.maximum((sumsq_a - n_a * mean_a ** 2) / (n_a - 1.0), 0.0)
    var_b = np.maximum((sumsq_b - n_b * mean_b ** 2) / (n_b - 1.0), 0.0)

    diff = mean_b - mean_a
    term_a = var_a / n_a
    term_b = var_b / n_b
    se = np.sqrt(term_a + term_b)
    positive = se > 0

    safe_se = np.where(positive, se, 1.0)
    t = np.where(positive, diff / safe_se, 0.0)

    denom = np.where(positive, term_a ** 2 / (n_a - 1.0) + term_b ** 2 / (n_b - 1.0), 1.0)
    df = np.where(positive & (denom > 0), (term_a + term_b) ** 2 / denom, 1.0)

    # Zero pooled variance means every observation in both arms is identical.
    # If the two constants differ the difference is real and certain; if they
    # match there is no difference at all. Neither case is a nan.
    pvalue = np.where(positive, 2.0 * stats.t.sf(np.abs(t), df),
                      np.where(diff == 0.0, 1.0, 0.0))
    half = np.where(positive, stats.t.ppf(1.0 - alpha / 2.0, df) * se, 0.0)
    return TestResult(diff, se, t, pvalue, diff - half, diff + half)


def welch_ttest(a: np.ndarray, b: np.ndarray, alpha: float = 0.05) -> TestResult:
    """Welch's t-test on two raw samples."""
    a = _as_float(a)
    b = _as_float(b)
    return welch_ttest_from_moments(a.size, a.sum(), (a ** 2).sum(),
                                    b.size, b.sum(), (b ** 2).sum(), alpha)
