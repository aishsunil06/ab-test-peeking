"""Multiple comparisons: the other way a 5 percent test stops being 5 percent.

Peeking inflates error by testing the same metric repeatedly over time. Testing
several metrics or variants at once inflates it the same way, across a different
axis. The arithmetic is the familiar one: with m independent tests at alpha, the
chance that at least one fires under a complete null is 1 - (1 - alpha)^m. At
m = 10 that is 40 percent.

Two corrections are implemented, and they control different things, which is the
part worth being precise about.

Bonferroni controls the family-wise error rate: the probability of even one
false positive anywhere in the family. Testing each hypothesis at alpha / m
does it. Conservative, and the cost in power grows with m.

Benjamini-Hochberg controls the false discovery rate: the expected share of
false positives among the hypotheses you reject. It does not promise you zero
false positives, it promises that most of your rejections are real. For a
dashboard of twenty metrics that is usually the more useful promise, and it is
far more powerful than Bonferroni. Under a complete null the two coincide in
family-wise terms, because with no true effects any rejection at all makes the
false discovery proportion equal to one. That coincidence is a good test of an
implementation and the study checks it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .inference import two_proportion_ztest
from .simulate import Seedish, make_rng


@dataclass(frozen=True)
class CorrectionResult:
    """Per-hypothesis decisions from a multiplicity correction."""

    method: str
    pvalues: np.ndarray
    reject: np.ndarray
    adjusted: np.ndarray

    @property
    def n_rejected(self) -> np.ndarray:
        return self.reject.sum(axis=-1)

    @property
    def any_rejected(self) -> np.ndarray:
        return self.reject.any(axis=-1)


def _as_2d(pvalues: np.ndarray) -> tuple[np.ndarray, bool]:
    p = np.asarray(pvalues, dtype=float)
    if np.any((p < 0) | (p > 1)):
        raise ValueError("p-values must lie in [0, 1]")
    if p.ndim == 1:
        return p[None, :], True
    if p.ndim != 2:
        raise ValueError("pvalues must be 1 or 2 dimensional")
    return p, False


def uncorrected(pvalues: np.ndarray, alpha: float = 0.05) -> CorrectionResult:
    """No correction. The baseline whose family-wise error rate we measure."""
    p, squeeze = _as_2d(pvalues)
    reject = p < alpha
    out = CorrectionResult("uncorrected", p, reject, np.minimum(p, 1.0))
    return _unsqueeze(out, squeeze)


def bonferroni(pvalues: np.ndarray, alpha: float = 0.05) -> CorrectionResult:
    """Bonferroni: test each hypothesis at alpha / m."""
    p, squeeze = _as_2d(pvalues)
    m = p.shape[1]
    reject = p < alpha / m
    out = CorrectionResult("bonferroni", p, reject, np.minimum(p * m, 1.0))
    return _unsqueeze(out, squeeze)


def benjamini_hochberg(pvalues: np.ndarray, alpha: float = 0.05) -> CorrectionResult:
    """Benjamini-Hochberg step-up procedure, vectorised over families.

    Sort each family's p-values ascending, find the largest rank k with
    p_(k) <= k alpha / m, and reject everything up to that rank. Rejecting all
    the way up to k rather than only the p-values that individually clear the
    line is the step-up part, and skipping it makes the procedure needlessly
    conservative.

    The adjusted values are the usual monotone-enforced ones: take
    m / k * p_(k), then sweep from the largest rank down taking a running
    minimum, so the adjusted values never decrease with rank.
    """
    p, squeeze = _as_2d(pvalues)
    n_fam, m = p.shape
    order = np.argsort(p, axis=1, kind="stable")
    sorted_p = np.take_along_axis(p, order, axis=1)

    ranks = np.arange(1, m + 1, dtype=float)[None, :]
    passes = sorted_p <= ranks * alpha / m
    # Largest passing rank per family, or zero if none pass. Reversing and
    # using argmax finds the last True without a Python loop.
    any_pass = passes.any(axis=1)
    last_pass = m - 1 - np.argmax(passes[:, ::-1], axis=1)
    k = np.where(any_pass, last_pass + 1, 0)

    reject_sorted = ranks <= k[:, None]
    reject = np.zeros_like(reject_sorted)
    np.put_along_axis(reject, order, reject_sorted, axis=1)

    adj_sorted = np.minimum.accumulate(
        (sorted_p * m / ranks)[:, ::-1], axis=1)[:, ::-1]
    adj_sorted = np.minimum(adj_sorted, 1.0)
    adjusted = np.zeros_like(adj_sorted)
    np.put_along_axis(adjusted, order, adj_sorted, axis=1)

    out = CorrectionResult("benjamini_hochberg", p, reject, adjusted)
    return _unsqueeze(out, squeeze)


def _unsqueeze(result: CorrectionResult, squeeze: bool) -> CorrectionResult:
    if not squeeze:
        return result
    return CorrectionResult(result.method, result.pvalues[0], result.reject[0],
                            result.adjusted[0])


CORRECTIONS = {"uncorrected": uncorrected, "bonferroni": bonferroni,
               "benjamini_hochberg": benjamini_hochberg}


def theoretical_fwer(n_tests: int, alpha: float = 0.05) -> float:
    """Family-wise error rate of m independent uncorrected tests under the null."""
    if n_tests < 1:
        raise ValueError("n_tests must be at least 1")
    return float(1.0 - (1.0 - alpha) ** n_tests)


def simulate_metric_family(n_reps: int, n_metrics: int, n_per_arm: int,
                           p_control: float, true_effects: np.ndarray | None = None,
                           seed: Seedish = None) -> np.ndarray:
    """P-values for a family of independent metrics per replication.

    Shape is (n_reps, n_metrics). Metrics are independent here, which is the
    optimistic case. Real metric suites are correlated, and correlation reduces
    the family-wise error rate below the independent figure, so the number this
    produces is an upper bound on the damage rather than a prediction.

    true_effects lets some metrics carry a real effect, which is what makes the
    false discovery rate meaningful: with a complete null there are no true
    discoveries for a false one to be a fraction of.
    """
    if min(n_reps, n_metrics, n_per_arm) < 1:
        raise ValueError("n_reps, n_metrics and n_per_arm must all be at least 1")
    effects = (np.zeros(n_metrics) if true_effects is None
               else np.asarray(true_effects, dtype=float))
    if effects.size != n_metrics:
        raise ValueError("true_effects must have length n_metrics")

    rng = make_rng(seed)
    p_t = p_control + effects
    if np.any((p_t < 0) | (p_t > 1)):
        raise ValueError("p_control plus each effect must lie in [0, 1]")

    x_c = rng.binomial(n_per_arm, p_control, size=(n_reps, n_metrics))
    x_t = rng.binomial(n_per_arm, p_t[None, :], size=(n_reps, n_metrics))
    return two_proportion_ztest(x_c, n_per_arm, x_t, n_per_arm).pvalue


def false_discovery_proportion(reject: np.ndarray, is_null: np.ndarray) -> np.ndarray:
    """Per-family share of rejections that were null hypotheses.

    Defined as zero when a family rejects nothing, which is the convention the
    false discovery rate is defined under. Getting that wrong (for instance
    returning nan and then taking a mean) silently drops the families that
    behaved well and inflates the reported rate.
    """
    reject = np.atleast_2d(np.asarray(reject, dtype=bool))
    is_null = np.asarray(is_null, dtype=bool)
    if reject.shape[1] != is_null.size:
        raise ValueError("is_null must have one entry per hypothesis")

    n_rej = reject.sum(axis=1)
    n_false = (reject & is_null[None, :]).sum(axis=1)
    return np.where(n_rej > 0, n_false / np.maximum(n_rej, 1), 0.0)
