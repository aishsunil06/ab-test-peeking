"""The peeking experiment: what repeated significance testing actually costs.

The analyst being modelled here is not careless. They run a test, they check it
every day, and the moment the p-value drops below 0.05 they stop and ship. Each
individual test is a correct 5 percent test. The problem is the stopping rule:
they get many chances to cross the line and they only need one, so the relevant
error rate is the probability that the path ever crosses, not the probability it
is across at any fixed point.

This module turns interim-look streams into test statistics, then into stopping
decisions, then into rates with Monte Carlo standard errors.

One thing to be careful about when reading the output. The false positive rate
at 1, 2, ... k peeks is estimated from the same set of simulated experiments, so
the points on the curve are strongly positively correlated. Each point's
standard error is correct for that point. The standard error of the difference
between two points is much smaller than combining them independently would
suggest, because they share the same underlying replications.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .inference import two_proportion_ztest, welch_ttest_from_moments
from .mc import RateEstimate, rate_estimate
from .simulate import (BernoulliLookStream, MomentLookStream, Seedish,
                       bernoulli_look_stream, revenue_look_stream)


# ---------------------------------------------------------------------------
# Streams to statistics
# ---------------------------------------------------------------------------

def bernoulli_stats_by_look(stream: BernoulliLookStream, alpha: float = 0.05):
    """Z statistics, p-values, effect estimates and variances at every look."""
    n = stream.n_at_look[None, :]
    res = two_proportion_ztest(stream.successes_control, n,
                               stream.successes_treatment, n, alpha=alpha)
    # Variance of the difference estimate, unpooled, for the mSPRT. The pooled
    # version would be the right null variance but the mSPRT needs the variance
    # of the estimator itself, which does not assume the null.
    p_c = stream.successes_control / n
    p_t = stream.successes_treatment / n
    variance = p_c * (1.0 - p_c) / n + p_t * (1.0 - p_t) / n
    return res.statistic, res.pvalue, res.estimate, variance


def revenue_stats_by_look(stream: MomentLookStream, alpha: float = 0.05):
    """Welch t statistics, p-values, effect estimates and variances per look."""
    n = stream.n_at_look[None, :].astype(float)
    res = welch_ttest_from_moments(n, stream.sum_control, stream.sumsq_control,
                                   n, stream.sum_treatment, stream.sumsq_treatment,
                                   alpha=alpha)
    variance = np.where(res.se > 0, res.se ** 2, np.inf)
    return res.statistic, res.pvalue, res.estimate, variance


# ---------------------------------------------------------------------------
# Stopping rules
# ---------------------------------------------------------------------------

def first_crossing(flags: np.ndarray) -> np.ndarray:
    """One-based index of the first True per row, or 0 if a row is all False."""
    flags = np.asarray(flags, dtype=bool)
    if flags.ndim != 2:
        raise ValueError("flags must be two dimensional (n_reps, n_looks)")
    any_true = flags.any(axis=1)
    return np.where(any_true, flags.argmax(axis=1) + 1, 0)


def naive_peeking_decisions(pvalues: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """First look at which an uncorrected p-value drops below alpha."""
    return first_crossing(np.asarray(pvalues) < alpha)


def marginal_rates_by_look(pvalues: np.ndarray, alpha: float = 0.05) -> list[dict]:
    """Rejection rate at each look treated as the only look.

    This is the fixed-horizon calibration of the test at that sample size, with
    no stopping rule involved. It separates two causes of a wrong error rate.
    If these per-look rates all sit at alpha then any inflation in the peeking
    curve is caused purely by the stopping rule. If they do not sit at alpha,
    the test statistic itself is miscalibrated at that sample size and the
    peeking curve is measuring both problems at once.
    """
    pvalues = np.asarray(pvalues)
    n_reps, n_looks = pvalues.shape
    out = []
    for k in range(n_looks):
        est = rate_estimate(int(np.count_nonzero(pvalues[:, k] < alpha)), n_reps)
        out.append({"look": k + 1, "rate": est.rate, "se": est.se,
                    "ci_low": est.ci_low, "ci_high": est.ci_high})
    return out


@dataclass(frozen=True)
class PeekingCurve:
    """Realised false positive rate as a function of how many looks were taken."""

    n_peeks: np.ndarray
    estimates: list[RateEstimate] = field(default_factory=list)

    @property
    def rates(self) -> np.ndarray:
        return np.array([e.rate for e in self.estimates])

    @property
    def ses(self) -> np.ndarray:
        return np.array([e.se for e in self.estimates])

    @property
    def ci_low(self) -> np.ndarray:
        return np.array([e.ci_low for e in self.estimates])

    @property
    def ci_high(self) -> np.ndarray:
        return np.array([e.ci_high for e in self.estimates])

    def as_records(self) -> list[dict]:
        return [{"n_peeks": int(k), "rate": e.rate, "se": e.se,
                 "ci_low": e.ci_low, "ci_high": e.ci_high,
                 "rejections": e.successes, "n_reps": e.trials}
                for k, e in zip(self.n_peeks, self.estimates)]


def peeking_curve(stop_look: np.ndarray, n_looks: int) -> PeekingCurve:
    """Cumulative rejection rate after each additional allowed look.

    An analyst who peeks k times rejects if the first crossing happened at any
    look from 1 to k. Reading the curve off a single set of simulations is valid
    because the first crossing look fully determines the decision for every
    smaller budget as well, so there is no need to re-simulate per budget.
    """
    stop_look = np.asarray(stop_look)
    if n_looks < 1:
        raise ValueError("n_looks must be at least 1")
    n_reps = stop_look.size
    peeks = np.arange(1, n_looks + 1)
    crossed = stop_look > 0
    estimates = [rate_estimate(int(np.count_nonzero(crossed & (stop_look <= k))),
                               n_reps) for k in peeks]
    return PeekingCurve(peeks, estimates)


# ---------------------------------------------------------------------------
# Experiment runners
# ---------------------------------------------------------------------------

def run_bernoulli_peeking(n_reps: int, n_looks: int, n_per_look: int,
                          p_control: float, absolute_lift: float = 0.0,
                          alpha: float = 0.05, seed: Seedish = None) -> dict:
    """Simulate naive peeking on a conversion metric and summarise it."""
    stream = bernoulli_look_stream(n_reps, n_looks, n_per_look, p_control,
                                   absolute_lift, seed=seed)
    _, pvalues, _, _ = bernoulli_stats_by_look(stream, alpha)
    stop = naive_peeking_decisions(pvalues, alpha)
    curve = peeking_curve(stop, n_looks)

    crossed = stop > 0
    sample_used = np.where(crossed, stop, n_looks) * n_per_look
    return {
        "outcome": "bernoulli", "n_reps": n_reps, "n_looks": n_looks,
        "n_per_look": n_per_look, "p_control": p_control,
        "absolute_lift": absolute_lift, "alpha": alpha,
        "truth": stream.truth, "curve": curve.as_records(),
        "mean_sample_per_arm": float(sample_used.mean()),
        "marginal_rates": marginal_rates_by_look(pvalues, alpha),
        "final_look_only_rate": curve.as_records()[0] if n_looks == 1 else None,
        "stop_look_histogram": np.bincount(stop, minlength=n_looks + 1).tolist(),
    }


def run_revenue_peeking(n_reps: int, n_looks: int, n_per_look: int,
                        payer_rate: float, payer_mean: float, log_sd: float = 1.2,
                        relative_lift: float = 0.0, alpha: float = 0.05,
                        seed: Seedish = None) -> dict:
    """Same experiment on a heavy-tailed revenue metric.

    Worth running separately because two different things can inflate the error
    rate here: the sequential stopping rule, and the t-test's reliance on a
    normal approximation that a skewness of 20 does not deliver quickly. The
    single-look rate isolates the second effect, since with one look there is no
    peeking at all and any departure from alpha is approximation error.
    """
    stream = revenue_look_stream(n_reps, n_looks, n_per_look, payer_rate,
                                 payer_mean, log_sd, relative_lift, seed=seed)
    _, pvalues, _, _ = revenue_stats_by_look(stream, alpha)
    stop = naive_peeking_decisions(pvalues, alpha)
    curve = peeking_curve(stop, n_looks)
    return {
        "outcome": "revenue", "n_reps": n_reps, "n_looks": n_looks,
        "n_per_look": n_per_look, "payer_rate": payer_rate,
        "payer_mean": payer_mean, "log_sd": log_sd,
        "relative_lift": relative_lift, "alpha": alpha,
        "truth": stream.truth, "curve": curve.as_records(),
        "marginal_rates": marginal_rates_by_look(pvalues, alpha),
        "stop_look_histogram": np.bincount(stop, minlength=n_looks + 1).tolist(),
    }
