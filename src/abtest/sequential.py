"""Sequential designs that keep the false positive rate at the nominal level.

Three approaches are implemented.

1. Lan-DeMets alpha spending with O'Brien-Fleming and Pocock spending
   functions. You decide in advance how much of your 5 percent you are willing
   to spend by each interim look, then solve for the critical values that spend
   exactly that much. This needs the joint distribution of the test statistic
   across looks, which is where most of the work in this file goes.

2. A mixture sequential probability ratio test (mSPRT). The likelihood ratio
   against a prior on the effect size is a non-negative martingale with mean one
   under the null, so Ville's inequality caps the probability it ever exceeds
   1 / alpha at alpha. That bound holds at every sample size at once, so there
   is no look schedule to declare.

3. The confidence sequence obtained by inverting the mSPRT. Same guarantee,
   reported as an interval, which is what a stakeholder actually wants.

Why the boundary solver works the way it does
---------------------------------------------
With equal increments of information, the cumulative score statistic behaves
like Brownian motion. Write B(t) for that process on normalised information
time t in (0, 1], so B(t_k) has variance t_k and the usual z statistic at look k
is Z_k = B(t_k) / sqrt(t_k). The probability of crossing a boundary for the
first time at look k is an integral over the paths that stayed inside every
earlier boundary. That is the Armitage-McPherson recursion: carry the sub-density
of B(t_k) restricted to the continuation region, convolve it with the Gaussian
increment to step to the next look, and read the tail mass off each end.

The convolution is done with an FFT on a uniform grid. A dense matrix version
would need a grid-squared array, which at the resolution needed here is several
gigabytes; the FFT version is linear in memory and runs in milliseconds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import optimize, signal, stats

# Grid for the Brownian recursion. B(1) has unit variance, so +/- 9 is far
# beyond where any mass lives, and 0.0025 resolves the smallest increment
# standard deviation used here (1/sqrt(40) = 0.158) into about 60 points.
_GRID_HALF_WIDTH = 9.0
_GRID_STEP = 0.0025


def obrien_fleming_spending(t: np.ndarray, alpha: float) -> np.ndarray:
    """Lan-DeMets spending function that approximates O'Brien-Fleming.

    Spends almost nothing early, which is why the first boundaries are extreme
    and the final boundary is close to the fixed-horizon 1.96. The practical
    consequence is that an early look can almost never stop the test, so you
    give up very little power at the end.
    """
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    nz = t > 0
    z_half = stats.norm.ppf(1.0 - alpha / 2.0)
    out[nz] = 2.0 * stats.norm.sf(z_half / np.sqrt(t[nz]))
    return np.minimum(out, alpha)


def pocock_spending(t: np.ndarray, alpha: float) -> np.ndarray:
    """Lan-DeMets spending function that approximates Pocock.

    Spends alpha roughly evenly across looks, which gives a nearly constant
    critical value. Good if you want a genuine chance of stopping early, at the
    price of a noticeably stricter final look than 1.96.
    """
    t = np.asarray(t, dtype=float)
    return np.minimum(alpha * np.log1p((np.e - 1.0) * t), alpha)


SPENDING_FUNCTIONS: dict[str, Callable[[np.ndarray, float], np.ndarray]] = {
    "obrien_fleming": obrien_fleming_spending,
    "pocock": pocock_spending,
}


@dataclass(frozen=True)
class Boundaries:
    """Two-sided critical values on the z scale, one per interim look."""

    spending: str
    alpha: float
    information_times: np.ndarray
    z_critical: np.ndarray
    alpha_spent: np.ndarray

    @property
    def n_looks(self) -> int:
        return int(self.z_critical.size)

    @property
    def incremental_alpha(self) -> np.ndarray:
        return np.diff(self.alpha_spent, prepend=0.0)

    def nominal_pvalue_threshold(self) -> np.ndarray:
        """The two-sided p-value cutoff each look is really being held to."""
        return 2.0 * stats.norm.sf(self.z_critical)


def _grid() -> tuple[np.ndarray, float]:
    n = int(round(2 * _GRID_HALF_WIDTH / _GRID_STEP)) + 1
    return np.linspace(-_GRID_HALF_WIDTH, _GRID_HALF_WIDTH, n), _GRID_STEP


def _gaussian_kernel(sd: float, step: float) -> np.ndarray:
    half = max(int(np.ceil(6.0 * sd / step)), 1)
    offsets = np.arange(-half, half + 1) * step
    return stats.norm.pdf(offsets, scale=sd)


def _step_density(density: np.ndarray, sd: float, step: float) -> np.ndarray:
    """Convolve a sub-density of B(t) with the increment to reach B(t + dt)."""
    kernel = _gaussian_kernel(sd, step)
    return signal.fftconvolve(density, kernel, mode="same") * step


def _cumulative(density: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Trapezoid running integrals of a density, from the left and the right.

    Both directions are returned on purpose. Each tail is then read off the
    integral that accumulates *into* that tail, which keeps the arithmetic to
    small numbers. See _tail_mass for why that matters.
    """
    segments = 0.5 * (density[:-1] + density[1:]) * step
    from_left = np.concatenate(([0.0], np.cumsum(segments)))
    from_right = np.concatenate((np.cumsum(segments[::-1])[::-1], [0.0]))
    return from_left, from_right


def _tail_mass(z: float, sd: float, grid: np.ndarray, from_left: np.ndarray,
               from_right: np.ndarray) -> float:
    """Two-sided mass of a sub-density outside +/- z * sd.

    Interpolating a running integral rather than summing the grid points
    outside the boundary is what makes this a smooth function of z. The naive
    sum is a step function: it can only change when z crosses a grid point, so
    a root finder on it cannot do better than one cell of mass, which here is
    1.4e-4 of alpha. That is a 0.3 percent error on a 0.05 budget.

    Each tail is read off the integral accumulated from that same side. The
    obvious alternative, total minus the integral up to x, loses the answer
    completely for an extreme boundary: the first O'Brien-Fleming boundary at
    twenty looks needs a tail mass of 1.9e-18, and recovering that as a
    difference between two numbers of order one leaves nothing but the rounding
    error of the subtraction. Accumulating inward from the tail keeps every
    quantity the same size as the answer.
    """
    x = z * sd
    if x >= grid[-1]:
        return 0.0
    right = float(np.interp(x, grid, from_right))
    left = float(np.interp(-x, grid, from_left))
    return left + right


def _continuation_weights(grid: np.ndarray, cut: float, step: float) -> np.ndarray:
    """Fraction of each grid cell lying inside the continuation region |b| < cut.

    A hard mask would move the effective boundary by up to half a cell, which
    propagates into every later look. The linear ramp keeps that error second
    order in the grid step.
    """
    return np.clip((cut - np.abs(grid)) / step + 0.5, 0.0, 1.0)


def compute_boundaries(n_looks: int, alpha: float = 0.05,
                       spending: str = "obrien_fleming",
                       information_times: np.ndarray | None = None) -> Boundaries:
    """Solve for alpha-spending critical values look by look.

    At each look we already know the sub-density of the Brownian path that has
    not yet crossed, so the only unknown is this look's critical value. We solve
    for the value whose tail mass makes the cumulative exit probability equal
    the alpha the spending function allots by that information time. Because
    each solve conditions on the earlier boundaries, the boundaries must be
    computed in order and cannot be read off a one-dimensional formula.
    """
    if n_looks < 1:
        raise ValueError("n_looks must be at least 1")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly inside (0, 1)")
    if spending not in SPENDING_FUNCTIONS:
        raise ValueError(f"unknown spending function {spending!r}; "
                         f"choose from {sorted(SPENDING_FUNCTIONS)}")

    if information_times is None:
        times = np.arange(1, n_looks + 1, dtype=float) / n_looks
    else:
        times = np.asarray(information_times, dtype=float)
        if times.size != n_looks:
            raise ValueError("information_times must have length n_looks")
        if np.any(np.diff(times) <= 0) or times[0] <= 0 or times[-1] > 1.0 + 1e-12:
            raise ValueError("information_times must increase through (0, 1]")

    target = SPENDING_FUNCTIONS[spending](times, alpha)
    grid, step = _grid()

    z_crit = np.zeros(n_looks)
    spent = np.zeros(n_looks)
    density = stats.norm.pdf(grid, scale=np.sqrt(times[0]))
    cumulative = 0.0

    for k in range(n_looks):
        sd_k = np.sqrt(times[k])
        want = max(target[k] - cumulative, 0.0)
        from_left, from_right = _cumulative(density, step)

        def exit_gap(z: float, sd: float = sd_k, left: np.ndarray = from_left,
                     right: np.ndarray = from_right, want: float = want) -> float:
            return _tail_mass(z, sd, grid, left, right) - want

        if want <= 0.0 or exit_gap(_GRID_HALF_WIDTH / sd_k) > 0:
            # Nothing left to spend at this look, or the request is beyond the
            # grid. Park the boundary at the far edge: it can never be crossed.
            z_k = _GRID_HALF_WIDTH / sd_k
            spent_here = 0.0
        else:
            z_k = optimize.brentq(exit_gap, 1e-6, _GRID_HALF_WIDTH / sd_k,
                                  xtol=1e-10, rtol=1e-12)
            spent_here = exit_gap(z_k) + want

        z_crit[k] = z_k
        cumulative += spent_here
        spent[k] = cumulative

        if k + 1 < n_looks:
            density = density * _continuation_weights(grid, z_k * sd_k, step)
            density = _step_density(density, np.sqrt(times[k + 1] - times[k]), step)

    return Boundaries(spending, alpha, times, z_crit, spent)


def crossing_decisions(z_by_look: np.ndarray,
                       boundaries: Boundaries) -> tuple[np.ndarray, np.ndarray]:
    """Apply boundaries to a (n_reps, n_looks) array of z statistics.

    Returns a boolean reject flag per replication and the one-based index of the
    look at which the test stopped. A replication that never crosses is recorded
    as stopping at the final look, which is what happens in practice: you run to
    the planned horizon and report no effect.
    """
    z_by_look = np.asarray(z_by_look, dtype=float)
    if z_by_look.ndim != 2:
        raise ValueError("z_by_look must be two dimensional (n_reps, n_looks)")
    if z_by_look.shape[1] != boundaries.n_looks:
        raise ValueError("z_by_look has a different number of looks than the boundaries")

    crossed = np.abs(z_by_look) >= boundaries.z_critical[None, :]
    reject = crossed.any(axis=1)
    first = np.where(reject, crossed.argmax(axis=1) + 1, boundaries.n_looks)
    return reject, first


# ---------------------------------------------------------------------------
# Mixture SPRT and the confidence sequence it implies
# ---------------------------------------------------------------------------

def msprt_log_likelihood_ratio(estimate: np.ndarray, variance: np.ndarray,
                               tau: float, null_effect: float = 0.0) -> np.ndarray:
    """Log of the mixture likelihood ratio against the null effect.

    The estimate is treated as normal around the true effect with the given
    variance, and the effect is mixed over a N(null_effect, tau^2) prior. The
    mixture integrates in closed form:

        Lambda = sqrt(V / (V + tau^2)) * exp(d^2 tau^2 / (2 V (V + tau^2)))

    with d the estimate minus the null and V its variance. Returned on the log
    scale because Lambda overflows a float64 on a clearly significant result.

    tau is the one real design choice. It says what effect size you came looking
    for. Set it too small and the test is slow to detect a large effect; too
    large and it is slow to detect a small one. The guarantee holds either way,
    which is the appeal: a mis-specified tau costs power, never validity.
    """
    if tau <= 0:
        raise ValueError("tau must be positive")
    d = np.asarray(estimate, dtype=float) - null_effect
    v = np.asarray(variance, dtype=float)
    if np.any(v < 0):
        raise ValueError("variance must be non-negative")

    # Two degenerate variances show up in practice and both mean the same thing
    # for the decision: do not reject. An infinite variance is the Welch test
    # before any spread has been observed, so there is genuinely no information.
    # A zero variance happens when no conversion has occurred in either arm,
    # which forces the estimated difference to zero as well, so there is no
    # evidence of an effect either. Reporting a likelihood ratio of one for both
    # is conservative: it can never trigger a rejection.
    #
    # The substituted value below has to be finite rather than np.inf. With
    # np.inf the first term becomes inf / inf, which is nan, and a nan would
    # pass straight through the np.where and then compare false against every
    # threshold downstream.
    informative = (v > 0) & np.isfinite(v)
    tau2 = tau * tau
    safe_v = np.where(informative, v, 1.0)
    log_lr = 0.5 * np.log(safe_v / (safe_v + tau2)) + \
        d * d * tau2 / (2.0 * safe_v * (safe_v + tau2))
    return np.where(informative, log_lr, 0.0)


def msprt_always_valid_pvalue(estimate: np.ndarray, variance: np.ndarray,
                              tau: float, null_effect: float = 0.0) -> np.ndarray:
    """Running always-valid p-value along axis 1 of a (n_reps, n_looks) array.

    The p-value is 1 / (running maximum of Lambda), clipped at one. It is
    monotone non-increasing by construction, so comparing it to alpha at every
    look still controls the error rate at alpha. An ordinary p-value has no such
    property, and that is the whole problem this project measures.
    """
    log_lr = msprt_log_likelihood_ratio(estimate, variance, tau, null_effect)
    running = np.maximum.accumulate(np.atleast_2d(log_lr), axis=1)
    return np.minimum(np.exp(-running), 1.0)


def msprt_confidence_sequence(estimate: np.ndarray, variance: np.ndarray,
                              tau: float, alpha: float = 0.05
                              ) -> tuple[np.ndarray, np.ndarray]:
    """Always-valid confidence interval, valid simultaneously at every look.

    Invert the mSPRT: keep every null value the test would not reject. Solving
    Lambda(d0) < 1 / alpha for d0 gives a symmetric interval around the estimate
    with half width

        sqrt( 2 V (V + tau^2) / tau^2 * log( sqrt((V + tau^2) / V) / alpha ) )

    This is wider than the fixed-horizon interval, and the extra width is the
    price of being allowed to look whenever you like. The interval also does not
    shrink to zero the way a fixed-horizon interval does; it narrows like
    sqrt(log(n) / n) rather than sqrt(1 / n).
    """
    if tau <= 0:
        raise ValueError("tau must be positive")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly inside (0, 1)")
    est = np.asarray(estimate, dtype=float)
    v = np.asarray(variance, dtype=float)
    tau2 = tau * tau

    # Same degenerate cases as the likelihood ratio, handled the same way and
    # for the same reason: a finite placeholder keeps nan out of the arithmetic.
    informative = (v > 0) & np.isfinite(v)
    safe_v = np.where(informative, v, 1.0)
    ratio = (safe_v + tau2) / safe_v
    half = np.sqrt(2.0 * safe_v * (safe_v + tau2) / tau2
                   * np.log(np.sqrt(ratio) / alpha))
    # No usable information means no constraint on the effect, so the interval
    # is the whole real line. An infinite interval never excludes the truth,
    # which is the correct conservative behaviour for a coverage guarantee.
    half = np.where(informative, half, np.inf)
    return est - half, est + half


def msprt_decisions(estimate: np.ndarray, variance: np.ndarray, tau: float,
                    alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Reject flag and stopping look for the mSPRT applied at each look."""
    pvals = msprt_always_valid_pvalue(estimate, variance, tau)
    crossed = pvals < alpha
    reject = crossed.any(axis=1)
    n_looks = pvals.shape[1]
    first = np.where(reject, crossed.argmax(axis=1) + 1, n_looks)
    return reject, first
