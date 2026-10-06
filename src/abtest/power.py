"""Sample size and power for a two-proportion test.

Every analytical number in this module is checked against simulation in the
test suite. That is the only reason to trust it. Sample size formulas have a
handful of conventions that are easy to get subtly wrong (pooled against
unpooled variance, one-sided against two-sided, per-arm against total, absolute
against relative effect) and each wrong choice produces a plausible number.
A simulation with a known ground truth catches all of them.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy import optimize, stats

from .inference import two_proportion_ztest
from .simulate import Seedish, bernoulli_look_stream


@dataclass(frozen=True)
class SampleSizePlan:
    """A fixed-horizon design."""

    n_per_arm: int
    p_control: float
    p_treatment: float
    absolute_effect: float
    alpha: float
    power: float
    achieved_power: float

    @property
    def n_total(self) -> int:
        return 2 * self.n_per_arm


def sample_size_two_proportions(p_control: float, absolute_effect: float,
                                alpha: float = 0.05, power: float = 0.80
                                ) -> SampleSizePlan:
    """Per-arm sample size for a two-sided two-proportion z-test.

    n = (z_{1-alpha/2} sqrt(2 p_bar q_bar) + z_{power} sqrt(p1 q1 + p2 q2))^2
        / effect^2

    The two variance terms are deliberately different. The first is the null
    variance, pooled, because that is the variance the test statistic has when
    it is being compared against the critical value under the null. The second
    is the alternative variance, unpooled, because that is the variance it has
    when the effect is real. Using the pooled form in both places is the single
    most common error here and it understates the required sample size.
    """
    _validate(p_control, absolute_effect, alpha, power)
    p_treatment = p_control + absolute_effect
    p_bar = 0.5 * (p_control + p_treatment)

    z_alpha = stats.norm.ppf(1.0 - alpha / 2.0)
    z_beta = stats.norm.ppf(power)
    null_sd = math.sqrt(2.0 * p_bar * (1.0 - p_bar))
    alt_sd = math.sqrt(p_control * (1.0 - p_control)
                       + p_treatment * (1.0 - p_treatment))

    n = (z_alpha * null_sd + z_beta * alt_sd) ** 2 / absolute_effect ** 2
    n_per_arm = int(math.ceil(n))
    return SampleSizePlan(
        n_per_arm, p_control, p_treatment, absolute_effect, alpha, power,
        analytical_power(n_per_arm, p_control, absolute_effect, alpha))


def analytical_power(n_per_arm: int, p_control: float, absolute_effect: float,
                     alpha: float = 0.05) -> float:
    """Power of the two-sided two-proportion z-test at a given per-arm size.

    This is the exact inverse of the sample size formula, so a test that checks
    they round-trip is only checking algebra. The test that matters compares
    this against the simulated rejection rate.
    """
    if n_per_arm < 1:
        raise ValueError("n_per_arm must be at least 1")
    _validate(p_control, absolute_effect, alpha, 0.5, allow_zero_effect=True)
    p_treatment = p_control + absolute_effect
    p_bar = 0.5 * (p_control + p_treatment)

    z_alpha = stats.norm.ppf(1.0 - alpha / 2.0)
    null_se = math.sqrt(2.0 * p_bar * (1.0 - p_bar) / n_per_arm)
    alt_se = math.sqrt((p_control * (1.0 - p_control)
                        + p_treatment * (1.0 - p_treatment)) / n_per_arm)
    if alt_se == 0.0:
        return 0.0

    # Two-sided, so add the probability of crossing the wrong tail. It is
    # negligible for a well powered design but not for a small effect, and
    # dropping it makes the analytical curve sit below the simulated one near
    # zero effect, where it should converge to alpha rather than to zero.
    shift = abs(absolute_effect) / alt_se
    scaled = z_alpha * null_se / alt_se
    return float(stats.norm.sf(scaled - shift) + stats.norm.cdf(-scaled - shift))


def minimum_detectable_effect(n_per_arm: int, p_control: float,
                              alpha: float = 0.05, power: float = 0.80) -> float:
    """Smallest absolute effect detectable with the given power at this size.

    Solved numerically rather than algebraically. The closed form would require
    inverting the formula in the effect, which appears inside the pooled
    variance as well as in the denominator, so there is no clean inverse.
    """
    if n_per_arm < 1:
        raise ValueError("n_per_arm must be at least 1")
    if not 0.0 < power < 1.0:
        raise ValueError("power must lie strictly inside (0, 1)")

    hi = 1.0 - p_control
    if hi <= 0:
        raise ValueError("p_control must be below 1 to admit a positive effect")

    def gap(effect: float) -> float:
        return analytical_power(n_per_arm, p_control, effect, alpha) - power

    lo = 1e-9
    if gap(lo) > 0:
        return lo
    # Shrink the upper end off the boundary so p_treatment stays below one.
    hi = hi * (1.0 - 1e-9)
    if gap(hi) < 0:
        return float("nan")
    return float(optimize.brentq(gap, lo, hi, xtol=1e-12, rtol=1e-14))


def mde_curve(sizes: np.ndarray, p_control: float, alpha: float = 0.05,
              power: float = 0.80) -> np.ndarray:
    """Minimum detectable effect across a range of per-arm sample sizes."""
    return np.array([minimum_detectable_effect(int(n), p_control, alpha, power)
                     for n in np.asarray(sizes)])


def simulated_power(n_per_arm: int, p_control: float, absolute_effect: float,
                    alpha: float = 0.05, n_reps: int = 40_000,
                    seed: Seedish = None) -> tuple[int, int]:
    """Rejection count and replication count for a fixed-horizon test.

    Returns raw counts rather than a rate so the caller decides how to attach a
    Monte Carlo standard error. Uses a single-look stream, which is the whole
    experiment observed once at the end.
    """
    stream = bernoulli_look_stream(n_reps, 1, n_per_arm, p_control,
                                   absolute_effect, seed=seed)
    result = two_proportion_ztest(stream.successes_control[:, 0], n_per_arm,
                                  stream.successes_treatment[:, 0], n_per_arm,
                                  alpha=alpha)
    return int(np.count_nonzero(result.significant(alpha))), n_reps


def _validate(p_control: float, absolute_effect: float, alpha: float,
              power: float, allow_zero_effect: bool = False) -> None:
    if not 0.0 < p_control < 1.0:
        raise ValueError("p_control must lie strictly inside (0, 1)")
    p_treatment = p_control + absolute_effect
    if not 0.0 <= p_treatment <= 1.0:
        raise ValueError("p_control + absolute_effect must lie in [0, 1]")
    if absolute_effect == 0.0 and not allow_zero_effect:
        raise ValueError("absolute_effect must be non-zero to size a test")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly inside (0, 1)")
    if not 0.0 < power < 1.0:
        raise ValueError("power must lie strictly inside (0, 1)")
