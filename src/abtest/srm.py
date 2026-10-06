"""Sample ratio mismatch: the cheapest guard against a broken experiment.

If you meant to split traffic 50/50 and you did not, something in the
assignment path is wrong, and whatever that something is had the opportunity to
correlate with the outcome. A mismatch is not itself a false positive. It is
evidence that randomisation did not happen, which removes the only reason to
believe the comparison at all.

The check is a one degree of freedom chi-square goodness of fit on the arm
counts. It is worth running on every experiment because it costs nothing and
catches a class of bug that no amount of statistical sophistication downstream
will fix.

A note on the threshold. People often use alpha = 0.05 for the SRM check, which
flags one in twenty healthy experiments. Because the cost of investigating is
low and the cost of shipping a conclusion from a broken experiment is high, a
stricter threshold such as 0.001 is the usual recommendation. Both are supported
and the default is 0.001.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .inference import two_proportion_ztest
from .simulate import Seedish, make_rng


@dataclass(frozen=True)
class SrmResult:
    """Outcome of a sample ratio mismatch check."""

    n_control: int
    n_treatment: int
    expected_ratio: float
    observed_ratio: float
    chi2: float
    pvalue: float
    threshold: float

    @property
    def mismatch(self) -> bool:
        return self.pvalue < self.threshold

    def summary(self) -> str:
        verdict = "SRM DETECTED" if self.mismatch else "ratio looks fine"
        return (f"{verdict}: {self.n_control} vs {self.n_treatment} "
                f"(observed {self.observed_ratio:.4f}, expected "
                f"{self.expected_ratio:.4f}), chi2 = {self.chi2:.2f}, "
                f"p = {self.pvalue:.3e}")


def srm_check(n_control: int, n_treatment: int, expected_ratio: float = 0.5,
              threshold: float = 0.001) -> SrmResult:
    """Chi-square goodness of fit on the observed arm split.

    expected_ratio is the intended share of traffic going to control.

    The statistic is sum over arms of (observed - expected)^2 / expected on one
    degree of freedom. No continuity correction is applied: the counts in an
    online experiment are in the thousands, where the correction changes
    nothing, and leaving it out keeps the statistic equal to the square of the
    corresponding z statistic, which makes the result easier to reason about.
    """
    if n_control < 0 or n_treatment < 0:
        raise ValueError("counts must be non-negative")
    total = n_control + n_treatment
    if total == 0:
        raise ValueError("need at least one assigned user")
    if not 0.0 < expected_ratio < 1.0:
        raise ValueError("expected_ratio must lie strictly inside (0, 1)")
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must lie strictly inside (0, 1)")

    expected = np.array([total * expected_ratio, total * (1.0 - expected_ratio)])
    observed = np.array([n_control, n_treatment], dtype=float)
    chi2 = float(np.sum((observed - expected) ** 2 / expected))
    pvalue = float(stats.chi2.sf(chi2, df=1))
    return SrmResult(int(n_control), int(n_treatment), expected_ratio,
                     n_control / total, chi2, pvalue, threshold)


def srm_check_many(n_control: np.ndarray, n_treatment: np.ndarray,
                   expected_ratio: float = 0.5,
                   threshold: float = 0.001) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised SRM check over many experiments. Returns (pvalues, flags)."""
    n_control = np.asarray(n_control, dtype=float)
    n_treatment = np.asarray(n_treatment, dtype=float)
    total = n_control + n_treatment
    if np.any(total <= 0):
        raise ValueError("every experiment needs at least one assigned user")

    exp_c = total * expected_ratio
    exp_t = total * (1.0 - expected_ratio)
    chi2 = (n_control - exp_c) ** 2 / exp_c + (n_treatment - exp_t) ** 2 / exp_t
    pvalues = stats.chi2.sf(chi2, df=1)
    return pvalues, pvalues < threshold


# ---------------------------------------------------------------------------
# The bug demonstration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AssignmentBugConfig:
    """A traffic-splitting bug that manufactures a treatment effect.

    The population has two user types. High-intent users convert much more
    often than low-intent users. There is no true treatment effect: both arms
    use the same conversion rate for each user type.

    The bug is that the assignment hash is computed from a field that is only
    populated for high-intent users, so those users land in treatment more often
    than chance. The result is a treatment arm enriched in users who were always
    going to convert. The measured lift is entirely composition.

    This is the shape of a real class of bug. Common causes are a redirect that
    loses slow clients, a bot filter applied to one arm, assignment keyed on a
    field that is null for some users, and logging that drops one arm's events.
    """

    n_users: int = 200_000
    high_intent_share: float = 0.30
    p_convert_high: float = 0.30
    p_convert_low: float = 0.05
    treatment_prob_high: float = 0.65
    treatment_prob_low: float = 0.50
    true_effect: float = 0.0


def simulate_assignment_bug(config: AssignmentBugConfig | None = None,
                            seed: Seedish = None) -> dict:
    """Run one experiment with a biased assignment and report both diagnoses.

    Returns the naive test result, the SRM check, and the within-stratum
    comparison. The within-stratum comparison is the proof that the effect is
    composition: hold user type fixed and the difference disappears, because by
    construction there is no effect inside either type.
    """
    cfg = config or AssignmentBugConfig()
    if cfg.n_users < 2:
        raise ValueError("need at least two users")
    rng = make_rng(seed)

    is_high = rng.random(cfg.n_users) < cfg.high_intent_share
    # The bug: assignment probability depends on the user property.
    p_treat = np.where(is_high, cfg.treatment_prob_high, cfg.treatment_prob_low)
    to_treatment = rng.random(cfg.n_users) < p_treat

    p_base = np.where(is_high, cfg.p_convert_high, cfg.p_convert_low)
    # The true effect is added identically to whichever arm a user lands in, so
    # setting it to zero means the arms are genuinely identical.
    p_outcome = p_base + np.where(to_treatment, cfg.true_effect, 0.0)
    converted = rng.random(cfg.n_users) < p_outcome

    n_c = int(np.count_nonzero(~to_treatment))
    n_t = int(np.count_nonzero(to_treatment))
    x_c = int(np.count_nonzero(converted & ~to_treatment))
    x_t = int(np.count_nonzero(converted & to_treatment))

    naive = two_proportion_ztest(x_c, n_c, x_t, n_t)
    srm = srm_check(n_c, n_t)

    strata = {}
    for label, mask in (("high_intent", is_high), ("low_intent", ~is_high)):
        s_nc = int(np.count_nonzero(mask & ~to_treatment))
        s_nt = int(np.count_nonzero(mask & to_treatment))
        s_xc = int(np.count_nonzero(mask & converted & ~to_treatment))
        s_xt = int(np.count_nonzero(mask & converted & to_treatment))
        res = two_proportion_ztest(s_xc, s_nc, s_xt, s_nt)
        strata[label] = {"n_control": s_nc, "n_treatment": s_nt,
                         "rate_control": s_xc / s_nc, "rate_treatment": s_xt / s_nt,
                         "diff": float(res.estimate), "pvalue": float(res.pvalue)}

    return {
        "config": cfg.__dict__.copy(),
        "n_control": n_c, "n_treatment": n_t,
        "rate_control": x_c / n_c, "rate_treatment": x_t / n_t,
        "naive_diff": float(naive.estimate),
        "naive_z": float(naive.statistic),
        "naive_pvalue": float(naive.pvalue),
        "naive_significant": bool(naive.pvalue < 0.05),
        "srm_observed_ratio": srm.observed_ratio,
        "srm_chi2": srm.chi2,
        "srm_pvalue": srm.pvalue,
        "srm_detected": srm.mismatch,
        "srm_summary": srm.summary(),
        "high_intent_share_control": float(np.mean(is_high[~to_treatment])),
        "high_intent_share_treatment": float(np.mean(is_high[to_treatment])),
        "strata": strata,
    }


def simulate_assignment_bug_many(n_reps: int,
                                 config: AssignmentBugConfig | None = None,
                                 seed: Seedish = None) -> dict:
    """Repeat the bug scenario and the healthy scenario to get rates.

    The healthy scenario is identical except that both user types are assigned
    with probability one half. Running both is what turns the demonstration into
    a measurement: we need the false positive rate under the bug and the false
    alarm rate of the SRM check when nothing is wrong.
    """
    cfg = config or AssignmentBugConfig()
    rng = make_rng(seed)
    out = {"n_reps": n_reps, "config": cfg.__dict__.copy()}

    for label, treat_high, treat_low in (
            ("buggy", cfg.treatment_prob_high, cfg.treatment_prob_low),
            ("healthy", 0.5, 0.5)):
        sig = np.zeros(n_reps, dtype=bool)
        srm_flag = np.zeros(n_reps, dtype=bool)
        ratios = np.zeros(n_reps)
        diffs = np.zeros(n_reps)
        for i in range(n_reps):
            is_high = rng.random(cfg.n_users) < cfg.high_intent_share
            p_treat = np.where(is_high, treat_high, treat_low)
            to_t = rng.random(cfg.n_users) < p_treat
            p_base = np.where(is_high, cfg.p_convert_high, cfg.p_convert_low)
            conv = rng.random(cfg.n_users) < p_base + np.where(to_t, cfg.true_effect, 0.0)

            n_c = int(np.count_nonzero(~to_t))
            n_t = cfg.n_users - n_c
            if n_c == 0 or n_t == 0:
                continue
            x_c = int(np.count_nonzero(conv & ~to_t))
            x_t = int(np.count_nonzero(conv & to_t))
            res = two_proportion_ztest(x_c, n_c, x_t, n_t)
            sig[i] = bool(res.pvalue < 0.05)
            diffs[i] = float(res.estimate)
            s = srm_check(n_c, n_t)
            srm_flag[i] = s.mismatch
            ratios[i] = s.observed_ratio

        out[label] = {
            "significant": sig, "srm_flagged": srm_flag,
            "mean_ratio": float(ratios.mean()), "mean_diff": float(diffs.mean()),
        }
    return out
