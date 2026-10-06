"""Two-arm experiment simulators with a ground truth we chose.

The point of simulating is that the answer is known before the test runs. If a
method claims a 5 percent false positive rate, we can generate many thousands
of experiments with no true effect and count how often it fires. A disagreement
is a bug or a broken method, not a matter of interpretation.

Two outcome families are supported.

Bernoulli: a conversion indicator. The workhorse of online experimentation and
the case the textbook formulas are written for.

Revenue: a zero-inflated lognormal. Most users spend nothing, and the ones who
do spend amounts with a long right tail. This matters because the central limit
theorem is what licenses the t-test, and a heavy tail slows its arrival. Running
the peeking study on both outcomes shows whether the inflation we measure comes
from sequential stopping or from a bad normal approximation.

Randomness discipline: every function takes an explicit numpy Generator or an
integer seed and builds one with numpy.random.default_rng. The global numpy
random state is never read or written. That is what makes the study
reproducible, and it is why a test can assert that two runs with the same seed
agree exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

Seedish = int | np.random.Generator | None


def make_rng(seed: Seedish) -> np.random.Generator:
    """Return a Generator from a seed, or pass an existing Generator through.

    Accepting either lets callers compose: a top-level script seeds once and
    hands the same stream down, while a test can seed a single function.
    """
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# Single-experiment simulators
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TwoArmSample:
    """Raw per-user outcomes for one simulated experiment."""

    control: np.ndarray
    treatment: np.ndarray
    truth: dict

    @property
    def n_control(self) -> int:
        return int(self.control.size)

    @property
    def n_treatment(self) -> int:
        return int(self.treatment.size)

    @property
    def observed_diff(self) -> float:
        return float(self.treatment.mean() - self.control.mean())


def simulate_bernoulli_trial(n_per_arm: int, p_control: float,
                             absolute_lift: float = 0.0,
                             seed: Seedish = None,
                             n_treatment: int | None = None) -> TwoArmSample:
    """One conversion experiment with a known absolute lift.

    absolute_lift is in percentage points of conversion rate, not a relative
    percentage. Absolute is the less ambiguous unit and is what the sample size
    formula in power.py takes, so the two modules cannot drift apart.
    """
    if n_per_arm < 1:
        raise ValueError("n_per_arm must be at least 1")
    p_treatment = p_control + absolute_lift
    for name, p in (("p_control", p_control),
                    ("p_control + absolute_lift", p_treatment)):
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"{name} must lie in [0, 1], got {p}")

    rng = make_rng(seed)
    n_b = n_per_arm if n_treatment is None else n_treatment
    if n_b < 1:
        raise ValueError("n_treatment must be at least 1")
    control = rng.random(n_per_arm) < p_control
    treatment = rng.random(n_b) < p_treatment
    return TwoArmSample(control.astype(np.int8), treatment.astype(np.int8),
                        {"outcome": "bernoulli", "p_control": p_control,
                         "p_treatment": p_treatment, "true_diff": absolute_lift})


def simulate_revenue_trial(n_per_arm: int, payer_rate: float, payer_mean: float,
                           log_sd: float = 1.2, relative_lift: float = 0.0,
                           seed: Seedish = None,
                           n_treatment: int | None = None) -> TwoArmSample:
    """One revenue-per-user experiment: zero inflated, lognormal among payers.

    relative_lift scales the mean spend of payers, which is how a pricing or
    merchandising change usually shows up. The payer rate is held fixed so the
    effect lands entirely in the heavy-tailed part of the distribution, which is
    the harder case for a t-test.

    payer_mean is the arithmetic mean among payers, not the lognormal mu. Those
    differ by a factor of exp(log_sd ** 2 / 2), and conflating them is an easy
    way to simulate an effect you did not intend.
    """
    if n_per_arm < 1:
        raise ValueError("n_per_arm must be at least 1")
    if not 0.0 <= payer_rate <= 1.0:
        raise ValueError("payer_rate must lie in [0, 1]")
    if payer_mean <= 0 or log_sd <= 0:
        raise ValueError("payer_mean and log_sd must be positive")
    if relative_lift <= -1.0:
        raise ValueError("relative_lift must be greater than -1")

    rng = make_rng(seed)
    n_b = n_per_arm if n_treatment is None else n_treatment
    control = _draw_revenue(rng, n_per_arm, payer_rate, payer_mean, log_sd)
    treatment = _draw_revenue(rng, n_b, payer_rate,
                              payer_mean * (1.0 + relative_lift), log_sd)
    mean_c = payer_rate * payer_mean
    mean_t = payer_rate * payer_mean * (1.0 + relative_lift)
    return TwoArmSample(control, treatment,
                        {"outcome": "revenue", "mean_control": mean_c,
                         "mean_treatment": mean_t, "true_diff": mean_t - mean_c,
                         "payer_rate": payer_rate, "log_sd": log_sd})


def _draw_revenue(rng: np.random.Generator, n: int, payer_rate: float,
                  payer_mean: float, log_sd: float) -> np.ndarray:
    pays = rng.random(n) < payer_rate
    mu = np.log(payer_mean) - 0.5 * log_sd ** 2
    out = np.zeros(n, dtype=float)
    k = int(np.count_nonzero(pays))
    if k:
        out[pays] = rng.lognormal(mean=mu, sigma=log_sd, size=k)
    return out


def revenue_population_moments(payer_rate: float, payer_mean: float,
                               log_sd: float) -> tuple[float, float]:
    """Exact mean and variance of the zero-inflated lognormal outcome.

    Having the closed form lets the test suite check the simulator against
    algebra rather than against another simulation.
    """
    second_moment_payer = payer_mean ** 2 * np.exp(log_sd ** 2)
    mean = payer_rate * payer_mean
    var = payer_rate * second_moment_payer - mean ** 2
    return float(mean), float(var)


# ---------------------------------------------------------------------------
# Interim-look streams
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BernoulliLookStream:
    """Cumulative conversion counts at each interim look, for many experiments.

    Shape is (n_reps, n_looks). Cumulative rather than per-look because every
    analysis in this study uses the data collected so far, which is exactly what
    makes consecutive looks dependent and the peeking problem real.
    """

    successes_control: np.ndarray
    successes_treatment: np.ndarray
    n_at_look: np.ndarray
    truth: dict

    @property
    def n_reps(self) -> int:
        return int(self.successes_control.shape[0])

    @property
    def n_looks(self) -> int:
        return int(self.successes_control.shape[1])


def bernoulli_look_stream(n_reps: int, n_looks: int, n_per_look: int,
                          p_control: float, absolute_lift: float = 0.0,
                          seed: Seedish = None) -> BernoulliLookStream:
    """Simulate many conversion experiments observed at equally spaced looks.

    Only per-look counts are drawn, not per-user indicators. A sum of
    n_per_look Bernoulli draws is exactly Binomial(n_per_look, p), so this is
    the same distribution at a fraction of the cost: 40k replications at 20
    looks of 192 users would otherwise be 300 million individual draws.
    """
    if min(n_reps, n_looks, n_per_look) < 1:
        raise ValueError("n_reps, n_looks and n_per_look must all be at least 1")
    p_treatment = p_control + absolute_lift
    if not (0.0 <= p_control <= 1.0 and 0.0 <= p_treatment <= 1.0):
        raise ValueError("both arm rates must lie in [0, 1]")

    rng = make_rng(seed)
    inc_c = rng.binomial(n_per_look, p_control, size=(n_reps, n_looks))
    inc_t = rng.binomial(n_per_look, p_treatment, size=(n_reps, n_looks))
    return BernoulliLookStream(
        np.cumsum(inc_c, axis=1), np.cumsum(inc_t, axis=1),
        np.arange(1, n_looks + 1, dtype=np.int64) * n_per_look,
        {"outcome": "bernoulli", "p_control": p_control,
         "p_treatment": p_treatment, "true_diff": absolute_lift})


@dataclass(frozen=True)
class MomentLookStream:
    """Cumulative count, sum and sum of squares per arm at each interim look."""

    n_at_look: np.ndarray
    sum_control: np.ndarray
    sumsq_control: np.ndarray
    sum_treatment: np.ndarray
    sumsq_treatment: np.ndarray
    truth: dict

    @property
    def n_reps(self) -> int:
        return int(self.sum_control.shape[0])

    @property
    def n_looks(self) -> int:
        return int(self.sum_control.shape[1])


def revenue_look_stream(n_reps: int, n_looks: int, n_per_look: int,
                        payer_rate: float, payer_mean: float,
                        log_sd: float = 1.2, relative_lift: float = 0.0,
                        seed: Seedish = None) -> MomentLookStream:
    """Simulate many revenue experiments observed at equally spaced looks.

    Unlike the Bernoulli case there is no compact sufficient statistic to draw
    directly, so users really are generated. They are generated one look-block
    at a time and reduced to sums immediately, which keeps peak memory at
    n_reps * n_per_look floats rather than n_reps * n_looks * n_per_look.
    """
    if min(n_reps, n_looks, n_per_look) < 1:
        raise ValueError("n_reps, n_looks and n_per_look must all be at least 1")
    rng = make_rng(seed)

    shape = (n_reps, n_looks)
    acc = {k: np.zeros(shape) for k in ("sc", "qc", "st", "qt")}
    mean_c = payer_mean
    mean_t = payer_mean * (1.0 + relative_lift)

    run = {k: np.zeros(n_reps) for k in ("sc", "qc", "st", "qt")}
    for look in range(n_looks):
        block_c = _draw_revenue(rng, n_reps * n_per_look, payer_rate, mean_c,
                                log_sd).reshape(n_reps, n_per_look)
        block_t = _draw_revenue(rng, n_reps * n_per_look, payer_rate, mean_t,
                                log_sd).reshape(n_reps, n_per_look)
        run["sc"] += block_c.sum(axis=1)
        run["qc"] += (block_c ** 2).sum(axis=1)
        run["st"] += block_t.sum(axis=1)
        run["qt"] += (block_t ** 2).sum(axis=1)
        for k in acc:
            acc[k][:, look] = run[k]

    m_c, _ = revenue_population_moments(payer_rate, mean_c, log_sd)
    m_t, _ = revenue_population_moments(payer_rate, mean_t, log_sd)
    return MomentLookStream(
        np.arange(1, n_looks + 1, dtype=np.int64) * n_per_look,
        acc["sc"], acc["qc"], acc["st"], acc["qt"],
        {"outcome": "revenue", "mean_control": m_c, "mean_treatment": m_t,
         "true_diff": m_t - m_c, "payer_rate": payer_rate, "log_sd": log_sd})


def iter_look_slices(n_looks: int, n_per_look: int) -> Iterator[tuple[int, int]]:
    """Yield (look_index, cumulative_n) pairs. A small helper for readable loops."""
    for i in range(n_looks):
        yield i, (i + 1) * n_per_look
