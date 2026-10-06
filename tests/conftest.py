"""Make the package importable without an install step, and fix tolerances.

Every tolerance used in the suite is defined here and derived from a stated
principle, not tuned until a test passed.

N_SE is the number of Monte Carlo standard errors a simulated rate is allowed
to sit away from its target. At 4 standard errors a correct implementation
fails with probability 6e-5. Since every test is seeded, the realised outcome
is fixed anyway, so this bound is about whether the test is meaningful rather
than whether it is stable.

APPROXIMATION_SLACK covers the gap between a continuous normal formula and the
discrete test it describes. It is not a fudge factor: the gap was measured at
400000 replications and came out at 0.0009 in absolute power, so 0.003 is that
measurement with a factor of three of headroom. Without it, a test comparing
analytical power to simulated power at high replication counts would fail on a
known and documented approximation error rather than on a bug.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

N_SE = 4.0
APPROXIMATION_SLACK = 0.003

# Replication counts for in-test simulations. Small enough that the whole suite
# runs in seconds, large enough that the standard error can separate a correct
# rate from a visibly wrong one.
REPS_FAST = 20_000
REPS_RATE = 40_000


@pytest.fixture(scope="session")
def n_se() -> float:
    return N_SE


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return ROOT


# ---------------------------------------------------------------------------
# Shared simulated data
# ---------------------------------------------------------------------------
# Several tests interrogate the same simulated stream from different angles.
# Generating it once per session rather than once per test is not just a speed
# tweak: it also guarantees the tests are commenting on identical data, so a
# disagreement between them is a real disagreement rather than two different
# random draws. The suite is run twenty times to confirm determinism, so the
# cost of regenerating these mattered.

@pytest.fixture(scope="session")
def revenue_null_stream():
    """20000 replications of a null revenue experiment over 10 looks."""
    from abtest.simulate import revenue_look_stream
    return revenue_look_stream(REPS_FAST, 10, 192, 0.08, 40.0, 1.2, 0.0,
                               seed=3006)


@pytest.fixture(scope="session")
def srm_fair_counts():
    """Control-arm counts from 200000 genuinely fair 100000-user experiments."""
    from abtest.simulate import make_rng
    n_total = 100_000
    n_c = make_rng(1234).binomial(n_total, 0.5, size=200_000)
    return n_c, n_total - n_c, n_total
