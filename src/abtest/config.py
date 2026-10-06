"""One place for the study design, so no two scripts can disagree about it.

The design is anchored on a realistic e-commerce checkout test: a 10 percent
baseline conversion rate and a 2 percentage point minimum detectable effect, at
alpha 0.05 and 80 percent power. The sample size formula returns 3841 users per
arm for that.

The look schedule is then chosen to land on the same horizon: 20 looks of 192
users per arm is 3840 per arm. That matters for a fair comparison. If the
peeking analyst were allowed to collect more data than the fixed-horizon test,
part of any difference in error rate would just be the extra data. They are not.
They see exactly the same experiment, they simply look at it 20 times instead of
once.

Replication counts are set from the standard error we need, not rounded for
appearance. 40000 replications put the standard error of a rate near 0.05 at
0.0011, so the nominal 5 percent and an inflated rate above 8 percent are
separated by more than 25 standard errors. Pushing to hundreds of thousands
would narrow the interval without changing any conclusion.

The revenue study uses fewer replications and fewer looks because it has to
generate individual users rather than binomial counts. Its standard errors are
correspondingly larger and are reported as such.
"""

from __future__ import annotations

# Design of the experiment being simulated.
P_CONTROL = 0.10
MDE_ABSOLUTE = 0.02
ALPHA = 0.05
TARGET_POWER = 0.80

# Look schedule. N_PER_LOOK * N_LOOKS is the fixed-horizon sample size, so the
# peeking analyst and the disciplined analyst see the same amount of data.
N_PER_LOOK = 192
N_LOOKS = 20

# Replication counts, chosen from the target Monte Carlo standard error.
N_REPS = 40_000           # SE near 0.0011 for a rate around 0.05
N_REPS_REVENUE = 20_000   # SE near 0.0015 for a rate around 0.05
N_LOOKS_REVENUE = 10
N_REPS_SRM = 400          # each replication simulates 200k users
N_REPS_MULTIPLE = 40_000

# Revenue outcome: 8 percent of users buy, mean order 40, log standard
# deviation 1.2 gives a skewness around 20.
PAYER_RATE = 0.08
PAYER_MEAN = 40.0
LOG_SD = 1.2
REVENUE_RELATIVE_LIFT = 0.10

# mSPRT prior width on the effect scale. Set to the minimum detectable effect,
# which is the defensible choice: it says the test is tuned for the effect the
# experiment was designed to find.
MSPRT_TAU = MDE_ABSOLUTE

# SRM check threshold. Stricter than 0.05 because a false alarm costs an
# investigation and a miss costs a wrong decision.
SRM_THRESHOLD = 0.001

# Multiple comparisons study.
N_METRICS = 10

# Master seed. Every script derives its own stream from this by offset, so the
# scripts are independent of each other and of execution order.
BASE_SEED = 20261006

SEEDS = {
    "peeking_bernoulli_null": BASE_SEED + 1,
    "peeking_bernoulli_effect": BASE_SEED + 2,
    "peeking_revenue_null": BASE_SEED + 3,
    "peeking_revenue_effect": BASE_SEED + 4,
    "sequential_null": BASE_SEED + 5,
    "sequential_effect": BASE_SEED + 6,
    "fixed_null": BASE_SEED + 7,
    "fixed_effect": BASE_SEED + 8,
    "power_validation": BASE_SEED + 9,
    "srm_demo": BASE_SEED + 10,
    "srm_rates": BASE_SEED + 11,
    "multiple_null": BASE_SEED + 12,
    "multiple_mixed": BASE_SEED + 13,
}
