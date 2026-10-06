# Peeking at A/B tests: measuring what it costs, and fixing it

**An A/B test with no real effect, checked for significance 20 times instead of
once, declares a false winner 24.4% of the time (standard error 0.21%). The
nominal rate is 5%. Same data, same test, same total sample of 3,840 users per
arm. The only thing that changed is how often someone looked.**

Two looks instead of one is already enough to push it to 7.9%.

This repository measures that inflation across 40,000 simulated experiments,
then implements three methods that bring the error rate back to 5% and reports
exactly what each one costs in sample size and power. Every experiment is
simulated under a ground truth chosen in advance, so every verdict is checkable
rather than merely plausible, and every rate is reported with its Monte Carlo
standard error.

![False positive rate against number of peeks](docs/figures/01_peeking_false_positive_rate.png)

Full numbers, including every table and every standard error, are in
[docs/FINDINGS.md](docs/FINDINGS.md).

## The headline number

40,000 simulated experiments, all with a true effect of exactly zero. A 10%
baseline conversion rate, sized for a 2 percentage point effect at 80% power,
which calls for 3,841 users per arm. The analyst checks after every 192 users
and stops at the first p < 0.05.

| Peeks | False positive rate | MC standard error | Multiple of nominal |
| ---: | ---: | ---: | ---: |
| 1 | 0.0478 | 0.0011 | 0.96 |
| 2 | 0.0791 | 0.0013 | 1.58 |
| 5 | 0.1360 | 0.0017 | 2.72 |
| 10 | 0.1880 | 0.0020 | 3.76 |
| **20** | **0.2439** | **0.0021** | **4.88** |

The 24.4% figure is 91 standard errors away from 5%, so it is not noise.

Before blaming the stopping rule I checked the test itself. Analysing each look
as if it were the only look gives rejection rates of 0.0478 to 0.0500 across all
twenty looks, every one within 2.6 standard errors of 0.05. The test is a
correct 5% test at every sample size. The inflation is the stopping rule.

![Per-look calibration](docs/figures/02_per_look_calibration.png)

## What the fixes cost

Three methods, each validated by simulating 40,000 null experiments and counting
how often it fires, then priced by simulating 40,000 experiments with a real 2
point effect.

| Method | False positive rate | Power at the 2pp effect | Mean sample used | Extra sample for 80% power |
| --- | ---: | ---: | ---: | ---: |
| Fixed horizon (one look) | 0.0497 +/- 0.0011 | 0.7988 | 3,840 | baseline |
| O'Brien-Fleming spending | 0.0483 +/- 0.0011 | 0.7746 | 2,835 (74%) | +6.7% |
| Pocock spending | 0.0481 +/- 0.0011 | 0.6956 | 2,619 (68%) | +26.3% |
| mSPRT (anytime valid) | 0.0108 +/- 0.0005 | 0.4928 | 3,136 (82%) | +75.5% |
| Naive peeking | **0.2463 +/- 0.0022** | 0.8832 | 1,707 (44%) | invalid |

![Method comparison](docs/figures/04_method_comparison.png)

O'Brien-Fleming is the one I would reach for. Roughly 7% extra sample buys the
right to look twenty times, and the average experiment finishes on 74% of the
data because real effects let it stop early. Pocock stops earlier still but
gives up more power, because it never relaxes its bar: even its final look
demands p < 0.011 rather than 0.05.

![Sequential boundaries](docs/figures/03_sequential_boundaries.png)

The mSPRT is the odd one out, and the number to notice is 0.0108, not 0.05. Its
guarantee is a one-sided bound from Ville's inequality, so landing below the
nominal level is correct behaviour rather than a failure. It pays for that in
power: 0.4928 against the fixed design's 0.7988. I swept its prior width tau
over 0.005 to 0.15 to check this was not a tuning mistake, and power peaked at
0.4928 near tau = 0.02 while the error rate never exceeded 0.0143. The weak
power is the genuine cost of never having to declare a horizon.

Note the naive peeker's 0.8832 power. It beats the correct design on power and
speed, and it is worthless, because the same procedure fires on 24.6% of
experiments where nothing is happening.

## The assignment bug that manufactures a winner

The most useful thing here in practice. One experiment, 200,000 users, true
effect exactly zero, and a bug that routes high-intent users to treatment 65% of
the time instead of 50%.

![SRM demonstration](docs/figures/06_srm_demonstration.png)

| Quantity | Value |
| --- | --- |
| True effect | **0.000** |
| Measured difference | **+3.302 pp** |
| p-value | **1.79e-109** |
| Control / treatment split | 90,995 / 109,005 (0.4550) |
| SRM chi-square | **1,621.8** |
| Within high-intent users | +0.500 pp, p = 0.201 |
| Within low-intent users | +0.045 pp, p = 0.701 |

A 3.3 point lift at p = 1.8e-109 out of an experiment with nothing in it. The
treatment arm holds 35.7% high-intent users against 23.2% in control, and
high-intent users convert at 30% against 5%. The whole effect is composition.
Condition on user type and it vanishes, which proves it, because no effect was
ever added inside either type. Nothing you do to the conversion numbers recovers
the truth. The arm sizes are the only clue.

The blatant version is easy. The dangerous one is small:

| Scenario | Split | Fake effect | Test says significant | SRM check fires |
| --- | ---: | ---: | ---: | ---: |
| Subtle bug | 49.1 / 50.9 | +0.634 pp | **86.3% +/- 2.0%** | **99.3% +/- 0.5%** |
| Healthy traffic | 50.0 / 50.0 | -0.011 pp | 6.0% +/- 1.4% | 0.0% |

A 49.1/50.9 split nobody notices, producing a 6.3% relative lift that looks
exactly like the modest win a team hopes for. The naive test calls it real 86%
of the time. The chi-square check on arm sizes catches it 99.3% of the time, and
on healthy traffic it fired in 0 of 600 replications while its false alarm rate
matched its threshold to within 1.2 standard errors at 0.05, 0.01 and 0.001.

It costs nothing to run on every experiment. [Section 6 of the findings](docs/FINDINGS.md#6-sample-ratio-mismatch)
has the sensitivity curves.

## Multiple comparisons

The same inflation along a different axis. Ten independent metrics with nothing
happening produce at least one significant result 40.0% of the time, matching
the closed form 1 - 0.95^10 = 0.4013 to within 0.5 standard errors.

| Metrics | Uncorrected | Bonferroni | Benjamini-Hochberg |
| ---: | ---: | ---: | ---: |
| 5 | 0.2253 +/- 0.0021 | 0.0493 +/- 0.0011 | 0.0505 +/- 0.0011 |
| 10 | 0.4002 +/- 0.0024 | 0.0492 +/- 0.0011 | 0.0500 +/- 0.0011 |
| 20 | 0.6396 +/- 0.0024 | 0.0476 +/- 0.0011 | 0.0488 +/- 0.0011 |

![Multiple comparisons](docs/figures/08_multiple_comparisons.png)

With 3 of 10 metrics carrying a real effect, the Benjamini-Hochberg false
discovery rate is 0.0359 +/- 0.0006, which sits 1.5 standard errors from its
theoretical bound of alpha times 7/10 = 0.0350 rather than from the nominal
0.05. It finds 61% of the real effects against Bonferroni's 50%.

## Power and sample size

Every analytical number is checked against simulation. The sample size formula
gives 3,841 per arm at the design point; statsmodels gives 3,835 by a different
variance-stabilising route. Across a 26-point power curve the largest gap
between formula and simulation is 1.88 Monte Carlo standard errors.

![Power and MDE](docs/figures/05_power_and_mde.png)

One row of the sample size round trip came out at +3.00 standard errors, so I
re-ran that case at 400,000 replications. The gap fell to +1.2 standard errors
and the real bias is +0.0009 in absolute power, which is the expected error from
a continuous normal formula describing a test on discrete counts. That measured
figure, not a tuned one, sets the tolerance used in the test suite.

## Three things that did not go as expected

**The revenue test is conservative, not inflated.** On a zero-inflated lognormal
revenue metric with skewness near 21, a single look at 192 users per arm rejects
3.81% +/- 0.14% of the time, which is 8.8 standard errors below the nominal 5%
rather than above it. With about 15 payers per arm the sample variance is driven
by a few large draws and comes out too large, shrinking the t statistic. The
bias decays monotonically with sample size, which marks it as a central limit
theorem problem rather than a bug. A conservative test is not a safe test; it is
a test whose error rate you do not know.

**That revenue experiment could never have found its own effect.** Given a true
10% lift, the fixed-horizon test detected it 6.51% +/- 0.17% of the time against
a 4.65% false positive rate at the same sample size. Revenue per user here has a
coefficient of variation of 7.19, so 80% power needs 81,250 per arm, 42 times
the 1,920 the study used. Under peeking the lifted experiment rejected 20.2% of
the time against 17.5% under the null, meaning nearly every win it produced was
false. No sequential method rescues an experiment that was never powered.

**The boundary solver was silently wrong by 1e-18.** The first O'Brien-Fleming
boundary at 20 looks has a closed form, z = 8.765225, and my solver returned
8.686897. It was computing a tail mass of 1.9e-18 as the difference between two
numbers of order 1, where the rounding error alone is 1e-13. The answer was pure
noise and looked completely plausible. Every simulated error rate still
validated at the nominal level, because mis-spending 1e-18 of alpha is
invisible. It was caught only by checking against the one boundary with an exact
closed form. Simulation validates what a method does; only algebra validates
what the code computes.

All of these are written up with numbers in [section 8 of the findings](docs/FINDINGS.md#8-five-things-that-did-not-match-expectation).

## Reproducing this

Needs Python 3.11 or newer with numpy, scipy, pandas, matplotlib, statsmodels
and pytest. No data to download, no credentials, no network access.

```bash
python -m pip install numpy scipy pandas matplotlib statsmodels pytest

# The five study scripts. Each writes a JSON file to results/ and prints
# progress as it goes. Total runtime is about 40 seconds.
python scripts/run_peeking.py      # the headline peeking sweep
python scripts/run_sequential.py   # boundaries, validation, and costs
python scripts/run_power.py        # power and sample size validation
python scripts/run_srm.py          # sample ratio mismatch
python scripts/run_multiple.py     # multiple comparisons

# Redraw all 10 figures into docs/figures/ from the stored results.
python scripts/make_figures.py

# The test suite: 337 tests, about 45 seconds.
python -m pytest

# Confirm the suite is deterministic: 20 runs, hashing the per-test verdicts
# and comparing them. Takes about 15 minutes.
bash scripts/repeat_tests.sh 20
```

Everything is seeded through `numpy.random.default_rng`. The global numpy random
state is never touched, and a test asserts that. Rerunning any script reproduces
its numbers exactly.

## How it is organised

```
src/abtest/
  simulate.py     Two-arm simulators: Bernoulli conversion and zero-inflated
                  lognormal revenue, plus memory-efficient interim-look streams
  inference.py    Two-proportion z-test and Welch t-test, vectorised over
                  replications and explicit about degenerate inputs
  sequential.py   Lan-DeMets alpha spending (O'Brien-Fleming, Pocock) solved by
                  Armitage-McPherson recursion; mSPRT and its confidence sequence
  peeking.py      The peeking experiment: streams to statistics to stopping
                  decisions to rates
  power.py        Sample size, power, and the minimum detectable effect curve
  srm.py          Chi-square SRM check and the assignment bug simulation
  multiple.py     Bonferroni and Benjamini-Hochberg, with FDR accounting
  mc.py           Monte Carlo standard errors and Wilson intervals
  config.py       The study design in one place, so no two scripts disagree
  resultstore.py  Atomic JSON writes, so an interrupted run cannot corrupt output

scripts/          One script per study, plus figures and the repeat-run check
tests/            337 tests across 8 modules
results/          Computed results as JSON, and the 20-run log
docs/FINDINGS.md  Every table, every standard error
docs/figures/     10 PNGs, regenerated by scripts/make_figures.py
```

## On the tests

337 tests. The ones that matter are the simulated error rates: each method is
run against 40,000 experiments with a known null and its realised false positive
rate is checked against the nominal level.

Two decisions worth stating.

Tolerances come from the Monte Carlo standard error, not from a number adjusted
until the test passed. A rate is required to sit within 4 standard errors of its
target, which scales correctly if the replication count changes. Where a
continuous formula is compared against a discrete test, a 0.003 allowance is
added, and that figure came from measuring the bias at 400,000 replications
rather than from guessing.

One-sided guarantees are tested one-sidedly. The alpha-spending designs target
the nominal level exactly, so a deviation either way is a failure. The mSPRT and
the confidence sequence guarantee only that the error rate does not exceed
alpha, so only an excess counts as a failure. Applying the same rule to both
would either reject a correct method or let a broken one through.

Also tested: the simulator reproduces exactly for a fixed seed and differs
across seeds; a known effect is recovered within Monte Carlo error; the revenue
simulator matches its closed-form mean and variance; the z-test and t-test match
statsmodels and scipy to machine precision; both multiplicity corrections match
statsmodels on rejections and adjusted p-values; the SRM check fires on skewed
traffic and not on balanced traffic; and the edge cases (zero variance, all
conversions, no conversions, a single observation, zero effect) return finite
p-values rather than nan. A nan p-value compares false against any threshold and
would silently drag a measured error rate downward, so there is an exhaustive
check over a small count grid for exactly that.

## Honest limitations

The simulation assumes things reality does not provide.

**Independent users.** Real users share households, devices and social graphs.
Interference inflates the true variance above the binomial value, so a real
test's error rate is worse than measured here. The 24.4% is a lower bound.

**Stationary behaviour.** Conversion rates and traffic mix are constant here.
Real traffic shifts by day of week, campaign and season, so a real interim look
carries a time-composition bias this model has none of. Alpha spending assumes
information accrues in proportion to sample size, which non-stationary traffic
breaks.

**No novelty effect.** The treatment effect is identical for the first user and
the last. Real interface changes often spike from curiosity and decay over
weeks. An early look then measures something that will not persist, and error
control does not help, because the estimate is unbiased for the wrong quantity.

**No network effects.** One user's assignment never affects another's outcome.
Marketplaces and social products violate this directly, and there a two-arm test
is the wrong instrument regardless of the stopping rule.

**Independent metrics.** The multiple-comparisons section assumes independence,
which is the worst case. Real metric suites are correlated, and correlation
lowers the family-wise error rate, so those figures are upper bounds.

**One specific revenue distribution.** The conservatism finding depends on the
particular tail of the zero-inflated lognormal used. A different tail could give
a different magnitude, or a different sign.

**Equal allocation, equally spaced looks.** The code supports arbitrary
information times, but every result reported uses a 50/50 split and equal
increments.

What the study does establish is narrower: given independent, stationary users
and a correctly specified outcome, the stopping rule alone takes a 5% test to
24.4%, and the three methods validated here bring it back. The mechanism is
real. The magnitude in any particular production setting will differ.
