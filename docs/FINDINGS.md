# Findings

Every number here comes from simulation under a ground truth chosen in advance,
so each one is checkable by construction. Every rate carries its Monte Carlo
standard error. Nothing below is quoted from a textbook; where a measurement
disagrees with the usual story, the measurement is what is printed.

Reproduce with the commands in [the README](../README.md#reproducing-this).

## Contents

- [The design being simulated](#the-design-being-simulated)
- [1. Peeking inflates the false positive rate](#1-peeking-inflates-the-false-positive-rate)
- [2. The inflation is the stopping rule, not a broken test](#2-the-inflation-is-the-stopping-rule-not-a-broken-test)
- [3. Methods that control the error rate](#3-methods-that-control-the-error-rate)
- [4. What each method costs](#4-what-each-method-costs)
- [5. Power and sample size, validated](#5-power-and-sample-size-validated)
- [6. Sample ratio mismatch](#6-sample-ratio-mismatch)
- [7. Multiple comparisons](#7-multiple-comparisons)
- [8. Five things that did not match expectation](#8-five-things-that-did-not-match-expectation)
- [9. How the error bars were computed](#9-how-the-error-bars-were-computed)
- [10. Limitations](#10-limitations)

## The design being simulated

A checkout conversion test, sized the way a real one would be.

| Parameter | Value |
| --- | --- |
| Baseline conversion rate | 10% |
| Minimum detectable effect | 2 percentage points absolute (20% relative) |
| alpha | 0.05, two sided |
| Target power | 80% |
| Fixed-horizon sample size | 3,841 per arm |
| Look schedule for the peeker | 20 looks of 192 users per arm |
| Peeker's total sample | 3,840 per arm |
| Replications | 40,000 (conversion), 20,000 (revenue) |

The peeking horizon of 3,840 and the fixed-horizon requirement of 3,841 are the
same experiment to within one user. This is deliberate. Both analysts see
exactly the same amount of data. The only difference is how often they look at
it, so any difference in error rate cannot be attributed to sample size.

A second outcome is used throughout: revenue per user, modelled as zero
inflated lognormal with an 8% payer rate, a mean order of 40 and a log standard
deviation of 1.2. That gives a mean of 3.200, a variance of 530.0 and a
skewness near 21. It is there to test whether the conclusions survive an
outcome the normal approximation handles badly.

## 1. Peeking inflates the false positive rate

There is no true effect in any of these experiments. The analyst checks
significance after every 192 users per arm and stops the moment p < 0.05.

![False positive rate against number of peeks](figures/01_peeking_false_positive_rate.png)

### Conversion metric, two-proportion z-test, 40,000 replications

| Peeks | False positive rate | MC standard error | 95% CI | Multiple of nominal |
| ---: | ---: | ---: | :---: | ---: |
| 1 | 0.0478 | 0.0011 | [0.0457, 0.0499] | 0.96 |
| 2 | 0.0791 | 0.0013 | [0.0765, 0.0818] | 1.58 |
| 3 | 0.1033 | 0.0015 | [0.1004, 0.1064] | 2.07 |
| 4 | 0.1208 | 0.0016 | [0.1177, 0.1241] | 2.42 |
| 5 | 0.1360 | 0.0017 | [0.1327, 0.1394] | 2.72 |
| 6 | 0.1489 | 0.0018 | [0.1454, 0.1524] | 2.98 |
| 7 | 0.1613 | 0.0018 | [0.1578, 0.1650] | 3.23 |
| 8 | 0.1710 | 0.0019 | [0.1673, 0.1747] | 3.42 |
| 9 | 0.1800 | 0.0019 | [0.1763, 0.1838] | 3.60 |
| 10 | 0.1880 | 0.0020 | [0.1842, 0.1919] | 3.76 |
| 11 | 0.1960 | 0.0020 | [0.1921, 0.1999] | 3.92 |
| 12 | 0.2031 | 0.0020 | [0.1992, 0.2070] | 4.06 |
| 13 | 0.2097 | 0.0020 | [0.2057, 0.2137] | 4.19 |
| 14 | 0.2156 | 0.0021 | [0.2116, 0.2197] | 4.31 |
| 15 | 0.2209 | 0.0021 | [0.2169, 0.2250] | 4.42 |
| 16 | 0.2265 | 0.0021 | [0.2224, 0.2307] | 4.53 |
| 17 | 0.2318 | 0.0021 | [0.2276, 0.2359] | 4.64 |
| 18 | 0.2364 | 0.0021 | [0.2323, 0.2406] | 4.73 |
| 19 | 0.2402 | 0.0021 | [0.2361, 0.2444] | 4.80 |
| **20** | **0.2439** | **0.0021** | **[0.2397, 0.2481]** | **4.88** |

At twenty looks, 9,756 of 40,000 experiments with no effect produced a
significant result. The gap from the nominal 0.05 is 91 standard errors, so
this is not a Monte Carlo artefact.

Two looks instead of one already takes the rate to 0.0791, above 5% by 22
standard errors. The damage starts immediately. It does not need a careless
analyst, only a second look.

### Revenue per user, Welch t-test, 20,000 replications

| Peeks | False positive rate | MC standard error | 95% CI |
| ---: | ---: | ---: | :---: |
| 1 | 0.0381 | 0.0014 | [0.0355, 0.0408] |
| 2 | 0.0672 | 0.0018 | [0.0638, 0.0708] |
| 3 | 0.0896 | 0.0020 | [0.0857, 0.0936] |
| 4 | 0.1076 | 0.0022 | [0.1034, 0.1120] |
| 5 | 0.1240 | 0.0023 | [0.1195, 0.1286] |
| 6 | 0.1370 | 0.0024 | [0.1323, 0.1418] |
| 7 | 0.1485 | 0.0025 | [0.1437, 0.1535] |
| 8 | 0.1592 | 0.0026 | [0.1541, 0.1643] |
| 9 | 0.1683 | 0.0026 | [0.1632, 0.1735] |
| **10** | **0.1752** | **0.0027** | **[0.1700, 0.1805]** |

### Where the false positives come from

![Distribution of stopping looks](figures/10_stopping_distribution.png)

The first look contributes 4.78 percentage points, which is simply its marginal
rate: no earlier look could have already stopped the test. Each later look adds
only the probability of a first crossing given that no earlier look crossed.
Those increments decline (4.78, 3.13, 2.42, 1.75, down to 0.37) but never reach
zero, which is why the curve keeps climbing rather than levelling off.

## 2. The inflation is the stopping rule, not a broken test

Before blaming the stopping rule, the test itself has to be cleared. Each look
was re-analysed as if it were the only look, with no stopping rule at all.

![Per-look calibration](figures/02_per_look_calibration.png)

### Conversion metric, each look analysed alone

| Users per arm | Rejection rate | MC SE | Deviation from 0.05 |
| ---: | ---: | ---: | ---: |
| 192 | 0.0478 | 0.0011 | -2.1 SE |
| 576 | 0.0491 | 0.0011 | -0.8 SE |
| 960 | 0.0480 | 0.0011 | -1.9 SE |
| 1,920 | 0.0487 | 0.0011 | -1.2 SE |
| 2,880 | 0.0500 | 0.0011 | 0.0 SE |
| 3,840 | 0.0491 | 0.0011 | -0.9 SE |

The conversion test sits at the nominal level at every look. All twenty looks
fall within 2.6 standard errors of 0.05, with no trend. The jump from 0.0478 at
one look to 0.2439 at twenty is therefore entirely the stopping rule.

### Revenue metric, each look analysed alone

| Users per arm | Rejection rate | MC SE | Deviation from 0.05 |
| ---: | ---: | ---: | ---: |
| 192 | 0.0381 | 0.0014 | -8.8 SE |
| 384 | 0.0408 | 0.0014 | -6.6 SE |
| 576 | 0.0428 | 0.0014 | -5.0 SE |
| 960 | 0.0445 | 0.0015 | -3.7 SE |
| 1,344 | 0.0471 | 0.0015 | -2.0 SE |
| 1,920 | 0.0465 | 0.0015 | -2.4 SE |

The revenue test is not at the nominal level. At 192 users per arm it rejects
3.81% of the time against a nominal 5%, which is 8.8 standard errors low. With
an 8% payer rate, 192 users contain about 15 payers, and the sample variance is
then dominated by a handful of large draws. An overstated variance makes the t
statistic too small, so the test is conservative. The bias shrinks steadily as
the sample grows, which is the signature of a central limit theorem problem
rather than a coding error.

This matters for reading the revenue row of section 1. Its peeking curve is
measuring two things at once: a conservative test, and an inflationary stopping
rule. The stopping rule wins by a wide margin, but the starting point was not 5%.

## 3. Methods that control the error rate

Boundaries were solved with the Lan-DeMets alpha-spending construction, using
the Armitage-McPherson recursion over the Brownian motion the cumulative test
statistic approximates. Both spending functions spend exactly 0.05 in total,
verified to 9 decimal places.

![Sequential boundaries](figures/03_sequential_boundaries.png)

### Critical values at 20 looks

| Look | O'Brien-Fleming z | Equivalent p-value | Pocock z | Equivalent p-value |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 8.765 | 1.9e-18 | 2.869 | 0.0041 |
| 2 | 6.195 | 5.8e-10 | 2.829 | 0.0047 |
| 5 | 3.932 | 8.4e-05 | 2.721 | 0.0065 |
| 10 | 2.859 | 0.0043 | 2.622 | 0.0087 |
| 15 | 2.417 | 0.016 | 2.567 | 0.0103 |
| 20 | 2.167 | 0.030 | 2.531 | 0.0114 |
| Fixed horizon | 1.960 | 0.050 | 1.960 | 0.050 |

The two designs answer the same question differently. O'Brien-Fleming makes
early stopping nearly impossible (a first look would need z = 8.8) and in
exchange its final look asks for only p < 0.030 rather than 0.050. Pocock holds
a roughly constant bar near z = 2.6, so stopping early is realistic, but it
never relaxes: even the final look demands p < 0.011.

### Validation under a true null, 40,000 replications

Every method applied to the same 40,000 simulated experiments, all with a true
effect of exactly zero.

| Method | False positive rate | MC SE | Deviation from 0.05 | Verdict |
| --- | ---: | ---: | ---: | --- |
| Fixed horizon, one look at n = 3,840 | 0.0497 | 0.0011 | -0.3 SE | at nominal |
| O'Brien-Fleming, 20 looks | 0.0483 | 0.0011 | -1.6 SE | at nominal |
| Pocock, 20 looks | 0.0481 | 0.0011 | -1.8 SE | at nominal |
| mSPRT, 20 looks, tau = 0.02 | 0.0108 | 0.0005 | -75.9 SE | conservative, still valid |
| Naive peeking, 20 looks | 0.2463 | 0.0022 | +91.1 SE | **inflated, invalid** |

![Method comparison](figures/04_method_comparison.png)

Both alpha-spending designs land on the nominal level: 1.6 and 1.8 standard
errors below 0.05, which is ordinary Monte Carlo scatter.

The mSPRT is a different kind of result and the "conservative" label is not a
hedge. Its guarantee comes from Ville's inequality applied to a non-negative
martingale, which bounds the probability that the likelihood ratio ever exceeds
1/alpha. A bound is an inequality, so a realised rate below alpha is the method
working correctly rather than failing. The cost appears in section 4.

### The always-valid confidence sequence

The mSPRT inverts to an interval valid at every sample size simultaneously.
Coverage was checked the way the guarantee is stated: the share of experiments
in which the interval ever, at any of the 20 looks, excluded the truth. Under a
true effect of zero that was 0.0108 plus or minus 0.0005, and under a true
effect of 0.02 it also stayed within the bound (asserted in the test suite).

![Confidence sequence width](figures/09_confidence_sequence_width.png)

| Users per arm | Fixed 95% half width | Always-valid half width | Ratio |
| ---: | ---: | ---: | ---: |
| 192 | 0.0600 | 0.1411 | 2.35x |
| 960 | 0.0268 | 0.0443 | 1.65x |
| 1,920 | 0.0190 | 0.0298 | 1.57x |
| 3,840 | 0.0134 | 0.0208 | 1.55x |
| 10,000 | 0.0083 | 0.0131 | 1.58x |
| 50,000 | 0.0037 | 0.0062 | 1.68x |

The ratio does not converge to 1. It bottoms out near 1.55x and then rises
again, because the confidence sequence narrows like sqrt(log n / n) while the
fixed interval narrows like sqrt(1 / n). Being allowed to look whenever you
like costs roughly 55% to 70% extra width, permanently.

## 4. What each method costs

Same 40,000 experiments, now with a true effect of 2 percentage points, the
effect the design was sized to find.

| Method | Power | MC SE | Mean looks used | Mean sample per arm | Sample vs fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed horizon | 0.7988 | 0.0020 | 20.00 | 3,840 | 100% |
| O'Brien-Fleming | 0.7746 | 0.0021 | 14.77 | 2,835 | 74% |
| Pocock | 0.6956 | 0.0023 | 13.64 | 2,619 | 68% |
| mSPRT, tau = 0.02 | 0.4928 | 0.0025 | 16.33 | 3,136 | 82% |
| Naive peeking | 0.8832 | 0.0016 | 8.89 | 1,707 | 44% |

The naive peeker's 0.8832 is the trap in one number. It beats the correctly
designed test on both power and speed, and it is worthless, because the same
procedure fires on 24.6% of experiments where nothing is happening. Power
without error control is just a high rejection rate.

### Extra sample needed to recover 80% power

Each design was re-run at horizons from 1.0x to 3.0x the fixed-horizon sample
and the multiplier reaching 80% power was interpolated.

| Method | Horizon multiplier for 80% power | Extra sample |
| --- | ---: | ---: |
| Fixed horizon | 1.005x | +0.5% |
| O'Brien-Fleming | 1.067x | +6.7% |
| Pocock | 1.263x | +26.3% |
| mSPRT, tau = 0.02 | 1.755x | +75.5% |

This is the practical ranking. O'Brien-Fleming buys the right to look twenty
times for about 7% extra sample, and in exchange the average experiment
finishes on 74% of the data. Pocock costs 26% for a better chance of stopping
early. The mSPRT costs 76%, and buys something the others cannot offer: it does
not require the look schedule to be declared in advance, or a horizon at all.

### The mSPRT's low power is not a tuning failure

The mSPRT's only free parameter is tau, the prior width on the effect. Blaming
its weak power on a badly chosen tau would be convenient, so tau was swept.

| tau | False positive rate | MC SE | Power | MC SE |
| ---: | ---: | ---: | ---: | ---: |
| 0.005 | 0.0000 | 0.0000 | 0.0598 | 0.0012 |
| 0.010 | 0.0023 | 0.0002 | 0.3700 | 0.0024 |
| **0.020** | **0.0108** | **0.0005** | **0.4928** | **0.0025** |
| 0.040 | 0.0143 | 0.0006 | 0.4738 | 0.0025 |
| 0.080 | 0.0117 | 0.0005 | 0.4069 | 0.0025 |
| 0.150 | 0.0073 | 0.0004 | 0.3361 | 0.0024 |

Power peaks at 0.4928 near tau = 0.02, which is the minimum detectable effect
and the natural choice. No setting reaches 0.80. The error rate stays at or
below 0.0143 everywhere, so validity never depended on getting tau right. The
weak power is the real price of anytime validity at a horizon only just
sufficient for a fixed-horizon test, not a mis-specified prior.

## 5. Power and sample size, validated

![Power curve and minimum detectable effect](figures/05_power_and_mde.png)

The analytical sample size at the design point is 3,841 per arm. For reference,
the arcsine-transform approach in statsmodels gives 3,835 for the same design,
a 0.2% difference arising from a different variance-stabilising choice.

### Analytical power against simulated power

40,000 replications per row. Cases chosen to include the places the normal
approximation is weakest.

| Baseline | Effect | n per arm | Analytical | Simulated | MC SE | Gap |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.10 | +0.020 | 3,841 | 0.8000 | 0.8006 | 0.0020 | +0.29 SE |
| 0.10 | 0.000 | 3,841 | 0.0500 | 0.0485 | 0.0011 | -1.37 SE |
| 0.10 | +0.050 | 1,000 | 0.9229 | 0.9254 | 0.0013 | +1.94 SE |
| 0.02 | +0.005 | 12,000 | 0.7427 | 0.7459 | 0.0022 | +1.47 SE |
| 0.50 | +0.020 | 3,841 | 0.4182 | 0.4206 | 0.0025 | +0.97 SE |
| 0.80 | +0.030 | 1,000 | 0.4082 | 0.4082 | 0.0025 | +0.02 SE |
| 0.10 | -0.020 | 3,841 | 0.8651 | 0.8658 | 0.0017 | +0.45 SE |

At a zero effect the formula returns exactly 0.0500 and simulation gives 0.0485
plus or minus 0.0011. Power at no effect must equal alpha, and it does. A power
formula that omits the wrong-tail term would return a number near zero here, so
this row is a real check rather than a formality.

Across a 26-point power curve at the design sample size, the largest
disagreement between formula and simulation is 1.88 standard errors.

### Round trip through the sample size formula

Size a test for a target, simulate it, confirm the target is met. The
comparison is against the analytical power at the returned n, because the
formula rounds n up to a whole user and the achieved power is therefore always
a little above the request.

| Baseline | Effect | Target | n per arm | Analytical at n | Simulated | MC SE | Gap |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.10 | 0.020 | 0.70 | 3,021 | 0.7001 | 0.7069 | 0.0023 | +3.00 SE |
| 0.10 | 0.020 | 0.80 | 3,841 | 0.8000 | 0.8040 | 0.0020 | +2.02 SE |
| 0.10 | 0.020 | 0.90 | 5,142 | 0.9000 | 0.9000 | 0.0015 | -0.01 SE |
| 0.05 | 0.010 | 0.70 | 6,416 | 0.7001 | 0.7015 | 0.0023 | +0.64 SE |
| 0.05 | 0.010 | 0.80 | 8,158 | 0.8000 | 0.7998 | 0.0020 | -0.12 SE |
| 0.05 | 0.010 | 0.90 | 10,921 | 0.9000 | 0.9040 | 0.0015 | +2.69 SE |
| 0.30 | 0.050 | 0.70 | 1,083 | 0.7002 | 0.7004 | 0.0023 | +0.10 SE |
| 0.30 | 0.050 | 0.80 | 1,377 | 0.8002 | 0.7996 | 0.0020 | -0.28 SE |
| 0.30 | 0.050 | 0.90 | 1,842 | 0.9000 | 0.9019 | 0.0015 | +1.26 SE |
| 0.50 | 0.030 | 0.70 | 3,426 | 0.7001 | 0.6970 | 0.0023 | -1.36 SE |
| 0.50 | 0.030 | 0.80 | 4,356 | 0.8001 | 0.8004 | 0.0020 | +0.16 SE |
| 0.50 | 0.030 | 0.90 | 5,831 | 0.9000 | 0.8999 | 0.0015 | -0.08 SE |

One row sits at +3.00 SE. Rather than wave at it, that case was re-run with
400,000 replications:

| Case | Analytical | Simulated at 400k reps | MC SE | Gap |
| --- | ---: | ---: | ---: | ---: |
| p = 0.10, effect 0.020, n = 3,021 | 0.70007 | 0.70096 | 0.00072 | +1.2 SE |
| p = 0.05, effect 0.010, n = 10,921 | 0.90002 | 0.90074 | 0.00047 | +1.5 SE |

So the +3.00 SE was mostly Monte Carlo noise sitting on top of a small real
bias. The genuine bias is about +0.0009 in absolute power, and it is the
expected error from using a continuous normal formula for a test on discrete
binomial counts. This measurement is what sets the 0.003 approximation
allowance in the test suite, rather than a tolerance adjusted until tests went
green.

### Minimum detectable effect

| Users per arm | MDE absolute | MDE relative |
| ---: | ---: | ---: |
| 250 | 8.77 pp | 87.7% |
| 563 | 5.57 pp | 55.7% |
| 1,268 | 3.59 pp | 35.9% |
| 2,856 | 2.34 pp | 23.3% |
| 3,841 | 2.00 pp | 20.0% |
| 6,433 | 1.53 pp | 15.3% |
| 14,490 | 1.01 pp | 10.1% |
| 32,635 | 0.67 pp | 6.7% |

The fitted log-log slope is -0.524 against a theoretical -0.5. The gap is real
rather than numerical: the exact formula carries a pooled variance term that
itself depends on the effect size, so the relationship is only asymptotically a
clean power law. Over the large-n part of the range the ratio between MDEs at n
and 2n is sqrt(2) to within 2%.

## 6. Sample ratio mismatch

This is the part with the most direct practical payoff, because it catches a
class of error that no downstream statistical care can repair.

### One experiment, in detail

200,000 users. True treatment effect exactly zero. A bug routes high-intent
users to treatment with probability 0.65 instead of 0.50.

![SRM demonstration](figures/06_srm_demonstration.png)

| Quantity | Value |
| --- | --- |
| True effect | 0.000, by construction |
| Control arm | 90,995 users, 10.71% conversion |
| Treatment arm | 109,005 users, 14.01% conversion |
| Measured difference | **+3.302 pp** |
| z statistic | 22.2 |
| p-value | **1.79e-109** |
| Verdict a naive analysis reaches | ship it |
| Control share of traffic | 0.4550 against an expected 0.5000 |
| SRM chi-square (1 df) | **1,621.8** |
| SRM p-value | below float64 resolution |
| High-intent share, control | 0.2317 |
| High-intent share, treatment | 0.3572 |
| Within high-intent users | +0.500 pp, p = 0.201 |
| Within low-intent users | +0.045 pp, p = 0.701 |

A difference of 3.3 percentage points at p = 1.8e-109, from an experiment with
no effect in it. The mechanism is visible in the last three rows: treatment
holds 35.7% high-intent users against 23.2% in control, and high-intent users
convert at 30% against 5%. The entire measured lift is composition. Condition
on user type and it disappears, which is the proof, because no effect was ever
added within either type.

No amount of statistical sophistication applied to the conversion numbers would
recover the truth. The only signal that something is wrong is the arm sizes.

### The subtle bug is the dangerous one

A 65/35 routing bug produces a 3.3 point swing and a 45.5/54.5 split that
anyone would notice. The realistic failure is smaller. Below, the bug routes
high-intent users to treatment with probability 0.53, giving a 49.1/50.9 split.
300 replications of 100,000 users each.

| Scenario | Mean control share | Mean measured effect | Test declares significance | SRM check fires |
| --- | ---: | ---: | ---: | ---: |
| Blatant bug (0.65) | 0.4551 | +3.183 pp | 1.0000 +/- 0.0000 | 1.0000 +/- 0.0000 |
| Healthy control | 0.5000 | -0.006 pp | 0.0533 +/- 0.0130 | 0.0000 +/- 0.0000 |
| **Subtle bug (0.53)** | **0.4910** | **+0.634 pp** | **0.8633 +/- 0.0198** | **0.9933 +/- 0.0047** |
| Healthy control | 0.5000 | -0.011 pp | 0.0600 +/- 0.0137 | 0.0000 +/- 0.0000 |

The subtle bug manufactures a +0.63 percentage point lift, a 6.3% relative
improvement. That is exactly the size of result a team hopes for and would
happily ship. The naive test calls it significant 86.3% of the time. A 49.1/50.9
split is not something anyone notices by eye. The SRM check catches it 99.3% of
the time.

On healthy traffic the check fired in 0 of 600 replications, while the
conversion test fired at its nominal rate (0.0533 and 0.0600, both consistent
with 0.05 given 300 replications). The check is not simply trigger-happy.

### The check is calibrated and sensitive

![SRM sensitivity](figures/07_srm_sensitivity.png)

False alarm rate on genuinely fair traffic, 200,000 replications of a 100,000
user experiment:

| Threshold | Measured false alarm rate | MC SE | Deviation |
| ---: | ---: | ---: | ---: |
| 0.05 | 0.05047 | 0.00049 | +1.0 SE |
| 0.01 | 0.00983 | 0.00022 | -0.8 SE |
| 0.001 | 0.00109 | 0.00007 | +1.2 SE |

Detection rate against the size of the true skew, at 100,000 users and a 0.001
threshold:

| True split | Detection rate | MC SE |
| :---: | ---: | ---: |
| 50.0 / 50.0 | 0.0007 | 0.0001 |
| 50.1 / 49.9 | 0.0036 | 0.0003 |
| 50.2 / 49.8 | 0.0212 | 0.0006 |
| 50.5 / 49.5 | 0.4476 | 0.0022 |
| 51.0 / 49.0 | 0.9988 | 0.0002 |
| 52.0 / 48.0 | 1.0000 | 0.0000 |
| 55.0 / 45.0 | 1.0000 | 0.0000 |

A threshold of 0.001 rather than 0.05 is the right default here. The asymmetry
of costs is not close: a false alarm costs an engineer an hour, and a missed
mismatch costs a wrong product decision that nobody will ever trace back.

## 7. Multiple comparisons

Peeking gives many chances across time. A metrics dashboard gives many chances
across metrics. Same arithmetic, different axis, and the second one is usually
invisible because nobody records how many charts they looked at.

![Multiple comparisons](figures/08_multiple_comparisons.png)

### Complete null, 40,000 replications, n = 3,841 per arm

| Metrics | Uncorrected FWER | MC SE | Theory | Bonferroni | MC SE | Benjamini-Hochberg | MC SE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0531 | 0.0011 | 0.0500 | 0.0531 | 0.0011 | 0.0531 | 0.0011 |
| 2 | 0.0998 | 0.0015 | 0.0975 | 0.0514 | 0.0011 | 0.0521 | 0.0011 |
| 3 | 0.1420 | 0.0017 | 0.1426 | 0.0493 | 0.0011 | 0.0500 | 0.0011 |
| 5 | 0.2253 | 0.0021 | 0.2262 | 0.0493 | 0.0011 | 0.0505 | 0.0011 |
| 10 | 0.4002 | 0.0024 | 0.4013 | 0.0492 | 0.0011 | 0.0500 | 0.0011 |
| 20 | 0.6396 | 0.0024 | 0.6415 | 0.0476 | 0.0011 | 0.0488 | 0.0011 |

Theory is 1 - (1 - alpha)^m. Ten independent metrics and nothing happening: a
40.0% chance of at least one significant result. The measured values track the
closed form to within 2.74 standard errors at worst. Both corrections hold the
family-wise rate at 5%.

### Multiple variants against one control

A five-arm test is four comparisons. Teams who would hesitate at twenty metrics
ship five-variant tests without a second thought.

| Arms | Comparisons | Uncorrected FWER | MC SE | Bonferroni | MC SE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | 0.0503 | 0.0011 | 0.0503 | 0.0011 |
| 3 | 2 | 0.0974 | 0.0015 | 0.0510 | 0.0011 |
| 4 | 3 | 0.1415 | 0.0017 | 0.0483 | 0.0011 |
| 5 | 4 | 0.1837 | 0.0019 | 0.0487 | 0.0011 |
| 6 | 5 | 0.2258 | 0.0021 | 0.0476 | 0.0011 |
| 10 | 9 | 0.3658 | 0.0024 | 0.0493 | 0.0011 |

### When some effects are real

10 metrics, 3 carrying a true 2 point effect, 40,000 replications. This is where
the two corrections stop agreeing and the choice between them starts to matter.

| Method | False discovery rate | MC SE | FWER | MC SE | Real effects found | Mean rejections |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uncorrected | 0.1016 | 0.0008 | 0.3028 | 0.0023 | 0.8024 | 2.759 |
| Bonferroni | 0.0165 | 0.0005 | 0.0350 | 0.0009 | 0.5005 | 1.537 |
| Benjamini-Hochberg | 0.0359 | 0.0006 | 0.1019 | 0.0015 | 0.6066 | 1.932 |

The Benjamini-Hochberg false discovery rate of 0.0359 plus or minus 0.0006 is
worth pausing on. BH controls the FDR at alpha times m0/m, where m0 is the
number of true nulls. Here that bound is 0.05 times 7/10, which is 0.0350. The
measurement sits 1.5 standard errors from that bound, not from the nominal 0.05.
The procedure is operating exactly at its theoretical limit, which is a sharper
confirmation of the implementation than a loose "below 0.05" check.

The trade is legible in the last two columns. Bonferroni drives the false
discovery rate to 0.0165 and finds half the real effects. BH sits at 0.0359,
still under target, and finds 61%. If the cost of missing a real win exceeds the
cost of occasionally chasing a false one, BH is the better choice, and it is the
right default for a metrics dashboard.

## 8. Five things that did not match expectation

### 8.1 The revenue test is conservative, not inflated, at small samples

The textbook worry about skewed data is that tests become anti-conservative.
The measured direction is the opposite: 0.0381 plus or minus 0.0014 against a
nominal 0.05 at 192 users per arm, which is 8.8 standard errors low. With about
15 payers per arm the sample variance is driven by a few large draws and comes
out too large on average, which shrinks the t statistic. The effect decays
monotonically with sample size (0.0381, 0.0408, 0.0428, 0.0445, 0.0471, 0.0465),
confirming it as an approximation problem rather than a bug.

The practical reading is uncomfortable. A conservative test is not a safe test;
it is a test whose error rate you do not know. Here it happened to err toward
caution. Nothing guarantees the next heavy-tailed metric will.

### 8.2 The revenue experiment could not have detected its own effect

A separate run gave the revenue metric a true 10% lift. At the full horizon of
1,920 users per arm, the fixed-horizon test detected it 6.51% of the time plus
or minus 0.17%, against a false positive rate of 4.65% at the same sample size.
The experiment had essentially no ability to find the effect it was looking for.

The reason is the coefficient of variation. Revenue per user here has mean 3.200
and standard deviation 23.02, a ratio of 7.19.

| Quantity | Value |
| --- | --- |
| Required n per arm (analytical) | 81,250 |
| Simulated power at that n | 0.7805 +/- 0.0065 |
| n actually used in the study | 1,920 |
| Shortfall | 42x |

The simulated 0.7805 at n = 81,250 sits slightly below the nominal 0.80, which
is the conservatism from 8.1 persisting even at that sample size.

This reframes the revenue peeking curve. Under peeking with 10 looks, the lifted
experiment rejected 20.19% of the time against 17.52% under the null. Almost
every win that procedure produces is a false positive. The lesson is a
sequencing one: a sequential method cannot rescue an experiment that was never
powered, and checking the variance of a metric before designing around it would
have caught this before any data was collected.

### 8.3 Conditioning on crossing makes peeking look slower, not faster

An early version of a test asserted that peeking reaches a decision sooner when
an effect is real, measured as the mean stopping look among experiments that
crossed. It failed: 7.40 under a true effect against 6.25 under the null.

The conditioning is the problem. Under the null the only crossings are early
random excursions, because a path that has not wandered out by look 6 is
unlikely to later. Under a real effect the crossings also include the many
experiments that simply needed more data, and those would never have crossed
under the null at all. The two conditional means describe different populations.

On the unconditional measure, which is what faster means operationally, peeking
does finish sooner: 1,707 users per arm against 3,203 under the null and 3,840
for the fixed design. The claim was right and the first measurement of it was
wrong. The test now states it the way it is meant.

### 8.4 The mSPRT spends only a fifth of its error budget

At 20 looks the mSPRT realised 0.0108 plus or minus 0.0005 against a nominal
0.05, using 22% of its budget. This follows from where the guarantee comes from.
Ville's inequality bounds the probability that a martingale ever crosses a level
over an infinite horizon; truncating at 20 looks and 3,840 users per arm leaves
most of that budget unspent. The tau sweep in section 4 shows the conservatism
is structural and not a tuning artefact.

The design consequence is concrete: if you expect to look a fixed number of
times at a known horizon, alpha spending dominates, because it spends the whole
budget by construction. The mSPRT earns its 76% sample premium only when you
genuinely cannot commit to a horizon.

### 8.5 The alpha-spending solver was wrong by 1.4e-4, and then by 1e-18

Two numerical problems surfaced in the boundary solver, both found by checking
against algebra rather than by anything failing loudly.

The first: the exit probability was computed by summing grid points outside the
boundary, which makes it a step function of the critical value. A root finder on
a step function cannot do better than one cell of probability mass, which was
1.4e-4, so the total alpha spent came out at 0.050142 instead of 0.05. A 0.3%
error in alpha. Fixed by interpolating the running integral, which is smooth.

The second was more interesting. The first O'Brien-Fleming boundary at 20 looks
has a closed form, z = 1.95996 / sqrt(1/20) = 8.765225, and the solver returned
8.686897. The tail mass being solved for there is 1.9e-18, and it was being
computed as a total of order 1 minus a partial sum of order 1. The accumulated
rounding error in that subtraction is about 1e-13, five orders of magnitude
larger than the answer. The result was pure noise, and it looked entirely
plausible. Fixed by accumulating the integral inward from each tail, so every
quantity in the calculation is the same size as the result.

Neither bug would have been caught by the simulation checks. Both error rates
still validated at the nominal level, because mis-spending 1e-18 of alpha
changes nothing observable. They were caught only by comparing against the one
boundary that has an exact closed form. This is the argument for keeping an
analytical check alongside the empirical ones: simulation validates what the
method does, and only algebra validates what the code computes.

## 9. How the error bars were computed

For a rate estimated from R independent replications, the standard error is
sqrt(p(1-p)/R). At R = 40,000 and a rate near 0.05 that is 0.0011; near 0.25 it
is 0.0022. Replication counts were chosen from the standard error required
rather than rounded for appearance: 40,000 separates the nominal 5% from an
inflated 8% by more than 25 standard errors, which is ample, and going higher
would narrow the intervals without changing a single conclusion.

Confidence intervals are Wilson rather than normal, because several rates here
sit close to zero (a well behaved sequential test under the null rejects rarely,
and the mSPRT at tau = 0.005 rejected 0 times in 40,000) where the normal
interval leaves the unit interval. Wilson endpoints were checked against
statsmodels.

Two cautions on reading the tables.

The peeking curve is one correlated curve, not 20 independent measurements.
Every point comes from the same 40,000 simulated experiments, so consecutive
points are strongly positively correlated. Each point's standard error is
correct for that point. The standard error of a difference between two points is
much smaller than treating them as independent would suggest.

A rate below nominal is not necessarily a failure. For the alpha-spending
designs, which target the nominal level exactly, a deviation in either direction
is a problem. For the mSPRT and the confidence sequence, whose guarantees are
one-sided inequalities, only an excess above nominal is a failure. The test
suite encodes this distinction rather than applying one rule to both.

## 10. Limitations

What the simulation assumes, and how reality violates it.

**Independent users.** Every simulated user is drawn independently. Real users
share households, devices, referral links and social graphs. Interference
inflates the true variance above the binomial value, so a real test's error rate
is worse than the figures here, not better. The peeking inflation measured here
is a lower bound.

**Stationary behaviour.** Arrival rates and conversion rates are constant. Real
traffic has weekday and weekend composition shifts, campaign spikes and
seasonality. Interim looks land at different points in that cycle, so a real
interim estimate carries a time-composition bias this model has none of. The
alpha-spending boundaries assume information accrues proportionally to sample
size, which non-stationary traffic breaks.

**No novelty or primacy effects.** The treatment effect is constant from the
first user to the last. Real interface changes often show an initial spike from
curiosity that decays over weeks. An early look under a novelty effect is
measuring something that will not persist, and no amount of error control fixes
that, because the estimate is unbiased for the wrong quantity.

**No network effects.** One user's assignment never affects another's outcome.
Marketplace and social features violate this directly, and there the two-arm
design is the wrong instrument regardless of the stopping rule.

**Independent metrics.** Section 7 treats metrics as independent, which is the
worst case for family-wise error. Real metric suites are heavily correlated, and
correlation reduces the family-wise rate below the figures quoted, so those are
upper bounds on the damage.

**Known variance structure.** The revenue model is a specific zero-inflated
lognormal. The conservatism in 8.1 depends on its tail; a different tail gives a
different magnitude and possibly a different sign.

**No ratio metrics or outlier handling.** Real analyses wrestle with ratio
metrics whose denominators are random, and with capping rules for outliers. Both
change the variance and neither is modelled.

**Only equal allocation and equally spaced looks.** Boundaries are computed for
arbitrary information times and the code supports unequal spacing, but every
result reported here uses 50/50 allocation and equal increments. Unequal
allocation changes the sample size formula by a factor that is not exercised.

What the simulation does establish is narrow and solid: given independent,
stationary users and a correctly specified outcome distribution, the stopping
rule alone takes a 5% test to 24.4%, and the three methods validated here bring
it back. The mechanism is real. The magnitude in any particular production
setting will differ.
