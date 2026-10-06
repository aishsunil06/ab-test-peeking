"""Tests for the peeking machinery and the headline claim.

The headline claim is that naive peeking inflates the false positive rate well
above 5 percent and keeps climbing with more looks. It is asserted here against
simulation, with tolerances derived from the Monte Carlo standard error.
"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import N_SE, REPS_FAST, REPS_RATE

from abtest.mc import rate_estimate
from abtest.peeking import (bernoulli_stats_by_look, first_crossing,
                            marginal_rates_by_look, naive_peeking_decisions,
                            peeking_curve, revenue_stats_by_look,
                            run_bernoulli_peeking, run_revenue_peeking)
from abtest.simulate import bernoulli_look_stream, revenue_look_stream


class TestFirstCrossing:
    def test_finds_the_first_true(self):
        flags = np.array([[False, True, True], [True, False, False]])
        assert np.array_equal(first_crossing(flags), [2, 1])

    def test_reports_zero_when_nothing_crosses(self):
        assert np.array_equal(first_crossing(np.zeros((2, 3), dtype=bool)), [0, 0])

    def test_rejects_one_dimensional_input(self):
        with pytest.raises(ValueError):
            first_crossing(np.array([True, False]))

    def test_naive_decisions_use_the_alpha_given(self):
        p = np.array([[0.2, 0.04, 0.001]])
        assert naive_peeking_decisions(p, 0.05)[0] == 2
        assert naive_peeking_decisions(p, 0.01)[0] == 3
        assert naive_peeking_decisions(p, 0.0001)[0] == 0


class TestPeekingCurve:
    def test_is_non_decreasing_in_the_number_of_peeks(self):
        # More chances to stop can only raise the chance of having stopped.
        # This is a structural property, so it must hold exactly, not on
        # average.
        stop = np.array([0, 1, 3, 5, 2, 0, 4])
        curve = peeking_curve(stop, 5)
        assert np.all(np.diff(curve.rates) >= 0)

    def test_first_point_counts_only_look_one(self):
        stop = np.array([1, 2, 0, 1])
        curve = peeking_curve(stop, 3)
        assert curve.rates[0] == pytest.approx(0.5)

    def test_final_point_counts_every_crossing(self):
        stop = np.array([1, 2, 0, 3])
        curve = peeking_curve(stop, 3)
        assert curve.rates[-1] == pytest.approx(0.75)

    def test_records_carry_standard_errors(self):
        curve = peeking_curve(np.array([1, 0, 2, 0]), 2)
        for row in curve.as_records():
            assert row["se"] > 0 or row["rate"] in (0.0, 1.0)
            assert "ci_low" in row and "ci_high" in row

    def test_rejects_zero_looks(self):
        with pytest.raises(ValueError):
            peeking_curve(np.array([0, 1]), 0)


class TestHeadlineClaim:
    """The core empirical result of the project."""

    def test_one_look_sits_at_the_nominal_level(self):
        # The baseline. A single look is an ordinary fixed-horizon test, so if
        # this were not at 0.05 the inflation measured below would be
        # confounded with a miscalibrated test.
        s = bernoulli_look_stream(REPS_RATE, 20, 192, 0.10, 0.0, seed=3001)
        _, p, _, _ = bernoulli_stats_by_look(s)
        est = rate_estimate(int(np.count_nonzero(p[:, 0] < 0.05)), REPS_RATE)
        assert est.within(0.05, N_SE), str(est)

    def test_twenty_looks_inflate_the_rate_far_above_nominal(self):
        s = bernoulli_look_stream(REPS_RATE, 20, 192, 0.10, 0.0, seed=3001)
        _, p, _, _ = bernoulli_stats_by_look(s)
        stop = naive_peeking_decisions(p, 0.05)
        est = rate_estimate(int(np.count_nonzero(stop > 0)), REPS_RATE)
        # Asserted as a distance in standard errors rather than against a
        # remembered number, so the test states the finding without being
        # pinned to one particular seed's third decimal place.
        assert est.rate > 0.05 + 20 * est.se
        assert est.rate > 0.20

    def test_the_rate_climbs_monotonically_with_more_looks(self):
        s = bernoulli_look_stream(REPS_RATE, 20, 192, 0.10, 0.0, seed=3001)
        _, p, _, _ = bernoulli_stats_by_look(s)
        curve = peeking_curve(naive_peeking_decisions(p, 0.05), 20)
        assert np.all(np.diff(curve.rates) >= 0)
        # And it is still rising at the end rather than having levelled off.
        assert curve.rates[-1] > curve.rates[-5]

    def test_inflation_is_caused_by_stopping_not_by_a_broken_test(self):
        # Each look taken on its own must be a valid 5 percent test. If these
        # marginal rates were off, the peeking curve would be measuring the
        # test statistic rather than the stopping rule.
        s = bernoulli_look_stream(REPS_RATE, 20, 192, 0.10, 0.0, seed=3001)
        _, p, _, _ = bernoulli_stats_by_look(s)
        for row in marginal_rates_by_look(p, 0.05):
            assert abs(row["rate"] - 0.05) <= N_SE * row["se"], row

    def test_more_frequent_looking_is_worse(self):
        # Same total sample, different look counts. The analyst who checks more
        # often ends up with the higher error rate.
        rates = []
        for n_looks, n_per_look in ((1, 3840), (4, 960), (10, 384), (40, 96)):
            s = bernoulli_look_stream(REPS_FAST, n_looks, n_per_look, 0.10, 0.0,
                                      seed=3002)
            _, p, _, _ = bernoulli_stats_by_look(s)
            stop = naive_peeking_decisions(p, 0.05)
            rates.append(np.mean(stop > 0))
        assert np.all(np.diff(rates) > 0)

    def test_a_stricter_alpha_lowers_the_inflated_rate(self):
        s = bernoulli_look_stream(REPS_FAST, 20, 192, 0.10, 0.0, seed=3003)
        _, p, _, _ = bernoulli_stats_by_look(s)
        rates = [np.mean(naive_peeking_decisions(p, a) > 0)
                 for a in (0.001, 0.01, 0.05, 0.10)]
        assert np.all(np.diff(rates) > 0)

    def test_peeking_reaches_a_decision_on_less_sample_when_the_effect_is_real(self):
        # Peeking is not irrational: when there is a real effect it does reach a
        # verdict on less data than the fixed horizon. That is the whole appeal.
        # The problem is only that it cannot tell a real effect from a lucky path.
        #
        # The comparison has to be the unconditional sample used, counting an
        # experiment that never crosses as having run to the full horizon. An
        # earlier version of this test compared the mean stopping look among
        # the replications that did cross, and it failed: 7.40 under a real
        # effect against 6.25 under the null. Conditioning on crossing selects
        # a different population in each case. Under the null the only crossings
        # are early random excursions, because a path that has not wandered out
        # by then is unlikely to later. Under a real effect the crossings also
        # include the many experiments that simply needed more data, and those
        # would never have crossed under the null at all. The conditional mean
        # is therefore not a measure of speed.
        stops = []
        for seed, lift in ((3004, 0.0), (3005, 0.02)):
            s = bernoulli_look_stream(REPS_FAST, 20, 192, 0.10, lift, seed=seed)
            _, p, _, _ = bernoulli_stats_by_look(s)
            stop = naive_peeking_decisions(p, 0.05)
            used = np.where(stop > 0, stop, 20)
            stops.append(used.mean())
        assert stops[1] < stops[0]
        assert stops[1] < 20


class TestRevenueOutcome:
    def test_single_look_rate_on_revenue_is_not_nominal(self, revenue_null_stream):
        # A documented finding rather than a bug. At 192 users per arm with a
        # payer rate of 8 percent, the Welch t-test on this heavy-tailed
        # outcome is conservative, not inflated. Asserting the direction keeps
        # the finding honest: if a future change made it inflated instead, the
        # surprise section of the write-up would need rewriting.
        s = revenue_null_stream
        _, p, _, _ = revenue_stats_by_look(s)
        est = rate_estimate(int(np.count_nonzero(p[:, 0] < 0.05)), REPS_FAST)
        assert est.rate < 0.05 - 3 * est.se

    def test_conservatism_eases_as_the_sample_grows(self, revenue_null_stream):
        # The mechanism: it is a central limit theorem problem, so it should
        # shrink with sample size.
        s = revenue_null_stream
        _, p, _, _ = revenue_stats_by_look(s)
        rows = marginal_rates_by_look(p, 0.05)
        assert rows[-1]["rate"] > rows[0]["rate"]

    def test_peeking_still_inflates_the_rate_on_revenue(self, revenue_null_stream):
        s = revenue_null_stream
        _, p, _, _ = revenue_stats_by_look(s)
        est = rate_estimate(
            int(np.count_nonzero(naive_peeking_decisions(p, 0.05) > 0)), REPS_FAST)
        assert est.rate > 0.05 + 20 * est.se

    def test_revenue_statistics_are_finite_everywhere(self):
        s = revenue_look_stream(2000, 5, 50, 0.05, 40.0, 1.5, 0.0, seed=3007)
        t, p, est, var = revenue_stats_by_look(s)
        assert np.all(np.isfinite(t))
        assert np.all(np.isfinite(p))
        assert np.all(np.isfinite(est))

    def test_a_tiny_look_with_no_payers_does_not_produce_nan(self):
        # With a 1 percent payer rate and 4 users per look, many replications
        # see no revenue at all in either arm. That is zero variance, and it
        # must not turn into a nan p-value.
        s = revenue_look_stream(500, 3, 4, 0.01, 40.0, 1.2, 0.0, seed=3008)
        _, p, _, _ = revenue_stats_by_look(s)
        assert np.all(np.isfinite(p))
        assert np.all((p >= 0.0) & (p <= 1.0))


class TestRunners:
    def test_bernoulli_runner_reports_a_full_curve(self):
        out = run_bernoulli_peeking(2000, 5, 100, 0.10, 0.0, 0.05, seed=3009)
        assert len(out["curve"]) == 5
        assert out["curve"][0]["n_peeks"] == 1
        assert out["truth"]["true_diff"] == 0.0
        assert len(out["marginal_rates"]) == 5

    def test_bernoulli_runner_is_reproducible(self):
        a = run_bernoulli_peeking(2000, 5, 100, 0.10, 0.0, 0.05, seed=3010)
        b = run_bernoulli_peeking(2000, 5, 100, 0.10, 0.0, 0.05, seed=3010)
        assert a["curve"] == b["curve"]

    def test_bernoulli_runner_differs_across_seeds(self):
        a = run_bernoulli_peeking(2000, 5, 100, 0.10, 0.0, 0.05, seed=3010)
        b = run_bernoulli_peeking(2000, 5, 100, 0.10, 0.0, 0.05, seed=3011)
        assert a["curve"] != b["curve"]

    def test_stop_histogram_accounts_for_every_replication(self):
        out = run_bernoulli_peeking(2000, 5, 100, 0.10, 0.0, 0.05, seed=3012)
        assert sum(out["stop_look_histogram"]) == 2000

    def test_mean_sample_is_lower_than_the_full_horizon_when_stopping_early(self):
        out = run_bernoulli_peeking(2000, 5, 100, 0.10, 0.05, 0.05, seed=3013)
        assert out["mean_sample_per_arm"] < 5 * 100

    def test_revenue_runner_reports_a_full_curve(self):
        out = run_revenue_peeking(500, 4, 100, 0.08, 40.0, 1.2, 0.0, 0.05, seed=3014)
        assert len(out["curve"]) == 4
        assert out["outcome"] == "revenue"

    def test_revenue_runner_is_reproducible(self):
        a = run_revenue_peeking(500, 3, 50, 0.08, 40.0, 1.2, 0.0, 0.05, seed=3015)
        b = run_revenue_peeking(500, 3, 50, 0.08, 40.0, 1.2, 0.0, 0.05, seed=3015)
        assert a["curve"] == b["curve"]

    def test_single_look_runner_is_a_fixed_horizon_test(self):
        out = run_bernoulli_peeking(REPS_FAST, 1, 3841, 0.10, 0.0, 0.05, seed=3016)
        row = out["curve"][0]
        est = rate_estimate(row["rejections"], row["n_reps"])
        assert est.within(0.05, N_SE)
