"""Tests for the Monte Carlo error accounting.

Small module, but everything else leans on it. If the standard error is wrong,
every tolerance in the suite is wrong by the same factor and the whole study
reports confidence it has not earned.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from statsmodels.stats.proportion import proportion_confint

from abtest.mc import (mean_estimate, rate_estimate, rate_from_flags,
                       reps_for_se)


class TestRateEstimate:
    def test_rate_is_the_plain_proportion(self):
        assert rate_estimate(50, 200).rate == pytest.approx(0.25)

    def test_standard_error_matches_the_binomial_formula(self):
        est = rate_estimate(2000, 40_000)
        assert est.se == pytest.approx(math.sqrt(0.05 * 0.95 / 40_000))

    def test_standard_error_shrinks_like_one_over_root_n(self):
        a = rate_estimate(500, 10_000)
        b = rate_estimate(2000, 40_000)
        assert a.se / b.se == pytest.approx(2.0, rel=1e-9)

    def test_wilson_interval_matches_statsmodels(self):
        for k, n in ((2000, 40_000), (1, 1000), (0, 500), (500, 500), (37, 100)):
            est = rate_estimate(k, n)
            lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
            assert est.ci_low == pytest.approx(lo, abs=1e-12)
            assert est.ci_high == pytest.approx(hi, abs=1e-12)

    def test_interval_contains_the_point_estimate(self):
        for k, n in ((2000, 40_000), (1, 1000), (999, 1000)):
            est = rate_estimate(k, n)
            assert est.ci_low <= est.rate <= est.ci_high

    def test_interval_stays_inside_the_unit_interval(self):
        for k, n in ((0, 100), (100, 100), (1, 10), (9, 10)):
            est = rate_estimate(k, n)
            assert 0.0 <= est.ci_low <= est.ci_high <= 1.0

    def test_within_accepts_a_target_close_to_the_estimate(self):
        est = rate_estimate(2000, 40_000)
        assert est.within(0.05, 3.0)

    def test_within_rejects_a_distant_target(self):
        est = rate_estimate(2000, 40_000)
        assert not est.within(0.08, 3.0)

    def test_within_scales_with_the_replication_count(self):
        # The same observed rate, a hundred times the replications: a target
        # that was acceptable becomes unacceptable. This is the behaviour the
        # whole suite relies on, so it gets its own test.
        loose = rate_estimate(26, 400)
        tight = rate_estimate(2600, 40_000)
        assert loose.within(0.05, 3.0)
        assert not tight.within(0.05, 3.0)

    def test_within_handles_a_zero_count(self):
        # Plug-in standard error is zero here, so the comparison falls back to
        # the Wilson interval rather than demanding exact equality.
        est = rate_estimate(0, 1000)
        assert est.se == 0.0
        assert est.within(0.0)
        assert est.within(0.001)
        assert not est.within(0.05)

    def test_within_handles_a_full_count(self):
        est = rate_estimate(1000, 1000)
        assert est.within(1.0)
        assert not est.within(0.9)

    def test_string_form_shows_the_error(self):
        assert str(rate_estimate(2000, 40_000)) == "0.0500 +/- 0.0011"

    def test_from_flags_counts_true_values(self):
        flags = np.array([True, False, True, True])
        est = rate_from_flags(flags)
        assert est.successes == 3 and est.trials == 4

    @pytest.mark.parametrize("args", [(0, 0), (5, 4), (-1, 10)])
    def test_rejects_impossible_counts(self, args):
        with pytest.raises(ValueError):
            rate_estimate(*args)


class TestMeanEstimate:
    def test_returns_the_mean_and_its_error(self):
        values = np.arange(100.0)
        mean, se = mean_estimate(values)
        assert mean == pytest.approx(49.5)
        assert se == pytest.approx(values.std(ddof=1) / 10.0)

    def test_error_shrinks_with_more_values(self):
        rng = np.random.default_rng(0)
        small = mean_estimate(rng.normal(size=100))[1]
        large = mean_estimate(rng.normal(size=10_000))[1]
        assert large < small

    def test_rejects_a_single_value(self):
        with pytest.raises(ValueError):
            mean_estimate(np.array([1.0]))


class TestRepsForSe:
    def test_inverts_the_standard_error_formula(self):
        n = reps_for_se(0.001, 0.05)
        assert math.sqrt(0.05 * 0.95 / n) <= 0.001

    def test_is_the_smallest_sufficient_count(self):
        n = reps_for_se(0.001, 0.05)
        assert math.sqrt(0.05 * 0.95 / (n - 1)) > 0.001

    def test_design_point_needs_about_forty_thousand(self):
        # Sanity check on the number quoted in the write-up: 40000
        # replications give a standard error near 0.0011 at a rate of 0.05.
        assert rate_estimate(2000, 40_000).se == pytest.approx(0.00109, abs=1e-5)

    @pytest.mark.parametrize("args", [(0.0, 0.05), (-1.0, 0.05), (0.01, 0.0),
                                      (0.01, 1.0)])
    def test_rejects_bad_arguments(self, args):
        with pytest.raises(ValueError):
            reps_for_se(*args)
