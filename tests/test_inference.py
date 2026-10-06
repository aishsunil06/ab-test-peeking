"""Tests for the fixed-horizon tests.

These are cross-checked against statsmodels and scipy where an independent
implementation exists, and against known degenerate behaviour where it does not.
An agreement with an independent library is worth more than an agreement with
my own algebra.
"""

from __future__ import annotations

import numpy as np
import pytest
import statsmodels.stats.proportion as smp
from conftest import N_SE, REPS_RATE
from scipy import stats

from abtest.inference import (two_proportion_ztest, welch_ttest,
                              welch_ttest_from_moments)
from abtest.mc import rate_estimate
from abtest.simulate import bernoulli_look_stream, make_rng


class TestTwoProportionZTest:
    @pytest.mark.parametrize("x_a,n_a,x_b,n_b", [
        (100, 1000, 130, 1000),
        (5, 100, 7, 100),
        (500, 1000, 500, 1000),
        (1, 10, 9, 10),
        (250, 900, 400, 1100),
    ])
    def test_matches_statsmodels(self, x_a, n_a, x_b, n_b):
        mine = two_proportion_ztest(x_a, n_a, x_b, n_b)
        z, p = smp.proportions_ztest([x_b, x_a], [n_b, n_a])
        assert float(mine.statistic) == pytest.approx(z, rel=1e-12)
        assert float(mine.pvalue) == pytest.approx(p, rel=1e-12)

    def test_estimate_is_treatment_minus_control(self):
        r = two_proportion_ztest(100, 1000, 130, 1000)
        assert float(r.estimate) == pytest.approx(0.03)

    def test_sign_flips_with_the_arms(self):
        a = two_proportion_ztest(100, 1000, 130, 1000)
        b = two_proportion_ztest(130, 1000, 100, 1000)
        assert float(a.statistic) == pytest.approx(-float(b.statistic))
        assert float(a.pvalue) == pytest.approx(float(b.pvalue))

    def test_confidence_interval_covers_the_estimate(self):
        r = two_proportion_ztest(100, 1000, 130, 1000)
        assert r.ci_low < r.estimate < r.ci_high

    def test_interval_excludes_zero_when_significant(self):
        r = two_proportion_ztest(100, 2000, 160, 2000)
        assert r.pvalue < 0.05
        assert r.ci_low > 0

    def test_vectorises_over_replications(self):
        x_a = np.array([100, 110, 90])
        x_b = np.array([130, 100, 95])
        r = two_proportion_ztest(x_a, 1000, x_b, 1000)
        assert r.pvalue.shape == (3,)
        for i in range(3):
            one = two_proportion_ztest(x_a[i], 1000, x_b[i], 1000)
            assert float(r.pvalue[i]) == pytest.approx(float(one.pvalue))

    def test_realised_false_positive_rate_is_nominal(self):
        # The test itself must be a 5 percent test at a single look, or the
        # whole peeking study is measuring the wrong thing.
        s = bernoulli_look_stream(REPS_RATE, 1, 3841, 0.10, 0.0, seed=515)
        r = two_proportion_ztest(s.successes_control[:, 0], 3841,
                                 s.successes_treatment[:, 0], 3841)
        est = rate_estimate(int(np.count_nonzero(r.pvalue < 0.05)), REPS_RATE)
        assert est.within(0.05, N_SE)

    def test_no_conversions_anywhere_gives_p_of_one(self):
        r = two_proportion_ztest(0, 100, 0, 100)
        assert float(r.statistic) == 0.0
        assert float(r.pvalue) == 1.0

    def test_all_conversions_everywhere_gives_p_of_one(self):
        r = two_proportion_ztest(100, 100, 100, 100)
        assert float(r.statistic) == 0.0
        assert float(r.pvalue) == 1.0

    def test_complete_separation_is_significant(self):
        r = two_proportion_ztest(0, 50, 50, 50)
        assert float(r.pvalue) < 1e-10

    def test_single_observation_per_arm_does_not_raise(self):
        r = two_proportion_ztest(0, 1, 1, 1)
        assert np.isfinite(float(r.pvalue))

    def test_pvalue_is_never_nan_across_the_whole_count_grid(self):
        # Exhaustive over a small grid. A nan p-value compares false against
        # any threshold and would silently depress a measured error rate, so
        # this is the single most important guard in the module.
        n = 8
        for x_a in range(n + 1):
            for x_b in range(n + 1):
                p = float(two_proportion_ztest(x_a, n, x_b, n).pvalue)
                assert np.isfinite(p) and 0.0 <= p <= 1.0

    @pytest.mark.parametrize("args", [
        (0, 0, 0, 10), (5, 4, 1, 10), (-1, 10, 1, 10), (1, 10, 11, 10),
    ])
    def test_rejects_impossible_counts(self, args):
        with pytest.raises(ValueError):
            two_proportion_ztest(*args)


class TestWelchTTest:
    def test_matches_scipy_on_normal_data(self):
        rng = make_rng(1)
        a, b = rng.normal(0, 1, 300), rng.normal(0.2, 2, 400)
        mine = welch_ttest(a, b)
        ref = stats.ttest_ind(b, a, equal_var=False)
        assert float(mine.statistic) == pytest.approx(ref.statistic, rel=1e-12)
        assert float(mine.pvalue) == pytest.approx(ref.pvalue, rel=1e-12)

    def test_matches_scipy_on_heavy_tailed_data(self):
        rng = make_rng(2)
        a, b = rng.lognormal(1, 1.5, 250), rng.lognormal(1.1, 1.5, 250)
        mine = welch_ttest(a, b)
        ref = stats.ttest_ind(b, a, equal_var=False)
        assert float(mine.statistic) == pytest.approx(ref.statistic, rel=1e-12)
        assert float(mine.pvalue) == pytest.approx(ref.pvalue, rel=1e-12)

    def test_from_moments_matches_from_raw_data(self):
        rng = make_rng(3)
        a, b = rng.normal(5, 2, 200), rng.normal(5.5, 3, 300)
        raw = welch_ttest(a, b)
        mom = welch_ttest_from_moments(a.size, a.sum(), (a ** 2).sum(),
                                       b.size, b.sum(), (b ** 2).sum())
        assert float(mom.pvalue) == pytest.approx(float(raw.pvalue), rel=1e-10)

    def test_identical_constant_arms_give_p_of_one(self):
        r = welch_ttest(np.ones(5), np.ones(5))
        assert float(r.pvalue) == 1.0
        assert float(r.statistic) == 0.0

    def test_different_constant_arms_give_p_of_zero(self):
        r = welch_ttest(np.ones(5), np.full(5, 2.0))
        assert float(r.pvalue) == 0.0

    def test_zero_variance_in_one_arm_only(self):
        rng = make_rng(4)
        r = welch_ttest(np.ones(50), rng.normal(2, 1, 50))
        assert np.isfinite(float(r.pvalue))
        assert float(r.pvalue) < 0.05

    def test_rejects_a_single_observation(self):
        with pytest.raises(ValueError):
            welch_ttest(np.array([1.0]), np.array([1.0, 2.0]))

    def test_realised_false_positive_rate_on_normal_data(self):
        reps, n = REPS_RATE, 500
        rng = make_rng(616)
        a = rng.normal(0, 1, (reps, n))
        b = rng.normal(0, 1, (reps, n))
        r = welch_ttest_from_moments(n, a.sum(1), (a ** 2).sum(1),
                                     n, b.sum(1), (b ** 2).sum(1))
        est = rate_estimate(int(np.count_nonzero(r.pvalue < 0.05)), reps)
        assert est.within(0.05, N_SE)

    def test_vectorises_over_replications(self):
        rng = make_rng(5)
        a = rng.normal(0, 1, (4, 100))
        b = rng.normal(0, 1, (4, 100))
        r = welch_ttest_from_moments(100, a.sum(1), (a ** 2).sum(1),
                                     100, b.sum(1), (b ** 2).sum(1))
        assert r.pvalue.shape == (4,)

    def test_significant_helper_respects_alpha(self):
        r = two_proportion_ztest(100, 1000, 130, 1000)
        assert bool(r.significant(0.05))
        assert not bool(r.significant(0.01))
