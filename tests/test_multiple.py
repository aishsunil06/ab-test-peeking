"""Tests for the multiplicity corrections.

Both corrections are cross-checked against statsmodels, which is the strongest
test available: an independent implementation of a procedure with a lot of
fiddly ordering detail. The simulated error rates then confirm that the
procedures control what they claim to control.
"""

from __future__ import annotations

import numpy as np
import pytest
import statsmodels.stats.multitest as smm
from conftest import N_SE, REPS_RATE

from abtest.mc import mean_estimate, rate_estimate
from abtest.multiple import (benjamini_hochberg, bonferroni,
                             false_discovery_proportion, simulate_metric_family,
                             theoretical_fwer, uncorrected)

N_PER_ARM = 3841


class TestAgainstStatsmodels:
    @pytest.mark.parametrize("seed", [0, 1, 2])
    @pytest.mark.parametrize("m", [1, 3, 10, 25])
    def test_bonferroni_matches(self, seed, m):
        p = np.random.default_rng(seed).random(m)
        mine = bonferroni(p, 0.05)
        reject, adj, _, _ = smm.multipletests(p, alpha=0.05, method="bonferroni")
        assert np.array_equal(mine.reject, reject)
        assert np.allclose(mine.adjusted, adj)

    @pytest.mark.parametrize("seed", [0, 1, 2])
    @pytest.mark.parametrize("m", [1, 3, 10, 25])
    def test_benjamini_hochberg_matches(self, seed, m):
        p = np.random.default_rng(seed).random(m)
        mine = benjamini_hochberg(p, 0.05)
        reject, adj, _, _ = smm.multipletests(p, alpha=0.05, method="fdr_bh")
        assert np.array_equal(mine.reject, reject)
        assert np.allclose(mine.adjusted, adj)

    def test_benjamini_hochberg_matches_on_clustered_pvalues(self):
        # The step-up rule is easiest to get wrong when several p-values sit
        # just either side of the line, so test that case directly.
        p = np.array([0.001, 0.008, 0.012, 0.013, 0.02, 0.04, 0.045, 0.3])
        mine = benjamini_hochberg(p, 0.05)
        reject, adj, _, _ = smm.multipletests(p, alpha=0.05, method="fdr_bh")
        assert np.array_equal(mine.reject, reject)
        assert np.allclose(mine.adjusted, adj)

    def test_benjamini_hochberg_handles_ties(self):
        p = np.array([0.01, 0.01, 0.01, 0.5, 0.5])
        mine = benjamini_hochberg(p, 0.05)
        reject, _, _, _ = smm.multipletests(p, alpha=0.05, method="fdr_bh")
        assert np.array_equal(mine.reject, reject)

    def test_vectorised_over_families(self):
        P = np.random.default_rng(7).random((20, 12))
        mine = benjamini_hochberg(P, 0.05)
        for i in range(20):
            reject, _, _, _ = smm.multipletests(P[i], alpha=0.05, method="fdr_bh")
            assert np.array_equal(mine.reject[i], reject)


class TestCorrectionProperties:
    def test_uncorrected_rejects_below_alpha(self):
        p = np.array([0.001, 0.04, 0.049, 0.051, 0.9])
        assert np.array_equal(uncorrected(p, 0.05).reject,
                              [True, True, True, False, False])

    def test_bonferroni_is_the_most_conservative(self):
        P = np.random.default_rng(3).random((50, 10))
        n_b = bonferroni(P, 0.05).reject.sum()
        n_bh = benjamini_hochberg(P, 0.05).reject.sum()
        n_u = uncorrected(P, 0.05).reject.sum()
        assert n_b <= n_bh <= n_u

    def test_a_single_hypothesis_leaves_everything_unchanged(self):
        p = np.array([0.03])
        for fn in (uncorrected, bonferroni, benjamini_hochberg):
            assert fn(p, 0.05).reject[0]
            assert fn(p, 0.05).adjusted[0] == pytest.approx(0.03)

    def test_adjusted_pvalues_stay_in_the_unit_interval(self):
        P = np.random.default_rng(4).random((30, 15))
        for fn in (bonferroni, benjamini_hochberg):
            adj = fn(P, 0.05).adjusted
            assert np.all(adj >= 0) and np.all(adj <= 1)

    def test_benjamini_hochberg_adjusted_values_are_monotone_in_rank(self):
        P = np.random.default_rng(5).random((20, 10))
        res = benjamini_hochberg(P, 0.05)
        for i in range(20):
            order = np.argsort(res.pvalues[i])
            assert np.all(np.diff(res.adjusted[i][order]) >= -1e-15)

    def test_rejecting_by_adjusted_value_agrees_with_the_reject_flag(self):
        P = np.random.default_rng(6).random((30, 10))
        for fn in (bonferroni, benjamini_hochberg):
            res = fn(P, 0.05)
            assert np.array_equal(res.reject, res.adjusted < 0.05)

    def test_theoretical_fwer_formula(self):
        assert theoretical_fwer(1, 0.05) == pytest.approx(0.05)
        assert theoretical_fwer(10, 0.05) == pytest.approx(0.4012630607616213)
        assert theoretical_fwer(20, 0.05) == pytest.approx(1 - 0.95 ** 20)

    def test_theoretical_fwer_rejects_zero_tests(self):
        with pytest.raises(ValueError):
            theoretical_fwer(0)

    @pytest.mark.parametrize("bad", [np.array([-0.1]), np.array([1.1])])
    def test_rejects_pvalues_outside_the_unit_interval(self, bad):
        with pytest.raises(ValueError):
            bonferroni(bad)

    def test_rejects_three_dimensional_input(self):
        with pytest.raises(ValueError):
            bonferroni(np.zeros((2, 2, 2)))


class TestSimulatedErrorRates:
    @pytest.mark.parametrize("m", [1, 2, 5, 10])
    def test_uncorrected_fwer_matches_the_closed_form(self, m):
        p = simulate_metric_family(REPS_RATE, m, N_PER_ARM, 0.10, seed=800 + m)
        est = rate_estimate(int(np.count_nonzero((p < 0.05).any(axis=1))), REPS_RATE)
        assert est.within(theoretical_fwer(m, 0.05), N_SE), f"m={m}: {est}"

    @pytest.mark.parametrize("m", [5, 10, 20])
    def test_bonferroni_controls_the_family_wise_error_rate(self, m):
        p = simulate_metric_family(REPS_RATE, m, N_PER_ARM, 0.10, seed=900 + m)
        res = bonferroni(p, 0.05)
        est = rate_estimate(int(np.count_nonzero(res.any_rejected)), REPS_RATE)
        assert est.rate <= 0.05 + N_SE * est.se, f"m={m}: {est}"

    @pytest.mark.parametrize("m", [5, 10, 20])
    def test_benjamini_hochberg_controls_fwer_under_a_complete_null(self, m):
        # With no true effects, controlling the false discovery rate and
        # controlling the family-wise error rate are the same requirement: any
        # rejection at all makes the false discovery proportion equal one.
        p = simulate_metric_family(REPS_RATE, m, N_PER_ARM, 0.10, seed=1000 + m)
        res = benjamini_hochberg(p, 0.05)
        est = rate_estimate(int(np.count_nonzero(res.any_rejected)), REPS_RATE)
        assert est.rate <= 0.05 + N_SE * est.se, f"m={m}: {est}"

    def test_benjamini_hochberg_controls_fdr_with_some_true_effects(self):
        # BH controls the false discovery rate at alpha * m0 / m, where m0 is
        # the number of true nulls. With 7 nulls out of 10 that bound is 0.035,
        # which is a sharper prediction than the nominal 0.05 and so a better
        # test of the implementation.
        m, n_true = 10, 3
        effects = np.zeros(m)
        effects[:n_true] = 0.02
        is_null = effects == 0.0
        p = simulate_metric_family(REPS_RATE, m, N_PER_ARM, 0.10, effects,
                                   seed=1100)
        res = benjamini_hochberg(p, 0.05)
        fdp = false_discovery_proportion(res.reject, is_null)
        fdr, se = mean_estimate(fdp)
        bound = 0.05 * is_null.sum() / m
        assert fdr <= bound + N_SE * se
        # It should also come close to the bound rather than far below it,
        # since that is what makes BH more powerful than Bonferroni.
        assert fdr > 0.5 * bound

    def test_bonferroni_loses_power_relative_to_benjamini_hochberg(self):
        m, n_true = 10, 3
        effects = np.zeros(m)
        effects[:n_true] = 0.02
        is_null = effects == 0.0
        p = simulate_metric_family(REPS_RATE, m, N_PER_ARM, 0.10, effects,
                                   seed=1200)
        found_b = bonferroni(p, 0.05).reject[:, ~is_null].mean()
        found_bh = benjamini_hochberg(p, 0.05).reject[:, ~is_null].mean()
        assert found_b < found_bh

    def test_metric_family_is_reproducible(self):
        a = simulate_metric_family(100, 5, 1000, 0.1, seed=11)
        b = simulate_metric_family(100, 5, 1000, 0.1, seed=11)
        assert np.array_equal(a, b)

    def test_metric_family_differs_across_seeds(self):
        a = simulate_metric_family(100, 5, 1000, 0.1, seed=11)
        b = simulate_metric_family(100, 5, 1000, 0.1, seed=12)
        assert not np.array_equal(a, b)

    def test_metric_family_recovers_a_planted_effect(self):
        # A metric given a real effect must be rejected far more often than a
        # null one, or the mixed scenario is not testing what it claims.
        effects = np.array([0.0, 0.05])
        p = simulate_metric_family(5000, 2, 2000, 0.10, effects, seed=13)
        assert np.mean(p[:, 1] < 0.05) > 0.9
        assert np.mean(p[:, 0] < 0.05) < 0.1

    def test_metric_family_rejects_bad_arguments(self):
        with pytest.raises(ValueError):
            simulate_metric_family(0, 5, 100, 0.1, seed=1)
        with pytest.raises(ValueError):
            simulate_metric_family(10, 5, 100, 0.1, np.zeros(3), seed=1)
        with pytest.raises(ValueError):
            simulate_metric_family(10, 2, 100, 0.9, np.array([0.5, 0.0]), seed=1)


class TestFalseDiscoveryProportion:
    def test_no_rejections_counts_as_zero(self):
        # The false discovery rate is defined with this convention. Returning
        # nan here and then averaging would drop the well behaved families and
        # overstate the rate.
        fdp = false_discovery_proportion(np.zeros((3, 4), dtype=bool),
                                        np.ones(4, dtype=bool))
        assert np.all(fdp == 0.0)

    def test_all_rejections_null_counts_as_one(self):
        fdp = false_discovery_proportion(np.ones((2, 3), dtype=bool),
                                        np.ones(3, dtype=bool))
        assert np.all(fdp == 1.0)

    def test_mixed_case(self):
        reject = np.array([[True, True, False, True]])
        is_null = np.array([True, False, False, False])
        assert false_discovery_proportion(reject, is_null)[0] == pytest.approx(1 / 3)

    def test_rejects_a_length_mismatch(self):
        with pytest.raises(ValueError):
            false_discovery_proportion(np.zeros((2, 4), dtype=bool),
                                      np.ones(3, dtype=bool))
