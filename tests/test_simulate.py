"""Tests for the simulation engine.

The simulator is the ground truth for everything else, so these tests are the
foundation. If the simulator is wrong, every method below it validates against a
lie. That is exactly the failure mode worth spending tests on.
"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import N_SE, REPS_FAST
from scipy import stats

from abtest.simulate import (bernoulli_look_stream, iter_look_slices, make_rng,
                             revenue_look_stream, revenue_population_moments,
                             simulate_bernoulli_trial, simulate_revenue_trial)


class TestReproducibility:
    def test_same_seed_gives_identical_bernoulli_data(self):
        a = simulate_bernoulli_trial(5000, 0.1, 0.02, seed=123)
        b = simulate_bernoulli_trial(5000, 0.1, 0.02, seed=123)
        assert np.array_equal(a.control, b.control)
        assert np.array_equal(a.treatment, b.treatment)

    def test_different_seeds_give_different_bernoulli_data(self):
        a = simulate_bernoulli_trial(5000, 0.1, 0.02, seed=123)
        b = simulate_bernoulli_trial(5000, 0.1, 0.02, seed=124)
        assert not np.array_equal(a.control, b.control)

    def test_same_seed_gives_identical_revenue_data(self):
        a = simulate_revenue_trial(3000, 0.08, 40.0, 1.2, 0.1, seed=7)
        b = simulate_revenue_trial(3000, 0.08, 40.0, 1.2, 0.1, seed=7)
        assert np.array_equal(a.control, b.control)
        assert np.array_equal(a.treatment, b.treatment)

    def test_different_seeds_give_different_revenue_data(self):
        a = simulate_revenue_trial(3000, 0.08, 40.0, 1.2, 0.1, seed=7)
        b = simulate_revenue_trial(3000, 0.08, 40.0, 1.2, 0.1, seed=8)
        assert not np.array_equal(a.control, b.control)

    def test_look_stream_reproducible(self):
        a = bernoulli_look_stream(500, 5, 100, 0.1, 0.0, seed=99)
        b = bernoulli_look_stream(500, 5, 100, 0.1, 0.0, seed=99)
        assert np.array_equal(a.successes_control, b.successes_control)
        assert np.array_equal(a.successes_treatment, b.successes_treatment)

    def test_look_stream_differs_across_seeds(self):
        a = bernoulli_look_stream(500, 5, 100, 0.1, 0.0, seed=99)
        b = bernoulli_look_stream(500, 5, 100, 0.1, 0.0, seed=100)
        assert not np.array_equal(a.successes_control, b.successes_control)

    def test_revenue_look_stream_reproducible(self):
        a = revenue_look_stream(200, 3, 50, 0.08, 40.0, 1.2, 0.0, seed=5)
        b = revenue_look_stream(200, 3, 50, 0.08, 40.0, 1.2, 0.0, seed=5)
        assert np.array_equal(a.sum_control, b.sum_control)
        assert np.array_equal(a.sumsq_treatment, b.sumsq_treatment)

    def test_global_random_state_is_untouched(self):
        # The whole reproducibility story depends on never using the global
        # state, so assert it directly: seeding numpy's legacy global generator
        # and then simulating must not advance it.
        np.random.seed(0)
        before = np.random.get_state()[1][:10].copy()
        simulate_bernoulli_trial(1000, 0.1, 0.0, seed=1)
        bernoulli_look_stream(100, 3, 50, 0.1, 0.0, seed=1)
        simulate_revenue_trial(1000, 0.08, 40.0, 1.2, 0.0, seed=1)
        assert np.array_equal(before, np.random.get_state()[1][:10])

    def test_make_rng_passes_generator_through(self):
        rng = np.random.default_rng(3)
        assert make_rng(rng) is rng

    def test_make_rng_builds_from_int(self):
        assert np.array_equal(make_rng(4).random(5), np.random.default_rng(4).random(5))


class TestKnownEffectRecovery:
    def test_bernoulli_recovers_the_true_difference(self):
        # One large experiment: the observed difference must sit within a few
        # standard errors of the effect that was put in.
        n, p_c, lift = 200_000, 0.10, 0.02
        s = simulate_bernoulli_trial(n, p_c, lift, seed=2024)
        se = np.sqrt(p_c * (1 - p_c) / n + (p_c + lift) * (1 - p_c - lift) / n)
        assert abs(s.observed_diff - lift) <= N_SE * se

    def test_bernoulli_zero_effect_recovers_zero(self):
        n, p_c = 200_000, 0.10
        s = simulate_bernoulli_trial(n, p_c, 0.0, seed=2025)
        se = np.sqrt(2 * p_c * (1 - p_c) / n)
        assert abs(s.observed_diff) <= N_SE * se

    def test_bernoulli_arm_rates_match_the_requested_rates(self):
        n = 400_000
        s = simulate_bernoulli_trial(n, 0.25, 0.05, seed=11)
        for arm, target in ((s.control, 0.25), (s.treatment, 0.30)):
            se = np.sqrt(target * (1 - target) / n)
            assert abs(arm.mean() - target) <= N_SE * se

    def test_revenue_mean_matches_the_closed_form(self):
        n = 400_000
        payer_rate, payer_mean, log_sd = 0.08, 40.0, 1.2
        mean, var = revenue_population_moments(payer_rate, payer_mean, log_sd)
        s = simulate_revenue_trial(n, payer_rate, payer_mean, log_sd, 0.0, seed=31)
        assert abs(s.control.mean() - mean) <= N_SE * np.sqrt(var / n)

    def test_revenue_recovers_a_relative_lift(self):
        n = 400_000
        mean_c, var = revenue_population_moments(0.08, 40.0, 1.2)
        s = simulate_revenue_trial(n, 0.08, 40.0, 1.2, 0.10, seed=32)
        se = np.sqrt(2 * var / n) * 1.1  # treatment variance is slightly larger
        assert abs(s.observed_diff - 0.10 * mean_c) <= N_SE * se

    def test_revenue_closed_form_moments_match_a_direct_draw(self):
        # Check the algebra in revenue_population_moments against the empirical
        # second moment, independently of the mean test above.
        rng = make_rng(77)
        payer_rate, payer_mean, log_sd = 0.2, 10.0, 0.5
        mean, var = revenue_population_moments(payer_rate, payer_mean, log_sd)
        pays = rng.random(2_000_000) < payer_rate
        mu = np.log(payer_mean) - 0.5 * log_sd ** 2
        vals = np.where(pays, rng.lognormal(mu, log_sd, 2_000_000), 0.0)
        assert abs(vals.mean() - mean) < 0.02
        assert abs(vals.var() - var) / var < 0.02

    def test_revenue_is_heavy_tailed(self):
        # The point of the revenue outcome is that it is not nearly normal.
        # If this ever stops holding, the revenue half of the study is pointless.
        s = simulate_revenue_trial(200_000, 0.08, 40.0, 1.2, 0.0, seed=33)
        assert stats.skew(s.control) > 5.0

    def test_revenue_has_the_requested_share_of_zeros(self):
        n = 200_000
        payer_rate = 0.08
        s = simulate_revenue_trial(n, payer_rate, 40.0, 1.2, 0.0, seed=34)
        observed = np.mean(s.control > 0)
        se = np.sqrt(payer_rate * (1 - payer_rate) / n)
        assert abs(observed - payer_rate) <= N_SE * se


class TestLookStreams:
    def test_cumulative_counts_are_non_decreasing(self):
        s = bernoulli_look_stream(300, 8, 50, 0.2, 0.0, seed=1)
        assert np.all(np.diff(s.successes_control, axis=1) >= 0)
        assert np.all(np.diff(s.successes_treatment, axis=1) >= 0)

    def test_counts_never_exceed_the_sample_size(self):
        s = bernoulli_look_stream(300, 8, 50, 0.9, 0.0, seed=1)
        assert np.all(s.successes_control <= s.n_at_look[None, :])

    def test_look_sizes_are_the_expected_multiples(self):
        s = bernoulli_look_stream(10, 6, 25, 0.1, 0.0, seed=1)
        assert np.array_equal(s.n_at_look, np.array([25, 50, 75, 100, 125, 150]))

    def test_stream_increments_have_the_right_mean(self):
        n_reps, n_looks, n_per_look, p = 4000, 5, 200, 0.3
        s = bernoulli_look_stream(n_reps, n_looks, n_per_look, p, 0.0, seed=42)
        total_n = n_reps * n_looks * n_per_look
        observed = s.successes_control[:, -1].sum() / (n_reps * n_looks * n_per_look)
        assert abs(observed - p) <= N_SE * np.sqrt(p * (1 - p) / total_n)

    def test_revenue_stream_sums_are_non_decreasing(self):
        s = revenue_look_stream(200, 4, 40, 0.1, 20.0, 1.0, 0.0, seed=2)
        assert np.all(np.diff(s.sum_control, axis=1) >= 0)
        assert np.all(np.diff(s.sumsq_treatment, axis=1) >= 0)

    def test_revenue_stream_mean_matches_the_closed_form(self):
        n_reps, n_looks, n_per_look = 2000, 4, 100
        mean, var = revenue_population_moments(0.1, 20.0, 1.0)
        s = revenue_look_stream(n_reps, n_looks, n_per_look, 0.1, 20.0, 1.0, 0.0,
                                seed=3)
        total = n_reps * n_looks * n_per_look
        observed = s.sum_control[:, -1].sum() / total
        assert abs(observed - mean) <= N_SE * np.sqrt(var / total)

    def test_sum_of_squares_exceeds_the_squared_sum_over_n(self):
        # Equivalent to a non-negative variance, which must hold for every
        # replication at every look or the Welch test downstream is meaningless.
        s = revenue_look_stream(200, 4, 40, 0.1, 20.0, 1.0, 0.0, seed=4)
        n = s.n_at_look[None, :]
        assert np.all(s.sumsq_control >= s.sum_control ** 2 / n - 1e-9)

    def test_iter_look_slices(self):
        assert list(iter_look_slices(3, 10)) == [(0, 10), (1, 20), (2, 30)]


class TestEdgeCases:
    def test_single_observation_per_arm(self):
        s = simulate_bernoulli_trial(1, 0.5, 0.0, seed=1)
        assert s.n_control == 1 and s.n_treatment == 1

    def test_zero_variance_all_conversions(self):
        s = simulate_bernoulli_trial(500, 1.0, 0.0, seed=1)
        assert s.control.sum() == 500 and s.treatment.sum() == 500
        assert s.control.var() == 0.0

    def test_zero_variance_no_conversions(self):
        s = simulate_bernoulli_trial(500, 0.0, 0.0, seed=1)
        assert s.control.sum() == 0 and s.treatment.sum() == 0

    def test_lift_to_certainty(self):
        s = simulate_bernoulli_trial(500, 0.5, 0.5, seed=1)
        assert s.treatment.sum() == 500

    def test_unequal_arm_sizes(self):
        s = simulate_bernoulli_trial(100, 0.3, 0.0, seed=1, n_treatment=250)
        assert s.n_control == 100 and s.n_treatment == 250

    def test_single_look_stream(self):
        s = bernoulli_look_stream(10, 1, 7, 0.5, 0.0, seed=1)
        assert s.successes_control.shape == (10, 1)
        assert s.n_at_look.tolist() == [7]

    def test_zero_payer_rate_gives_all_zero_revenue(self):
        s = simulate_revenue_trial(100, 0.0, 40.0, 1.2, 0.0, seed=1)
        assert np.all(s.control == 0.0)

    @pytest.mark.parametrize("kwargs", [
        {"n_per_arm": 0, "p_control": 0.5},
        {"n_per_arm": 10, "p_control": 1.5},
        {"n_per_arm": 10, "p_control": -0.1},
        {"n_per_arm": 10, "p_control": 0.9, "absolute_lift": 0.2},
    ])
    def test_bernoulli_rejects_bad_arguments(self, kwargs):
        with pytest.raises(ValueError):
            simulate_bernoulli_trial(seed=1, **kwargs)

    @pytest.mark.parametrize("kwargs", [
        {"n_per_arm": 10, "payer_rate": 1.4, "payer_mean": 10.0},
        {"n_per_arm": 10, "payer_rate": 0.5, "payer_mean": 0.0},
        {"n_per_arm": 10, "payer_rate": 0.5, "payer_mean": 10.0, "log_sd": 0.0},
        {"n_per_arm": 10, "payer_rate": 0.5, "payer_mean": 10.0,
         "relative_lift": -1.0},
    ])
    def test_revenue_rejects_bad_arguments(self, kwargs):
        with pytest.raises(ValueError):
            simulate_revenue_trial(seed=1, **kwargs)

    def test_look_stream_rejects_bad_arguments(self):
        with pytest.raises(ValueError):
            bernoulli_look_stream(0, 5, 10, 0.5, seed=1)
        with pytest.raises(ValueError):
            bernoulli_look_stream(5, 5, 10, 0.95, 0.1, seed=1)
