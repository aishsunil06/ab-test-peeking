"""Tests for the sequential methods.

The important tests here are the simulated error rates. A boundary can be
beautifully derived and still be wrong, and the only way to find out is to run
experiments under a known null and count.
"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import N_SE, REPS_RATE
from scipy import stats

from abtest.mc import rate_estimate
from abtest.peeking import bernoulli_stats_by_look
from abtest.sequential import (SPENDING_FUNCTIONS, compute_boundaries,
                               crossing_decisions, msprt_confidence_sequence,
                               msprt_decisions, msprt_log_likelihood_ratio,
                               msprt_always_valid_pvalue,
                               obrien_fleming_spending, pocock_spending)
from abtest.simulate import bernoulli_look_stream

Z_FIXED = float(stats.norm.ppf(0.975))


class TestSpendingFunctions:
    @pytest.mark.parametrize("fn", [obrien_fleming_spending, pocock_spending])
    def test_spends_nothing_at_time_zero(self, fn):
        assert fn(np.array([0.0]), 0.05)[0] == pytest.approx(0.0, abs=1e-12)

    @pytest.mark.parametrize("fn", [obrien_fleming_spending, pocock_spending])
    def test_spends_everything_by_time_one(self, fn):
        assert fn(np.array([1.0]), 0.05)[0] == pytest.approx(0.05, rel=1e-6)

    @pytest.mark.parametrize("fn", [obrien_fleming_spending, pocock_spending])
    def test_is_monotone_increasing(self, fn):
        t = np.linspace(0.01, 1.0, 50)
        assert np.all(np.diff(fn(t, 0.05)) > 0)

    def test_obrien_fleming_spends_less_early_than_pocock(self):
        t = np.array([0.1, 0.25, 0.5])
        assert np.all(obrien_fleming_spending(t, 0.05) < pocock_spending(t, 0.05))


class TestBoundaries:
    @pytest.mark.parametrize("spending", sorted(SPENDING_FUNCTIONS))
    def test_single_look_reduces_to_the_fixed_horizon_critical_value(self, spending):
        b = compute_boundaries(1, 0.05, spending)
        assert b.z_critical[0] == pytest.approx(Z_FIXED, rel=1e-6)

    @pytest.mark.parametrize("spending", sorted(SPENDING_FUNCTIONS))
    @pytest.mark.parametrize("n_looks", [2, 5, 10, 20])
    def test_total_alpha_spent_equals_alpha(self, spending, n_looks):
        b = compute_boundaries(n_looks, 0.05, spending)
        # The recursion is numerical, so this is the accuracy check on the
        # whole solver. 1e-6 is far tighter than the Monte Carlo error that
        # validates the boundaries downstream.
        assert b.alpha_spent[-1] == pytest.approx(0.05, abs=1e-6)

    @pytest.mark.parametrize("spending", sorted(SPENDING_FUNCTIONS))
    def test_incremental_alpha_is_positive(self, spending):
        b = compute_boundaries(10, 0.05, spending)
        assert np.all(b.incremental_alpha > 0)

    def test_obrien_fleming_boundaries_decrease(self):
        b = compute_boundaries(10, 0.05, "obrien_fleming")
        assert np.all(np.diff(b.z_critical) < 0)

    @pytest.mark.parametrize("n_looks", [2, 4, 5, 10, 20, 40])
    def test_obrien_fleming_first_boundary_is_the_spending_function_inverse(
            self, n_looks):
        # With nothing spent before look one, the critical value is exactly
        # z_{alpha/2} / sqrt(t_1) by construction of the spending function.
        # This is the only boundary in the file with a closed form, so it is
        # the one place the numerical solver can be checked against algebra.
        #
        # The tolerance is the grid resolution of the solver, not a tuned
        # number. At twenty looks this boundary sits at z = 8.77, where the
        # tail mass being solved for is 1.9e-18; resolving that on a finite
        # grid leaves about 1e-5 relative error in z, which corresponds to
        # mis-spending a part of alpha around 1e-18. Nothing downstream can
        # see it.
        b = compute_boundaries(n_looks, 0.05, "obrien_fleming")
        assert b.z_critical[0] == pytest.approx(
            Z_FIXED / np.sqrt(1.0 / n_looks), rel=1e-4)

    def test_obrien_fleming_final_boundary_is_near_the_fixed_value(self):
        # The selling point of O'Brien-Fleming: the final look is barely
        # stricter than the ordinary 1.96, so almost no power is given up.
        b = compute_boundaries(5, 0.05, "obrien_fleming")
        assert Z_FIXED < b.z_critical[-1] < Z_FIXED + 0.15

    def test_pocock_boundaries_are_nearly_constant(self):
        b = compute_boundaries(5, 0.05, "pocock")
        assert b.z_critical.max() - b.z_critical.min() < 0.1

    def test_pocock_five_looks_matches_the_published_constant(self):
        # Pocock's tabulated two-sided constant for five equally spaced looks
        # at alpha 0.05 is 2.413. The Lan-DeMets spending version is not
        # identical but must average to it closely.
        b = compute_boundaries(5, 0.05, "pocock")
        assert b.z_critical.mean() == pytest.approx(2.413, abs=0.02)

    def test_every_boundary_is_stricter_than_the_fixed_horizon_value(self):
        for spending in SPENDING_FUNCTIONS:
            b = compute_boundaries(10, 0.05, spending)
            assert np.all(b.z_critical > Z_FIXED)

    def test_more_looks_means_a_stricter_final_boundary(self):
        for spending in SPENDING_FUNCTIONS:
            finals = [compute_boundaries(k, 0.05, spending).z_critical[-1]
                      for k in (2, 5, 10, 20)]
            assert np.all(np.diff(finals) > 0)

    def test_smaller_alpha_gives_stricter_boundaries(self):
        strict = compute_boundaries(5, 0.01, "pocock")
        loose = compute_boundaries(5, 0.05, "pocock")
        assert np.all(strict.z_critical > loose.z_critical)

    def test_unequal_information_times_are_accepted(self):
        times = np.array([0.2, 0.5, 0.75, 1.0])
        b = compute_boundaries(4, 0.05, "obrien_fleming", times)
        assert b.alpha_spent[-1] == pytest.approx(0.05, abs=1e-6)
        assert np.array_equal(b.information_times, times)

    def test_pvalue_thresholds_round_trip_to_the_z_values(self):
        b = compute_boundaries(5, 0.05, "pocock")
        back = stats.norm.ppf(1.0 - b.nominal_pvalue_threshold() / 2.0)
        assert np.allclose(back, b.z_critical, rtol=1e-9)

    @pytest.mark.parametrize("kwargs", [
        {"n_looks": 0}, {"n_looks": 5, "alpha": 0.0}, {"n_looks": 5, "alpha": 1.0},
        {"n_looks": 5, "spending": "nope"},
    ])
    def test_rejects_bad_arguments(self, kwargs):
        with pytest.raises(ValueError):
            compute_boundaries(**kwargs)

    def test_rejects_mismatched_information_times(self):
        with pytest.raises(ValueError):
            compute_boundaries(3, 0.05, "pocock", np.array([0.5, 1.0]))

    def test_rejects_non_increasing_information_times(self):
        with pytest.raises(ValueError):
            compute_boundaries(3, 0.05, "pocock", np.array([0.5, 0.4, 1.0]))


class TestBoundaryErrorControl:
    """The tests that actually matter: realised error rates under a true null."""

    @pytest.mark.parametrize("spending", sorted(SPENDING_FUNCTIONS))
    def test_realised_false_positive_rate_is_nominal(self, spending):
        n_looks, n_per_look = 20, 192
        s = bernoulli_look_stream(REPS_RATE, n_looks, n_per_look, 0.10, 0.0,
                                  seed=7001)
        z, _, _, _ = bernoulli_stats_by_look(s)
        b = compute_boundaries(n_looks, 0.05, spending)
        reject, _ = crossing_decisions(z, b)
        est = rate_estimate(int(np.count_nonzero(reject)), REPS_RATE)
        assert est.within(0.05, N_SE), f"{spending}: {est}"

    @pytest.mark.parametrize("spending", sorted(SPENDING_FUNCTIONS))
    def test_error_control_holds_with_only_five_looks(self, spending):
        n_looks, n_per_look = 5, 768
        s = bernoulli_look_stream(REPS_RATE, n_looks, n_per_look, 0.10, 0.0,
                                  seed=7002)
        z, _, _, _ = bernoulli_stats_by_look(s)
        reject, _ = crossing_decisions(z, compute_boundaries(n_looks, 0.05, spending))
        est = rate_estimate(int(np.count_nonzero(reject)), REPS_RATE)
        assert est.within(0.05, N_SE), f"{spending}: {est}"

    def test_naive_peeking_is_clearly_worse(self):
        # The control condition. If this ever came out at nominal, the study
        # would be measuring nothing.
        n_looks, n_per_look = 20, 192
        s = bernoulli_look_stream(REPS_RATE, n_looks, n_per_look, 0.10, 0.0,
                                  seed=7001)
        _, p, _, _ = bernoulli_stats_by_look(s)
        est = rate_estimate(int(np.count_nonzero((p < 0.05).any(axis=1))), REPS_RATE)
        assert est.rate > 0.05 + 20 * est.se

    def test_boundaries_have_power_against_a_real_effect(self):
        s = bernoulli_look_stream(REPS_RATE, 20, 192, 0.10, 0.02, seed=7003)
        z, _, _, _ = bernoulli_stats_by_look(s)
        reject, _ = crossing_decisions(z, compute_boundaries(20, 0.05,
                                                             "obrien_fleming"))
        est = rate_estimate(int(np.count_nonzero(reject)), REPS_RATE)
        assert est.rate > 0.70

    def test_boundaries_stop_early_on_a_real_effect(self):
        # The reason to use a sequential design at all.
        s = bernoulli_look_stream(5000, 20, 192, 0.10, 0.04, seed=7004)
        z, _, _, _ = bernoulli_stats_by_look(s)
        _, stop = crossing_decisions(z, compute_boundaries(20, 0.05, "pocock"))
        assert stop.mean() < 20

    def test_crossing_decisions_shape_validation(self):
        b = compute_boundaries(5, 0.05, "pocock")
        with pytest.raises(ValueError):
            crossing_decisions(np.zeros(5), b)
        with pytest.raises(ValueError):
            crossing_decisions(np.zeros((10, 4)), b)

    def test_non_crossing_replications_report_the_final_look(self):
        b = compute_boundaries(5, 0.05, "pocock")
        reject, stop = crossing_decisions(np.zeros((3, 5)), b)
        assert not reject.any()
        assert np.all(stop == 5)


class TestMsprt:
    def test_log_likelihood_ratio_is_zero_at_a_zero_estimate(self):
        lr = msprt_log_likelihood_ratio(np.array([0.0]), np.array([1e-4]), 0.02)
        # With no observed difference the mixture ratio is below one, since the
        # prior spreads mass over effects the data does not support.
        assert lr[0] < 0

    def test_log_likelihood_ratio_grows_with_the_estimate(self):
        v = np.full(5, 1e-5)
        lr = msprt_log_likelihood_ratio(np.array([0.0, 0.01, 0.02, 0.03, 0.04]), v, 0.02)
        assert np.all(np.diff(lr) > 0)

    def test_log_likelihood_ratio_is_symmetric_in_sign(self):
        v = np.array([1e-5])
        up = msprt_log_likelihood_ratio(np.array([0.02]), v, 0.02)
        down = msprt_log_likelihood_ratio(np.array([-0.02]), v, 0.02)
        assert up[0] == pytest.approx(down[0])

    def test_zero_variance_gives_a_ratio_of_one(self):
        lr = msprt_log_likelihood_ratio(np.array([0.5]), np.array([0.0]), 0.02)
        assert lr[0] == 0.0

    def test_closed_form_matches_numerical_integration(self):
        # The mixture integral was done by hand. Check it against quadrature.
        from scipy import integrate
        tau, v, d = 0.03, 4e-5, 0.025

        def integrand(delta):
            lr = np.exp(d * delta / v - delta ** 2 / (2 * v))
            return lr * stats.norm.pdf(delta, 0.0, tau)

        numeric, _ = integrate.quad(integrand, -1.0, 1.0, limit=400)
        closed = float(np.exp(msprt_log_likelihood_ratio(
            np.array([d]), np.array([v]), tau)[0]))
        assert closed == pytest.approx(numeric, rel=1e-6)

    def test_always_valid_pvalue_is_monotone_non_increasing(self):
        rng = np.random.default_rng(8)
        est = rng.normal(0, 0.01, (50, 20))
        var = np.full((50, 20), 1e-4)
        p = msprt_always_valid_pvalue(est, var, 0.02)
        assert np.all(np.diff(p, axis=1) <= 1e-15)

    def test_always_valid_pvalue_is_bounded_by_one(self):
        p = msprt_always_valid_pvalue(np.zeros((5, 5)), np.full((5, 5), 1e-4), 0.02)
        assert np.all(p <= 1.0) and np.all(p > 0.0)

    def test_realised_false_positive_rate_does_not_exceed_nominal(self):
        # The mSPRT guarantee is one-sided: the error rate is at most alpha.
        # Being below alpha is valid, so this asserts the bound, not equality.
        s = bernoulli_look_stream(REPS_RATE, 20, 192, 0.10, 0.0, seed=7005)
        _, _, est_arr, var = bernoulli_stats_by_look(s)
        reject, _ = msprt_decisions(est_arr, var, 0.02, 0.05)
        e = rate_estimate(int(np.count_nonzero(reject)), REPS_RATE)
        assert e.rate <= 0.05 + N_SE * e.se

    @pytest.mark.parametrize("tau", [0.005, 0.02, 0.08])
    def test_error_control_holds_for_every_prior_width(self, tau):
        # Validity must not depend on tuning tau correctly. A mis-set tau is
        # allowed to cost power but never validity.
        s = bernoulli_look_stream(REPS_RATE, 20, 192, 0.10, 0.0, seed=7006)
        _, _, est_arr, var = bernoulli_stats_by_look(s)
        reject, _ = msprt_decisions(est_arr, var, tau, 0.05)
        e = rate_estimate(int(np.count_nonzero(reject)), REPS_RATE)
        assert e.rate <= 0.05 + N_SE * e.se

    def test_error_control_holds_under_very_frequent_looking(self):
        # The anytime-valid claim is about looking at every single user, so
        # check a much denser schedule than the headline study uses.
        s = bernoulli_look_stream(10_000, 100, 40, 0.10, 0.0, seed=7007)
        _, _, est_arr, var = bernoulli_stats_by_look(s)
        reject, _ = msprt_decisions(est_arr, var, 0.02, 0.05)
        e = rate_estimate(int(np.count_nonzero(reject)), 10_000)
        assert e.rate <= 0.05 + N_SE * e.se

    def test_has_power_against_a_large_effect(self):
        s = bernoulli_look_stream(5000, 20, 192, 0.10, 0.05, seed=7008)
        _, _, est_arr, var = bernoulli_stats_by_look(s)
        reject, _ = msprt_decisions(est_arr, var, 0.05, 0.05)
        e = rate_estimate(int(np.count_nonzero(reject)), 5000)
        assert e.rate > 0.80

    def test_rejects_a_non_positive_tau(self):
        with pytest.raises(ValueError):
            msprt_log_likelihood_ratio(np.array([0.0]), np.array([1e-4]), 0.0)

    def test_rejects_a_negative_variance(self):
        with pytest.raises(ValueError):
            msprt_log_likelihood_ratio(np.array([0.0]), np.array([-1.0]), 0.02)


class TestConfidenceSequence:
    def test_interval_is_centred_on_the_estimate(self):
        lo, hi = msprt_confidence_sequence(np.array([0.03]), np.array([1e-5]), 0.02)
        assert (lo[0] + hi[0]) / 2 == pytest.approx(0.03)

    def test_is_wider_than_the_fixed_horizon_interval(self):
        var = np.array([1e-5, 1e-6, 1e-7])
        lo, hi = msprt_confidence_sequence(np.zeros(3), var, 0.02, 0.05)
        assert np.all((hi - lo) / 2 > Z_FIXED * np.sqrt(var))

    def test_narrows_as_the_sample_grows(self):
        var = 2 * 0.1 * 0.9 / np.array([200.0, 2000.0, 20000.0, 200000.0])
        lo, hi = msprt_confidence_sequence(np.zeros(4), var, 0.02, 0.05)
        assert np.all(np.diff(hi - lo) < 0)

    def test_agrees_with_the_test_it_inverts(self):
        # The interval must exclude zero exactly when the mSPRT rejects the
        # null of zero effect. If these ever disagree, one of them is wrong.
        rng = np.random.default_rng(9)
        est = rng.normal(0, 0.02, 400)
        var = np.full(400, 2e-5)
        lo, hi = msprt_confidence_sequence(est, var, 0.02, 0.05)
        excludes_zero = (lo > 0) | (hi < 0)
        log_lr = msprt_log_likelihood_ratio(est, var, 0.02, 0.0)
        rejects = np.exp(log_lr) >= 1.0 / 0.05
        assert np.array_equal(excludes_zero, rejects)

    def test_zero_variance_gives_an_infinite_interval(self):
        lo, hi = msprt_confidence_sequence(np.array([0.0]), np.array([0.0]), 0.02)
        assert np.isinf(hi[0]) and np.isinf(lo[0])

    def test_coverage_under_the_null_holds_simultaneously(self):
        # The guarantee is simultaneous: the probability that the interval ever
        # excludes the truth, at any look, is at most alpha.
        s = bernoulli_look_stream(REPS_RATE, 20, 192, 0.10, 0.0, seed=7009)
        _, _, est_arr, var = bernoulli_stats_by_look(s)
        lo, hi = msprt_confidence_sequence(est_arr, var, 0.02, 0.05)
        ever_missed = ((lo > 0.0) | (hi < 0.0)).any(axis=1)
        e = rate_estimate(int(np.count_nonzero(ever_missed)), REPS_RATE)
        assert e.rate <= 0.05 + N_SE * e.se

    def test_coverage_holds_for_a_non_zero_true_effect(self):
        true_effect = 0.02
        s = bernoulli_look_stream(REPS_RATE, 20, 192, 0.10, true_effect, seed=7010)
        _, _, est_arr, var = bernoulli_stats_by_look(s)
        lo, hi = msprt_confidence_sequence(est_arr, var, 0.02, 0.05)
        ever_missed = ((lo > true_effect) | (hi < true_effect)).any(axis=1)
        e = rate_estimate(int(np.count_nonzero(ever_missed)), REPS_RATE)
        assert e.rate <= 0.05 + N_SE * e.se

    @pytest.mark.parametrize("bad", [{"tau": 0.0}, {"alpha": 0.0}, {"alpha": 1.0}])
    def test_rejects_bad_arguments(self, bad):
        kwargs = {"tau": 0.02, "alpha": 0.05, **bad}
        with pytest.raises(ValueError):
            msprt_confidence_sequence(np.array([0.0]), np.array([1e-5]), **kwargs)
