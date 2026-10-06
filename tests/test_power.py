"""Tests for power and sample size.

The central test is that analytical power equals simulated power. Everything
else in the module is supporting detail.

Tolerance note. Agreement is asserted to within N_SE Monte Carlo standard
errors plus APPROXIMATION_SLACK. The slack is needed because the formula is a
continuous normal approximation to a test on discrete counts, and those are not
the same thing. The size of the gap was measured, not guessed: at 400000
replications the analytical power sat 0.0009 below the simulated power at two
separate design points, consistently. APPROXIMATION_SLACK is 0.003, which is
that measurement with room to spare.
"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import APPROXIMATION_SLACK, N_SE, REPS_RATE

from abtest.mc import rate_estimate
from abtest.power import (analytical_power, mde_curve, minimum_detectable_effect,
                          sample_size_two_proportions, simulated_power)

DESIGNS = [
    (0.10, 0.02), (0.05, 0.01), (0.30, 0.05), (0.50, 0.03), (0.02, 0.005),
    (0.80, 0.03),
]


class TestSampleSize:
    def test_design_point_matches_the_hand_computed_value(self):
        # Worked by hand: z=1.95996, z_beta=0.84162, pooled sd=0.44249,
        # alternative sd=0.44227, effect 0.02 gives n = 3840.3, so 3841.
        plan = sample_size_two_proportions(0.10, 0.02, 0.05, 0.80)
        assert plan.n_per_arm == 3841

    def test_total_is_twice_the_per_arm_size(self):
        plan = sample_size_two_proportions(0.10, 0.02)
        assert plan.n_total == 2 * plan.n_per_arm

    def test_achieved_power_meets_the_request(self):
        for p_c, eff in DESIGNS:
            for target in (0.70, 0.80, 0.90):
                plan = sample_size_two_proportions(p_c, eff, 0.05, target)
                assert plan.achieved_power >= target

    def test_rounding_up_never_overshoots_by_a_whole_user(self):
        # The ceiling should be the smallest integer that works, so one fewer
        # user must fall short of the target.
        for p_c, eff in DESIGNS:
            plan = sample_size_two_proportions(p_c, eff, 0.05, 0.80)
            assert analytical_power(plan.n_per_arm - 1, p_c, eff, 0.05) < 0.80

    def test_smaller_effects_need_more_sample(self):
        sizes = [sample_size_two_proportions(0.10, e).n_per_arm
                 for e in (0.05, 0.04, 0.03, 0.02, 0.01)]
        assert np.all(np.diff(sizes) > 0)

    def test_higher_power_needs_more_sample(self):
        sizes = [sample_size_two_proportions(0.10, 0.02, 0.05, p).n_per_arm
                 for p in (0.60, 0.70, 0.80, 0.90, 0.95)]
        assert np.all(np.diff(sizes) > 0)

    def test_smaller_alpha_needs_more_sample(self):
        sizes = [sample_size_two_proportions(0.10, 0.02, a, 0.80).n_per_arm
                 for a in (0.10, 0.05, 0.01)]
        assert np.all(np.diff(sizes) > 0)

    def test_scales_as_one_over_effect_squared(self):
        # Halving the effect should roughly quadruple the sample size. Not
        # exactly, because the pooled variance also shifts with the effect.
        small = sample_size_two_proportions(0.10, 0.01).n_per_arm
        big = sample_size_two_proportions(0.10, 0.02).n_per_arm
        assert 3.7 < small / big < 4.3

    def test_negative_effect_gives_the_same_size_as_positive(self):
        # Two-sided test, so only the magnitude should matter, up to the small
        # asymmetry from the treatment rate differing.
        up = sample_size_two_proportions(0.50, 0.03).n_per_arm
        down = sample_size_two_proportions(0.50, -0.03).n_per_arm
        assert up == down

    @pytest.mark.parametrize("kwargs", [
        {"p_control": 0.0, "absolute_effect": 0.02},
        {"p_control": 1.0, "absolute_effect": 0.02},
        {"p_control": 0.10, "absolute_effect": 0.0},
        {"p_control": 0.95, "absolute_effect": 0.10},
        {"p_control": 0.10, "absolute_effect": 0.02, "alpha": 0.0},
        {"p_control": 0.10, "absolute_effect": 0.02, "power": 1.0},
    ])
    def test_rejects_bad_arguments(self, kwargs):
        with pytest.raises(ValueError):
            sample_size_two_proportions(**kwargs)


class TestAnalyticalPower:
    def test_zero_effect_gives_exactly_alpha(self):
        # A two-sided test with no effect rejects at exactly alpha. If this
        # returned zero, the whole power curve would be wrong near the origin.
        for alpha in (0.01, 0.05, 0.10):
            assert analytical_power(5000, 0.10, 0.0, alpha) == pytest.approx(
                alpha, rel=1e-9)

    def test_increases_with_the_effect(self):
        powers = [analytical_power(3841, 0.10, e) for e in np.linspace(0, 0.06, 20)]
        assert np.all(np.diff(powers) > 0)

    def test_increases_with_the_sample_size(self):
        powers = [analytical_power(n, 0.10, 0.02) for n in (500, 1000, 2000, 8000)]
        assert np.all(np.diff(powers) > 0)

    def test_saturates_at_one_for_a_huge_effect(self):
        assert analytical_power(100_000, 0.10, 0.20) == pytest.approx(1.0, abs=1e-9)

    def test_is_symmetric_in_the_sign_at_a_half_baseline(self):
        # At p = 0.5 the variance is the same either way, so power must match.
        up = analytical_power(3000, 0.50, 0.03)
        down = analytical_power(3000, 0.50, -0.03)
        assert up == pytest.approx(down, rel=1e-9)

    def test_round_trips_with_the_sample_size_formula(self):
        # The achieved power is bracketed exactly, with no chosen tolerance.
        # It must reach the target, and it cannot exceed it by more than the
        # power that one extra user buys, because n was the ceiling of the
        # real-valued solution. A tolerance picked by hand here would either
        # be loose enough to hide a bug or tight enough to fail on the
        # smallest design in the list, where one user is worth the most.
        for p_c, eff in DESIGNS:
            plan = sample_size_two_proportions(p_c, eff, 0.05, 0.80)
            achieved = analytical_power(plan.n_per_arm, p_c, eff, 0.05)
            one_user = achieved - analytical_power(plan.n_per_arm - 1, p_c, eff,
                                                   0.05)
            assert 0.80 <= achieved <= 0.80 + one_user

    def test_rejects_a_zero_sample_size(self):
        with pytest.raises(ValueError):
            analytical_power(0, 0.10, 0.02)


class TestPowerMatchesSimulation:
    @pytest.mark.parametrize("p_control,effect,n_per_arm", [
        (0.10, 0.02, 3841),
        (0.10, 0.05, 1000),
        (0.10, 0.00, 3841),
        (0.50, 0.02, 3841),
        (0.80, 0.03, 1000),
        (0.02, 0.005, 12000),
        (0.10, -0.02, 3841),
        (0.30, 0.04, 2000),
    ])
    def test_analytical_power_matches_simulated_power(self, p_control, effect,
                                                      n_per_arm):
        analytic = analytical_power(n_per_arm, p_control, effect, 0.05)
        k, reps = simulated_power(n_per_arm, p_control, effect, 0.05, REPS_RATE,
                                  seed=int(abs(effect) * 1e5) + n_per_arm)
        est = rate_estimate(k, reps)
        tol = N_SE * est.se + APPROXIMATION_SLACK
        assert abs(est.rate - analytic) <= tol, (
            f"analytic {analytic:.5f} vs simulated {est} (tolerance {tol:.5f})")

    @pytest.mark.parametrize("target", [0.70, 0.80, 0.90])
    def test_a_test_sized_for_a_target_achieves_it(self, target):
        # The check that matters for planning a real experiment.
        p_c, eff = 0.10, 0.02
        plan = sample_size_two_proportions(p_c, eff, 0.05, target)
        k, reps = simulated_power(plan.n_per_arm, p_c, eff, 0.05, REPS_RATE,
                                  seed=4200 + int(target * 100))
        est = rate_estimate(k, reps)
        tol = N_SE * est.se + APPROXIMATION_SLACK
        assert abs(est.rate - plan.achieved_power) <= tol

    def test_simulated_power_at_zero_effect_is_alpha(self):
        k, reps = simulated_power(3841, 0.10, 0.0, 0.05, REPS_RATE, seed=4321)
        est = rate_estimate(k, reps)
        assert est.within(0.05, N_SE)

    def test_simulated_power_is_reproducible(self):
        a = simulated_power(1000, 0.10, 0.02, 0.05, 5000, seed=1)
        b = simulated_power(1000, 0.10, 0.02, 0.05, 5000, seed=1)
        assert a == b

    def test_simulated_power_differs_across_seeds(self):
        a = simulated_power(1000, 0.10, 0.02, 0.05, 5000, seed=1)
        b = simulated_power(1000, 0.10, 0.02, 0.05, 5000, seed=2)
        assert a != b


class TestMinimumDetectableEffect:
    def test_inverts_the_power_calculation(self):
        for n in (500, 1000, 3841, 20000):
            mde = minimum_detectable_effect(n, 0.10, 0.05, 0.80)
            assert analytical_power(n, 0.10, mde, 0.05) == pytest.approx(0.80,
                                                                         abs=1e-6)

    def test_matches_the_design_point(self):
        # The design was sized for a 2 point effect at n=3841, so the minimum
        # detectable effect at that n must come back as 2 points.
        assert minimum_detectable_effect(3841, 0.10, 0.05, 0.80) == \
            pytest.approx(0.02, abs=1e-4)

    def test_decreases_with_the_sample_size(self):
        mdes = mde_curve([250, 500, 1000, 5000, 20000, 60000], 0.10)
        assert np.all(np.diff(mdes) < 0)

    def test_scales_like_one_over_root_n(self):
        # Doubling n should shrink the minimum detectable effect by about
        # sqrt(2). Checked in the large-n regime, where the effect is small
        # enough that the pooled variance barely moves.
        a = minimum_detectable_effect(20000, 0.10)
        b = minimum_detectable_effect(40000, 0.10)
        assert a / b == pytest.approx(np.sqrt(2.0), rel=0.02)

    def test_higher_power_demands_a_larger_effect(self):
        mdes = [minimum_detectable_effect(3841, 0.10, 0.05, p)
                for p in (0.60, 0.70, 0.80, 0.90)]
        assert np.all(np.diff(mdes) > 0)

    def test_curve_has_one_entry_per_size(self):
        sizes = [100, 200, 400]
        assert mde_curve(sizes, 0.10).shape == (3,)

    def test_tiny_sample_cannot_detect_anything_and_says_so(self):
        # At n = 1 no effect reaches 80 percent power, since the largest
        # possible effect is bounded by the rates. Returning nan is the honest
        # answer, rather than silently clipping to the boundary.
        assert np.isnan(minimum_detectable_effect(1, 0.10, 0.05, 0.80))

    def test_rejects_bad_arguments(self):
        with pytest.raises(ValueError):
            minimum_detectable_effect(0, 0.10)
        with pytest.raises(ValueError):
            minimum_detectable_effect(1000, 0.10, 0.05, 1.0)
        with pytest.raises(ValueError):
            minimum_detectable_effect(1000, 1.0, 0.05, 0.80)
