"""Tests for the sample ratio mismatch check and the assignment bug demo.

Two requirements, and both matter. The check has to fire when traffic really is
skewed, or it is useless. It also has to stay quiet when traffic is fine, or it
gets ignored, which is worse than useless.
"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import N_SE

from abtest.mc import rate_estimate
from abtest.simulate import make_rng
from abtest.srm import (AssignmentBugConfig, simulate_assignment_bug,
                        simulate_assignment_bug_many, srm_check, srm_check_many)

REPS_CALIBRATION = 200_000


class TestSrmCheck:
    def test_perfectly_balanced_traffic_gives_a_pvalue_of_one(self):
        r = srm_check(50_000, 50_000)
        assert r.chi2 == pytest.approx(0.0)
        assert r.pvalue == pytest.approx(1.0)
        assert not r.mismatch

    def test_a_blatant_skew_is_detected(self):
        r = srm_check(45_000, 55_000)
        assert r.mismatch
        assert r.pvalue < 1e-50

    def test_observed_ratio_is_the_control_share(self):
        r = srm_check(30, 70)
        assert r.observed_ratio == pytest.approx(0.30)

    def test_chi_square_equals_the_squared_z_statistic(self):
        # No continuity correction is applied, so this identity must hold
        # exactly. It is the cheapest possible check that the statistic is
        # the one claimed in the docstring.
        n_c, n_t = 49_000, 51_000
        total = n_c + n_t
        z = (n_c - total * 0.5) / np.sqrt(total * 0.25)
        assert srm_check(n_c, n_t).chi2 == pytest.approx(z ** 2)

    def test_a_small_sample_cannot_detect_a_small_skew(self):
        # 52/48 on 100 users is not evidence of anything. A check that fired
        # here would be reporting noise.
        assert not srm_check(48, 52).mismatch

    def test_the_same_skew_is_detected_at_a_larger_sample(self):
        assert srm_check(48_000, 52_000).mismatch

    def test_an_unequal_intended_split_is_respected(self):
        # A deliberate 90/10 holdout is not a mismatch when 90/10 is intended.
        assert not srm_check(90_000, 10_000, expected_ratio=0.9).mismatch
        # But it is a mismatch against a 50/50 expectation.
        assert srm_check(90_000, 10_000, expected_ratio=0.5).mismatch

    def test_threshold_controls_sensitivity(self):
        # Take the p-value the check actually produces, then bracket it. Picking
        # counts and guessing which side of 0.05 they land on is how the first
        # version of this test got it wrong: 49700 vs 50300 gives p = 0.0578,
        # which is above 0.05, so the "loose" threshold did not fire either.
        n_c, n_t = 49_600, 50_400
        p = srm_check(n_c, n_t).pvalue
        assert 1e-6 < p < 0.05, f"test case is no longer borderline: p={p}"
        assert srm_check(n_c, n_t, threshold=p * 2).mismatch
        assert not srm_check(n_c, n_t, threshold=p / 2).mismatch

    def test_summary_mentions_detection(self):
        assert "SRM DETECTED" in srm_check(45_000, 55_000).summary()
        assert "fine" in srm_check(50_000, 50_000).summary()

    def test_single_user_does_not_raise(self):
        assert np.isfinite(srm_check(1, 0).pvalue)

    @pytest.mark.parametrize("args,kwargs", [
        ((0, 0), {}),
        ((-1, 10), {}),
        ((10, 10), {"expected_ratio": 0.0}),
        ((10, 10), {"expected_ratio": 1.0}),
        ((10, 10), {"threshold": 0.0}),
        ((10, 10), {"threshold": 1.0}),
    ])
    def test_rejects_bad_arguments(self, args, kwargs):
        with pytest.raises(ValueError):
            srm_check(*args, **kwargs)


class TestSrmCalibration:
    """The check must fire at its stated threshold on genuinely fair traffic."""

    @pytest.mark.parametrize("threshold", [0.05, 0.01, 0.001])
    def test_false_alarm_rate_equals_the_threshold(self, threshold,
                                                   srm_fair_counts):
        n_c, n_t, _ = srm_fair_counts
        _, flags = srm_check_many(n_c, n_t, 0.5, threshold)
        est = rate_estimate(int(np.count_nonzero(flags)), n_c.size)
        assert est.within(threshold, N_SE), f"threshold {threshold}: {est}"

    def test_vectorised_check_matches_the_scalar_check(self):
        n_c = np.array([50_000, 49_000, 45_000, 50_500])
        n_t = 100_000 - n_c
        pvals, flags = srm_check_many(n_c, n_t, 0.5, 0.001)
        for i in range(n_c.size):
            one = srm_check(int(n_c[i]), int(n_t[i]), 0.5, 0.001)
            assert pvals[i] == pytest.approx(one.pvalue)
            assert bool(flags[i]) == one.mismatch

    def test_detection_rate_rises_with_the_skew(self):
        rng = make_rng(4321)
        rates = []
        for share in (0.500, 0.502, 0.505, 0.510, 0.520):
            n_c = rng.binomial(100_000, share, size=20_000)
            _, flags = srm_check_many(n_c, 100_000 - n_c, 0.5, 0.001)
            rates.append(np.mean(flags))
        assert np.all(np.diff(rates) > 0)

    def test_a_two_percent_skew_is_always_caught_at_this_volume(self):
        rng = make_rng(5555)
        n_c = rng.binomial(100_000, 0.52, size=5000)
        _, flags = srm_check_many(n_c, 100_000 - n_c, 0.5, 0.001)
        assert np.all(flags)

    def test_rejects_an_empty_experiment(self):
        with pytest.raises(ValueError):
            srm_check_many(np.array([0]), np.array([0]))


class TestAssignmentBug:
    def test_the_bug_manufactures_a_significant_effect_from_nothing(self):
        cfg = AssignmentBugConfig(n_users=200_000, true_effect=0.0)
        r = simulate_assignment_bug(cfg, seed=20261006)
        assert r["config"]["true_effect"] == 0.0
        assert r["naive_significant"]
        assert r["naive_pvalue"] < 1e-20
        assert r["naive_diff"] > 0.02

    def test_the_srm_check_catches_it(self):
        r = simulate_assignment_bug(AssignmentBugConfig(n_users=200_000),
                                    seed=20261006)
        assert r["srm_detected"]
        assert r["srm_pvalue"] < 1e-10

    def test_the_arms_really_are_unbalanced(self):
        r = simulate_assignment_bug(AssignmentBugConfig(n_users=200_000),
                                    seed=20261006)
        assert r["n_treatment"] > r["n_control"]
        assert abs(r["srm_observed_ratio"] - 0.455) < 0.01

    def test_the_fake_lift_is_a_composition_shift(self):
        # The mechanism, stated as a test: treatment holds more high-intent
        # users, and those users were always going to convert more.
        r = simulate_assignment_bug(AssignmentBugConfig(n_users=200_000),
                                    seed=20261006)
        assert r["high_intent_share_treatment"] > r["high_intent_share_control"] + 0.10

    def test_within_stratum_there_is_no_effect(self):
        # The proof. Condition on user type and the difference vanishes,
        # because no effect was ever put in.
        r = simulate_assignment_bug(AssignmentBugConfig(n_users=400_000),
                                    seed=20261006)
        for label, st in r["strata"].items():
            assert st["pvalue"] > 0.01, f"{label} showed an effect that was never added"

    def test_a_balanced_assignment_produces_no_fake_effect(self):
        cfg = AssignmentBugConfig(n_users=200_000, treatment_prob_high=0.5,
                                  treatment_prob_low=0.5)
        r = simulate_assignment_bug(cfg, seed=20261006)
        assert not r["srm_detected"]
        assert abs(r["naive_diff"]) < 0.005

    def test_a_real_effect_is_measured_correctly_when_assignment_is_fair(self):
        # The control condition for the whole demonstration: with fair
        # assignment the estimate recovers the effect that was added.
        cfg = AssignmentBugConfig(n_users=400_000, treatment_prob_high=0.5,
                                  treatment_prob_low=0.5, true_effect=0.02)
        r = simulate_assignment_bug(cfg, seed=20261006)
        assert not r["srm_detected"]
        assert abs(r["naive_diff"] - 0.02) < 0.005

    def test_reproducible_for_a_fixed_seed(self):
        a = simulate_assignment_bug(AssignmentBugConfig(n_users=50_000), seed=5)
        b = simulate_assignment_bug(AssignmentBugConfig(n_users=50_000), seed=5)
        assert a["naive_pvalue"] == b["naive_pvalue"]
        assert a["n_control"] == b["n_control"]

    def test_differs_across_seeds(self):
        a = simulate_assignment_bug(AssignmentBugConfig(n_users=50_000), seed=5)
        b = simulate_assignment_bug(AssignmentBugConfig(n_users=50_000), seed=6)
        assert a["n_control"] != b["n_control"]

    def test_rejects_a_degenerate_population(self):
        with pytest.raises(ValueError):
            simulate_assignment_bug(AssignmentBugConfig(n_users=1), seed=1)

    def test_many_replications_report_both_rates(self):
        cfg = AssignmentBugConfig(n_users=20_000)
        res = simulate_assignment_bug_many(30, cfg, seed=9)
        assert res["buggy"]["significant"].size == 30
        # The blatant bug at this volume should fire essentially every time,
        # and the SRM check should catch essentially every one.
        assert res["buggy"]["significant"].mean() > 0.9
        assert res["buggy"]["srm_flagged"].mean() > 0.9
        # Healthy traffic: the SRM check must stay quiet.
        assert res["healthy"]["srm_flagged"].mean() == 0.0
        assert abs(res["healthy"]["mean_ratio"] - 0.5) < 0.01
