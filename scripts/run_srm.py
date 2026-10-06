"""Sample ratio mismatch: catch a broken experiment before you trust it.

Four things are measured.

1. One worked example of an assignment bug, in detail. No true effect, and the
   naive test reports a large significant lift. The SRM check catches it.
2. Calibration of the SRM check itself. Under a genuinely fair coin the check
   must fire at its threshold and no more often, or it is just an alarm that
   cries wolf.
3. Detection power of the SRM check against the size of the skew, so we can say
   how small a mismatch it can find at a given traffic volume.
4. Rates over many replications for a blatant bug and a subtle one, against a
   healthy control scenario.

The subtle bug is the interesting case. A large skew produces a large fake
effect and anyone would notice the ratio. A small skew produces a small fake
effect that looks exactly like the modest win teams hope for, and the only thing
that distinguishes it from a real win is the ratio check.

Writes results/srm.json.

Run: python scripts/run_srm.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from abtest import config as cfg
from abtest import resultstore
from abtest.mc import rate_estimate
from abtest.simulate import make_rng
from abtest.srm import (AssignmentBugConfig, simulate_assignment_bug,
                        simulate_assignment_bug_many, srm_check, srm_check_many)

N_USERS_HEADLINE = 200_000
N_USERS_RATES = 100_000
N_REPS_RATES = 300
N_REPS_CALIBRATION = 200_000


def log(message: str, started: float) -> None:
    print(f"[{time.time() - started:6.1f}s] {message}", flush=True)


def main() -> int:
    t0 = time.time()
    payload = {}

    log("worked example: an assignment bug with no true effect ...", t0)
    cfg_bug = AssignmentBugConfig(n_users=N_USERS_HEADLINE)
    demo = simulate_assignment_bug(cfg_bug, seed=cfg.SEEDS["srm_demo"])
    payload["headline_demo"] = demo
    log(f"  true effect: {cfg_bug.true_effect} (exactly zero by construction)", t0)
    log(f"  arm sizes: {demo['n_control']} control, {demo['n_treatment']} "
        f"treatment ({demo['srm_observed_ratio']:.4f} control share)", t0)
    log(f"  conversion: {demo['rate_control']:.4f} control vs "
        f"{demo['rate_treatment']:.4f} treatment", t0)
    log(f"  naive test says: {demo['naive_diff'] * 100:+.3f} pp, z={demo['naive_z']:.1f}, "
        f"p={demo['naive_pvalue']:.2e} -> "
        f"{'SIGNIFICANT' if demo['naive_significant'] else 'not significant'}", t0)
    log(f"  high-intent share: {demo['high_intent_share_control']:.4f} control vs "
        f"{demo['high_intent_share_treatment']:.4f} treatment "
        f"(the composition shift that produced the fake lift)", t0)
    log(f"  {demo['srm_summary']}", t0)
    for label, st in demo["strata"].items():
        log(f"  within {label}: {st['diff'] * 100:+.4f} pp, p={st['pvalue']:.3f} "
            f"(no effect, as built)", t0)
    resultstore.save("srm", payload)

    log(f"calibrating the SRM check on genuinely fair traffic, "
        f"{N_REPS_CALIBRATION} reps ...", t0)
    rng = make_rng(cfg.SEEDS["srm_rates"])
    n_c = rng.binomial(N_USERS_RATES, 0.5, size=N_REPS_CALIBRATION)
    n_t = N_USERS_RATES - n_c
    calib = []
    for thr in (0.05, 0.01, 0.001):
        _, flags = srm_check_many(n_c, n_t, 0.5, thr)
        est = rate_estimate(int(np.count_nonzero(flags)), N_REPS_CALIBRATION)
        gap = (est.rate - thr) / est.se if est.se > 0 else 0.0
        calib.append({"threshold": thr, "false_alarm_rate": est.rate,
                      "se": est.se, "ci_low": est.ci_low, "ci_high": est.ci_high,
                      "gap_in_se": gap})
        log(f"  threshold {thr:<6}: false alarm rate {est.rate:.5f} +/- "
            f"{est.se:.5f} ({gap:+.1f} SE from {thr})", t0)
    payload["calibration"] = calib
    resultstore.save("srm", payload)

    log("detection power of the SRM check against the size of the skew ...", t0)
    power_rows = []
    for true_share in (0.500, 0.501, 0.502, 0.505, 0.510, 0.520, 0.550):
        nc = rng.binomial(N_USERS_RATES, true_share, size=50_000)
        _, flags = srm_check_many(nc, N_USERS_RATES - nc, 0.5, cfg.SRM_THRESHOLD)
        est = rate_estimate(int(np.count_nonzero(flags)), 50_000)
        power_rows.append({"true_control_share": true_share,
                           "detection_rate": est.rate, "se": est.se,
                           "n_users": N_USERS_RATES,
                           "threshold": cfg.SRM_THRESHOLD})
        log(f"  true split {true_share:.3f}/{1 - true_share:.3f}: detected "
            f"{est.rate:.4f} +/- {est.se:.4f} of the time", t0)
    payload["detection_power"] = power_rows
    resultstore.save("srm", payload)

    log(f"rates over {N_REPS_RATES} replications: blatant bug, subtle bug, healthy ...", t0)
    scenarios = {
        "blatant_bug": AssignmentBugConfig(n_users=N_USERS_RATES,
                                          treatment_prob_high=0.65),
        "subtle_bug": AssignmentBugConfig(n_users=N_USERS_RATES,
                                         treatment_prob_high=0.53),
    }
    rate_results = {}
    for name, bug_cfg in scenarios.items():
        res = simulate_assignment_bug_many(N_REPS_RATES, bug_cfg,
                                           seed=cfg.SEEDS["srm_rates"] + len(name))
        for arm in ("buggy", "healthy"):
            sig = rate_estimate(int(np.count_nonzero(res[arm]["significant"])),
                                N_REPS_RATES)
            srm = rate_estimate(int(np.count_nonzero(res[arm]["srm_flagged"])),
                                N_REPS_RATES)
            key = f"{name}__{arm}" if arm == "buggy" else f"healthy_for_{name}"
            rate_results[key] = {
                "false_positive_rate": sig.rate, "fpr_se": sig.se,
                "srm_detection_rate": srm.rate, "srm_se": srm.se,
                "mean_control_share": res[arm]["mean_ratio"],
                "mean_measured_effect": res[arm]["mean_diff"],
                "n_reps": N_REPS_RATES, "n_users": bug_cfg.n_users,
                "treatment_prob_high": (bug_cfg.treatment_prob_high
                                        if arm == "buggy" else 0.5),
            }
            log(f"  {key:26s} split={res[arm]['mean_ratio']:.4f} "
                f"fake effect={res[arm]['mean_diff'] * 100:+.3f}pp  "
                f"test fires {sig.rate:.4f} +/- {sig.se:.4f}  "
                f"SRM fires {srm.rate:.4f} +/- {srm.se:.4f}", t0)
    payload["rates"] = rate_results

    path = resultstore.save("srm", payload)
    log(f"wrote {path}", t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
