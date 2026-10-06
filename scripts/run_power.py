"""Check every analytical power and sample size number against simulation.

An analytical formula that has never been simulated is a guess with good
typography. Each row below computes power from the closed form, then simulates
the same design and reports the gap in units of the Monte Carlo standard error.
A gap inside roughly 3 standard errors means the formula and the simulator agree;
anything larger is a bug in one of them.

Writes results/power.json.

Run: python scripts/run_power.py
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
from abtest.power import (analytical_power, mde_curve, minimum_detectable_effect,
                          sample_size_two_proportions, simulated_power)

# Deliberately spread across the awkward regions: a tiny baseline rate where the
# normal approximation is weakest, a rate near one half where variance is
# largest, a zero effect where power must equal alpha, and a large effect where
# power must saturate.
CASES = [
    {"p_control": 0.10, "effect": 0.02, "label": "design point"},
    {"p_control": 0.10, "effect": 0.00, "label": "zero effect, power must equal alpha"},
    {"p_control": 0.10, "effect": 0.05, "label": "large effect"},
    {"p_control": 0.02, "effect": 0.005, "label": "low baseline rate"},
    {"p_control": 0.50, "effect": 0.02, "label": "maximum variance baseline"},
    {"p_control": 0.80, "effect": 0.03, "label": "high baseline rate"},
    {"p_control": 0.10, "effect": -0.02, "label": "negative effect, two-sided"},
]


def log(message: str, started: float) -> None:
    print(f"[{time.time() - started:6.1f}s] {message}", flush=True)


def main() -> int:
    t0 = time.time()
    alpha = cfg.ALPHA
    payload = {"design": {"alpha": alpha, "target_power": cfg.TARGET_POWER,
                          "n_reps": cfg.N_REPS}}

    log("sample size at the design point ...", t0)
    plan = sample_size_two_proportions(cfg.P_CONTROL, cfg.MDE_ABSOLUTE, alpha,
                                       cfg.TARGET_POWER)
    payload["plan"] = {
        "n_per_arm": plan.n_per_arm, "n_total": plan.n_total,
        "p_control": plan.p_control, "p_treatment": plan.p_treatment,
        "absolute_effect": plan.absolute_effect, "alpha": plan.alpha,
        "requested_power": plan.power, "achieved_power": plan.achieved_power,
    }
    log(f"  n={plan.n_per_arm}/arm, analytical power at that n = "
        f"{plan.achieved_power:.6f} (requested {plan.power})", t0)

    log("validating analytical power against simulation ...", t0)
    rows = []
    for i, case in enumerate(CASES):
        n = 3841 if abs(case["effect"]) < 0.03 else 1000
        if case["p_control"] == 0.02:
            n = 12000
        analytic = analytical_power(n, case["p_control"], case["effect"], alpha)
        k, reps = simulated_power(n, case["p_control"], case["effect"], alpha,
                                  cfg.N_REPS, seed=cfg.SEEDS["power_validation"] + i)
        est = rate_estimate(k, reps)
        gap_se = (est.rate - analytic) / est.se if est.se > 0 else 0.0
        rows.append({**case, "n_per_arm": n, "analytical_power": analytic,
                     "simulated_power": est.rate, "se": est.se,
                     "ci_low": est.ci_low, "ci_high": est.ci_high,
                     "gap_in_se": gap_se, "agrees": bool(abs(gap_se) <= 3.0)})
        log(f"  {'OK ' if abs(gap_se) <= 3 else 'OFF'} p={case['p_control']:.2f} "
            f"eff={case['effect']:+.3f} n={n:5d}: analytic={analytic:.4f} "
            f"simulated={est.rate:.4f} +/- {est.se:.4f} ({gap_se:+.2f} SE) "
            f"[{case['label']}]", t0)
    payload["power_validation"] = rows
    resultstore.save("power", payload)

    log("validating the sample size formula by round trip ...", t0)
    # Size a test for 80 percent power, simulate it, and confirm the simulated
    # power really is 80 percent. This is the check that matters for anyone
    # planning a real experiment off these numbers.
    size_rows = []
    for p_c, eff in ((0.10, 0.02), (0.05, 0.01), (0.30, 0.05), (0.50, 0.03)):
        for target in (0.70, 0.80, 0.90):
            pl = sample_size_two_proportions(p_c, eff, alpha, target)
            k, reps = simulated_power(pl.n_per_arm, p_c, eff, alpha, cfg.N_REPS,
                                      seed=cfg.SEEDS["power_validation"]
                                      + int(p_c * 1000) + int(target * 100))
            est = rate_estimate(k, reps)
            # Two different comparisons, and only the second one tests the code.
            # The sample size formula rounds n up to a whole user, so the
            # analytical power at the returned n is always slightly above the
            # requested target. Judging the simulator against the target would
            # charge it for that rounding. The formula-against-simulator check
            # uses the analytical power at the exact n that was returned.
            gap_target = (est.rate - target) / est.se
            analytic_at_n = analytical_power(pl.n_per_arm, p_c, eff, alpha)
            gap_analytic = (est.rate - analytic_at_n) / est.se
            size_rows.append({"p_control": p_c, "effect": eff,
                              "target_power": target, "n_per_arm": pl.n_per_arm,
                              "analytical_power_at_n": analytic_at_n,
                              "simulated_power": est.rate, "se": est.se,
                              "gap_vs_target_in_se": gap_target,
                              "gap_vs_analytical_in_se": gap_analytic,
                              "agrees": bool(abs(gap_analytic) <= 3.0)})
            log(f"  {'OK ' if abs(gap_analytic) <= 3 else 'OFF'} p={p_c:.2f} "
                f"eff={eff:.3f} target={target:.2f}: n={pl.n_per_arm:6d} "
                f"analytic={analytic_at_n:.4f} simulated={est.rate:.4f} +/- "
                f"{est.se:.4f} ({gap_analytic:+.2f} SE vs analytic, "
                f"{gap_target:+.2f} SE vs target)", t0)
    payload["sample_size_validation"] = size_rows
    resultstore.save("power", payload)

    log("minimum detectable effect curve ...", t0)
    sizes = np.unique(np.round(np.logspace(np.log10(250), np.log10(60000), 28)
                               ).astype(int))
    mdes = mde_curve(sizes, cfg.P_CONTROL, alpha, cfg.TARGET_POWER)
    payload["mde_curve"] = {
        "p_control": cfg.P_CONTROL, "alpha": alpha, "power": cfg.TARGET_POWER,
        "n_per_arm": sizes.tolist(), "mde_absolute": mdes.tolist(),
        "mde_relative_pct": (mdes / cfg.P_CONTROL * 100.0).tolist(),
    }
    # The MDE should scale like one over the square root of n. Reporting the
    # fitted exponent is a cheap check that the curve is not quietly wrong.
    slope = np.polyfit(np.log(sizes), np.log(mdes), 1)[0]
    payload["mde_curve"]["log_log_slope"] = float(slope)
    log(f"  MDE at n=1000: {minimum_detectable_effect(1000, cfg.P_CONTROL):.5f}; "
        f"at n=3841: {minimum_detectable_effect(3841, cfg.P_CONTROL):.5f}; "
        f"at n=20000: {minimum_detectable_effect(20000, cfg.P_CONTROL):.5f}", t0)
    log(f"  log-log slope = {slope:.4f} (theory says -0.5)", t0)

    log("power curve across effect sizes ...", t0)
    effects = np.linspace(0.0, 0.05, 26)
    analytic_curve = [analytical_power(plan.n_per_arm, cfg.P_CONTROL, float(e), alpha)
                      for e in effects]
    sim_curve = []
    for i, e in enumerate(effects):
        k, reps = simulated_power(plan.n_per_arm, cfg.P_CONTROL, float(e), alpha,
                                  cfg.N_REPS,
                                  seed=cfg.SEEDS["power_validation"] + 500 + i)
        est = rate_estimate(k, reps)
        sim_curve.append({"effect": float(e), "power": est.rate, "se": est.se})
    payload["power_curve"] = {
        "n_per_arm": plan.n_per_arm, "p_control": cfg.P_CONTROL,
        "effects": effects.tolist(), "analytical": analytic_curve,
        "simulated": sim_curve,
    }
    worst = max(abs(s["power"] - a) / s["se"]
                for s, a in zip(sim_curve, analytic_curve) if s["se"] > 0)
    payload["power_curve"]["worst_gap_in_se"] = float(worst)
    log(f"  largest analytic-vs-simulated gap across 26 effect sizes: "
        f"{worst:.2f} SE", t0)

    path = resultstore.save("power", payload)
    log(f"wrote {path}", t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
