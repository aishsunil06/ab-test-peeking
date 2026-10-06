"""Measure the false positive rate of naive peeking. This is the headline result.

Writes results/peeking.json. Prints a progress line per stage so a long run is
never silent.

Run: python scripts/run_peeking.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from abtest import config as cfg
from abtest import resultstore
from abtest.peeking import run_bernoulli_peeking, run_revenue_peeking
from abtest.power import sample_size_two_proportions


def log(message: str, started: float) -> None:
    print(f"[{time.time() - started:6.1f}s] {message}", flush=True)


def main() -> int:
    t0 = time.time()
    plan = sample_size_two_proportions(cfg.P_CONTROL, cfg.MDE_ABSOLUTE,
                                       cfg.ALPHA, cfg.TARGET_POWER)
    horizon = cfg.N_PER_LOOK * cfg.N_LOOKS
    log(f"design: p_control={cfg.P_CONTROL}, mde={cfg.MDE_ABSOLUTE}, "
        f"fixed-horizon n={plan.n_per_arm}/arm, peeking horizon={horizon}/arm", t0)

    payload = {"design": {
        "p_control": cfg.P_CONTROL, "mde_absolute": cfg.MDE_ABSOLUTE,
        "alpha": cfg.ALPHA, "target_power": cfg.TARGET_POWER,
        "fixed_horizon_n_per_arm": plan.n_per_arm,
        "n_per_look": cfg.N_PER_LOOK, "n_looks": cfg.N_LOOKS,
        "peeking_horizon_n_per_arm": horizon,
        "n_reps": cfg.N_REPS, "n_reps_revenue": cfg.N_REPS_REVENUE,
    }}

    log(f"bernoulli null, {cfg.N_REPS} reps x {cfg.N_LOOKS} looks ...", t0)
    payload["bernoulli_null"] = run_bernoulli_peeking(
        cfg.N_REPS, cfg.N_LOOKS, cfg.N_PER_LOOK, cfg.P_CONTROL, 0.0,
        cfg.ALPHA, seed=cfg.SEEDS["peeking_bernoulli_null"])
    curve = payload["bernoulli_null"]["curve"]
    log(f"  1 peek: {curve[0]['rate']:.4f} +/- {curve[0]['se']:.4f}", t0)
    log(f" {cfg.N_LOOKS} peeks: {curve[-1]['rate']:.4f} +/- {curve[-1]['se']:.4f}", t0)
    resultstore.save("peeking", payload)

    log("bernoulli with a true 2pp effect (power under peeking) ...", t0)
    payload["bernoulli_effect"] = run_bernoulli_peeking(
        cfg.N_REPS, cfg.N_LOOKS, cfg.N_PER_LOOK, cfg.P_CONTROL,
        cfg.MDE_ABSOLUTE, cfg.ALPHA, seed=cfg.SEEDS["peeking_bernoulli_effect"])
    log(f"  detection rate at {cfg.N_LOOKS} peeks: "
        f"{payload['bernoulli_effect']['curve'][-1]['rate']:.4f}", t0)
    resultstore.save("peeking", payload)

    log(f"revenue null, {cfg.N_REPS_REVENUE} reps x {cfg.N_LOOKS_REVENUE} looks ...", t0)
    payload["revenue_null"] = run_revenue_peeking(
        cfg.N_REPS_REVENUE, cfg.N_LOOKS_REVENUE, cfg.N_PER_LOOK, cfg.PAYER_RATE,
        cfg.PAYER_MEAN, cfg.LOG_SD, 0.0, cfg.ALPHA,
        seed=cfg.SEEDS["peeking_revenue_null"])
    rc = payload["revenue_null"]["curve"]
    log(f"  1 peek: {rc[0]['rate']:.4f} +/- {rc[0]['se']:.4f} "
        f"(departure from {cfg.ALPHA} here is t-test approximation error, "
        f"not peeking)", t0)
    log(f" {cfg.N_LOOKS_REVENUE} peeks: {rc[-1]['rate']:.4f} +/- {rc[-1]['se']:.4f}", t0)
    resultstore.save("peeking", payload)

    log("revenue with a true 10 percent lift ...", t0)
    payload["revenue_effect"] = run_revenue_peeking(
        cfg.N_REPS_REVENUE, cfg.N_LOOKS_REVENUE, cfg.N_PER_LOOK, cfg.PAYER_RATE,
        cfg.PAYER_MEAN, cfg.LOG_SD, cfg.REVENUE_RELATIVE_LIFT, cfg.ALPHA,
        seed=cfg.SEEDS["peeking_revenue_effect"])
    path = resultstore.save("peeking", payload)

    print()
    print("Realised false positive rate under the null, conversion metric")
    print(f"{'peeks':>6}  {'FPR':>8}  {'MC SE':>8}  {'95% CI':>18}  {'x nominal':>9}")
    for row in payload["bernoulli_null"]["curve"]:
        if row["n_peeks"] in (1, 2, 3, 5, 10, 15, 20):
            print(f"{row['n_peeks']:>6}  {row['rate']:>8.4f}  {row['se']:>8.4f}  "
                  f"[{row['ci_low']:.4f}, {row['ci_high']:.4f}]  "
                  f"{row['rate'] / cfg.ALPHA:>9.2f}")
    log(f"wrote {path}", t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
