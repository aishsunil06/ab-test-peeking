"""Validate each error-controlling method and price it.

Validation means: simulate under a true null and confirm the realised false
positive rate sits within Monte Carlo error of 0.05. A method that does not pass
this is not usable, no matter how good its derivation looks.

Pricing means: simulate under the true 2 percentage point effect the design was
sized for and report the power achieved and the expected sample size consumed.
Then ask how much the horizon has to grow for each sequential method to recover
the 80 percent power the fixed-horizon test was designed for.

Writes results/sequential.json.

Run: python scripts/run_sequential.py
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
from abtest.peeking import bernoulli_stats_by_look, naive_peeking_decisions
from abtest.power import sample_size_two_proportions
from abtest.sequential import (compute_boundaries, crossing_decisions,
                               msprt_confidence_sequence, msprt_decisions)
from abtest.simulate import bernoulli_look_stream

METHODS = ("fixed_horizon", "obrien_fleming", "pocock", "msprt")


def log(message: str, started: float) -> None:
    print(f"[{time.time() - started:6.1f}s] {message}", flush=True)


def verdict(rate: float, se: float, alpha: float, n_se: float = 3.0) -> str:
    """Classify a realised false positive rate against the nominal level.

    Three outcomes, not two. A rate significantly below alpha still controls the
    error rate, so calling it a failure would be wrong; it is a valid method
    paying for its guarantee in power. Only a rate significantly above alpha is
    a broken method.
    """
    if rate > alpha + n_se * se:
        return "INFLATED (invalid)"
    if rate < alpha - n_se * se:
        return "conservative (valid)"
    return "at nominal"


def evaluate(stream, boundaries: dict, alpha: float, n_per_look: int) -> dict:
    """Apply every method to one simulated stream and summarise each."""
    z, pvalues, estimate, variance = bernoulli_stats_by_look(stream, alpha)
    n_looks = stream.n_looks
    out = {}

    # Fixed horizon: one test, at the end, ignoring everything in between.
    final_reject = pvalues[:, -1] < alpha
    out["fixed_horizon"] = (final_reject, np.full(stream.n_reps, n_looks))

    for name in ("obrien_fleming", "pocock"):
        out[name] = crossing_decisions(z, boundaries[name])

    out["msprt"] = msprt_decisions(estimate, variance, cfg.MSPRT_TAU, alpha)

    # The naive peeker, carried along as the thing being improved upon.
    naive_stop = naive_peeking_decisions(pvalues, alpha)
    out["naive_peeking"] = (naive_stop > 0, np.where(naive_stop > 0, naive_stop, n_looks))

    summary = {}
    for name, (reject, stop) in out.items():
        est = rate_estimate(int(np.count_nonzero(reject)), stream.n_reps)
        summary[name] = {
            "rate": est.rate, "se": est.se,
            "ci_low": est.ci_low, "ci_high": est.ci_high,
            "rejections": est.successes, "n_reps": est.trials,
            "mean_looks_used": float(stop.mean()),
            "mean_n_per_arm": float(stop.mean() * n_per_look),
        }
    return summary


def main() -> int:
    t0 = time.time()
    alpha = cfg.ALPHA
    n_looks = cfg.N_LOOKS
    plan = sample_size_two_proportions(cfg.P_CONTROL, cfg.MDE_ABSOLUTE, alpha,
                                       cfg.TARGET_POWER)

    log(f"solving alpha-spending boundaries for {n_looks} looks ...", t0)
    boundaries = {name: compute_boundaries(n_looks, alpha, name)
                  for name in ("obrien_fleming", "pocock")}
    for name, b in boundaries.items():
        log(f"  {name}: z1={b.z_critical[0]:.3f} zK={b.z_critical[-1]:.3f} "
            f"total alpha spent={b.alpha_spent[-1]:.8f}", t0)

    payload = {
        "design": {"alpha": alpha, "n_looks": n_looks,
                   "n_per_look": cfg.N_PER_LOOK, "n_reps": cfg.N_REPS,
                   "p_control": cfg.P_CONTROL, "mde_absolute": cfg.MDE_ABSOLUTE,
                   "fixed_horizon_n_per_arm": plan.n_per_arm,
                   "msprt_tau": cfg.MSPRT_TAU,
                   "analytical_fixed_power": plan.achieved_power},
        "boundaries": {name: {
            "spending": b.spending,
            "information_times": b.information_times.tolist(),
            "z_critical": b.z_critical.tolist(),
            "alpha_spent": b.alpha_spent.tolist(),
            "incremental_alpha": b.incremental_alpha.tolist(),
            "pvalue_threshold": b.nominal_pvalue_threshold().tolist(),
        } for name, b in boundaries.items()},
    }

    log(f"null validation, {cfg.N_REPS} reps ...", t0)
    null_stream = bernoulli_look_stream(cfg.N_REPS, n_looks, cfg.N_PER_LOOK,
                                        cfg.P_CONTROL, 0.0,
                                        seed=cfg.SEEDS["sequential_null"])
    payload["null"] = evaluate(null_stream, boundaries, alpha, cfg.N_PER_LOOK)
    for name, row in payload["null"].items():
        row["verdict"] = verdict(row["rate"], row["se"], alpha)
        log(f"  {row['verdict']:22s} {name:16s} FPR={row['rate']:.4f} +/- "
            f"{row['se']:.4f} ({(row['rate'] - alpha) / row['se']:+.1f} SE "
            f"from {alpha})", t0)
    resultstore.save("sequential", payload)

    log(f"power and cost under a true {cfg.MDE_ABSOLUTE} effect ...", t0)
    eff_stream = bernoulli_look_stream(cfg.N_REPS, n_looks, cfg.N_PER_LOOK,
                                       cfg.P_CONTROL, cfg.MDE_ABSOLUTE,
                                       seed=cfg.SEEDS["sequential_effect"])
    payload["effect"] = evaluate(eff_stream, boundaries, alpha, cfg.N_PER_LOOK)
    for name, row in payload["effect"].items():
        log(f"  {name:16s} power={row['rate']:.4f} +/- {row['se']:.4f}  "
            f"mean n/arm={row['mean_n_per_arm']:.0f}", t0)
    resultstore.save("sequential", payload)

    log("how much extra sample each method needs to recover 80 percent power ...", t0)
    multipliers = [1.0, 1.1, 1.2, 1.3, 1.4, 1.6, 2.0, 2.5, 3.0]
    sweep = {name: [] for name in METHODS}
    for m in multipliers:
        n_per_look = int(round(cfg.N_PER_LOOK * m))
        s = bernoulli_look_stream(cfg.N_REPS, n_looks, n_per_look, cfg.P_CONTROL,
                                  cfg.MDE_ABSOLUTE,
                                  seed=cfg.SEEDS["sequential_effect"] + int(m * 100))
        res = evaluate(s, boundaries, alpha, n_per_look)
        for name in METHODS:
            sweep[name].append({"multiplier": m, "n_per_arm": n_per_look * n_looks,
                                "power": res[name]["rate"], "se": res[name]["se"],
                                "mean_n_per_arm": res[name]["mean_n_per_arm"]})
        log(f"  x{m:.1f} (n={n_per_look * n_looks}/arm): "
            + "  ".join(f"{k}={res[k]['rate']:.3f}" for k in METHODS), t0)
    payload["power_sweep"] = sweep

    cost = {}
    for name in METHODS:
        rows = sweep[name]
        powers = np.array([r["power"] for r in rows])
        mults = np.array([r["multiplier"] for r in rows])
        if powers[-1] < cfg.TARGET_POWER:
            needed = float("nan")
        else:
            # Monotone in the multiplier, so a straight interpolation on the
            # sampled grid is enough. Reported to two decimals because the
            # Monte Carlo noise on each power estimate is about 0.002.
            needed = float(np.interp(cfg.TARGET_POWER, powers, mults))
        cost[name] = {"multiplier_for_80pct_power": needed,
                      "extra_sample_pct": (needed - 1.0) * 100.0}
        log(f"  {name:16s} needs x{needed:.3f} the fixed horizon "
            f"({(needed - 1.0) * 100:+.1f} percent sample)", t0)
    payload["cost"] = cost

    log("mSPRT sensitivity to the prior width tau ...", t0)
    # The mSPRT's power depends entirely on tau, so reporting a single tau would
    # risk blaming the method for a bad tuning choice. Sweep it, and confirm
    # that validity holds at every setting while power does not.
    tau_rows = []
    for tau in (0.005, 0.01, 0.02, 0.04, 0.08, 0.15):
        _, _, est_n, var_n = bernoulli_stats_by_look(null_stream, alpha)
        _, _, est_e, var_e = bernoulli_stats_by_look(eff_stream, alpha)
        rej_n, _ = msprt_decisions(est_n, var_n, tau, alpha)
        rej_e, stop_e = msprt_decisions(est_e, var_e, tau, alpha)
        fp = rate_estimate(int(np.count_nonzero(rej_n)), cfg.N_REPS)
        pw = rate_estimate(int(np.count_nonzero(rej_e)), cfg.N_REPS)
        tau_rows.append({"tau": tau, "fpr": fp.rate, "fpr_se": fp.se,
                         "power": pw.rate, "power_se": pw.se,
                         "verdict": verdict(fp.rate, fp.se, alpha),
                         "mean_n_per_arm": float(stop_e.mean() * cfg.N_PER_LOOK)})
        log(f"  tau={tau:.3f}: FPR={fp.rate:.4f} +/- {fp.se:.4f} "
            f"({tau_rows[-1]['verdict']}), power={pw.rate:.4f} +/- {pw.se:.4f}", t0)
    payload["msprt_tau_sweep"] = tau_rows
    resultstore.save("sequential", payload)

    log("confidence sequence width against the fixed-horizon interval ...", t0)
    n_grid = np.array([192, 960, 1920, 3840, 10000, 50000], dtype=float)
    var = 2.0 * cfg.P_CONTROL * (1.0 - cfg.P_CONTROL) / n_grid
    lo, hi = msprt_confidence_sequence(np.zeros_like(var), var, cfg.MSPRT_TAU, alpha)
    fixed_half = 1.959963984540054 * np.sqrt(var)
    payload["interval_width"] = [
        {"n_per_arm": int(n), "fixed_half_width": float(f),
         "always_valid_half_width": float(h), "ratio": float(h / f)}
        for n, f, h in zip(n_grid, fixed_half, (hi - lo) / 2.0)]
    for row in payload["interval_width"]:
        log(f"  n={row['n_per_arm']:6d}: fixed +/-{row['fixed_half_width']:.5f}, "
            f"always-valid +/-{row['always_valid_half_width']:.5f} "
            f"({row['ratio']:.2f}x wider)", t0)

    path = resultstore.save("sequential", payload)
    log(f"wrote {path}", t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
