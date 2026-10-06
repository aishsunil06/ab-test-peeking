"""Multiple comparisons: the same inflation along a different axis.

Peeking gives the analyst many chances across time. A metrics dashboard gives
them many chances across metrics. Both inflate the error rate, and the second
one is usually invisible because nobody writes down that they looked at twenty
charts.

Two scenarios.

Complete null: no metric has a real effect. Here we measure the family-wise
error rate, the probability of at least one false positive, and check it against
the closed form 1 - (1 - alpha)^m.

Mixed: some metrics have real effects. Here the family-wise error rate is less
interesting than the false discovery rate, the expected share of the
rejections that are wrong. This is the scenario where Bonferroni and
Benjamini-Hochberg come apart, and it shows why you would ever pick the
weaker guarantee.

Writes results/multiple.json.

Run: python scripts/run_multiple.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from abtest import config as cfg
from abtest import resultstore
from abtest.mc import mean_estimate, rate_estimate
from abtest.multiple import (CORRECTIONS, false_discovery_proportion,
                             simulate_metric_family, theoretical_fwer)

N_PER_ARM = 3841
METRIC_COUNTS = (1, 2, 3, 5, 10, 20)


def log(message: str, started: float) -> None:
    print(f"[{time.time() - started:6.1f}s] {message}", flush=True)


def main() -> int:
    t0 = time.time()
    alpha = cfg.ALPHA
    reps = cfg.N_REPS_MULTIPLE
    payload = {"design": {"alpha": alpha, "n_reps": reps,
                          "n_per_arm": N_PER_ARM, "p_control": cfg.P_CONTROL}}

    log(f"complete null, family-wise error rate against metric count, "
        f"{reps} reps ...", t0)
    rows = []
    for i, m in enumerate(METRIC_COUNTS):
        pvals = simulate_metric_family(reps, m, N_PER_ARM, cfg.P_CONTROL,
                                       seed=cfg.SEEDS["multiple_null"] + i)
        entry = {"n_metrics": m, "theoretical_fwer_uncorrected":
                 theoretical_fwer(m, alpha)}
        for name, fn in CORRECTIONS.items():
            res = fn(pvals, alpha)
            est = rate_estimate(int(np.count_nonzero(res.any_rejected)), reps)
            entry[name] = {"fwer": est.rate, "se": est.se,
                           "ci_low": est.ci_low, "ci_high": est.ci_high}
        rows.append(entry)
        log(f"  m={m:2d}: uncorrected {entry['uncorrected']['fwer']:.4f} +/- "
            f"{entry['uncorrected']['se']:.4f} (theory "
            f"{entry['theoretical_fwer_uncorrected']:.4f})  |  bonferroni "
            f"{entry['bonferroni']['fwer']:.4f} +/- {entry['bonferroni']['se']:.4f}"
            f"  |  BH {entry['benjamini_hochberg']['fwer']:.4f} +/- "
            f"{entry['benjamini_hochberg']['se']:.4f}", t0)
    payload["complete_null"] = rows
    resultstore.save("multiple", payload)

    log("checking the uncorrected rate against 1 - (1 - alpha)^m ...", t0)
    worst = max(abs(r["uncorrected"]["fwer"] - r["theoretical_fwer_uncorrected"])
                / r["uncorrected"]["se"] for r in rows)
    payload["complete_null_worst_gap_in_se"] = float(worst)
    log(f"  largest gap across {len(rows)} metric counts: {worst:.2f} SE", t0)

    log("mixed scenario: 10 metrics, 3 with a real 2pp effect ...", t0)
    n_metrics = cfg.N_METRICS
    effects = np.zeros(n_metrics)
    effects[:3] = cfg.MDE_ABSOLUTE
    is_null = effects == 0.0
    pvals = simulate_metric_family(reps, n_metrics, N_PER_ARM, cfg.P_CONTROL,
                                   effects, seed=cfg.SEEDS["multiple_mixed"])

    mixed = {"n_metrics": n_metrics, "n_true_effects": int((~is_null).sum()),
             "effect_size": cfg.MDE_ABSOLUTE, "methods": {}}
    for name, fn in CORRECTIONS.items():
        res = fn(pvals, alpha)
        fdp = false_discovery_proportion(res.reject, is_null)
        fdr, fdr_se = mean_estimate(fdp)
        # Power here means the share of the genuinely non-null metrics found,
        # averaged over replications. That is the quantity a correction trades
        # away, so reporting it is what makes the comparison fair.
        found = res.reject[:, ~is_null].mean()
        any_false = rate_estimate(
            int(np.count_nonzero((res.reject & is_null[None, :]).any(axis=1))), reps)
        mixed["methods"][name] = {
            "fdr": fdr, "fdr_se": fdr_se,
            "fwer": any_false.rate, "fwer_se": any_false.se,
            "true_effect_detection_rate": float(found),
            "mean_rejections": float(res.reject.sum(axis=1).mean()),
        }
        log(f"  {name:20s} FDR={fdr:.4f} +/- {fdr_se:.4f}  "
            f"FWER={any_false.rate:.4f} +/- {any_false.se:.4f}  "
            f"true effects found={found:.4f}  "
            f"mean rejections={res.reject.sum(axis=1).mean():.3f}", t0)
    payload["mixed"] = mixed
    resultstore.save("multiple", payload)

    log("many variants against one control, the other common multiplicity ...", t0)
    # A four-arm test is three comparisons against control, which is the same
    # arithmetic. Worth stating separately because teams who would never test 20
    # metrics will happily ship a five-variant test.
    variant_rows = []
    for i, n_variants in enumerate((1, 2, 3, 4, 5, 9)):
        pvals = simulate_metric_family(reps, n_variants, N_PER_ARM, cfg.P_CONTROL,
                                       seed=cfg.SEEDS["multiple_null"] + 100 + i)
        est = rate_estimate(int(np.count_nonzero((pvals < alpha).any(axis=1))), reps)
        bonf = rate_estimate(
            int(np.count_nonzero((pvals < alpha / n_variants).any(axis=1))), reps)
        variant_rows.append({"n_variants": n_variants, "n_arms": n_variants + 1,
                             "uncorrected_fwer": est.rate, "se": est.se,
                             "bonferroni_fwer": bonf.rate, "bonferroni_se": bonf.se,
                             "theoretical": theoretical_fwer(n_variants, alpha)})
        log(f"  {n_variants + 1} arms ({n_variants} comparisons): "
            f"uncorrected {est.rate:.4f} +/- {est.se:.4f}, "
            f"bonferroni {bonf.rate:.4f} +/- {bonf.se:.4f}", t0)
    payload["variants"] = variant_rows

    path = resultstore.save("multiple", payload)
    log(f"wrote {path}", t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
