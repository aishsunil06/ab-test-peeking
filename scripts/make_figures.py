"""Render every figure from the stored study results.

Figures read results/*.json rather than re-simulating. That keeps this script
fast and, more importantly, guarantees the numbers in the charts are the same
numbers in the tables, because both come from one computation.

Run the five study scripts first, then this. See the reproduction section of
README.md for the order.

Run: python scripts/make_figures.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")  # No display in this environment, and none needed.

import matplotlib.pyplot as plt
import numpy as np

from abtest import resultstore

FIG_DIR = Path(__file__).resolve().parents[1] / "docs" / "figures"

# A small consistent palette. Colour carries meaning here, so it is defined
# once: grey for the nominal level, red for the uncontrolled procedure, blues
# and greens for the methods that work.
C_NOMINAL = "#6b7280"
C_BAD = "#dc2626"
C_FIXED = "#111827"
C_OBF = "#1d4ed8"
C_POCOCK = "#0e9488"
C_MSPRT = "#7c3aed"
C_REVENUE = "#ea580c"

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 130,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})


def log(message: str, started: float) -> None:
    print(f"[{time.time() - started:5.1f}s] {message}", flush=True)


def caption(fig, text: str) -> None:
    """Put a caption under the axes so each PNG stands alone.

    wrap is off deliberately. The captions carry their own line breaks, chosen
    to break at clause boundaries; letting matplotlib re-wrap on top of that
    produces a ragged mix of the two.
    """
    fig.text(0.5, -0.04, text, ha="center", va="top", fontsize=8.5,
             color="#374151", wrap=False)


def fig_peeking(peeking: dict) -> Path:
    """The headline: false positive rate against number of peeks, with error bars."""
    d = peeking["design"]
    curve = peeking["bernoulli_null"]["curve"]
    peeks = np.array([r["n_peeks"] for r in curve])
    rate = np.array([r["rate"] for r in curve])
    se = np.array([r["se"] for r in curve])

    rev = peeking["revenue_null"]["curve"]
    rev_peeks = np.array([r["n_peeks"] for r in rev])
    rev_rate = np.array([r["rate"] for r in rev])
    rev_se = np.array([r["se"] for r in rev])

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    # Error bars are 1 standard error and are genuinely drawn, not decorative.
    # At 40000 replications they are about the height of the marker, which is
    # the point: the inflation is enormous relative to the uncertainty.
    ax.errorbar(peeks, rate, yerr=se, marker="o", ms=4.5, lw=2, capsize=3,
                color=C_BAD, label="conversion metric (two-proportion z-test)")
    ax.errorbar(rev_peeks, rev_rate, yerr=rev_se, marker="s", ms=4.5, lw=2,
                capsize=3, color=C_REVENUE, ls="--",
                label="revenue per user (Welch t-test)")
    ax.axhline(0.05, color=C_NOMINAL, lw=1.6, ls=":",
               label="nominal level, alpha = 0.05")

    ax.annotate(f"{rate[-1]:.1%}\nat {peeks[-1]} peeks",
                xy=(peeks[-1], rate[-1]), xytext=(-62, 14),
                textcoords="offset points", color=C_BAD, fontsize=9.5,
                fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_BAD, lw=1.2))
    ax.annotate("nominal 5%", xy=(d["n_looks"] - 0.3, 0.05), xytext=(0, 7),
                textcoords="offset points", color=C_NOMINAL, fontsize=9,
                ha="right")

    ax.set_xlabel("Number of times the analyst checked for significance")
    ax.set_ylabel("Realised false positive rate")
    ax.set_title("Checking an A/B test repeatedly inflates the false positive rate")
    ax.set_xticks([1, 2, 3, 5, 8, 10, 12, 15, 18, 20])
    ax.set_xlim(0.4, d["n_looks"] + 0.6)
    ax.set_ylim(0, max(rate.max(), rev_rate.max()) * 1.18)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.legend(loc="upper left")

    caption(fig, "No true effect exists in any simulated experiment. The analyst "
                 f"stops at the first look with p < 0.05.\nTotal sample is fixed at "
                 f"{d['peeking_horizon_n_per_arm']} users per arm either way, so "
                 f"the only thing changing is how often the data is inspected. "
                 f"Error bars are 1 Monte Carlo standard error\n"
                 f"({d['n_reps']} replications for conversion, "
                 f"{d['n_reps_revenue']} for revenue).")
    return save(fig, "01_peeking_false_positive_rate.png")


def fig_marginal_calibration(peeking: dict) -> Path:
    """Shows the inflation is the stopping rule, not a miscalibrated test."""
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for key, colour, label, marker in (
            ("bernoulli_null", C_BAD, "conversion metric (z-test)", "o"),
            ("revenue_null", C_REVENUE, "revenue per user (Welch t-test)", "s")):
        rows = peeking[key]["marginal_rates"]
        n_per_look = peeking[key]["n_per_look"]
        n = np.array([r["look"] * n_per_look for r in rows])
        rate = np.array([r["rate"] for r in rows])
        se = np.array([r["se"] for r in rows])
        ax.errorbar(n, rate, yerr=se, marker=marker, ms=4.5, lw=1.8, capsize=3,
                    color=colour, label=label)
    ax.axhline(0.05, color=C_NOMINAL, lw=1.6, ls=":", label="nominal alpha = 0.05")
    ax.set_xlabel("Users per arm at the look")
    ax.set_ylabel("Rejection rate at that look alone")
    ax.set_title("Each look on its own is a valid test, so the inflation is the "
                 "stopping rule")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1%}")
    ax.legend(loc="lower right")
    caption(fig, "Every look analysed as if it were the only look, under no true "
                 "effect. The conversion test sits at 5 percent throughout, which "
                 "means the\ninflation in figure 1 comes entirely from stopping "
                 "early. The revenue test is conservative at small samples because "
                 "a skewness near 20 defeats\nthe normal approximation the t-test "
                 "relies on; it recovers as the sample grows.")
    return save(fig, "02_per_look_calibration.png")


def fig_boundaries(sequential: dict) -> Path:
    """The alpha-spending boundaries and the alpha they spend."""
    b_obf = sequential["boundaries"]["obrien_fleming"]
    b_poc = sequential["boundaries"]["pocock"]
    t = np.array(b_obf["information_times"])
    looks = np.arange(1, t.size + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5))

    ax1.plot(looks, b_obf["z_critical"], marker="o", ms=4, color=C_OBF,
             label="O'Brien-Fleming")
    ax1.plot(looks, b_poc["z_critical"], marker="s", ms=4, color=C_POCOCK,
             label="Pocock")
    ax1.axhline(1.959963984540054, color=C_NOMINAL, ls=":", lw=1.6,
                label="fixed-horizon 1.96")
    ax1.set_xlabel("Interim look")
    ax1.set_ylabel("Critical value |z| required to stop")
    ax1.set_title("Alpha-spending boundaries, 20 looks")
    ax1.set_yscale("log")
    ax1.set_yticks([2, 3, 4, 6, 9])
    ax1.get_yaxis().set_major_formatter(lambda v, _: f"{v:g}")
    ax1.legend()

    ax2.plot(looks, b_obf["alpha_spent"], marker="o", ms=4, color=C_OBF,
             label="O'Brien-Fleming")
    ax2.plot(looks, b_poc["alpha_spent"], marker="s", ms=4, color=C_POCOCK,
             label="Pocock")
    ax2.axhline(0.05, color=C_NOMINAL, ls=":", lw=1.6, label="total budget 0.05")
    ax2.set_xlabel("Interim look")
    ax2.set_ylabel("Cumulative alpha spent")
    ax2.set_title("How each design spends its 5 percent")
    # Upper left would sit on the budget line this panel is about.
    ax2.legend(loc="center left")

    # Looks are integers, so suppress the half-look ticks matplotlib picks.
    for ax in (ax1, ax2):
        ax.set_xticks([1, 5, 10, 15, 20])

    caption(fig, "Left: the bar a test must clear to stop at each look. "
                 "O'Brien-Fleming is nearly unreachable early, which is why its "
                 "final look stays close to 1.96\nand it loses almost no power. "
                 "Pocock is roughly constant, so early stopping is realistic but "
                 "the final look is much stricter. Right: both spend exactly\n"
                 "0.05 in total, which is the constraint that makes them valid; "
                 "they differ only in when they spend it.")
    return save(fig, "03_sequential_boundaries.png")


def fig_method_comparison(sequential: dict) -> Path:
    """Validated false positive rate and the power each method costs."""
    order = ["fixed_horizon", "obrien_fleming", "pocock", "msprt", "naive_peeking"]
    labels = ["Fixed\nhorizon", "O'Brien-\nFleming", "Pocock",
              "mSPRT\n(anytime)", "Naive\npeeking"]
    colours = [C_FIXED, C_OBF, C_POCOCK, C_MSPRT, C_BAD]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6))
    x = np.arange(len(order))

    fpr = [sequential["null"][k]["rate"] for k in order]
    fpr_se = [sequential["null"][k]["se"] for k in order]
    ax1.bar(x, fpr, yerr=fpr_se, capsize=4, color=colours, width=0.62)
    ax1.axhline(0.05, color=C_NOMINAL, ls=":", lw=1.8)
    for xi, (v, s) in enumerate(zip(fpr, fpr_se)):
        ax1.text(xi, v + s + 0.008, f"{v:.3f}\n+/-{s:.4f}", ha="center",
                 fontsize=8)
    ax1.set_xticks(x, labels, fontsize=8.5)
    ax1.set_ylabel("Realised false positive rate")
    ax1.set_title("Error control under a true null")
    ax1.set_ylim(0, max(fpr) * 1.28)
    ax1.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    # Label the reference line on the line itself rather than in a legend box.
    # A legend would sit in a corner of the panel and make the reader match a
    # dotted swatch to a line half a chart away. The x limit is extended past
    # the last bar to give the label somewhere to sit that no bar can reach.
    ax1.set_xlim(-0.6, len(order) - 0.1)
    ax1.text(len(order) - 0.52, 0.05, " nominal\n 0.05", ha="left", va="center",
             fontsize=8.5, color=C_NOMINAL)

    power = [sequential["effect"][k]["rate"] for k in order]
    power_se = [sequential["effect"][k]["se"] for k in order]
    ax2.bar(x, power, yerr=power_se, capsize=4, color=colours, width=0.62)
    target = sequential["design"]["analytical_fixed_power"]
    ax2.axhline(target, color=C_NOMINAL, ls=":", lw=1.8)
    for xi, v in enumerate(power):
        n = sequential["effect"][order[xi]]["mean_n_per_arm"]
        ax2.text(xi, v + 0.025, f"{v:.3f}\n{n:,.0f}/arm", ha="center", fontsize=8)
    ax2.set_xticks(x, labels, fontsize=8.5)
    ax2.set_ylabel("Power against the 2 point effect")
    ax2.set_title("Power, and mean sample actually used")
    ax2.set_ylim(0, 1.18)
    ax2.set_xlim(-0.6, len(order) - 0.1)
    ax2.text(len(order) - 0.52, target, " design\n target\n 0.80", ha="left",
             va="center", fontsize=8.5, color=C_NOMINAL)

    caption(fig, "Left: only the naive peeker misses the nominal level. The two "
                 "alpha-spending designs land on 0.05; the mSPRT lands well below "
                 "it, which is valid\nbut conservative. Right: the naive peeker's "
                 "apparent power advantage is not real, because a quarter of those "
                 "rejections are false. The honest\ncomparison is among the four "
                 "controlled methods, where O'Brien-Fleming gives up the least "
                 "power while still saving sample.")
    return save(fig, "04_method_comparison.png")


def fig_power(power: dict) -> Path:
    """Power curve and the minimum detectable effect curve."""
    pc = power["power_curve"]
    effects = np.array(pc["effects"]) * 100
    analytic = np.array(pc["analytical"])
    sim = np.array([r["power"] for r in pc["simulated"]])
    sim_se = np.array([r["se"] for r in pc["simulated"]])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5))

    ax1.plot(effects, analytic, lw=2, color=C_OBF, label="analytical formula")
    ax1.errorbar(effects, sim, yerr=sim_se, fmt="o", ms=4, capsize=2.5,
                 color=C_BAD, alpha=0.85, label="simulated")
    ax1.axhline(0.80, color=C_NOMINAL, ls=":", lw=1.4)
    ax1.axvline(2.0, color=C_NOMINAL, ls=":", lw=1.4)
    ax1.set_xlabel("True effect (percentage points of conversion)")
    ax1.set_ylabel("Power")
    ax1.set_title(f"Power at n = {pc['n_per_arm']:,} per arm")
    ax1.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    # The curve fills the lower right, so the legend and the annotation both go
    # in the empty band above the plateau on the left.
    ax1.legend(loc="center right")
    ax1.text(0.03, 0.97, "design point: 2 pp at 80% power",
             transform=ax1.transAxes, va="top", fontsize=8.5, color="#374151")

    mde = power["mde_curve"]
    n = np.array(mde["n_per_arm"])
    ax2.plot(n, np.array(mde["mde_absolute"]) * 100, lw=2, color=C_POCOCK)
    ax2.scatter([3841], [2.0], s=45, zorder=5, color=C_BAD,
                label="design point (3,841 per arm, 2 pp)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Users per arm")
    ax2.set_ylabel("Minimum detectable effect (pp)")
    ax2.set_title("Smallest effect detectable at 80 percent power")
    ax2.legend(loc="lower left")
    ax2.text(0.97, 0.95, f"log-log slope {mde['log_log_slope']:.3f}\n"
                         "(theory: -0.5)", transform=ax2.transAxes, ha="right",
             va="top", fontsize=8.5, color="#374151")

    caption(fig, "Left: the closed-form power formula against simulation at the "
                 "design sample size. The largest disagreement across 26 effect "
                 f"sizes is {power['power_curve']['worst_gap_in_se']:.2f} Monte "
                 "Carlo\nstandard errors. Right: halving the detectable effect "
                 "costs four times the users, which is why a small effect is "
                 "expensive rather than merely slow to find.")
    return save(fig, "05_power_and_mde.png")


def fig_srm(srm: dict) -> Path:
    """The SRM demonstration: a fake win, and the check that catches it."""
    demo = srm["headline_demo"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))

    # Panel 1: the fake result the naive analysis reports.
    ax = axes[0]
    rates = [demo["rate_control"] * 100, demo["rate_treatment"] * 100]
    ax.bar(["Control", "Treatment"], rates, color=[C_FIXED, C_BAD], width=0.55)
    for i, v in enumerate(rates):
        ax.text(i, v + 0.15, f"{v:.2f}%", ha="center", fontweight="bold")
    ax.set_ylabel("Conversion rate")
    ax.set_title("What the dashboard shows")
    ax.set_ylim(0, max(rates) * 1.25)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.text(0.5, max(rates) * 1.12,
            f"{demo['naive_diff'] * 100:+.2f} pp, p = {demo['naive_pvalue']:.1e}",
            ha="center", fontsize=9.5, color=C_BAD, fontweight="bold")

    # Panel 2: the arm sizes, where the bug is visible.
    ax = axes[1]
    counts = [demo["n_control"], demo["n_treatment"]]
    ax.bar(["Control", "Treatment"], counts, color=[C_FIXED, C_BAD], width=0.55)
    expected = sum(counts) / 2
    ax.axhline(expected, color=C_NOMINAL, ls=":", lw=1.8, label="expected 50/50")
    for i, v in enumerate(counts):
        ax.text(i, v * 1.02, f"{v:,}", ha="center", fontsize=9)
    ax.set_ylabel("Users assigned (thousands)")
    ax.set_title("What the SRM check looks at")
    ax.set_ylim(0, max(counts) * 1.26)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}")
    ax.legend(loc="lower left")
    ax.text(0.5, max(counts) * 1.13,
            f"chi-square = {demo['srm_chi2']:,.0f}\np < 1e-300", ha="center",
            fontsize=9.5, color=C_BAD, fontweight="bold")

    # Panel 3: the mechanism and the disappearance of the effect.
    ax = axes[2]
    strata = demo["strata"]
    x = np.arange(2)
    w = 0.36
    ctrl = [strata["low_intent"]["rate_control"] * 100,
            strata["high_intent"]["rate_control"] * 100]
    treat = [strata["low_intent"]["rate_treatment"] * 100,
             strata["high_intent"]["rate_treatment"] * 100]
    ax.bar(x - w / 2, ctrl, w, label="Control", color=C_FIXED)
    ax.bar(x + w / 2, treat, w, label="Treatment", color=C_BAD)
    ax.set_xticks(x, ["Low intent\n(70% of users)", "High intent\n(30% of users)"])
    ax.set_ylabel("Conversion rate")
    ax.set_title("Within user type, the effect is gone")
    ax.set_ylim(0, max(treat) * 1.42)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.legend(loc="upper left")
    for i in range(2):
        label = ["low_intent", "high_intent"][i]
        ax.text(i, max(ctrl[i], treat[i]) + 1.0,
                f"p = {strata[label]['pvalue']:.2f}", ha="center", fontsize=9,
                color="#374151")

    caption(fig, "One simulated experiment with a true effect of exactly zero. A "
                 "bug routes high-intent users to treatment 65 percent of the time "
                 "instead of 50,\nso treatment is enriched in users who were always "
                 "going to convert. The naive test reports a 3.3 point lift at "
                 "p = 1.8e-109. The arm sizes give it\naway immediately, and "
                 "conditioning on user type makes the effect vanish, which is the "
                 "proof that it was composition rather than causation.")
    return save(fig, "06_srm_demonstration.png")


def fig_srm_sensitivity(srm: dict) -> Path:
    """How small a mismatch the check can find, and its false alarm rate."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

    rows = srm["detection_power"]
    # The zero-skew row is a false alarm rate, not a detection rate, and the
    # right panel already reports it properly. Dropping it here also allows a
    # log x axis, which matters because every interesting value sits between
    # 0.1 and 1 percentage points while the sweep runs out to 5.
    rows_pos = [r for r in rows if r["true_control_share"] > 0.5]
    share = np.array([r["true_control_share"] for r in rows_pos])
    rate = np.array([r["detection_rate"] for r in rows_pos])
    se = np.array([r["se"] for r in rows_pos])
    ax1.errorbar((share - 0.5) * 100, rate, yerr=se, marker="o", ms=5, lw=2,
                 capsize=3, color=C_POCOCK)
    ax1.set_xscale("log")
    ax1.set_xticks([0.1, 0.2, 0.5, 1.0, 2.0, 5.0])
    ax1.get_xaxis().set_major_formatter(lambda v, _: f"{v:g}")
    ax1.set_xlabel("True skew away from 50/50 (percentage points)")
    ax1.set_ylabel("Probability the SRM check fires")
    ax1.set_title(f"Detection power at {rows[0]['n_users']:,} users")
    ax1.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax1.axhline(0.8, color=C_NOMINAL, ls=":", lw=1.4)
    ax1.text(0.11, 0.82, "80%", fontsize=9, color=C_NOMINAL)

    cal = srm["calibration"]
    thr = np.array([r["threshold"] for r in cal])
    obs = np.array([r["false_alarm_rate"] for r in cal])
    obs_se = np.array([r["se"] for r in cal])
    ax2.errorbar(thr, obs, yerr=obs_se, fmt="o", ms=7, capsize=4, color=C_OBF,
                 label="measured", zorder=5)
    lim = [thr.min() * 0.5, thr.max() * 2]
    ax2.plot(lim, lim, ls=":", color=C_NOMINAL, lw=1.6, label="perfect calibration")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(*lim)
    ax2.set_ylim(*lim)
    ax2.set_xlabel("SRM threshold")
    ax2.set_ylabel("Measured false alarm rate")
    ax2.set_title("The check fires exactly as often as advertised")
    ax2.legend(loc="upper left")

    caption(fig, "Left: a half point skew is caught about 45 percent of the time "
                 "at this volume and a one point skew essentially always, so the "
                 "check is sensitive\nenough to find bugs too small to notice by "
                 "eye. Right: on genuinely fair traffic the check fires at its "
                 "stated threshold and no more often, which is\nwhat makes it safe "
                 "to run on every experiment without training people to ignore it.")
    return save(fig, "07_srm_sensitivity.png")


def fig_multiple(multiple: dict) -> Path:
    """Family-wise error rate against metric count, and the corrections."""
    rows = multiple["complete_null"]
    m = np.array([r["n_metrics"] for r in rows])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5))

    for key, colour, label, marker in (
            ("uncorrected", C_BAD, "uncorrected", "o"),
            ("benjamini_hochberg", C_POCOCK, "Benjamini-Hochberg", "s"),
            ("bonferroni", C_OBF, "Bonferroni", "^")):
        v = np.array([r[key]["fwer"] for r in rows])
        s = np.array([r[key]["se"] for r in rows])
        ax1.errorbar(m, v, yerr=s, marker=marker, ms=5, lw=2, capsize=3,
                     color=colour, label=label)
    theory = np.array([r["theoretical_fwer_uncorrected"] for r in rows])
    ax1.plot(m, theory, ls="--", lw=1.3, color="#9ca3af",
             label="theory: 1 - (1 - alpha)^m")
    ax1.axhline(0.05, color=C_NOMINAL, ls=":", lw=1.6, label="nominal 0.05")
    ax1.set_xlabel("Number of metrics tested at once")
    ax1.set_ylabel("Family-wise error rate")
    ax1.set_title("Testing many metrics, complete null")
    ax1.set_xticks(m)  # metric counts are integers, and only these were run
    ax1.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax1.legend(loc="upper left", fontsize=8.5)

    mixed = multiple["mixed"]["methods"]
    names = ["uncorrected", "bonferroni", "benjamini_hochberg"]
    labels = ["Uncorrected", "Bonferroni", "Benjamini-\nHochberg"]
    x = np.arange(3)
    w = 0.38
    fdr = [mixed[n]["fdr"] for n in names]
    fdr_se = [mixed[n]["fdr_se"] for n in names]
    found = [mixed[n]["true_effect_detection_rate"] for n in names]
    ax2.bar(x - w / 2, fdr, w, yerr=fdr_se, capsize=3, color=C_BAD,
            label="false discovery rate")
    ax2.bar(x + w / 2, found, w, color=C_POCOCK,
            label="share of real effects found")
    for i in range(3):
        ax2.text(i - w / 2, fdr[i] + 0.02, f"{fdr[i]:.3f}", ha="center", fontsize=8)
        ax2.text(i + w / 2, found[i] + 0.02, f"{found[i]:.3f}", ha="center",
                 fontsize=8)
    ax2.axhline(0.05, color=C_NOMINAL, ls=":", lw=1.6, label="FDR target 0.05")
    ax2.set_xticks(x, labels, fontsize=9)
    ax2.set_title("10 metrics, 3 with a real 2 point effect")
    ax2.set_ylabel("Rate")
    ax2.set_ylim(0, 1.0)
    ax2.legend(loc="upper center", fontsize=8.5)

    caption(fig, "Left: with ten independent metrics and no real effects, an "
                 "uncorrected dashboard produces at least one significant result "
                 "40 percent of the time.\nBoth corrections hold the rate at 5 "
                 "percent. Right: when some effects are real the corrections differ. "
                 "Bonferroni drives the false discovery rate lowest but\nfinds only "
                 "half the real effects; Benjamini-Hochberg keeps the false "
                 "discovery rate under target while finding noticeably more of them.")
    return save(fig, "08_multiple_comparisons.png")


def fig_confidence_sequence(sequential: dict) -> Path:
    """What anytime-valid intervals cost in width."""
    rows = sequential["interval_width"]
    n = np.array([r["n_per_arm"] for r in rows], dtype=float)
    fixed = np.array([r["fixed_half_width"] for r in rows])
    anytime = np.array([r["always_valid_half_width"] for r in rows])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    ax1.plot(n, fixed * 100, marker="o", ms=5, lw=2, color=C_FIXED,
             label="fixed-horizon 95% interval")
    ax1.plot(n, anytime * 100, marker="s", ms=5, lw=2, color=C_MSPRT,
             label="always-valid confidence sequence")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Users per arm")
    ax1.set_ylabel("Interval half width (pp)")
    ax1.set_title("Width of the interval you are allowed to watch")
    ax1.legend()

    ax2.plot(n, anytime / fixed, marker="s", ms=5, lw=2, color=C_MSPRT)
    ax2.axhline(1.0, color=C_NOMINAL, ls=":", lw=1.6, label="same width")
    ax2.set_xscale("log")
    ax2.set_xlabel("Users per arm")
    ax2.set_ylabel("Times wider than fixed horizon")
    ax2.set_title("The price of looking whenever you like")
    ax2.set_ylim(0, max(anytime / fixed) * 1.15)
    ax2.legend()

    caption(fig, "A fixed-horizon interval is only valid at the sample size you "
                 "committed to in advance. The confidence sequence is valid at "
                 "every sample size at once,\nand costs roughly 55 to 70 percent "
                 "extra width for that. It also narrows like sqrt(log n / n) "
                 "rather than sqrt(1 / n), which is why the ratio stops falling "
                 "and\nturns back upward rather than converging to one.")
    return save(fig, "09_confidence_sequence_width.png")


def fig_stopping_distribution(peeking: dict, sequential: dict) -> Path:
    """When the naive peeker stops, under the null. The anatomy of the inflation."""
    hist = np.array(peeking["bernoulli_null"]["stop_look_histogram"], dtype=float)
    n_reps = peeking["bernoulli_null"]["n_reps"]
    looks = np.arange(1, hist.size)
    share = hist[1:] / n_reps

    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    ax.bar(looks, share * 100, color=C_BAD, width=0.72)
    ax.set_xlabel("Look at which the analyst stopped and declared a winner")
    ax.set_ylabel("Share of all experiments (%)")
    ax.set_title("Where false positives come from, under no true effect")
    ax.set_xticks(looks[::2])
    total = share.sum()
    ax.text(0.97, 0.94, f"never stopped: {(1 - total):.1%}\n"
                        f"stopped at some point: {total:.1%}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9.5,
            color="#374151")
    caption(fig, "The first look contributes the full 4.8 percent, because no "
                 "earlier look could have already stopped the test. Every later "
                 "look adds only the\nchance of a first crossing given that no "
                 "earlier look crossed, which is why the bars decline. They decline "
                 "but never vanish, and that long tail is\nwhy the curve in figure 1 "
                 "keeps climbing instead of levelling off.")
    return save(fig, "10_stopping_distribution.png")


def save(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> int:
    t0 = time.time()
    missing = [n for n in ("peeking", "sequential", "power", "srm", "multiple")
               if not resultstore.exists(n)]
    if missing:
        print("Missing results: " + ", ".join(missing), file=sys.stderr)
        print("Run the study scripts first. See README.md.", file=sys.stderr)
        return 1

    peeking = resultstore.load("peeking")
    sequential = resultstore.load("sequential")
    power = resultstore.load("power")
    srm = resultstore.load("srm")
    multiple = resultstore.load("multiple")

    builders = [
        ("peeking false positive rate", lambda: fig_peeking(peeking)),
        ("per-look calibration", lambda: fig_marginal_calibration(peeking)),
        ("sequential boundaries", lambda: fig_boundaries(sequential)),
        ("method comparison", lambda: fig_method_comparison(sequential)),
        ("power and MDE", lambda: fig_power(power)),
        ("SRM demonstration", lambda: fig_srm(srm)),
        ("SRM sensitivity", lambda: fig_srm_sensitivity(srm)),
        ("multiple comparisons", lambda: fig_multiple(multiple)),
        ("confidence sequence width", lambda: fig_confidence_sequence(sequential)),
        ("stopping distribution",
         lambda: fig_stopping_distribution(peeking, sequential)),
    ]
    for label, fn in builders:
        path = fn()
        log(f"{label:30s} -> {path.name} ({path.stat().st_size // 1024} KB)", t0)

    log(f"wrote {len(builders)} figures to {FIG_DIR}", t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
