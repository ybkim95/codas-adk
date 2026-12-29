#!/usr/bin/env python3
"""Generate 4 Nature Medicine / NEJM-caliber Main Figures combining Nano Banana editorial
illustrations with razor-sharp empirical plots and plain biomedical English typography.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
AGG = json.loads((HERE / "agg_stats.json").read_text(encoding="utf-8"))

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.2,
    "axes.labelweight": "bold",
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.85,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

NAVY = "#1B3B6F"
BLUE = "#2E86AB"
TEAL = "#0E7C7B"
CRIMSON = "#B8332A"
AMBER = "#D97706"
SLATE = "#5C6B73"
PALE_RED = "#FADBD8"
PALE_BLUE = "#D6EAF8"


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.pdf")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"Saved {stem}.pdf/.png")


# =============================================================================
# FIGURE 1: Nano Banana Editorial Schematic + Quantitative E2E Audit
# =============================================================================
def make_fig1() -> None:
    fig = plt.figure(figsize=(13.2, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.22)

    # Panel A: Nano Banana editorial illustration + crisp vector annotations
    ax = fig.add_subplot(gs[0, 0])
    img = mpimg.imread(OUT_DIR / "nb_fig1_schematic.jpg")
    ax.imshow(img)
    H, W = img.shape[:2]
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    ax.set_title("a   Study partitioning and falsification-first autonomous discovery architecture", loc="left", pad=6)

    # Crisp Nature-style vector typography aligned to the Nano Banana icons (normalized coordinates)
    def lbl(nx, ny, text, col="#1C2833", sz=7.0, fw="bold", ha="center"):
        ax.text(nx * W, ny * H, text, color=col, fontsize=sz, fontweight=fw,
                ha=ha, va="center", linespacing=1.18,
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.82))

    lbl(0.14, 0.37, "1-min HR & steps", NAVY, 6.8)
    lbl(0.14, 0.61, "30-s sleep stages", NAVY, 6.8)
    lbl(0.14, 0.86, "EHR, survey & device", NAVY, 6.8)

    lbl(0.355, 0.68, "Park–Miller\nhash split\n(0 overlap)", NAVY, 6.7)
    lbl(0.47, 0.25, "Discovery (Share A)\n7 endpoints", TEAL, 6.8)
    lbl(0.625, 0.17, "4-round adversarial\nfalsification loop", BLUE, 6.8)
    lbl(0.685, 0.56, "Rejected\ncandidates", SLATE, 6.2, "normal")
    lbl(0.79, 0.21, "100% grounding\nfirewall", TEAL, 6.6)
    lbl(0.905, 0.51, "SHA-256 locked\nprotocol", NAVY, 6.6)

    lbl(0.625, 0.85, "Sealed holdout (Share B)\n(N = 13,247–13,325)", CRIMSON, 6.8)
    lbl(0.805, 0.85, "Single-shot\nconfirmation\n(α = 0.025)", CRIMSON, 6.8)

    # Panel B: Clean quantitative E2E scale & audit bars
    ax2 = fig.add_subplot(gs[0, 1])
    runs = [
        "Glycemic progression\n(ΔHbA1c | 2.1 h)",
        "Incident type 2\ndiabetes (2.2 h)",
        "Incident obstructive\nsleep apnea (2.8 h)",
    ]
    y = np.arange(len(runs))
    bh = 0.24
    llm_calls = [235, 211, 231]
    unique_ids = [121, 111, 128]
    grounded_n = [62, 93, 96]

    ax2.barh(y - bh, llm_calls, bh, label="Gemini 4 reasoning calls (100%)", color=NAVY, edgecolor="white")
    ax2.barh(y, unique_ids, bh, label="Unique ledger analyses (0 collisions)", color=BLUE, edgecolor="white")
    ax2.barh(y + bh, grounded_n, bh, label="Verified report claims (100% grounded)", color=TEAL, edgecolor="white")

    for i in range(len(runs)):
        ax2.text(llm_calls[i] + 5, y[i] - bh, f"{llm_calls[i]}", va="center", fontsize=7.2, color=NAVY, fontweight="bold")
        ax2.text(unique_ids[i] + 5, y[i], f"{unique_ids[i]}", va="center", fontsize=7.2, color=BLUE, fontweight="bold")
        ax2.text(grounded_n[i] + 5, y[i] + bh, f"{grounded_n[i]}/{grounded_n[i]}", va="center", fontsize=7.2, color=TEAL, fontweight="bold")

    ax2.invert_yaxis()
    ax2.set_ylim(2.55, -0.95)
    ax2.set_yticks(y)
    ax2.set_yticklabels(runs, fontsize=7.8, fontweight="bold")
    ax2.set_xlim(0, 295)
    ax2.set_xlabel("Verified count per autonomous campaign")
    ax2.set_title("b   Autonomous campaign scale & grounding integrity", loc="left", pad=6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, 1.01), ncol=1, frameon=True, facecolor="white", framealpha=0.96, fontsize=7.0)
    ax2.text(0.5, -0.20,
             "TRIPOD+AI compliance: 6/6 on all campaigns  |  Live Vision EDA: 16/16  |  Overclaim & privacy flags: 0",
             transform=ax2.transAxes, ha="center", va="top", fontsize=6.7, color=SLATE)

    _save(fig, "fig1_study_design_and_codas_audit")


# =============================================================================
# FIGURE 2: Pan-Disease Attrition Matrix & 5-Step Confounder Attenuation Ladders
# =============================================================================
def make_fig2() -> None:
    fig = plt.figure(figsize=(13.0, 4.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.30, 0.95, 0.95], wspace=0.30)

    ax = fig.add_subplot(gs[0, 0])
    endpoints = [
        "Type 2 diabetes (5,897 / 218)",
        "Glycemic change ΔHbA1c (980)",
        "Sleep apnea (5,710 / 492)",
        "Atrial fibrillation (6,687 / 171)",
        "Heart failure (6,712 / 149)",
        "Chronic kidney disease (6,508 / 173)",
        "Depression (5,055 / 526)",
        "Renal decline ΔeGFR (328)",
    ]
    stages = ["Unadjusted /\nbase screen", "Full 17–22\nconfounders", "Independent of\nincumbents (A)", "Confirmed in\nShare B"]
    mat = np.array([
        [6, 1, 0, 0],
        [3, 0, 0, 0],
        [5, 3, 1, 0],
        [0, 0, 0, 0],
        [2, 0, 0, 0],
        [11, 0, 0, 0],
        [2, 1, 0, 0],
        [0, 0, 0, 0],
    ], dtype=float)
    labels = [
        ["6 (incl. RHR)", "1 (RHR)", "0 novel*", "0 (falsified)"],
        ["3 (raw)", "0 / 29", "0", "—"],
        ["5 (imputed)", "1 (obs. BMI)", "1 (q = 0.058)", "0 (falsified)"],
        ["0", "0", "0", "—"],
        ["2 (sleep)", "0 novel", "0", "—"],
        ["11 (no age)", "0 (+age)", "0", "—"],
        ["2", "1 (steps)", "0 novel", "—"],
        ["0", "0", "0", "—"],
    ]
    cmap = mpl.colors.LinearSegmentedColormap.from_list("npg", ["#F8F9F9", "#AED6F1", "#2E86AB", "#1B3B6F"])
    ax.imshow(np.log1p(mat), cmap=cmap, aspect="auto", vmin=0, vmax=2.6)
    for i in range(len(endpoints)):
        for j in range(len(stages)):
            txt = labels[i][j]
            col = "white" if mat[i, j] >= 5 else (CRIMSON if "falsified" in txt else "#1C2833")
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.9, color=col,
                    fontweight="bold" if (mat[i, j] > 0 or "falsified" in txt) else "normal")
    ax.set_xticks(np.arange(len(stages)))
    ax.set_xticklabels(stages, fontsize=7.2, fontweight="bold")
    ax.set_yticks(np.arange(len(endpoints)))
    ax.set_yticklabels(endpoints, fontsize=7.1)
    ax.set_title("a   Pan-disease biomarker attrition (Share A → B)", loc="left", pad=8)
    ax.text(0.0, -0.15, "*Incumbent nocturnal resting heart rate (Share A obese non-OSA HR = 1.852) was tested in Share B and falsified.",
            transform=ax.transAxes, fontsize=6.4, color=SLATE, style="italic")

    step_keys = ["unadjusted", "age_sex", "plus_obs_bmi", "plus_all_confs", "plus_incumbents"]
    step_lbls = ["Unadjusted", "+ Age & sex", "+ Observed BMI", "+ All 17 confounders", "+ Wearable incumbents"]
    y = np.arange(len(step_keys))
    off = 0.14

    # Panel B: Daily step count -> OSA ladder
    ax2 = fig.add_subplot(gs[0, 1])
    la_s, lb_s = AGG["ladders"]["sa_osa_steps"], AGG["ladders"]["sb_osa_steps"]
    ax2.axvline(1.0, color="#7F8C8D", ls="--", lw=0.9)
    for i, k in enumerate(step_keys):
        da, db = la_s[k], lb_s[k]
        ax2.errorbar(da["hr"], y[i] - off, xerr=[[da["hr"] - da["lo"]], [da["hi"] - da["hr"]]],
                     fmt="o", color=BLUE, ecolor=BLUE, elinewidth=1.5, capsize=2.8, markersize=5.5,
                     label="Discovery (Share A)" if i == 0 else None)
        ax2.errorbar(db["hr"], y[i] + off, xerr=[[db["hr"] - db["lo"]], [db["hi"] - db["hr"]]],
                     fmt="s", color=CRIMSON, ecolor=CRIMSON, elinewidth=1.5, capsize=2.8, markersize=5.5,
                     label="Holdout (Share B)" if i == 0 else None)
    ax2.invert_yaxis()
    ax2.set_yticks(y)
    ax2.set_yticklabels(step_lbls, fontsize=7.4)
    ax2.set_xlim(0.55, 1.12)
    ax2.set_xlabel("Hazard ratio per 1 SD (95% CI)")
    ax2.set_title("b   Daily steps → sleep apnea ladder", loc="left", pad=8)
    ax2.legend(loc="lower left", fontsize=6.9, frameon=True, facecolor="white")
    ax2.annotate("Observed BMI removes\n>55% of log-hazard", xy=(0.85, 2.0), xytext=(0.57, 3.05),
                 fontsize=6.6, color=CRIMSON, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.0),
                 bbox=dict(boxstyle="round,pad=0.25", facecolor=PALE_RED, edgecolor=CRIMSON, lw=0.7))

    # Panel C: Sedentary-bout variability -> OSA ladder
    ax3 = fig.add_subplot(gs[0, 2])
    la_c, lb_c = AGG["ladders"]["sa_osa_sedcv"], AGG["ladders"]["sb_osa_sedcv"]
    ax3.axvline(1.0, color="#7F8C8D", ls="--", lw=0.9)
    for i, k in enumerate(step_keys):
        da, db = la_c[k], lb_c[k]
        ax3.errorbar(da["hr"], y[i] - off, xerr=[[da["hr"] - da["lo"]], [da["hi"] - da["hr"]]],
                     fmt="o", color=BLUE, ecolor=BLUE, elinewidth=1.5, capsize=2.8, markersize=5.5,
                     label="Discovery (Share A)" if i == 0 else None)
        ax3.errorbar(db["hr"], y[i] + off, xerr=[[db["hr"] - db["lo"]], [db["hi"] - db["hr"]]],
                     fmt="s", color=CRIMSON, ecolor=CRIMSON, elinewidth=1.5, capsize=2.8, markersize=5.5,
                     label="Holdout (Share B)" if i == 0 else None)
    ax3.invert_yaxis()
    ax3.set_yticks(y)
    ax3.set_yticklabels([""] * len(step_lbls))
    ax3.set_xlim(0.88, 1.38)
    ax3.set_xlabel("Hazard ratio per 1 SD (95% CI)")
    ax3.set_title("c   Sedentary variability → sleep apnea", loc="left", pad=8)
    ax3.legend(loc="lower right", fontsize=6.9, frameon=True, facecolor="white")
    ax3.text(1.16, 3.15, "Share B null once\nobserved BMI added\n(P = 0.42–0.82)",
             fontsize=6.6, color=CRIMSON, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", facecolor=PALE_RED, edgecolor=CRIMSON, lw=0.7))

    _save(fig, "fig2_pan_disease_attrition_and_ladders")


# =============================================================================
# FIGURE 3: Nano Banana Mechanism + Empirical Missing-BMI x Follow-Up Trap
# =============================================================================
def make_fig3() -> None:
    fig = plt.figure(figsize=(13.6, 8.2))
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.46)

    # Panel A: Nano Banana enrollment-wave mechanism diagram + clean vector labels
    ax0 = fig.add_subplot(gs[0, 0])
    img3 = mpimg.imread(OUT_DIR / "nb_fig3_mechanism.jpg")
    ax0.imshow(img3)
    H, W = img3.shape[:2]
    ax0.set_xlim(0, W)
    ax0.set_ylim(H, 0)
    ax0.axis("off")
    ax0.set_title("a   Enrollment-wave mechanism of informative BMI missingness", loc="left", pad=8)

    ax0.text(0.06 * W, 0.16 * H, "Early wearable-first enrollees (missing baseline clinic BMI)",
             color=TEAL, fontsize=7.4, fontweight="bold", ha="left")
    ax0.text(0.55 * W, 0.44 * H, "3.2×–3.5× longer follow-up  (median 4.5–5.4 yr; higher cumulative OSA)",
             color="#1C2833", fontsize=6.8, ha="center")
    ax0.text(0.25 * W, 0.56 * H, "Recent clinical enrollees (observed baseline clinic BMI)",
             color=NAVY, fontsize=7.4, fontweight="bold", ha="left")
    ax0.text(0.62 * W, 0.77 * H, "Shorter follow-up  (median 1.3–1.7 yr; lower cumulative OSA)",
             color="#1C2833", fontsize=6.8, ha="center")
    ax0.text(0.91 * W, 0.87 * H, "Administrative\ncensoring (6.8 yr)",
             color=SLATE, fontsize=6.6, fontweight="bold", ha="center")

    # Panel B: Empirical BMI Missingness Rate by Follow-Up Year
    ax1 = fig.add_subplot(gs[0, 1])
    ba = AGG["bmi_miss_by_fu_year"]["share_a"]
    bb = AGG["bmi_miss_by_fu_year"]["share_b"]
    bins = [x["bin"] for x in ba]
    xa = np.arange(len(bins))
    ya = [x["bmi_miss_pct"] for x in ba]
    yb = [x["bmi_miss_pct"] for x in bb]

    ax1.plot(xa, ya, "-o", color=BLUE, lw=2.2, markersize=6, label=r"Discovery Share A ($\rho = +0.315, P < 10^{-16}$)")
    ax1.plot(xa, yb, "-s", color=TEAL, lw=2.2, markersize=6, label=r"Sealed Share B ($\rho = +0.335, P < 10^{-300}$)")
    ax1.fill_between(xa, ya, yb, color="#AED6F1", alpha=0.22)
    for i in (0, 2, 6):
        ax1.text(xa[i], ya[i] - 4.8, f"{ya[i]:.1f}%", ha="center", fontsize=6.8, color=BLUE, fontweight="bold")
        ax1.text(xa[i], yb[i] + 2.6, f"{yb[i]:.1f}%", ha="center", fontsize=6.8, color=TEAL, fontweight="bold")
    ax1.set_xticks(xa)
    ax1.set_xticklabels(bins)
    ax1.set_ylim(10, 74)
    ax1.set_xlabel("Follow-up duration stratum (years)")
    ax1.set_ylabel("Baseline BMI missingness (%)")
    ax1.set_title("b   Baseline BMI missingness triples with follow-up duration", loc="left", pad=8)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", fontsize=7.2)

    # Panel C: Follow-Up Duration Quantiles by BMI Missingness
    ax2 = fig.add_subplot(gs[1, 0])
    fm = AGG["fu_by_bmi_miss"]
    groups = [
        ("Share A\nObserved BMI", fm["share_a"]["obs_bmi"], BLUE),
        ("Share A\nMissing BMI", fm["share_a"]["miss_bmi"], CRIMSON),
        ("Share B\nObserved BMI", fm["share_b"]["obs_bmi"], TEAL),
        ("Share B\nMissing BMI", fm["share_b"]["miss_bmi"], AMBER),
    ]
    y2 = np.arange(len(groups))
    for i, (lbl, d, col) in enumerate(groups):
        ax2.plot([d["q10"], d["q90"]], [i, i], color=col, lw=1.4, alpha=0.8)
        ax2.plot([d["q10"], d["q10"]], [i - 0.12, i + 0.12], color=col, lw=1.4)
        ax2.plot([d["q90"], d["q90"]], [i - 0.12, i + 0.12], color=col, lw=1.4)
        ax2.add_patch(FancyBboxPatch((d["q25"], i - 0.22), d["q75"] - d["q25"], 0.44,
                                     boxstyle="round,pad=0.0,rounding_size=0.04",
                                     facecolor=col, edgecolor=col, alpha=0.28, lw=1.2))
        ax2.plot([d["med"], d["med"]], [i - 0.23, i + 0.23], color=col, lw=2.6)
        ax2.text(2560, i, f"Med {d['med']:.0f} d\nOSA {d['osa_pct']:.1f}%", va="center", ha="left",
                 fontsize=7.0, color=col, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_yticks(y2)
    ax2.set_yticklabels([g[0] for g in groups], fontsize=7.5, fontweight="bold")
    ax2.set_xlim(0, 3180)
    ax2.set_xticks([0, 500, 1000, 1500, 2000, 2500])
    ax2.set_xlabel("Follow-up time (days; IQR box and 10th–90th percentile whiskers)")
    ax2.set_title("c   Empirical follow-up divergence by BMI ascertainment", loc="left", pad=8)
    ax2.axhline(1.5, color="#D5D8DC", ls=":", lw=1.0)

    # Panel D: Imputation Inflation vs Observed-BMI Complete Cases (Steps -> OSA)
    ax3 = fig.add_subplot(gs[1, 1])
    y_lbls = [
        "Share A: Pooled MI (N = 5,710)",
        "Share A: Obs. BMI CC (n = 3,329)",
        "Share B: Pooled imp. (N = 13,247)",
        "Share B: Obs. BMI CC (n = 6,826)",
    ]
    hrs = [0.841, 0.8931, 0.8087, 0.8981]
    lo = [np.exp(np.log(0.841) - 1.96 * 0.0579), np.exp(np.log(0.8931) - 1.96 * 0.0744), 0.7532, 0.8071]
    hi = [np.exp(np.log(0.841) + 1.96 * 0.0579), np.exp(np.log(0.8931) + 1.96 * 0.0744), 0.8682, 0.9992]
    p_s = ["HR 0.841, P = 0.0028", "HR 0.893, P = 0.129", "HR 0.809, P = 4.6×10⁻⁹", "HR 0.898, P = 0.048"]
    cols3 = [CRIMSON, SLATE, CRIMSON, TEAL]
    y3 = np.array([0, 0.85, 2.0, 2.85])
    ax3.axvline(1.0, color="#7F8C8D", ls="--", lw=1.0)
    for i in range(4):
        ax3.errorbar(hrs[i], y3[i], xerr=[[hrs[i] - lo[i]], [hi[i] - hrs[i]]],
                     fmt="o", color=cols3[i], ecolor=cols3[i], elinewidth=1.8, capsize=3.5, markersize=6.5)
        txt_p = r"HR 0.809, $P = 4.6\times 10^{-9}$" if i == 2 else p_s[i]
        ax3.text(1.05, y3[i], txt_p, va="center", ha="left", fontsize=7.1,
                 color=cols3[i], fontweight="bold" if i in (0, 2) else "normal")
    ax3.invert_yaxis()
    ax3.set_yticks(y3)
    ax3.set_yticklabels(y_lbls, fontsize=7.4)
    ax3.set_xlim(0.72, 1.35)
    ax3.axhline(1.425, color="#D5D8DC", ls=":", lw=1.0)
    ax3.set_xlabel("Mean daily step count → incident sleep apnea (HR per 1 SD)")
    ax3.set_title("d   Imputation inflates adiposity-coupled wearable signals", loc="left", pad=8)

    _save(fig, "fig3_informative_bmi_missingness_trap")


# =============================================================================
# FIGURE 4: Real KM Curves + Physiological Parity + NEJM-Style Forest Plot
# =============================================================================
def make_fig4() -> None:
    fig = plt.figure(figsize=(13.0, 8.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.95, 1.25], hspace=0.40, wspace=0.30)

    # Panel A & B: Real KM Cumulative Incidence Curves
    for idx, (sp, title, p_txt, hr_txt) in enumerate([
        ("share_a", "a   Discovery (Share A): obese non-OSA T2D", "Adjusted HR 1.852 (P = 5.3×10⁻⁵)", "median 67.0 bpm"),
        ("share_b", "b   Sealed holdout (Share B): obese non-OSA T2D", "Adjusted HR 1.085 (P = 0.619; falsified)", "median 67.5 bpm"),
    ]):
        ax = fig.add_subplot(gs[0, idx])
        km = AGG["km_t2d_obese_non_osa"][sp]
        d_hi = [x["day"] / 365.25 for x in km["high_rhr"]]
        c_hi = [x["cum_inc_pct"] for x in km["high_rhr"]]
        d_lo = [x["day"] / 365.25 for x in km["low_rhr"]]
        c_lo = [x["cum_inc_pct"] for x in km["low_rhr"]]

        ax.step(d_hi, c_hi, where="post", color=CRIMSON, lw=2.1, label=f"Nocturnal RHR ≥ {hr_txt}")
        ax.step(d_lo, c_lo, where="post", color=BLUE, lw=2.1, ls="--", label="Nocturnal RHR < median")
        ax.fill_between(d_hi, c_lo, c_hi, step="post", color=CRIMSON if idx == 0 else SLATE, alpha=0.10)
        ax.set_xlim(0, 7.0)
        ax.set_ylim(0, 17.5)
        ax.set_xlabel("Follow-up time (years)")
        ax.set_ylabel("Cumulative T2D incidence (%)")
        ax.set_title(title, loc="left", pad=8)
        ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=6.9)
        txt_box = r"Adjusted HR 1.852 ($P = 5.3\times 10^{-5}$)" if idx == 0 else p_txt
        ax.text(0.96, 0.08, txt_box, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=6.9, fontweight="bold", color=BLUE if idx == 0 else CRIMSON,
                bbox=dict(boxstyle="round,pad=0.28", facecolor=PALE_BLUE if idx == 0 else PALE_RED,
                          edgecolor=BLUE if idx == 0 else CRIMSON, lw=0.8))

    # Panel C: Share-A vs Share-B Physiological Correlation Parity
    ax_p = fig.add_subplot(gs[0, 2])
    r_a = np.array([+0.2133, -0.2482, +0.2885, -0.2400, +0.1281, +0.0312, -0.0933, +0.0897])
    r_b = np.array([+0.2295, -0.2632, +0.2630, -0.2338, +0.1357, +0.0255, -0.1297, +0.0423])
    plabels = ["RHR–BMI", "RHR–Steps", "RHR–Sex", "RHR–Age", "BMI–T2D", "Age–T2D", "SedCV–Steps", "RHR–T2D\n(halved)"]
    is_att = np.array([False] * 7 + [True])
    ax_p.plot([-0.32, 0.34], [-0.32, 0.34], ls="--", color="#95A5A6", lw=1.0, label="y = x (exact parity)")
    ax_p.scatter(r_a[~is_att], r_b[~is_att], color=NAVY, s=46, zorder=3, label="Reference pairs")
    ax_p.scatter(r_a[is_att], r_b[is_att], color=CRIMSON, s=62, marker="D", zorder=4, label="RHR–T2D")
    offs = [(-0.14, 0.015), (0.02, -0.045), (-0.09, 0.035), (0.02, 0.025), (0.015, 0.025), (-0.11, 0.035), (0.015, -0.045), (0.018, -0.055)]
    for i, txt in enumerate(plabels):
        ax_p.annotate(txt, (r_a[i], r_b[i]), xytext=(r_a[i] + offs[i][0], r_b[i] + offs[i][1]),
                      fontsize=6.4, color=CRIMSON if is_att[i] else "#2C3E50", fontweight="bold" if is_att[i] else "normal")
    ax_p.set_xlim(-0.32, 0.34)
    ax_p.set_ylim(-0.32, 0.34)
    ax_p.set_xlabel("Discovery Share-A correlation (r)")
    ax_p.set_ylabel("Holdout Share-B correlation (r)")
    ax_p.set_title("c   Cross-split physiological parity", loc="left", pad=8)
    ax_p.legend(loc="upper left", fontsize=6.6, frameon=True, facecolor="white")

    # Panel D: Full-width NEJM-style Table-Embedded Forest Plot
    ax3 = fig.add_subplot(gs[1, :])
    rows = [
        ("Primary T2D: Nocturnal RHR in obese non-OSA (α = 0.025)", 1.8519, 1.3736, 2.4967, 1.0846, 0.7871, 1.4946, "5.3e-5", "0.619", "1,102 / 51"),
        ("Secondary T2D: Obese non-OSA (365-day landmark lag)",     1.3537, 1.0498, 1.7456, 1.1016, 0.7604, 1.5961, "0.020",  "0.609", "861 / 40"),
        ("Secondary T2D: All observed-BMI complete cases",          1.5589, 1.2760, 1.9046, 1.0763, 0.8727, 1.3274, "1.4e-5", "0.492", "4,249 / 111"),
        ("Secondary T2D: Non-obese complete cases (BMI < 30)",      1.1164, 0.7928, 1.5721, 1.0003, 0.6986, 1.4323, "0.528",  "0.999", "2,754 / 35"),
        ("Primary OSA: Sedentary-bout variability + incumbents",    1.1960, 1.0710, 1.3350, 1.0399, 0.9279, 1.1655, "0.0015", "0.501", "4,124 / 303"),
        ("Secondary OSA: Sedentary variability (365-day lag)",      1.1730, 1.0210, 1.3480, 1.0656, 0.9280, 1.2237, "0.024",  "0.367", "3,103 / 192"),
        ("Secondary OSA: Sedentary variability (drug-naive CC)",    1.2880, 1.0990, 1.5090, 1.1355, 0.9727, 1.3254, "0.0017", "0.107", "2,320 / 128"),
        ("Disambiguation OSA: Prolonged sitting (≥60-min bouts)",   np.nan, np.nan, np.nan, 1.0535, 0.9340, 1.1884, "—",      "0.396", "4,126 / 303"),
    ]
    y = np.arange(len(rows))
    off = 0.16
    ax3.axvline(1.0, color="#7F8C8D", ls="--", lw=1.0)
    ax3.axhline(3.5, color="#BDC3C7", ls="-", lw=0.9)

    for i, (lbl, sa_h, sa_l, sa_u, sb_h, sb_l, sb_u, pa, pb, n_ev) in enumerate(rows):
        if np.isfinite(sa_h):
            ax3.errorbar(sa_h, y[i] - off, xerr=[[sa_h - sa_l], [sa_u - sa_h]],
                         fmt="o", color=BLUE, ecolor=BLUE, elinewidth=1.5, capsize=2.8, markersize=5.5,
                         label="Discovery (Share A)" if i == 0 else None)
        ax3.errorbar(sb_h, y[i] + off, xerr=[[sb_h - sb_l], [sb_u - sb_h]],
                     fmt="s", color=CRIMSON, ecolor=CRIMSON, elinewidth=1.5, capsize=2.8, markersize=5.5,
                     label="Sealed holdout (Share B)" if i == 0 else None)
        ax3.text(2.60, y[i], f"{n_ev}", va="center", ha="left", fontsize=7.0, color="#2C3E50")
        ax3.text(2.98, y[i], f"{sb_h:.3f} ({sb_l:.2f}–{sb_u:.2f})", va="center", ha="left", fontsize=7.0, color=CRIMSON, fontweight="bold" if i in (0, 4) else "normal")
        ax3.text(3.60, y[i], f"A: {pa}  |  B: {pb}", va="center", ha="left", fontsize=7.0, color="#1C2833")

    ax3.text(2.60, -0.58, "Share B N/Ev", fontsize=7.3, fontweight="bold", color="#1C2833")
    ax3.text(2.98, -0.58, "Share B HR (95% CI)", fontsize=7.3, fontweight="bold", color=CRIMSON)
    ax3.text(3.60, -0.58, "Two-sided P value", fontsize=7.3, fontweight="bold", color="#1C2833")

    ax3.invert_yaxis()
    ax3.set_ylim(7.6, -1.05)
    ax3.set_yticks(y)
    ax3.set_yticklabels([r[0] for r in rows], fontsize=7.4, fontweight="bold")
    ax3.set_xlim(0.65, 4.35)
    ax3.set_xticks([0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5])
    ax3.set_xlabel("Adjusted hazard ratio per 1 SD (95% CI)   |   Share-B 5-fold CV ΔC-index: T2D = −0.0060, OSA = −0.0003")
    ax3.set_title("d   Pre-registered single-shot sealed Share-B confirmatory forest plot", loc="left", pad=16)
    ax3.legend(loc="lower center", bbox_to_anchor=(0.30, 0.02), ncol=2, frameon=True, facecolor="white", fontsize=7.3)

    _save(fig, "fig4_sealed_share_b_confirmatory")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("ALL 4 REDESIGNED NATURE-CALIBER FIGURES GENERATED.")
