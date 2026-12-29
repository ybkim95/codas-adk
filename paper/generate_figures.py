#!/usr/bin/env python3
"""Generate 4 ultra-clean, minimalist Nature Medicine Main Figures.

Design principles:
- Generous whitespace, zero cramped parentheses, zero cluttered callout boxes.
- Plain, immediate biomedical labels that any clinician or scientist reads at a glance.
- All statistical details live in concise Nature-length captions and Tables.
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
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.labelweight": "normal",
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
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
    "savefig.pad_inches": 0.10,
})

NAVY = "#1B3B6F"
BLUE = "#2E86AB"
TEAL = "#0E7C7B"
CRIMSON = "#B8332A"
AMBER = "#D97706"
SLATE = "#5C6B73"


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.pdf")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"Saved {stem}.pdf/.png")


# =============================================================================
# FIGURE 1: Minimalist Nano Banana Schematic + Clean Audit Bar Chart
# =============================================================================
def make_fig1() -> None:
    fig = plt.figure(figsize=(13.0, 4.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.58, 1.0], wspace=0.26)

    ax = fig.add_subplot(gs[0, 0])
    img = mpimg.imread(OUT_DIR / "nb_fig1_schematic.jpg")
    ax.imshow(img)
    H, W = img.shape[:2]
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    ax.set_title("a   Study architecture and holdout partition", loc="left", pad=8)

    def lbl(nx, ny, text, col="#1C2833", sz=7.2, fw="bold"):
        ax.text(nx * W, ny * H, text, color=col, fontsize=sz, fontweight=fw,
                ha="center", va="center", linespacing=1.18,
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.85))

    lbl(0.14, 0.37, "Heart rate & steps", NAVY, 7.0)
    lbl(0.14, 0.61, "Sleep stages", NAVY, 7.0)
    lbl(0.14, 0.86, "Clinical records", NAVY, 7.0)
    lbl(0.355, 0.68, "Hash split", NAVY, 7.0)
    lbl(0.47, 0.25, "Discovery", TEAL, 7.2)
    lbl(0.625, 0.16, "Adversarial falsification", BLUE, 7.1)
    lbl(0.685, 0.56, "Rejected", SLATE, 6.6, "normal")
    lbl(0.79, 0.20, "Grounding check", TEAL, 7.0)
    lbl(0.905, 0.52, "Locked protocol", NAVY, 7.0)
    lbl(0.625, 0.85, "Sealed holdout", CRIMSON, 7.2)
    lbl(0.805, 0.85, "Single-shot test", CRIMSON, 7.1)

    ax2 = fig.add_subplot(gs[0, 1])
    runs = ["Glycemic change", "Type 2 diabetes", "Sleep apnea"]
    y = np.arange(len(runs))
    bh = 0.23
    llm_calls = [235, 211, 231]
    unique_ids = [121, 111, 128]
    grounded_n = [62, 93, 96]

    ax2.barh(y - bh, llm_calls, bh, label="Reasoning calls", color=NAVY, edgecolor="white")
    ax2.barh(y, unique_ids, bh, label="Unique analyses", color=BLUE, edgecolor="white")
    ax2.barh(y + bh, grounded_n, bh, label="Verified claims", color=TEAL, edgecolor="white")

    for i in range(len(runs)):
        ax2.text(llm_calls[i] + 5, y[i] - bh, f"{llm_calls[i]}", va="center", fontsize=7.6, color=NAVY, fontweight="bold")
        ax2.text(unique_ids[i] + 5, y[i], f"{unique_ids[i]}", va="center", fontsize=7.6, color=BLUE, fontweight="bold")
        ax2.text(grounded_n[i] + 5, y[i] + bh, f"{grounded_n[i]}", va="center", fontsize=7.6, color=TEAL, fontweight="bold")

    ax2.invert_yaxis()
    ax2.set_ylim(2.55, -0.85)
    ax2.set_yticks(y)
    ax2.set_yticklabels(runs, fontsize=8.2, fontweight="bold")
    ax2.set_xlim(0, 285)
    ax2.set_xlabel("Count per autonomous campaign")
    ax2.set_title("b   Autonomous campaign scale", loc="left", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, 1.02), ncol=3, frameon=False, fontsize=7.2, columnspacing=0.9, handletextpad=0.4)

    _save(fig, "fig1_study_design_and_codas_audit")


# =============================================================================
# FIGURE 2: Clean Attrition Heatmap + Uncluttered 5-Step Attenuation Ladders
# =============================================================================
def make_fig2() -> None:
    fig = plt.figure(figsize=(12.8, 4.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.0], wspace=0.34)

    ax = fig.add_subplot(gs[0, 0])
    endpoints = [
        "Type 2 diabetes",
        "Glycemic change",
        "Sleep apnea",
        "Atrial fibrillation",
        "Heart failure",
        "Kidney disease",
        "Depression",
        "Renal decline",
    ]
    stages = ["Base\nscreen", "Full\nconfs.", "Beyond\nincumb.", "Sealed\nholdout"]
    mat = np.array([
        [6, 1, 0, 0],
        [3, 0, 0, 0],
        [5, 1, 1, 0],
        [0, 0, 0, 0],
        [2, 0, 0, 0],
        [11, 0, 0, 0],
        [2, 1, 0, 0],
        [0, 0, 0, 0],
    ], dtype=float)
    labels = [
        ["6", "1", "0", "0"],
        ["3", "0", "0", "—"],
        ["5", "1", "1", "0"],
        ["0", "0", "0", "—"],
        ["2", "0", "0", "—"],
        ["11", "0", "0", "—"],
        ["2", "1", "0", "—"],
        ["0", "0", "0", "—"],
    ]
    cmap = mpl.colors.LinearSegmentedColormap.from_list("npg", ["#F8F9F9", "#AED6F1", "#2E86AB", "#1B3B6F"])
    ax.imshow(np.log1p(mat), cmap=cmap, aspect="auto", vmin=0, vmax=2.6)
    for i in range(len(endpoints)):
        for j in range(len(stages)):
            txt = labels[i][j]
            col = "white" if mat[i, j] >= 5 else (CRIMSON if (j == 3 and txt == "0") else "#1C2833")
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.2, color=col,
                    fontweight="bold" if (mat[i, j] > 0 or (j == 3 and txt == "0")) else "normal")
    ax.set_xticks(np.arange(len(stages)))
    ax.set_xticklabels(stages, fontsize=7.8, fontweight="bold")
    ax.set_yticks(np.arange(len(endpoints)))
    ax.set_yticklabels(endpoints, fontsize=8.0)
    ax.set_title("a   Surviving wearable signals", loc="left", pad=10)

    step_keys = ["unadjusted", "age_sex", "plus_obs_bmi", "plus_all_confs", "plus_incumbents"]
    step_lbls = ["Unadjusted", "Age and sex", "Observed BMI", "All confounders", "Wearables"]
    y = np.arange(len(step_keys))
    off = 0.14

    ax2 = fig.add_subplot(gs[0, 1])
    la_s, lb_s = AGG["ladders"]["sa_osa_steps"], AGG["ladders"]["sb_osa_steps"]
    ax2.axvline(1.0, color="#95A5A6", ls="--", lw=0.9)
    for i, k in enumerate(step_keys):
        da, db = la_s[k], lb_s[k]
        ax2.errorbar(da["hr"], y[i] - off, xerr=[[da["hr"] - da["lo"]], [da["hi"] - da["hr"]]],
                     fmt="o", color=BLUE, ecolor=BLUE, elinewidth=1.6, capsize=3.0, markersize=5.8,
                     label="Discovery" if i == 0 else None)
        ax2.errorbar(db["hr"], y[i] + off, xerr=[[db["hr"] - db["lo"]], [db["hi"] - db["hr"]]],
                     fmt="s", color=CRIMSON, ecolor=CRIMSON, elinewidth=1.6, capsize=3.0, markersize=5.8,
                     label="Holdout" if i == 0 else None)
    ax2.invert_yaxis()
    ax2.set_yticks(y)
    ax2.set_yticklabels(step_lbls, fontsize=8.0)
    ax2.set_xlim(0.55, 1.10)
    ax2.set_xlabel("Hazard ratio per SD")
    ax2.set_title("b   Daily steps and sleep apnea", loc="left", pad=10)
    ax2.legend(loc="lower left", frameon=False, fontsize=7.8)

    ax3 = fig.add_subplot(gs[0, 2])
    la_c, lb_c = AGG["ladders"]["sa_osa_sedcv"], AGG["ladders"]["sb_osa_sedcv"]
    ax3.axvline(1.0, color="#95A5A6", ls="--", lw=0.9)
    for i, k in enumerate(step_keys):
        da, db = la_c[k], lb_c[k]
        ax3.errorbar(da["hr"], y[i] - off, xerr=[[da["hr"] - da["lo"]], [da["hi"] - da["hr"]]],
                     fmt="o", color=BLUE, ecolor=BLUE, elinewidth=1.6, capsize=3.0, markersize=5.8,
                     label="Discovery" if i == 0 else None)
        ax3.errorbar(db["hr"], y[i] + off, xerr=[[db["hr"] - db["lo"]], [db["hi"] - db["hr"]]],
                     fmt="s", color=CRIMSON, ecolor=CRIMSON, elinewidth=1.6, capsize=3.0, markersize=5.8,
                     label="Holdout" if i == 0 else None)
    ax3.invert_yaxis()
    ax3.set_yticks(y)
    ax3.set_yticklabels([""] * len(step_lbls))
    ax3.set_xlim(0.88, 1.36)
    ax3.set_xlabel("Hazard ratio per SD")
    ax3.set_title("c   Sedentary variability and sleep apnea", loc="left", pad=10)
    ax3.legend(loc="lower right", frameon=False, fontsize=7.8)

    _save(fig, "fig2_pan_disease_attrition_and_ladders")


# =============================================================================
# FIGURE 3: Minimalist Mechanism + Empirical Missing-BMI x Follow-Up Trap
# =============================================================================
def make_fig3() -> None:
    fig = plt.figure(figsize=(13.2, 8.0))
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.42)

    # Panel A: Nano Banana mechanism illustration with minimal clean labels
    ax0 = fig.add_subplot(gs[0, 0])
    img3 = mpimg.imread(OUT_DIR / "nb_fig3_mechanism.jpg")
    ax0.imshow(img3)
    H, W = img3.shape[:2]
    ax0.set_xlim(0, W)
    ax0.set_ylim(H, 0)
    ax0.axis("off")
    ax0.set_title("a   Enrollment-wave missingness mechanism", loc="left", pad=8)

    ax0.text(0.06 * W, 0.16 * H, "Early wearable enrollees", color=TEAL, fontsize=8.2, fontweight="bold", ha="left")
    ax0.text(0.55 * W, 0.44 * H, "Missing baseline BMI, long follow-up", color="#2C3E50", fontsize=7.4, ha="center")
    ax0.text(0.25 * W, 0.56 * H, "Recent clinical enrollees", color=NAVY, fontsize=8.2, fontweight="bold", ha="left")
    ax0.text(0.62 * W, 0.77 * H, "Observed baseline BMI, shorter follow-up", color="#2C3E50", fontsize=7.4, ha="center")
    ax0.text(0.91 * W, 0.88 * H, "Censoring", color=SLATE, fontsize=7.2, fontweight="bold", ha="center")

    # Panel B: BMI Missingness Rate by Follow-Up Year
    ax1 = fig.add_subplot(gs[0, 1])
    ba = AGG["bmi_miss_by_fu_year"]["share_a"]
    bb = AGG["bmi_miss_by_fu_year"]["share_b"]
    bins = ["0–1", "1–2", "2–3", "3–4", "4–5", "5–6", "6–7"]
    xa = np.arange(len(bins))
    ya = [x["bmi_miss_pct"] for x in ba]
    yb = [x["bmi_miss_pct"] for x in bb]

    ax1.plot(xa, ya, "-o", color=BLUE, lw=2.2, markersize=6, label="Discovery")
    ax1.plot(xa, yb, "-s", color=TEAL, lw=2.2, markersize=6, label="Sealed holdout")
    ax1.fill_between(xa, ya, yb, color="#AED6F1", alpha=0.20)
    ax1.text(0, ya[0] - 5.2, f"{ya[0]:.0f}%", ha="center", fontsize=7.4, color=BLUE, fontweight="bold")
    ax1.text(6, ya[6] - 5.2, f"{ya[6]:.0f}%", ha="center", fontsize=7.4, color=BLUE, fontweight="bold")
    ax1.text(0, yb[0] + 3.0, f"{yb[0]:.0f}%", ha="center", fontsize=7.4, color=TEAL, fontweight="bold")
    ax1.text(6, yb[6] + 3.0, f"{yb[6]:.0f}%", ha="center", fontsize=7.4, color=TEAL, fontweight="bold")
    ax1.set_xticks(xa)
    ax1.set_xticklabels(bins)
    ax1.set_ylim(10, 74)
    ax1.set_xlabel("Follow-up duration (years)")
    ax1.set_ylabel("Missing baseline BMI (%)")
    ax1.set_title("b   BMI missingness across follow-up years", loc="left", pad=8)
    ax1.legend(loc="upper left", frameon=False, fontsize=8.0)

    # Panel C: Follow-Up Duration Quantiles
    ax2 = fig.add_subplot(gs[1, 0])
    fm = AGG["fu_by_bmi_miss"]
    groups = [
        ("Discovery observed", fm["share_a"]["obs_bmi"], BLUE),
        ("Discovery missing", fm["share_a"]["miss_bmi"], CRIMSON),
        ("Holdout observed", fm["share_b"]["obs_bmi"], TEAL),
        ("Holdout missing", fm["share_b"]["miss_bmi"], AMBER),
    ]
    y2 = np.arange(len(groups))
    for i, (lbl, d, col) in enumerate(groups):
        ax2.plot([d["q10"] / 365.25, d["q90"] / 365.25], [i, i], color=col, lw=1.4, alpha=0.8)
        ax2.plot([d["q10"] / 365.25, d["q10"] / 365.25], [i - 0.12, i + 0.12], color=col, lw=1.4)
        ax2.plot([d["q90"] / 365.25, d["q90"] / 365.25], [i - 0.12, i + 0.12], color=col, lw=1.4)
        ax2.add_patch(FancyBboxPatch((d["q25"] / 365.25, i - 0.22), (d["q75"] - d["q25"]) / 365.25, 0.44,
                                     boxstyle="round,pad=0.0,rounding_size=0.04",
                                     facecolor=col, edgecolor=col, alpha=0.26, lw=1.2))
        ax2.plot([d["med"] / 365.25, d["med"] / 365.25], [i - 0.23, i + 0.23], color=col, lw=2.6)
        ax2.text(7.05, i, f"{d['med']/365.25:.1f} yr", va="center", ha="left", fontsize=7.6, color=col, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_yticks(y2)
    ax2.set_yticklabels([g[0] for g in groups], fontsize=8.0)
    ax2.set_xlim(0, 8.1)
    ax2.set_xticks([0, 1, 2, 3, 4, 5, 6, 7])
    ax2.set_xlabel("Follow-up duration (years)")
    ax2.set_title("c   Follow-up distribution by BMI status", loc="left", pad=8)
    ax2.axhline(1.5, color="#D5D8DC", ls=":", lw=1.0)

    # Panel D: Imputation Inflation vs Observed-BMI Complete Cases
    ax3 = fig.add_subplot(gs[1, 1])
    y_lbls = ["Discovery imputed", "Discovery observed BMI", "Holdout imputed", "Holdout observed BMI"]
    hrs = [0.841, 0.8931, 0.8087, 0.8981]
    lo = [np.exp(np.log(0.841) - 1.96 * 0.0579), np.exp(np.log(0.8931) - 1.96 * 0.0744), 0.7532, 0.8071]
    hi = [np.exp(np.log(0.841) + 1.96 * 0.0579), np.exp(np.log(0.8931) + 1.96 * 0.0744), 0.8682, 0.9992]
    p_s = ["P = 0.003", "P = 0.13", r"$P = 4.6\times 10^{-9}$", "P = 0.048"]
    cols3 = [CRIMSON, SLATE, CRIMSON, TEAL]
    y3 = np.array([0, 0.85, 2.0, 2.85])
    ax3.axvline(1.0, color="#95A5A6", ls="--", lw=1.0)
    for i in range(4):
        ax3.errorbar(hrs[i], y3[i], xerr=[[hrs[i] - lo[i]], [hi[i] - hrs[i]]],
                     fmt="o", color=cols3[i], ecolor=cols3[i], elinewidth=1.8, capsize=3.5, markersize=6.5)
        ax3.text(1.05, y3[i], p_s[i], va="center", ha="left", fontsize=7.6,
                 color=cols3[i], fontweight="bold" if i in (0, 2) else "normal")
    ax3.invert_yaxis()
    ax3.set_yticks(y3)
    ax3.set_yticklabels(y_lbls, fontsize=8.0)
    ax3.set_xlim(0.72, 1.24)
    ax3.axhline(1.425, color="#D5D8DC", ls=":", lw=1.0)
    ax3.set_xlabel("Hazard ratio per SD daily steps")
    ax3.set_title("d   Imputation inflation in sleep apnea", loc="left", pad=8)

    _save(fig, "fig3_informative_bmi_missingness_trap")


# =============================================================================
# FIGURE 4: Clean KM Curves + Physiological Parity + Minimalist Forest Plot
# =============================================================================
def make_fig4() -> None:
    fig = plt.figure(figsize=(13.0, 8.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.95, 1.22], hspace=0.40, wspace=0.32)

    for idx, (sp, title) in enumerate([
        ("share_a", "a   Discovery diabetes incidence"),
        ("share_b", "b   Holdout diabetes incidence"),
    ]):
        ax = fig.add_subplot(gs[0, idx])
        km = AGG["km_t2d_obese_non_osa"][sp]
        d_hi = [x["day"] / 365.25 for x in km["high_rhr"]]
        c_hi = [x["cum_inc_pct"] for x in km["high_rhr"]]
        d_lo = [x["day"] / 365.25 for x in km["low_rhr"]]
        c_lo = [x["cum_inc_pct"] for x in km["low_rhr"]]

        ax.step(d_hi, c_hi, where="post", color=CRIMSON, lw=2.2, label="High nocturnal heart rate")
        ax.step(d_lo, c_lo, where="post", color=BLUE, lw=2.2, ls="--", label="Low nocturnal heart rate")
        ax.fill_between(d_hi, c_lo, c_hi, step="post", color=CRIMSON if idx == 0 else SLATE, alpha=0.09)
        ax.set_xlim(0, 7.0)
        ax.set_ylim(0, 17.0)
        ax.set_xlabel("Follow-up time (years)")
        ax.set_ylabel("Cumulative incidence (%)")
        ax.set_title(title, loc="left", pad=8)
        ax.legend(loc="upper left", frameon=False, fontsize=7.6)

    # Panel C: Physiological Correlation Parity
    ax_p = fig.add_subplot(gs[0, 2])
    r_a = np.array([+0.2133, -0.2482, +0.2885, -0.2400, +0.1281, +0.0312, -0.0933, +0.0897])
    r_b = np.array([+0.2295, -0.2632, +0.2630, -0.2338, +0.1357, +0.0255, -0.1297, +0.0423])
    plabels = ["HR–BMI", "HR–Steps", "HR–Sex", "HR–Age", "BMI–T2D", "Age–T2D", "Sed.–Steps", "HR–T2D"]
    is_att = np.array([False] * 7 + [True])
    ax_p.plot([-0.32, 0.34], [-0.32, 0.34], ls="--", color="#95A5A6", lw=1.0)
    ax_p.scatter(r_a[~is_att], r_b[~is_att], color=NAVY, s=48, zorder=3, label="Reference pairs")
    ax_p.scatter(r_a[is_att], r_b[is_att], color=CRIMSON, s=64, marker="D", zorder=4, label="HR and diabetes")
    offs = [(-0.13, 0.015), (0.02, -0.045), (-0.09, 0.035), (0.02, 0.025), (0.015, 0.025), (-0.11, 0.035), (0.015, -0.045), (0.02, -0.035)]
    for i, txt in enumerate(plabels):
        ax_p.annotate(txt, (r_a[i], r_b[i]), xytext=(r_a[i] + offs[i][0], r_b[i] + offs[i][1]),
                      fontsize=6.8, color=CRIMSON if is_att[i] else "#2C3E50", fontweight="bold" if is_att[i] else "normal")
    ax_p.set_xlim(-0.32, 0.34)
    ax_p.set_ylim(-0.32, 0.34)
    ax_p.set_xlabel("Discovery correlation (r)")
    ax_p.set_ylabel("Holdout correlation (r)")
    ax_p.set_title("c   Cross-split physiological parity", loc="left", pad=8)
    ax_p.legend(loc="upper left", frameon=False, fontsize=7.3)

    # Panel D: Ultra-Clean NEJM Forest Plot
    ax3 = fig.add_subplot(gs[1, :])
    rows = [
        ("Diabetes, obese without sleep apnea", 1.8519, 1.3736, 2.4967, 1.0846, 0.7871, 1.4946, "0.62"),
        ("Diabetes, 1-year lag",                1.3537, 1.0498, 1.7456, 1.1016, 0.7604, 1.5961, "0.61"),
        ("Diabetes, all observed BMI",          1.5589, 1.2760, 1.9046, 1.0763, 0.8727, 1.3274, "0.49"),
        ("Diabetes, non-obese",                 1.1164, 0.7928, 1.5721, 1.0003, 0.6986, 1.4323, "1.00"),
        ("Sleep apnea, primary",                1.1960, 1.0710, 1.3350, 1.0399, 0.9279, 1.1655, "0.50"),
        ("Sleep apnea, 1-year lag",             1.1730, 1.0210, 1.3480, 1.0656, 0.9280, 1.2237, "0.37"),
        ("Sleep apnea, medication-free",        1.2880, 1.0990, 1.5090, 1.1355, 0.9727, 1.3254, "0.11"),
        ("Sleep apnea, prolonged sitting",      np.nan, np.nan, np.nan, 1.0535, 0.9340, 1.1884, "0.40"),
    ]
    y = np.arange(len(rows))
    off = 0.16
    ax3.axvline(1.0, color="#95A5A6", ls="--", lw=1.0)
    ax3.axhline(3.5, color="#D5D8DC", ls="-", lw=0.9)

    for i, (lbl, sa_h, sa_l, sa_u, sb_h, sb_l, sb_u, pb) in enumerate(rows):
        if np.isfinite(sa_h):
            ax3.errorbar(sa_h, y[i] - off, xerr=[[sa_h - sa_l], [sa_u - sa_h]],
                         fmt="o", color=BLUE, ecolor=BLUE, elinewidth=1.6, capsize=3.0, markersize=5.8,
                         label="Discovery" if i == 0 else None)
        ax3.errorbar(sb_h, y[i] + off, xerr=[[sb_h - sb_l], [sb_u - sb_h]],
                     fmt="s", color=CRIMSON, ecolor=CRIMSON, elinewidth=1.6, capsize=3.0, markersize=5.8,
                     label="Sealed holdout" if i == 0 else None)
        ax3.text(2.65, y[i], f"{sb_h:.2f} ({sb_l:.2f}–{sb_u:.2f})", va="center", ha="left",
                 fontsize=7.6, color=CRIMSON, fontweight="bold" if i in (0, 4) else "normal")
        ax3.text(3.38, y[i], pb, va="center", ha="left", fontsize=7.6, color="#1C2833")

    ax3.text(2.65, -0.58, "Holdout HR (95% CI)", fontsize=7.8, fontweight="bold", color=CRIMSON)
    ax3.text(3.38, -0.58, "Holdout P", fontsize=7.8, fontweight="bold", color="#1C2833")

    ax3.invert_yaxis()
    ax3.set_ylim(7.6, -1.05)
    ax3.set_yticks(y)
    ax3.set_yticklabels([r[0] for r in rows], fontsize=8.0)
    ax3.set_xlim(0.65, 3.72)
    ax3.set_xticks([0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5])
    ax3.set_xlabel("Adjusted hazard ratio per SD")
    ax3.set_title("d   Pre-registered sealed holdout validation", loc="left", pad=16)
    ax3.legend(loc="lower center", bbox_to_anchor=(0.35, 0.02), ncol=2, frameon=False, fontsize=8.0)

    _save(fig, "fig4_sealed_share_b_confirmatory")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("ALL 4 MINIMALIST NATURE MEDICINE FIGURES GENERATED.")
