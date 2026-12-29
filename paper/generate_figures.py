#!/usr/bin/env python3
"""Generate 4 publication-grade Nature-style Main Figures for the CoDaS All of Us Whitepaper.

All numeric values are strictly verified aggregate statistics from:
- Share-A Gemini-4 E2E ledgers (b983410 HbA1c, 671993b T2D, c34c4e9 OSA)
- Share-A 7-disease expanded confounder audit (c34c4e9)
- Sealed Share-B single-shot confirmatory receipt (bdf8980, protocol SHA-256 c7d51b70...f3f2c7af)
Zero participant-level rows are read or plotted.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Global Nature-style typography & aesthetics
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.labelweight": "bold",
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

NAVY = "#1B4F72"
BLUE = "#2E86C1"
TEAL = "#117A65"
CRIMSON = "#C0392B"
AMBER = "#D68910"
SLATE = "#5D6D7E"
LIGHT_BG = "#F4F6F7"


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.pdf")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"Saved {stem}.pdf and {stem}.png")


# =============================================================================
# FIGURE 1: CoDaS Falsification-First Architecture & Forensic Audit Integrity
# =============================================================================
def make_fig1() -> None:
    fig = plt.figure(figsize=(11.5, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.22)

    # Panel A: Multi-agent falsification-first workflow diagram
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("a   CoDaS Falsification-First Multi-Agent Architecture (100% Gemini 4)", loc="left", pad=6)

    boxes = [
        (0.3, 8.1, 4.3, 1.35, NAVY, "1. Outcome-Blind Phase A",
         "EDA Squad (Geometry + Validity + Vision 4/4)\nLiterature Squad (3 Scholars + Synthesizer)\nGate-M Fail-Closed Reliability Allowlist"),
        (5.2, 8.1, 4.5, 1.35, BLUE, "2. Blind Pre-Registration Gate",
         "Hypotheses Agent (Pre-Registered H1–H7)\nHypothesis Reviewer + Strict Gate\nZero Outcome Peeking Before Lock"),
        (0.2, 5.4, 9.6, 1.9, "#1F618D", "3. Iterative 4-Round Falsification Loop (Share A Only)",
         "Dual-Track: Statistical Interpreter (Cox, Lags, Subgroups, CodeAct)  ||  ML Interpreter (CV, Incumbents)\n"
         "Adversarial Critic (Drug-Naive, Neg-Ctrl, Missingness, Counterfactuals)  ↔  Defender  →  Supervisor\n"
         "Specialist Router (Methodological Specialist)  ||  Phenotype Evolver (Gen-2 Sleep Markov)  →  Gap Finder"),
        (0.2, 2.75, 4.5, 1.8, CRIMSON, "4. Adversarial Candidate Debate",
         "Proponent vs. Opponent vs. Neutral Judge\nVerdicts: promote / caveat / concede\nEnforces BH-FDR, Obs-BMI CC & ΔC-Index"),
        (5.0, 2.75, 4.8, 1.8, TEAL, "5. Deep Research & Verification Firewall",
         "Mechanism + Novelty Agents (if survived)\nReport Reviewer → Auto-Reviser Pass\nDeterministic Numeric Grounding (100.0%)\nTRIPOD+AI 6/6 & Zero ID Collisions"),
        (0.8, 0.35, 8.4, 1.55, "#2C3E50", "6. SHA-256-Locked Sealed Holdout Gate (Share B)",
         "Canonical Park-Miller Split (Overlap = 0)  |  Bonferroni α = 0.025  |  Zero Re-Tuning\n"
         "Reports CONFIRMED, FALSIFIED, and Methodological Replication Verbatim"),
    ]

    for x, y, w, h, col, title, body in boxes:
        rect = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.18",
            facecolor="white", edgecolor=col, linewidth=1.6
        )
        ax.add_patch(rect)
        # Header band
        hdr = FancyBboxPatch(
            (x, y + h - 0.42), w, 0.42, boxstyle="round,pad=0.02,rounding_size=0.14",
            facecolor=col, edgecolor=col, linewidth=0.5
        )
        ax.add_patch(hdr)
        ax.text(x + 0.14, y + h - 0.21, title, color="white", fontsize=7.6, fontweight="bold", va="center")
        ax.text(x + 0.12, y + (h - 0.44) / 2, body, color="#1C2833", fontsize=6.15, va="center", linespacing=1.32)

    arrow_kw = dict(arrowstyle="-|>,head_width=0.22,head_length=0.28", color="#34495E", lw=1.3)
    ax.annotate("", xy=(5.15, 8.75), xytext=(4.68, 8.75), arrowprops=arrow_kw)
    ax.annotate("", xy=(7.45, 7.38), xytext=(7.45, 8.05), arrowprops=arrow_kw)
    ax.annotate("", xy=(2.5, 4.63), xytext=(2.5, 5.34), arrowprops=arrow_kw)
    ax.annotate("", xy=(5.05, 3.65), xytext=(4.78, 3.65), arrowprops=arrow_kw)
    ax.annotate("", xy=(5.0, 1.98), xytext=(7.4, 2.70), arrowprops=arrow_kw)

    # Panel B: Forensic Audit Scorecard across 3 completed Gemini-4 E2E runs
    ax2 = fig.add_subplot(gs[0, 1])
    runs = ["Longitudinal\nΔHbA1c\n(b983410)", "Incident\nT2D\n(671993b)", "Incident\nOSA\n(c34c4e9)"]
    x = np.arange(len(runs))
    width = 0.25

    grounding = [100.0, 100.0, 100.0]
    g4_purity = [100.0, 100.0, 100.0]
    id_uniq = [100.0, 100.0, 100.0]

    b1 = ax2.bar(x - width, grounding, width, label="Numeric Grounding (%)", color=TEAL, edgecolor="white")
    b2 = ax2.bar(x, g4_purity, width, label="Gemini-4 Purity (%)", color=NAVY, edgecolor="white")
    b3 = ax2.bar(x + width, id_uniq, width, label="Unique Ledger IDs (%)", color=BLUE, edgecolor="white")

    labels_g = ["62/62", "93/93", "96/96"]
    labels_m = ["235\ncalls", "211\ncalls", "231\ncalls"]
    labels_i = ["121/121\n(0 col)", "111/111\n(0 col)", "128/128\n(0 col)"]

    for idx in range(len(runs)):
        ax2.text(x[idx] - width, 101.5, labels_g[idx], ha="center", va="bottom", fontsize=6.8, color=TEAL, fontweight="bold")
        ax2.text(x[idx], 101.5, labels_m[idx], ha="center", va="bottom", fontsize=6.6, color=NAVY, fontweight="bold")
        ax2.text(x[idx] + width, 101.5, labels_i[idx], ha="center", va="bottom", fontsize=6.4, color=BLUE, fontweight="bold")

    ax2.set_ylim(0, 126)
    ax2.set_ylabel("Verified Audit Score (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(runs, fontsize=8.0, fontweight="bold")
    ax2.set_title("b   Forensic Integrity Across 3 Full E2E Runs", loc="left", pad=6)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=1, frameon=True, facecolor="white", framealpha=0.92)
    ax2.axhline(100, color="#BDC3C7", ls="--", lw=0.8, zorder=0)

    # Summary callout box inside Panel B
    summary_txt = (
        "Runtime: 2.1h (HbA1c) | 2.2h (T2D) | 2.8h (OSA)\n"
        "TRIPOD+AI Checklist: 6/6 on all 3 runs\n"
        "Vision EDA Reports: 8/8 | 4/4 | 4/4 live\n"
        "Overclaim / Privacy Flags: 0 across all 3 runs"
    )
    ax2.text(
        0.5, 0.42, summary_txt, transform=ax2.transAxes,
        ha="center", va="center", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=LIGHT_BG, edgecolor=SLATE, lw=0.9)
    )

    _save(fig, "fig1_codas_architecture_and_audit")


# =============================================================================
# FIGURE 2: Pan-Disease Attrition Matrix & OSA Falsification Funnel
# =============================================================================
def make_fig2() -> None:
    fig = plt.figure(figsize=(11.5, 4.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.28)

    # Panel A: 7-Disease Attrition Heatmap / Table Plot
    ax = fig.add_subplot(gs[0, 0])
    endpoints = [
        "Incident T2D\n(N=5,897 | 218 ev)",
        "Longitudinal ΔHbA1c\n(N=980 verified)",
        "Incident OSA\n(N=5,710 | 492 ev)",
        "Incident AFib\n(N=6,687 | 171 ev)",
        "Incident HF\n(N=6,712 | 149 ev)",
        "Incident CKD\n(N=6,508 | 173 ev)",
        "Incident Depression\n(N=5,055 | 526 ev)",
        "Longitudinal ΔeGFR\n(N=328)",
    ]
    stages = [
        "Base / Unadj.\nHits (p<0.01)",
        "Full 17–22 Conf.\nSurvivors",
        "Incumbent-Indep.\n(Share A)",
        "Sealed Share-B\nConfirmed",
    ]
    # Exact verified counts of NOVEL wearable candidates surviving each gate
    # (For T2D: nocturnal_rhr_bpm is an incumbent; novel = 0. For OSA: 1 exploratory survivor on Share A -> 0 on Share B)
    mat = np.array([
        [6, 1, 0, 0],  # T2D (novel = 0; incumbent RHR noted via annotation)
        [3, 0, 0, 0],  # HbA1c (0/29)
        [5, 3, 1, 0],  # OSA (prosp_sedentary_bout_cv survived Share A -> FALSIFIED Share B)
        [0, 0, 0, 0],  # AFib
        [2, 0, 0, 0],  # HF
        [11, 0, 0, 0], # CKD (all 11 attenuated by age_at_anchor + 22 confs)
        [2, 1, 0, 0],  # Depression
        [0, 0, 0, 0],  # eGFR
    ], dtype=float)

    cell_labels = [
        ["6 (incl. RHR)", "1 (RHR inc.)", "0 novel*", "0 (Falsified)"],
        ["3 (raw)", "0 / 29", "0", "Not req."],
        ["5 (MI)", "3 (MI) → 1 CC", "1 (q=0.058)", "0 (Falsified)"],
        ["0", "0", "0", "Not req."],
        ["2 (sleep inc.)", "0 novel", "0", "Not req."],
        ["11 (no age)", "0 (+age)", "0", "Not req."],
        ["2", "1 (steps)", "0 novel", "Not req."],
        ["0", "0", "0", "Not req."],
    ]

    cmap = mpl.colors.LinearSegmentedColormap.from_list("attr", ["#F8F9F9", "#AED6F1", "#2E86C1", "#1B4F72"])
    im = ax.imshow(np.log1p(mat), cmap=cmap, aspect="auto", vmin=0, vmax=2.6)

    for i in range(len(endpoints)):
        for j in range(len(stages)):
            val = mat[i, j]
            txt_col = "white" if val >= 5 else ("#C0392B" if (j == 3 and "Falsified" in cell_labels[i][j]) else "#1C2833")
            fw = "bold" if (val > 0 or "Falsified" in cell_labels[i][j]) else "normal"
            ax.text(j, i, cell_labels[i][j], ha="center", va="center", fontsize=7.2, color=txt_col, fontweight=fw)

    ax.set_xticks(np.arange(len(stages)))
    ax.set_xticklabels(stages, fontsize=7.6, fontweight="bold")
    ax.set_yticks(np.arange(len(endpoints)))
    ax.set_yticklabels(endpoints, fontsize=7.5)
    ax.set_title("a   Pan-Disease Wearable Biomarker Attrition (Share A → Share B)", loc="left", pad=8)
    ax.text(0.0, -0.14, "*T2D incumbent nocturnal_rhr_bpm (obese non-OSA HR=1.852, p=5.29e-5 on Share A) was tested in Share B (H-Confirm-1) and falsified (p=0.619).",
            transform=ax.transAxes, fontsize=6.7, color=SLATE, style="italic")

    # Panel B: OSA E2E Step-by-Step Falsification Funnel
    ax2 = fig.add_subplot(gs[0, 1])
    funnel_steps = [
        "Screened Features +\nGen-2 Sleep Markov",
        "Deterministic MI\nBattery Passing",
        "Strict Obs-BMI CC\n+ 17 Confounders",
        "365d Lag + Drug-Naive\n+ Neg-Ctrl Survival",
        "Significant ΔC-Index\nor BH-FDR q < 0.05",
        "Sealed Share-B\nConfirmatory (α=0.025)",
    ]
    counts = [53, 5, 1, 1, 0, 0]
    colors = [NAVY, BLUE, AMBER, AMBER, CRIMSON, CRIMSON]
    y_pos = np.arange(len(funnel_steps))

    bars = ax2.barh(y_pos, counts, color=colors, height=0.58, edgecolor="white")
    ax2.invert_yaxis()
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(funnel_steps, fontsize=7.6)
    ax2.set_xlabel("Surviving Candidate Biomarkers (Count)")
    ax2.set_xlim(0, 66)
    ax2.set_title("b   OSA E2E Falsification Funnel (c34c4e9 → Share B)", loc="left", pad=8)

    notes = [
        "53 (45 baseline + 8 Markov)",
        "5 (2 validated, 3 cond. in MI)",
        "1 (sedentary_bout_cv only)",
        "1 (HR=1.173 lag; 1.288 naive)",
        "0 (q=0.058; ΔC=+0.0025 NS)",
        "0 (Share B HR=1.040, p=0.501)",
    ]
    for idx, (c, note) in enumerate(zip(counts, notes)):
        ax2.text(c + 1.0, idx, note, va="center", ha="left", fontsize=7.0,
                 color=CRIMSON if c == 0 else "#1C2833", fontweight="bold" if c <= 1 else "normal")

    _save(fig, "fig2_pan_disease_attrition_funnel")


# =============================================================================
# FIGURE 3: Informative Missing-BMI Trap Replication & Physiological Parity
# =============================================================================
def make_fig3() -> None:
    fig = plt.figure(figsize=(13.2, 4.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.90, 1.20, 1.05], wspace=0.52)

    # Panel A: BMI missingness x follow-up correlation (Share A vs Sealed Share B)
    ax1 = fig.add_subplot(gs[0, 0])
    splits = ["Share A\nDiscovery\n(N=5,710)", "Sealed Share B\nConfirmatory\n(N=13,247)"]
    rhos = [0.3151, 0.3349]
    miss_pct = [37.0, 43.7]
    x = np.arange(len(splits))
    bars = ax1.bar(x, rhos, width=0.50, color=[BLUE, TEAL], edgecolor="white")
    ax1.set_ylim(0, 0.47)
    ax1.set_xticks(x)
    ax1.set_xticklabels(splits, fontsize=7.8, fontweight="bold")
    ax1.set_ylabel("Spearman ρ (BMI Missing vs. Follow-Up)")
    ax1.set_title("a   Missing-BMI × Follow-Up Trap", loc="left", pad=8)
    for i, (r, mp) in enumerate(zip(rhos, miss_pct)):
        p_txt = r"$p < 10^{-16}$" if i == 0 else r"$p < 10^{-300}$"
        ax1.text(i, r + 0.015, f"ρ = +{r:.4f}\n({p_txt})\n{mp:.1f}% missing",
                 ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#1C2833")
    ax1.axhline(0, color="black", lw=0.7)

    # Panel B: Imputed vs Observed-BMI CC Hazard Ratio Collapse for act_steps_mean -> OSA
    ax2 = fig.add_subplot(gs[0, 1])
    y_labels = [
        "Share A: Pooled MI\n(N=5,710 | 492 ev)",
        "Share A: Obs-BMI CC\n(n=3,329 | 253 ev)",
        "Share B: Pooled Imputed\n(N=13,247 | 1,125 ev)",
        "Share B: Obs-BMI CC\n(n=6,826 | 500 ev)",
    ]
    hrs = [0.841, 0.8931, 0.8087, 0.8981]
    # Exact verified CIs where available; for Share A MI/CC point estimates from ANL-0098/Evidence Board, approximate symmetric SE from p-value for display
    # Share A MI: HR=0.841, p=0.00277 -> z=2.992, se=abs(ln(0.841))/2.992=0.0579
    # Share A CC: HR=0.8931, p=0.1287 -> z=1.519, se=abs(ln(0.8931))/1.519=0.0744
    # Share B Imp: 0.7532 - 0.8682 (exact)
    # Share B CC:  0.8071 - 0.9992 (exact)
    lo = [np.exp(np.log(0.841) - 1.96 * 0.0579), np.exp(np.log(0.8931) - 1.96 * 0.0744), 0.7532, 0.8071]
    hi = [np.exp(np.log(0.841) + 1.96 * 0.0579), np.exp(np.log(0.8931) + 1.96 * 0.0744), 0.8682, 0.9992]
    p_strs = ["p = 0.0028", "p = 0.129 (NS)", "p = 4.63e-9", "p = 0.048"]
    cols_b = [CRIMSON, SLATE, CRIMSON, TEAL]

    y = np.array([0, 0.85, 2.0, 2.85])
    ax2.axvline(1.0, color="#7F8C8D", ls="--", lw=1.0)
    for i in range(4):
        ax2.errorbar(hrs[i], y[i], xerr=[[hrs[i] - lo[i]], [hi[i] - hrs[i]]],
                     fmt="o", color=cols_b[i], ecolor=cols_b[i], elinewidth=1.8, capsize=3.5, markersize=6.5)
        ax2.text(1.03, y[i], f"HR={hrs[i]:.3f}\n{p_strs[i]}", va="center", ha="left",
                 fontsize=7.0, color=cols_b[i], fontweight="bold" if i in (0, 2) else "normal")
    ax2.invert_yaxis()
    ax2.set_yticks(y)
    ax2.set_yticklabels(y_labels, fontsize=7.3)
    ax2.set_xlim(0.70, 1.24)
    ax2.set_xlabel("act_steps_mean → Incident OSA (HR per 1-SD)")
    ax2.set_title("b   Imputation Inflation vs. Obs-BMI CC", loc="left", pad=8)
    ax2.axhline(1.425, color="#D5D8DC", ls=":", lw=0.9)

    # Panel C: Physiological Parity Check (Share A r vs Share B r)
    ax3 = fig.add_subplot(gs[0, 2])
    r_a = np.array([+0.2133, -0.2482, +0.2885, -0.2400, +0.1281, +0.0312, -0.0933, +0.0897])
    r_b = np.array([+0.2295, -0.2632, +0.2630, -0.2338, +0.1357, +0.0255, -0.1297, +0.0423])
    plabels = [
        "RHR–BMI", "RHR–Steps", "RHR–Sex", "RHR–Age",
        "BMI–T2D", "Age–T2D", "SedCV–Steps", "RHR–T2D\n(halved)"
    ]
    is_t2d_rhr = np.array([False, False, False, False, False, False, False, True])

    ax3.plot([-0.32, 0.34], [-0.32, 0.34], ls="--", color="#95A5A6", lw=1.0, label="y = x (Perfect Parity)")
    ax3.scatter(r_a[~is_t2d_rhr], r_b[~is_t2d_rhr], color=NAVY, s=48, zorder=3, label="Physiological Baselines")
    ax3.scatter(r_a[is_t2d_rhr], r_b[is_t2d_rhr], color=CRIMSON, s=64, marker="D", zorder=4, label="RHR → T2D (Attenuated)")

    offsets = [
        (-0.14, 0.015), (0.02, -0.045), (-0.09, 0.035), (0.02, 0.03),
        (0.015, 0.025), (-0.095, 0.035), (0.015, -0.045), (0.015, -0.045)
    ]
    for i, txt in enumerate(plabels):
        dx, dy = offsets[i]
        ax3.annotate(txt, (r_a[i], r_b[i]), xytext=(r_a[i] + dx, r_b[i] + dy),
                     fontsize=6.5, color=CRIMSON if is_t2d_rhr[i] else "#2C3E50",
                     fontweight="bold" if is_t2d_rhr[i] else "normal")

    ax3.set_xlim(-0.32, 0.34)
    ax3.set_ylim(-0.32, 0.34)
    ax3.set_xlabel("Share-A Correlation (r)")
    ax3.set_ylabel("Sealed Share-B Correlation (r)")
    ax3.set_title("c   Share-A vs. Share-B Parity Check", loc="left", pad=8)
    ax3.legend(loc="upper left", fontsize=6.6, frameon=True, facecolor="white")

    _save(fig, "fig3_informative_bmi_missingness_trap")


# =============================================================================
# FIGURE 4: Share-A Discovery vs. Sealed Share-B Confirmatory Forest Plot
# =============================================================================
def make_fig4() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), gridspec_kw={"wspace": 0.34})

    # Panel A: H-Confirm-1 (nocturnal_rhr_bpm -> incident_t2d)
    strata_a = [
        "Primary: Obese Non-OSA\n(BMI≥30, OSA=0; α=0.025)",
        "Obese Non-OSA\n(365-Day Lag)",
        "All Observed-BMI CC\n(18 Confounders)",
        "All Obese CC\n(BMI ≥ 30)",
        "Non-Obese CC\n(BMI < 30)",
    ]
    # Share A exact verified values (18 confs, obs-BMI CC)
    sa_hr1 = [1.8519, 1.3537, 1.5589, 1.8255, 1.1164]
    sa_lo1 = [1.3736, 1.0498, 1.2760, 1.4134, 0.7928]
    sa_hi1 = [2.4967, 1.7456, 1.9046, 2.3577, 1.5721]
    # Share B exact verified values (receipt bdf8980)
    sb_hr1 = [1.0846, 1.1016, 1.0763, 1.0873, 1.0003]
    sb_lo1 = [0.7871, 0.7604, 0.8727, 0.8405, 0.6986]
    sb_hi1 = [1.4946, 1.5961, 1.3274, 1.4066, 1.4323]

    y = np.arange(len(strata_a))
    off = 0.16
    ax1.axvline(1.0, color="#7F8C8D", ls="--", lw=1.0)
    for i in range(len(strata_a)):
        ax1.errorbar(sa_hr1[i], y[i] - off, xerr=[[sa_hr1[i] - sa_lo1[i]], [sa_hi1[i] - sa_hr1[i]]],
                     fmt="o", color=BLUE, ecolor=BLUE, elinewidth=1.6, capsize=3, markersize=6,
                     label="Share A (Discovery)" if i == 0 else None)
        ax1.errorbar(sb_hr1[i], y[i] + off, xerr=[[sb_hr1[i] - sb_lo1[i]], [sb_hi1[i] - sb_hr1[i]]],
                     fmt="s", color=CRIMSON, ecolor=CRIMSON, elinewidth=1.6, capsize=3, markersize=6,
                     label="Sealed Share B (Confirmatory)" if i == 0 else None)

    ax1.invert_yaxis()
    ax1.set_yticks(y)
    ax1.set_yticklabels(strata_a, fontsize=7.5)
    ax1.set_xlim(0.60, 2.68)
    ax1.set_xlabel("Adjusted Hazard Ratio per 1-SD nocturnal_rhr_bpm (95% CI)")
    ax1.set_title("a   H-Confirm-1: Nocturnal RHR → T2D (FALSIFIED)", loc="left", pad=8)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.2)
    ax1.text(1.94, 1.15, "Share A: p=5.29e-5\nShare B: p=0.619\nΔC = −0.0060",
             fontsize=6.9, color=CRIMSON, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#FDEDEC", edgecolor=CRIMSON, lw=0.8))

    # Panel B: H-Confirm-2 (prosp_sedentary_bout_cv -> incident_osa)
    strata_b = [
        "Primary: Obs-BMI CC\n(+17 Conf + 2 Incumbents)",
        "180-Day Landmark Lag\n(Obs-BMI CC)",
        "365-Day Landmark Lag\n(Obs-BMI CC)",
        "Drug-Naive Subgroup\n(Obs-BMI CC)",
        "Exploratory Tail Metric\n(% ≥60-min Sed. Bouts)",
    ]
    # Share A exact verified values from e2e_share_a_osa_full_c34c4e9 report (ANL-0143, ANL-0146)
    sa_hr2 = [1.196, 1.184, 1.173, 1.288, np.nan]
    sa_lo2 = [1.071, 1.052, 1.021, 1.099, np.nan]
    sa_hi2 = [1.335, 1.333, 1.348, 1.509, np.nan]
    # Share B exact verified values (receipt bdf8980)
    sb_hr2 = [1.0399, 1.0488, 1.0656, 1.1355, 1.0535]
    sb_lo2 = [0.9279, 0.9283, 0.9280, 0.9727, 0.9340]
    sb_hi2 = [1.1655, 1.1849, 1.2237, 1.3254, 1.1884]

    y2 = np.arange(len(strata_b))
    ax2.axvline(1.0, color="#7F8C8D", ls="--", lw=1.0)
    for i in range(len(strata_b)):
        if np.isfinite(sa_hr2[i]):
            ax2.errorbar(sa_hr2[i], y2[i] - off, xerr=[[sa_hr2[i] - sa_lo2[i]], [sa_hi2[i] - sa_hr2[i]]],
                         fmt="o", color=BLUE, ecolor=BLUE, elinewidth=1.6, capsize=3, markersize=6,
                         label="Share A (Discovery)" if i == 0 else None)
        ax2.errorbar(sb_hr2[i], y2[i] + off, xerr=[[sb_hr2[i] - sb_lo2[i]], [sb_hi2[i] - sb_hr2[i]]],
                     fmt="s", color=CRIMSON, ecolor=CRIMSON, elinewidth=1.6, capsize=3, markersize=6,
                     label="Sealed Share B (Confirmatory)" if i == 0 else None)

    ax2.invert_yaxis()
    ax2.set_yticks(y2)
    ax2.set_yticklabels(strata_b, fontsize=7.5)
    ax2.set_xlim(0.85, 1.62)
    ax2.set_xlabel("Adjusted Hazard Ratio per 1-SD Sedentary Metric (95% CI)")
    ax2.set_title("b   H-Confirm-2: Sedentary Bout CV → OSA (FALSIFIED)", loc="left", pad=8)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.2)
    ax2.text(1.36, -0.05, "Share A: p=0.0015\nShare B: p=0.501\nΔC = −0.0003",
             fontsize=6.9, color=CRIMSON, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#FDEDEC", edgecolor=CRIMSON, lw=0.8))

    _save(fig, "fig4_share_a_vs_sealed_share_b_forest")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("ALL 4 FIGURES GENERATED SUCCESSFULLY.")
