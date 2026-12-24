"""Surprise-driven discovery scanner (strictly discovery-split, aggregate-only).

Proactively surfaces empirical anomalies that linear screens and literature priors miss:
1. Subgroup sign reversals (opposite effects across binary/median clinical strata),
2. Non-monotonic / U-shaped associations (both tails elevated relative to middle),
3. Unexpected resilience / vulnerability signatures (wearable differences between high-risk
   event-free participants vs high-risk cases, strictly aggregate standardized differences).

Domain-agnostic (zero imports from ``codas.aou``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from codas.core.statistics import safe_spearman


def scan_surprises(
    frame: pd.DataFrame,
    features: list[str],
    target: str,
    strata_cols: list[str] | tuple[str, ...] = (),
    *,
    min_group_n: int = 40,
    max_features: int = 25,
) -> dict[str, Any]:
    """Scan the discovery table for sign reversals, U-shapes, and resilience anomalies."""
    if target not in frame.columns or len(frame) < 120:
        return {"sign_reversals": [], "non_monotonic": [], "resilience_signals": [], "summary": ""}

    y = pd.to_numeric(frame[target], errors="coerce").to_numpy(dtype=float)
    y_ok = np.isfinite(y)
    cand_cols = [c for c in features if c in frame.columns and c != target][:max_features]

    sign_reversals: list[dict[str, Any]] = []
    non_monotonic: list[dict[str, Any]] = []
    resilience_signals: list[dict[str, Any]] = []

    # 1. Subgroup sign reversals across binary/median clinical strata
    valid_strata = [s for s in strata_cols if s in frame.columns and s != target][:5]
    for s_col in valid_strata:
        sv = pd.to_numeric(frame[s_col], errors="coerce").to_numpy(dtype=float)
        uniq = np.unique(sv[np.isfinite(sv)])
        if len(uniq) < 2:
            continue
        if len(uniq) == 2:
            m0, m1 = (sv == uniq[0]), (sv == uniq[1])
            labels = (f"{s_col}={uniq[0]:g}", f"{s_col}={uniq[1]:g}")
        else:
            med = float(np.nanmedian(sv))
            m0, m1 = (sv <= med), (sv > med)
            labels = (f"{s_col}<={med:.1f}", f"{s_col}>{med:.1f}")
        for feat in cand_cols[:15]:
            x = pd.to_numeric(frame[feat], errors="coerce").to_numpy(dtype=float)
            ok0 = y_ok & np.isfinite(x) & m0
            ok1 = y_ok & np.isfinite(x) & m1
            if int(ok0.sum()) < min_group_n or int(ok1.sum()) < min_group_n:
                continue
            r0, p0, _ = safe_spearman(x[ok0], y[ok0])
            r1, p1, _ = safe_spearman(x[ok1], y[ok1])
            if (
                math.isfinite(r0) and math.isfinite(r1)
                and p0 < 0.05 and p1 < 0.05
                and np.sign(r0) != np.sign(r1)
                and abs(r0 - r1) >= 0.08
            ):
                sign_reversals.append({
                    "feature": feat, "stratum": s_col,
                    "group_a": labels[0], "rho_a": round(float(r0), 4), "p_a": float(f"{p0:.3g}"),
                    "group_b": labels[1], "rho_b": round(float(r1), 4), "p_b": float(f"{p1:.3g}"),
                    "delta_rho": round(abs(float(r0 - r1)), 4),
                })

    # 2. Non-monotonic / U-shaped signals (both Q1 and Q5 deviate in the same direction vs Q3)
    for feat in cand_cols:
        x = pd.to_numeric(frame[feat], errors="coerce").to_numpy(dtype=float)
        ok = y_ok & np.isfinite(x)
        if int(ok.sum()) < max(150, 5 * min_group_n):
            continue
        xv, yv = x[ok], y[ok]
        qs = np.quantile(xv, [0.2, 0.4, 0.6, 0.8])
        if len(np.unique(qs)) < 4:
            continue
        bins = np.digitize(xv, qs)
        means = [float(np.mean(yv[bins == b])) for b in range(5)]
        sd_y = float(np.std(yv))
        if sd_y <= 1e-12:
            continue
        d_lo = (means[0] - means[2]) / sd_y
        d_hi = (means[4] - means[2]) / sd_y
        r_lin, _, _ = safe_spearman(xv, yv)
        # Flag when both tails shift in the same direction by >= 0.12 SD while linear |rho| is smaller
        if np.sign(d_lo) == np.sign(d_hi) and min(abs(d_lo), abs(d_hi)) >= 0.12 and abs(r_lin) < 0.15:
            non_monotonic.append({
                "feature": feat,
                "shape": "U-shape" if d_lo > 0 else "inverted-U",
                "q1_vs_q3_sd": round(d_lo, 4),
                "q5_vs_q3_sd": round(d_hi, 4),
                "linear_rho": round(float(r_lin), 4),
            })

    # 3. Unexpectedly resilient vs vulnerable aggregate signature (for binary/incident outcomes)
    y_uniq = np.unique(y[y_ok])
    if set(y_uniq.tolist()) <= {0.0, 1.0} and int(np.sum(y[y_ok] == 1.0)) >= min_group_n:
        # Identify high-risk quartile using available clinical risk covariates (e.g. age, bmi_cov)
        risk_cols = [c for c in ("age", "bmi_cov", "sbp_cov") if c in frame.columns]
        if risk_cols:
            rmat = []
            for rc in risk_cols:
                v = pd.to_numeric(frame[rc], errors="coerce").to_numpy(dtype=float)
                mu = float(np.nanmean(v)) if np.isfinite(v).any() else 0.0
                sd = float(np.nanstd(v)) if np.isfinite(v).any() else 1.0
                rmat.append(np.where(np.isfinite(v), (v - mu) / max(sd, 1e-9), 0.0))
            risk_score = np.mean(np.column_stack(rmat), axis=1)
            hi_risk = risk_score >= float(np.quantile(risk_score[y_ok], 0.70))
            resilient = y_ok & hi_risk & (y == 0.0)
            cases_hi = y_ok & hi_risk & (y == 1.0)
            if int(resilient.sum()) >= min_group_n and int(cases_hi.sum()) >= min_group_n:
                for feat in cand_cols:
                    x = pd.to_numeric(frame[feat], errors="coerce").to_numpy(dtype=float)
                    xr = x[resilient & np.isfinite(x)]
                    xc = x[cases_hi & np.isfinite(x)]
                    if len(xr) < min_group_n or len(xc) < min_group_n:
                        continue
                    pooled_sd = math.sqrt(0.5 * (float(np.var(xr)) + float(np.var(xc))))
                    if pooled_sd <= 1e-12:
                        continue
                    smd = (float(np.mean(xr)) - float(np.mean(xc))) / pooled_sd
                    if abs(smd) >= 0.22:
                        resilience_signals.append({
                            "feature": feat,
                            "high_risk_resilient_vs_case_smd": round(smd, 4),
                            "direction": "higher_in_resilient" if smd > 0 else "lower_in_resilient",
                        })

    sign_reversals.sort(key=lambda d: -d["delta_rho"])
    non_monotonic.sort(key=lambda d: -min(abs(d["q1_vs_q3_sd"]), abs(d["q5_vs_q3_sd"])))
    resilience_signals.sort(key=lambda d: -abs(d["high_risk_resilient_vs_case_smd"]))

    lines: list[str] = []
    if sign_reversals:
        lines.append("Subgroup Sign Reversals (potential effect modification / treatment confounding):")
        for s in sign_reversals[:4]:
            lines.append(f"  - `{s['feature']}` across `{s['stratum']}`: {s['group_a']} rho={s['rho_a']} vs {s['group_b']} rho={s['rho_b']}")
    if non_monotonic:
        lines.append("Non-Monotonic / U-Shaped Signals (missed by linear screens):")
        for nm in non_monotonic[:4]:
            lines.append(f"  - `{nm['feature']}` ({nm['shape']}): Q1-Q3={nm['q1_vs_q3_sd']} SD, Q5-Q3={nm['q5_vs_q3_sd']} SD (linear rho={nm['linear_rho']})")
    if resilience_signals:
        lines.append("Unexpected Resilience Signatures (high-risk event-free vs high-risk cases):")
        for rs in resilience_signals[:4]:
            lines.append(f"  - `{rs['feature']}`: SMD={rs['high_risk_resilient_vs_case_smd']} ({rs['direction']})")

    return {
        "sign_reversals": sign_reversals[:8],
        "non_monotonic": non_monotonic[:8],
        "resilience_signals": resilience_signals[:8],
        "summary": "\n".join(lines),
    }
