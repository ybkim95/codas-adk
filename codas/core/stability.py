"""Discovery-split resampling stability audit (zero holdout access).

Quantifies whether a candidate biomarker's adjusted association is genuinely stable across
participant subsamples or is an unstable/outlier-driven fluctuation likely to flip sign on
independent confirmation. Domain-agnostic (no imports from ``codas.aou``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from codas.core.statistics import partial_spearman, safe_spearman
from codas.core.survival import cox_ph


def assess_stability(
    frame: pd.DataFrame,
    feature: str,
    target: str,
    confounders: list[str] | tuple[str, ...] = (),
    *,
    time_col: str | None = None,
    direction: int | None = None,
    n_resamples: int = 30,
    subsample_frac: float = 0.80,
    seed: int = 17,
) -> dict[str, Any]:
    """Repeated participant subsampling audit on the discovery split.

    Returns sign consistency, subsample median/IQR/95% interval, optimism shrinkage ratio,
    and stability verdict (``STABLE``, ``FRAGILE``, ``UNSTABLE``, or ``INSUFFICIENT_DATA``).
    """
    if feature not in frame.columns or target not in frame.columns:
        return {"feature": feature, "verdict": "INSUFFICIENT_DATA", "reason": "missing feature or target"}

    x_all = pd.to_numeric(frame[feature], errors="coerce").to_numpy(dtype=float)
    y_all = pd.to_numeric(frame[target], errors="coerce").to_numpy(dtype=float)
    use_time = bool(time_col and time_col in frame.columns)
    t_all = pd.to_numeric(frame[time_col], errors="coerce").to_numpy(dtype=float) if use_time else None

    cov_cols = [c for c in confounders if c in frame.columns and c not in (feature, target, time_col)]
    ok = np.isfinite(x_all) & np.isfinite(y_all) & (np.isfinite(t_all) & (t_all > 0) if t_all is not None else True)
    n_ok = int(ok.sum())
    if n_ok < 50:
        return {"feature": feature, "verdict": "INSUFFICIENT_DATA", "n": n_ok, "reason": "fewer than 50 complete rows"}

    xv = x_all[ok]
    yv = y_all[ok]
    tv = t_all[ok] if t_all is not None else None
    events = int(np.sum(yv > 0)) if tv is not None else None
    if tv is not None and events is not None and events < 15:
        return {"feature": feature, "verdict": "INSUFFICIENT_DATA", "n": n_ok, "events": events,
                "reason": "fewer than 15 events for resampling stability"}

    sd = float(np.std(xv))
    if not (math.isfinite(sd) and sd > 1e-12):
        return {"feature": feature, "verdict": "INSUFFICIENT_DATA", "n": n_ok, "reason": "zero variance"}
    xz = (xv - float(np.mean(xv))) / sd

    cov_mat = None
    if cov_cols:
        cov_mat = np.column_stack([pd.to_numeric(frame[c], errors="coerce").to_numpy(dtype=float)[ok] for c in cov_cols])
        for j in range(cov_mat.shape[1]):
            col_v = cov_mat[:, j]
            med = float(np.nanmedian(col_v)) if np.isfinite(col_v).any() else 0.0
            cov_mat[:, j] = np.where(np.isfinite(col_v), col_v, med)

    def _fit(idx: np.ndarray) -> tuple[float, float]:
        xi, yi = xz[idx], yv[idx]
        if float(np.std(xi)) <= 1e-12:
            return math.nan, math.nan
        ci = cov_mat[idx] if cov_mat is not None else None
        if tv is not None:
            ti = tv[idx]
            if int(np.sum(yi > 0)) < 10:
                return math.nan, math.nan
            design = xi[:, None] if ci is None else np.column_stack([xi, ci])
            fit = cox_ph(ti, yi, design)
            return (float(fit.coef[0]), float(fit.p[0])) if np.isfinite(fit.coef[0]) else (math.nan, math.nan)
        if ci is not None:
            r, p, _ = partial_spearman(xi, yi, ci)
            return float(r), float(p)
        r, p, _ = safe_spearman(xi, yi)
        return float(r), float(p)

    full_eff, full_p = _fit(np.arange(n_ok))
    if not math.isfinite(full_eff):
        return {"feature": feature, "verdict": "INSUFFICIENT_DATA", "n": n_ok, "reason": "full model did not converge"}

    ref_sign = int(np.sign(direction)) if (direction is not None and direction != 0) else int(np.sign(full_eff))
    rng = np.random.default_rng(seed)
    # Nonparametric Efron bootstrap (replace=True, size=N) preserves true sampling variance
    # (unlike 80%-without-replacement which artificially shrinks variance by 4x on null noise).
    samples: list[float] = []
    for _ in range(max(12, int(n_resamples))):
        idx = rng.integers(0, n_ok, size=n_ok)
        eff, _ = _fit(idx)
        if math.isfinite(eff):
            samples.append(eff)

    if len(samples) < 8:
        return {"feature": feature, "verdict": "INSUFFICIENT_DATA", "n": n_ok, "reason": "too few converged resamples"}

    arr = np.asarray(samples, dtype=float)
    sign_consistency = float(np.mean(np.sign(arr) == ref_sign)) if ref_sign != 0 else 0.0
    med = float(np.median(arr))
    q25, q75 = float(np.quantile(arr, 0.25)), float(np.quantile(arr, 0.75))
    lo, hi = float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))
    ci_excludes_zero = bool((lo > 0 and hi > 0) if ref_sign > 0 else (lo < 0 and hi < 0))
    optimism = round(float(med / full_eff), 4) if abs(full_eff) > 1e-9 else None
    full_sig = bool(math.isfinite(full_p) and full_p < 0.05 and int(np.sign(full_eff)) == ref_sign)

    if full_sig and sign_consistency >= 0.85 and ci_excludes_zero:
        verdict = "STABLE"
    elif sign_consistency >= 0.65 and full_sig:
        verdict = "FRAGILE"
    else:
        verdict = "UNSTABLE"

    out: dict[str, Any] = {
        "feature": feature,
        "measure": "log_hr_per_sd" if tv is not None else "partial_rho",
        "n": n_ok,
        "resamples_converged": len(samples),
        "full_effect": round(full_eff, 4),
        "full_p": float(f"{full_p:.3g}") if math.isfinite(full_p) else None,
        "sign_consistency": round(sign_consistency, 4),
        "subsample_median": round(med, 4),
        "subsample_iqr": [round(q25, 4), round(q75, 4)],
        "subsample_ci95": [round(lo, 4), round(hi, 4)],
        "ci_excludes_zero": ci_excludes_zero,
        "optimism_ratio": optimism,
        "verdict": verdict,
    }
    if tv is not None:
        out["events"] = events
        out["full_hr_per_sd"] = round(float(math.exp(full_eff)), 4)
        out["subsample_median_hr"] = round(float(math.exp(med)), 4)
    return out
