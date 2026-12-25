"""Personal Longitudinal Phenotype Engine & Between-vs-Within Health-Change Decomposition.

Answers the core longitudinal biomarker question:
  "Does this wearable phenotype track changes in an individual's own health over time (within-person),
   or does it only distinguish chronically healthier from sicker individuals (between-person)?"

Implements the Allison (2009) / Bell & Jones (2015) hybrid random-intercept decomposition with:
- Standardized per-SD AND raw per-unit within- vs between-person slopes,
- Exposure longitudinal Intraclass Correlation (``exposure_icc``) & within/between SD ratio,
- Outcome-SD standardized betas (``within_std_beta``, ``between_std_beta``) for cross-biomarker comparison,
- Clustered-sandwich fallback if REML encounters boundary variance,
- Period-summary phenotype reconstruction so multi-signal ``panel="period"`` synthesized constructs
  can be evaluated directly on repeated-measures panels.

Domain-agnostic (zero imports from ``codas.aou``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from codas.core.analyses import rebuild_feature
from codas.core.mixed import mixed_model

_Z = 1.959964


def reconstruct_on_panel(
    panel: pd.DataFrame,
    feature: str,
    definition: dict[str, Any] | None = None,
) -> pd.Series | None:
    """Reconstruct ``feature`` across repeated period occasions on ``panel``."""
    return rebuild_feature(panel, feature, definition)


def _clustered_ols_fallback(
    y: np.ndarray,
    exog: pd.DataFrame,
    groups: np.ndarray,
) -> dict[str, Any]:
    """Cluster-robust (Liang-Zeger) OLS fallback when statsmodels MixedLM is absent or non-positive-definite."""
    X = exog.to_numpy(dtype=float)
    n, k = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    xtx_inv = np.linalg.pinv(X.T @ X)

    uniq, inv = np.unique(groups, return_inverse=True)
    g_cnt = len(uniq)
    # Sum X_i' e_i per cluster via bincount
    score_by_cluster = np.column_stack([np.bincount(inv, weights=X[:, j] * resid, minlength=g_cnt) for j in range(k)])
    meat = score_by_cluster.T @ score_by_cluster
    scale = (g_cnt / max(g_cnt - 1, 1)) * ((n - 1) / max(n - k, 1))
    vcov = scale * (xtx_inv @ meat @ xtx_inv)
    se = np.sqrt(np.clip(np.diag(vcov), 1e-18, None))

    def _term(idx: int) -> dict[str, Any]:
        est, s = float(beta[idx]), float(se[idx])
        p = float(2.0 * stats.norm.sf(abs(est / s))) if s > 0 else math.nan
        return {"estimate": est, "se": s, "p": p, "ci95": [est - _Z * s, est + _Z * s]}

    return {
        "model": "hybrid within-between model (cluster-robust sandwich SE)",
        "within": _term(1),
        "between": _term(2),
        "icc": math.nan,
        "converged": True,
    }


def decompose_between_within(
    panel: pd.DataFrame,
    feature: str,
    target: str,
    covariates: list[str] | tuple[str, ...] = ("age", "days_from_start"),
    *,
    definition: dict[str, Any] | None = None,
    direction: int | None = None,
    person: str = "person_index",
    min_repeats: int = 2,
) -> dict[str, Any]:
    """Decompose ``feature -> target`` into standardized within-person health tracking vs between-person trait association."""
    work = panel
    if feature not in work.columns:
        ser = reconstruct_on_panel(work, feature, definition)
        if ser is None:
            return {"feature": feature, "error": "the feature cannot be built from the panel's period summaries"}
        work = work.assign(**{feature: ser})

    covs = [c for c in covariates if c in work.columns and c not in (person, feature, target)]
    cols = [person, feature, target, *covs]
    missing = [c for c in (person, feature, target) if c not in work.columns]
    if missing:
        return {"feature": feature, "error": f"missing required panel column(s): {', '.join(missing)}"}

    data = work[cols].apply(pd.to_numeric, errors="coerce").dropna()
    if data.empty:
        return {"feature": feature, "error": "no complete panel observations available"}
    counts = data.groupby(person)[target].transform("size")
    repeats = int(data.loc[counts >= min_repeats, person].nunique())
    if repeats < 30:
        return {
            "feature": feature,
            "error": f"too few people with {min_repeats}+ measurements for a within-person model ({repeats})",
        }

    p_mean = data.groupby(person)[feature].transform("mean")
    within = data[feature] - p_mean
    between = p_mean
    sd_w = float(within.std(ddof=0))
    sd_b = float(between.std(ddof=0))
    sd_y = float(data[target].std(ddof=0))
    if sd_w <= 1e-12 or sd_b <= 1e-12:
        return {"feature": feature, "error": "the feature does not vary within or between people"}

    exposure_icc = round((sd_b ** 2) / (sd_b ** 2 + sd_w ** 2), 4)
    wb_sd_ratio = round(sd_w / sd_b, 4)

    try:
        base = mixed_model(work, feature, target, covs, person=person, min_repeats=min_repeats)
    except Exception:  # noqa: BLE001 - fall back cleanly to cluster-robust hybrid OLS
        exog = pd.DataFrame({"const": 1.0, "within": within / sd_w, "between": (between - between.mean()) / sd_b})
        for c in covs:
            exog[c] = data[c].to_numpy(dtype=float)
        fb = _clustered_ols_fallback(data[target].to_numpy(dtype=float), exog, data[person].to_numpy())
        base = {
            "feature": feature,
            **fb,
            "persons": int(data[person].nunique()),
            "rows": int(len(data)),
            "persons_with_repeats": repeats,
            "measure": "outcome units per SD of within-person / between-person variation in the feature",
        }

    if "error" in base:
        return base

    w_est = float(base["within"]["estimate"])
    w_p = float(base["within"]["p"])
    b_est = float(base["between"]["estimate"])
    b_p = float(base["between"]["p"])

    # Raw per-1-unit slopes (same physical units for within-person change and between-person difference!)
    raw_within_slope = w_est / sd_w
    raw_between_slope = b_est / sd_b
    raw_ratio = round(raw_within_slope / raw_between_slope, 4) if abs(raw_between_slope) > 1e-12 else None

    within_sig = bool(math.isfinite(w_p) and w_p < 0.05)
    between_sig = bool(math.isfinite(b_p) and b_p < 0.05)
    concordant = bool(w_est * b_est > 0) if (w_est != 0 and b_est != 0) else within_sig

    if within_sig and between_sig and concordant:
        regime = "WITHIN_AND_BETWEEN_TRACKER"
    elif within_sig and not between_sig:
        regime = "PURE_WITHIN_PERSON_SENSOR"
    elif between_sig and not within_sig:
        regime = "STABLE_TRAIT_BETWEEN_ONLY"
    elif within_sig and between_sig and not concordant:
        regime = "WITHIN_BETWEEN_DIVERGENT"
    else:
        regime = "NULL_OR_UNDERPOWERED"

    out = {
        **base,
        "exposure_icc": exposure_icc,
        "within_to_between_sd_ratio": wb_sd_ratio,
        "within_std_beta": round(w_est / sd_y, 5) if sd_y > 1e-12 else None,
        "between_std_beta": round(b_est / sd_y, 5) if sd_y > 1e-12 else None,
        "raw_within_to_between_slope_ratio": raw_ratio,
        "tracks_individual_change": bool(within_sig and (not between_sig or concordant)),
        "tracking_regime": regime,
    }
    if direction is not None:
        out["same_direction"] = bool(np.sign(w_est) == (1 if int(direction) > 0 else -1))
    return out
