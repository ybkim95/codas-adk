"""Isolated Pre-Fix V10 / V7-V8 Discovery Reproduction Module (§2.1).

Preserves the exact legacy behavior of:
- ``legacy_v7_mixed_model`` (un-harmonic REML MixedLM from ``codas.core.mixed``),
- ``legacy_v10_decompose_between_within`` (baseline commit ``f57839f`` binary significance branch
  and fixed AR(1)=0.30 ``m_eff = d * 0.538`` rule),
- ``legacy_v10_evaluate_preclinical_transition`` (baseline commit ``f57839f`` triplet builder with
  ``dt_future_days`` in ``M0``, future-feature non-missingness filter, and unclustered ``partial_spearman``),

SOLELY for side-by-side discrepancy reconciliation against the repaired V10.1-V10.3 estimators on
identical allowlisted discovery rows. Never used for new scientific claims.
Domain-agnostic (zero imports from ``codas.aou``).
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from codas.core.analyses import rebuild_feature
from codas.core.mixed import mixed_model as legacy_v7_mixed_model
from codas.core.statistics import partial_spearman, safe_spearman

__all__ = [
    "legacy_v7_mixed_model",
    "legacy_v10_decompose_between_within",
    "legacy_v10_evaluate_preclinical_transition",
]

_Z = 1.959964


def _clustered_wls(
    y: np.ndarray,
    exog: pd.DataFrame,
    groups: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    X = exog.to_numpy(dtype=float)
    n, k = X.shape
    if weights is not None:
        w = np.clip(np.asarray(weights, dtype=float), 1e-12, None)
        sw = np.sqrt(w)
        Xw = X * sw[:, None]
        yw = y * sw
        beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
        resid = y - X @ beta
        xtwx_inv = np.linalg.pinv(Xw.T @ Xw)
        uniq, inv = np.unique(groups, return_inverse=True)
        g_cnt = len(uniq)
        score_by_cluster = np.column_stack([
            np.bincount(inv, weights=X[:, j] * w * resid, minlength=g_cnt) for j in range(k)
        ])
        meat = score_by_cluster.T @ score_by_cluster
        scale = (g_cnt / max(g_cnt - 1, 1)) * ((n - 1) / max(n - k, 1))
        return beta, scale * (xtwx_inv @ meat @ xtwx_inv)

    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    xtx_inv = np.linalg.pinv(X.T @ X)
    uniq, inv = np.unique(groups, return_inverse=True)
    g_cnt = len(uniq)
    score_by_cluster = np.column_stack([
        np.bincount(inv, weights=X[:, j] * resid, minlength=g_cnt) for j in range(k)
    ])
    meat = score_by_cluster.T @ score_by_cluster
    scale = (g_cnt / max(g_cnt - 1, 1)) * ((n - 1) / max(n - k, 1))
    return beta, scale * (xtx_inv @ meat @ xtx_inv)


def _term(est: float, se: float) -> dict[str, Any]:
    s = float(max(se, 0.0))
    p = float(2.0 * stats.norm.sf(abs(est / s))) if s > 1e-18 else math.nan
    return {"estimate": float(est), "se": s, "p": p, "ci95": [float(est - _Z * s), float(est + _Z * s)]}


def legacy_v10_decompose_between_within(
    panel: pd.DataFrame,
    feature: str,
    target: str,
    covariates: list[str] | tuple[str, ...] = ("age", "days_from_start"),
    *,
    definition: dict[str, Any] | None = None,
    person: str = "person_index",
    min_repeats: int = 2,
    window_reliability: float | None = None,
    adjust_seasonality: bool = True,
) -> dict[str, Any]:
    """Exact reproduction of commit ``f57839f`` ``decompose_between_within`` for discrepancy reconciliation."""
    work = panel
    if feature not in work.columns:
        ser = rebuild_feature(work, feature, definition)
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
        return {"feature": feature, "error": f"too few people with {min_repeats}+ measurements ({repeats})"}

    p_mean = data.groupby(person)[feature].transform("mean")
    within = data[feature] - p_mean
    between = p_mean
    sd_w = float(within.std(ddof=0))
    sd_b = float(between.std(ddof=0))
    total_var = float(data[feature].var(ddof=0))
    if sd_w <= 1e-12 or sd_b <= 1e-12:
        return {"feature": feature, "error": "the feature does not vary within or between people"}

    exog = pd.DataFrame(
        {
            "const": 1.0,
            "within": (within / sd_w).to_numpy(dtype=float),
            "between": ((between - between.mean()) / sd_b).to_numpy(dtype=float),
        },
        index=data.index,
    )
    for c in covs:
        c_arr = data[c].to_numpy(dtype=float)
        c_sd = float(np.std(c_arr))
        exog[c] = (c_arr - float(np.mean(c_arr))) / (c_sd if c_sd > 1e-12 else 1.0)

    if adjust_seasonality and "days_from_start" in data.columns:
        d_span = float(data["days_from_start"].max() - data["days_from_start"].min())
        if d_span >= 180.0:
            ang = 2.0 * np.pi * data["days_from_start"].to_numpy(dtype=float) / 365.25
            exog["_sin_annual"] = np.sin(ang)
            exog["_cos_annual"] = np.cos(ang)

    y_arr = data[target].to_numpy(dtype=float)
    g_arr = data[person].to_numpy()
    try:
        if len(data) > 40000:
            raise ValueError("large panel >40k rows")
        from statsmodels.regression.mixed_linear_model import MixedLM

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = MixedLM(data[target], exog, groups=data[person]).fit(reml=True)
        params = fit.params.to_numpy(dtype=float)
        vcov = fit.cov_params().iloc[: len(params), : len(params)].to_numpy(dtype=float)
        if not (np.all(np.isfinite(params[:3])) and np.all(np.isfinite(vcov[:3, :3])) and vcov[1, 1] > 0 and vcov[2, 2] > 0):
            raise ValueError("non-PD MixedLM")
    except Exception:  # noqa: BLE001
        params, vcov = _clustered_wls(y_arr, exog, g_arr)

    within_term = _term(float(params[1]), float(math.sqrt(max(vcov[1, 1], 0.0))))
    between_term = _term(float(params[2]), float(math.sqrt(max(vcov[2, 2], 0.0))))
    w_est, w_p = float(within_term["estimate"]), float(within_term["p"])
    b_est, b_p = float(between_term["estimate"]), float(between_term["p"])
    raw_w, raw_b = w_est / sd_w, b_est / sd_b
    var_raw_w = float(max(vcov[1, 1], 0.0)) / (sd_w ** 2)
    var_raw_b = float(max(vcov[2, 2], 0.0)) / (sd_b ** 2)
    cov_raw_wb = float(vcov[1, 2]) / (sd_w * sd_b)
    se_diff_raw = math.sqrt(max(var_raw_w + var_raw_b - 2.0 * cov_raw_wb, 1e-24))
    diff_term = _term(raw_w - raw_b, se_diff_raw)

    # Legacy noise variance rule
    sigma_eta2, noise_source = 0.0, "unadjusted_no_window_reliability"
    if isinstance(window_reliability, (int, float)) and 0.05 < float(window_reliability) <= 1.0:
        r_w = float(min(1.0, max(0.10, window_reliability)))
        sigma_eta2, noise_source = max(0.0, (1.0 - r_w) * total_var), "split_half_window_reliability"
    elif feature.endswith("_mean"):
        sd_col = feature[: -len("_mean")] + "_sd"
        days_col = f"{feature.split('_', 1)[0]}_days"
        if sd_col in work.columns:
            s_vals = pd.to_numeric(work.loc[data.index, sd_col], errors="coerce").to_numpy(dtype=float)
            ok_s = np.isfinite(s_vals) & (s_vals >= 0)
            if ok_s.sum() >= 30:
                d_vals = (
                    np.clip(pd.to_numeric(work.loc[data.index, days_col], errors="coerce").to_numpy(dtype=float)[ok_s], 7.0, 180.0)
                    if days_col in work.columns else np.full(int(ok_s.sum()), 45.0)
                )
                m_eff = np.clip(d_vals * 0.538, 4.0, None)
                se2 = float(np.nanmedian((s_vals[ok_s] ** 2) / m_eff))
                if math.isfinite(se2) and se2 > 0:
                    sigma_eta2, noise_source = min(se2, 0.85 * total_var), "empirical_period_sd_se2"

    t_per_row = counts.to_numpy(dtype=float)
    c_within = float(np.mean((t_per_row - 1.0) / np.maximum(t_per_row, 1.0)))
    c_between = float(np.mean(1.0 / np.maximum(t_per_row, 1.0)))
    lambda_w = float(np.clip(1.0 - (c_within * sigma_eta2) / max(sd_w ** 2, 1e-18), 0.12, 1.0)) if sigma_eta2 > 0 else 1.0
    lambda_b = float(np.clip(1.0 - (c_between * sigma_eta2) / max(sd_b ** 2, 1e-18), 0.12, 1.0)) if sigma_eta2 > 0 else 1.0
    deatt_w, deatt_b = raw_w / lambda_w, raw_b / lambda_b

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

    return {
        "feature": feature,
        "rows": int(len(data)),
        "persons": int(data[person].nunique()),
        "persons_with_repeats": repeats,
        "sd_w": sd_w,
        "sd_b": sd_b,
        "within_per_sd": w_est,
        "within_p": w_p,
        "between_per_sd": b_est,
        "between_p": b_p,
        "per_sd_wb_ratio_unrounded": (w_est / b_est) if abs(b_est) > 1e-12 else None,
        "raw_wb_ratio_unrounded": (raw_w / raw_b) if abs(raw_b) > 1e-12 else None,
        "per_sd_wb_ratio": round(w_est / b_est, 4) if abs(b_est) > 1e-12 else None,
        "raw_wb_ratio": round(raw_w / raw_b, 4) if abs(raw_b) > 1e-12 else None,
        "deattenuated_wb_ratio": round(deatt_w / deatt_b, 4) if abs(deatt_b) > 1e-12 else None,
        "common_unit_diff_D": float(diff_term["estimate"]),
        "common_unit_diff_p": float(diff_term["p"]),
        "noise_source": noise_source,
        "legacy_tracking_regime": regime,
    }


def legacy_v10_evaluate_preclinical_transition(
    panel: pd.DataFrame,
    *,
    feature: str,
    target: str,
    person_col: str = "person_index",
    time_col: str = "days_from_start",
    m1_wearable_cols: list[str] | None = None,
    clinical_cols: list[str] | None = None,
    n_splits: int = 5,
    n_boot: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Exact reproduction of commit ``f57839f`` ``evaluate_preclinical_transition`` (including ``dt_future_days``
    and unclustered ``partial_spearman``) SOLELY for side-by-side discrepancy reconciliation."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if m1_wearable_cols is None:
        m1_wearable_cols = [
            c for c in ("act_steps_mean", "act_very_active_minutes_mean", "act_sedentary_minutes_mean",
                        "hr_mean_mean", "mainsleep_minute_asleep_mean", "sleep_asleep_minutes_mean")
            if c in panel.columns and c != feature
        ]
    if clinical_cols is None:
        clinical_cols = [c for c in ("age", "female", "bmi") if c in panel.columns]

    m1_w = [c for c in m1_wearable_cols if c in panel.columns and c not in (person_col, time_col, target, feature)]
    clin = [c for c in clinical_cols if c in panel.columns and c not in (person_col, time_col, target, feature, *m1_w)]
    use_cols = list(dict.fromkeys([person_col, time_col, target, feature, *m1_w, *clin]))
    df = panel[use_cols].apply(pd.to_numeric, errors="coerce").dropna(subset=[person_col, time_col, target, feature])
    df = df.sort_values([person_col, time_col])
    counts = df.groupby(person_col)[target].transform("size")
    df3 = df.loc[counts >= 3].copy().reset_index(drop=True)
    if df3.empty:
        return {"feature": feature, "target": target, "status": "INCONCLUSIVE", "n_triplets": 0, "n_persons": 0}

    grp = df3.groupby(person_col, sort=False)
    t_prev, t_fut = grp[time_col].shift(1), grp[time_col].shift(-1)
    dt_prior, dt_fut = df3[time_col] - t_prev, t_fut - df3[time_col]
    y_prev, y_fut, f_prev = grp[target].shift(1), grp[target].shift(-1), grp[feature].shift(1)
    valid = (
        t_prev.notna() & t_fut.notna() & (dt_prior > 14.0)
        & (dt_fut >= 45.0) & (dt_fut <= 540.0)
        & y_prev.notna() & y_fut.notna() & f_prev.notna()
    )
    if not bool(valid.any()):
        return {"feature": feature, "target": target, "status": "INCONCLUSIVE", "n_triplets": 0, "n_persons": 0}

    out_cols: dict[str, Any] = {
        person_col: df3.loc[valid, person_col].astype(int).to_numpy(),
        "t_index": df3.loc[valid, time_col].to_numpy(dtype=float),
        "dt_prior_days": dt_prior.loc[valid].to_numpy(dtype=float),
        "dt_future_days": dt_fut.loc[valid].to_numpy(dtype=float),
        "target_at_index": df3.loc[valid, target].to_numpy(dtype=float),
        "prior_target_change": (df3.loc[valid, target] - y_prev.loc[valid]).to_numpy(dtype=float),
        "future_target_change": (y_fut.loc[valid] - df3.loc[valid, target]).to_numpy(dtype=float),
        "feature_at_index": df3.loc[valid, feature].to_numpy(dtype=float),
        "delta_feature_prior": (df3.loc[valid, feature] - f_prev.loc[valid]).to_numpy(dtype=float),
        "delta_feature_rate_per_90d": (90.0 * (df3.loc[valid, feature] - f_prev.loc[valid]) / dt_prior.loc[valid]).to_numpy(dtype=float),
    }
    for c in clin:
        out_cols[c] = df3.loc[valid, c].to_numpy(dtype=float)
    for w in m1_w:
        w_prev = grp[w].shift(1).loc[valid].to_numpy(dtype=float)
        w_idx = df3.loc[valid, w].to_numpy(dtype=float)
        out_cols[w] = w_idx
        out_cols[f"delta_{w}"] = np.where(np.isfinite(w_idx) & np.isfinite(w_prev), w_idx - w_prev, 0.0)
    trip = pd.DataFrame(out_cols)
    n_people = int(trip[person_col].nunique())
    if len(trip) < 60 or n_people < 35:
        return {"feature": feature, "target": target, "status": "INCONCLUSIVE", "n_triplets": int(len(trip)), "n_persons": n_people}

    m0_cols = [c for c in [*clin, "target_at_index", "prior_target_change", "dt_prior_days", "dt_future_days"] if c in trip.columns]
    m1_extra = [c for w in m1_w for c in (w, f"delta_{w}") if c in trip.columns]
    m1_cols = list(dict.fromkeys([*m0_cols, *m1_extra]))
    m2_cols = list(dict.fromkeys([*m1_cols, "feature_at_index", "delta_feature_prior", "delta_feature_rate_per_90d"]))

    y = trip["future_target_change"].to_numpy(dtype=float)
    groups = trip[person_col].to_numpy(dtype=int)
    splits = list(GroupKFold(n_splits=min(n_splits, n_people)).split(trip, y, groups))

    def _oof(cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
        X = trip[cols].to_numpy(dtype=float)
        pl, pg = np.zeros(len(y)), np.zeros(len(y))
        for tr, te in splits:
            lin = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=(0.5, 5.0, 50.0, 250.0))).fit(X[tr], y[tr])
            gb = make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=15, min_samples_leaf=20, random_state=seed)).fit(X[tr], y[tr])
            pl[te], pg[te] = lin.predict(X[te]), gb.predict(X[te])
        return pl, pg

    def _r2(yt: np.ndarray, yp: np.ndarray) -> float:
        sst = float(np.sum((yt - np.mean(yt)) ** 2))
        return 1.0 - float(np.sum((yt - yp) ** 2)) / sst if sst > 1e-12 else 0.0

    p0l, p0g = _oof(m0_cols)
    p1l, p1g = _oof(m1_cols)
    p2l, p2g = _oof(m2_cols)
    r2_m0 = max(_r2(y, p0l), _r2(y, p0g))
    r2_m1_lin, r2_m1_gb = _r2(y, p1l), _r2(y, p1g)
    r2_m2_lin, r2_m2_gb = _r2(y, p2l), _r2(y, p2g)
    p1b = p1g if r2_m1_gb > r2_m1_lin else p1l
    p2b = p2g if r2_m2_gb > r2_m2_lin else p2l
    delta_r2 = max(r2_m2_lin, r2_m2_gb) - max(r2_m1_lin, r2_m1_gb)

    rng = np.random.default_rng(seed)
    uniq_g, inv_g = np.unique(groups, return_inverse=True)
    g_to_idx = [np.where(inv_g == k)[0] for k in range(len(uniq_g))]
    boots = []
    for _ in range(n_boot):
        draw = rng.integers(0, len(uniq_g), len(uniq_g))
        idx = np.concatenate([g_to_idx[k] for k in draw])
        boots.append(_r2(y[idx], p2b[idx]) - _r2(y[idx], p1b[idx]))
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

    X_m1_imp = SimpleImputer(strategy="median").fit_transform(trip[m1_cols].to_numpy(dtype=float))
    prho, pp, _ = partial_spearman(trip["delta_feature_prior"].to_numpy(float), y, X_m1_imp)
    if delta_r2 > 0.0 and ci_lo > 0.0 and math.isfinite(pp) and pp < 0.05:
        status = "PASS"
    elif math.isfinite(pp) and pp < 0.05 and delta_r2 > 0.0:
        status = "INCONCLUSIVE"
    else:
        status = "FAIL"

    return {
        "feature": feature,
        "target": target,
        "legacy_status": status,
        "n_triplets": int(len(trip)),
        "n_persons": n_people,
        "r2_m0": round(r2_m0, 5),
        "r2_m1_linear": round(r2_m1_lin, 5),
        "r2_m1_gbdt": round(r2_m1_gb, 5),
        "r2_m2_linear": round(r2_m2_lin, 5),
        "r2_m2_gbdt": round(r2_m2_gb, 5),
        "delta_r2_over_best_m1": round(delta_r2, 5),
        "delta_r2_over_m0": round(max(r2_m2_lin, r2_m2_gb) - r2_m0, 5),
        "delta_r2_ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "unclustered_partial_rho": round(float(prho), 4) if math.isfinite(prho) else None,
        "unclustered_partial_p": float(pp) if math.isfinite(pp) else None,
    }
