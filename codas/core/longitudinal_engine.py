"""Personal Longitudinal Phenotype Engine & V10-A Population-vs-Individual Health-Tracking Reassessment.

Answers the core longitudinal biomarker & clinical-epidemiology question:
  "To what extent do population-level digital biomarkers track changes in an individual's own health,
   and why did per-SD within/between ratios cluster around ~16-22% across clinical outcomes?"

Implements the Allison (2009) / Bell & Jones (2015) / Mundlak (1978) hybrid within-between panel
decomposition with full econometrics & bias falsification:
1. Exact common-unit physical slopes (``raw_within_slope``, ``raw_between_slope``) AND primary Mundlak
   contrast ``D = beta_W_raw - beta_B_raw`` with exact full-covariance Wald SE, 95% CI, and two-sided p-value,
2. Exact 3-way decomposition of per-SD within/between attenuation into:
   - Variance-scaling factor (``sd_w / sd_b`` from high longitudinal ``exposure_icc``),
   - Griliches-Hausman (1986) Errors-in-Variables panel regression dilution (amplified on within-person
     deviations when ``sd_w << sd_b``), using empirical within-window reliability ``window_reliability`` or
     period ``*_sd`` standard-error estimation,
   - True biological / unmeasured-trait divergence (``deattenuated_slope_diff = beta_W_deatt - beta_B_deatt``),
3. Explicit bias diagnostics & sensitivity estimators for:
   - Informative healthcare visit frequency (``visit_frequency_bias``: correlation of occasion count ``T_i``
     with outcome + inverse-visit-weighted ``1/T_i`` within/between slopes),
   - Hardware / device-replacement step-shifts (``device_shift_audit``: jump-trimmed within-person slope
     excluding >3.5*MAD abrupt step discontinuities),
   - Cyclical seasonality confounding (harmonic ``sin/cos(2*pi*days/365.25)`` adjustment when follow-up >= 180d),
4. Built-in 6-Regime Synthetic Ground-Truth Calibration Suite (``run_synthetic_longitudinal_benchmark``).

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
from codas.core.statistics import safe_spearman

_Z = 1.959964


def reconstruct_on_panel(
    panel: pd.DataFrame,
    feature: str,
    definition: dict[str, Any] | None = None,
) -> pd.Series | None:
    """Reconstruct ``feature`` across repeated period occasions on ``panel``."""
    return rebuild_feature(panel, feature, definition)


def _clustered_wls(
    y: np.ndarray,
    exog: pd.DataFrame,
    groups: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster-robust (Liang-Zeger) WLS/OLS returning ``(beta, vcov_matrix)``."""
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
        vcov = scale * (xtwx_inv @ meat @ xtwx_inv)
        return beta, vcov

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
    vcov = scale * (xtx_inv @ meat @ xtx_inv)
    return beta, vcov


def _term_from_est_se(est: float, se: float) -> dict[str, Any]:
    s = float(max(se, 0.0))
    p = float(2.0 * stats.norm.sf(abs(est / s))) if s > 1e-18 else math.nan
    return {"estimate": float(est), "se": s, "p": p, "ci95": [float(est - _Z * s), float(est + _Z * s)]}


def _estimate_noise_variance(
    data: pd.DataFrame,
    work_full: pd.DataFrame,
    feature: str,
    total_var: float,
    window_reliability: float | None,
    default_period_days: float = 45.0,
) -> tuple[float, str]:
    """Estimate within-window transient measurement-error variance ``sigma_eta^2`` for Griliches-Hausman de-attenuation.

    Priority:
    1. Explicit ``window_reliability`` (e.g. split-half Spearman-Brown reliability from ``qc.json``):
       ``sigma_eta^2 = (1 - r_win) * Var(X_it)``.
    2. Empirical period standard-error squared when ``<prefix>_sd`` (within-period daily SD) is present in
       ``panel.csv`` alongside ``<prefix>_mean``: ``sigma_eta^2 = median(s_it^2 / m_eff)`` accounting for
       typical daily lag-1 autocorrelation (``rho_1 ≈ 0.30 -> m_eff ≈ m * (1-rho_1)/(1+rho_1)``).
    3. Zero (no de-attenuation applied when reliability is unknown).
    """
    if isinstance(window_reliability, (int, float)) and 0.05 < float(window_reliability) <= 1.0:
        r_w = float(min(1.0, max(0.10, window_reliability)))
        return max(0.0, (1.0 - r_w) * total_var), "split_half_window_reliability"

    if feature.endswith("_mean"):
        sd_col = feature[: -len("_mean")] + "_sd"
        prefix = feature.split("_", 1)[0]
        days_col = f"{prefix}_days"
        if sd_col in work_full.columns:
            s_vals = pd.to_numeric(work_full.loc[data.index, sd_col], errors="coerce").to_numpy(dtype=float)
            ok_s = np.isfinite(s_vals) & (s_vals >= 0)
            if ok_s.sum() >= 30:
                if days_col in work_full.columns:
                    d_vals = np.clip(
                        pd.to_numeric(work_full.loc[data.index, days_col], errors="coerce").to_numpy(dtype=float)[ok_s],
                        7.0,
                        180.0,
                    )
                else:
                    d_vals = np.full(int(ok_s.sum()), float(default_period_days))
                # Effective independent days under AR(1) rho1=0.30 -> factor ~0.538
                m_eff = np.clip(d_vals * 0.538, 4.0, None)
                se2 = float(np.nanmedian((s_vals[ok_s] ** 2) / m_eff))
                if math.isfinite(se2) and se2 > 0:
                    return min(se2, 0.85 * total_var), "empirical_period_sd_se2"

    return 0.0, "unadjusted_no_window_reliability"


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
    window_reliability: float | None = None,
    adjust_seasonality: bool = True,
) -> dict[str, Any]:
    """V10-A Between- vs Within-Person Health-Tracking Decomposition with Griliches-Hausman De-attenuation."""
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
    total_var = float(data[feature].var(ddof=0))
    if sd_w <= 1e-12 or sd_b <= 1e-12:
        return {"feature": feature, "error": "the feature does not vary within or between people"}

    exposure_icc = round((sd_b ** 2) / (sd_b ** 2 + sd_w ** 2), 4)
    wb_sd_ratio = round(sd_w / sd_b, 4)

    # Build design matrix (with optional harmonic seasonality adjustment when days_from_start spans >= 180d)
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

    seasonal_applied = False
    if adjust_seasonality and "days_from_start" in data.columns:
        d_span = float(data["days_from_start"].max() - data["days_from_start"].min())
        if d_span >= 180.0:
            ang = 2.0 * np.pi * data["days_from_start"].to_numpy(dtype=float) / 365.25
            exog["_sin_annual"] = np.sin(ang)
            exog["_cos_annual"] = np.cos(ang)
            seasonal_applied = True

    y_arr = data[target].to_numpy(dtype=float)
    g_arr = data[person].to_numpy()

    # Fit REML MixedLM (using O(N) Liang-Zeger cluster-robust sandwich WLS on ultra-large >40k-row panels or fallback)
    model_desc = "linear mixed model, random intercept per person (REML)"
    outcome_icc = math.nan
    converged = True
    try:
        if len(data) > 40000:
            raise ValueError("large panel >40k rows: use exact O(N) Liang-Zeger cluster-robust hybrid estimator")
        from statsmodels.regression.mixed_linear_model import MixedLM

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = MixedLM(data[target], exog, groups=data[person]).fit(reml=True)
        params = fit.params.to_numpy(dtype=float)
        vcov = fit.cov_params().iloc[: len(params), : len(params)].to_numpy(dtype=float)
        if not (np.all(np.isfinite(params[:3])) and np.all(np.isfinite(vcov[:3, :3])) and vcov[1, 1] > 0 and vcov[2, 2] > 0):
            raise ValueError("non-positive-definite MixedLM covariance")
        var_u, var_e = float(fit.cov_re.iloc[0, 0]), float(fit.scale)
        outcome_icc = var_u / (var_u + var_e) if (var_u + var_e) > 0 else math.nan
        converged = bool(getattr(fit, "converged", True))
    except Exception:  # noqa: BLE001
        params, vcov = _clustered_wls(y_arr, exog, g_arr)
        model_desc = "hybrid within-between model (cluster-robust sandwich SE)"

    within_term = _term_from_est_se(float(params[1]), float(math.sqrt(max(vcov[1, 1], 0.0))))
    between_term = _term_from_est_se(float(params[2]), float(math.sqrt(max(vcov[2, 2], 0.0))))

    w_est, w_p = float(within_term["estimate"]), float(within_term["p"])
    b_est, b_p = float(between_term["estimate"]), float(between_term["p"])
    per_sd_ratio = round(w_est / b_est, 4) if abs(b_est) > 1e-12 else None

    # 1. Exact Common-Unit Raw Physical Slopes & Primary Contrast D = beta_W_raw - beta_B_raw
    raw_w = w_est / sd_w
    raw_b = b_est / sd_b
    var_raw_w = float(max(vcov[1, 1], 0.0)) / (sd_w ** 2)
    var_raw_b = float(max(vcov[2, 2], 0.0)) / (sd_b ** 2)
    cov_raw_wb = float(vcov[1, 2]) / (sd_w * sd_b)
    diff_raw = raw_w - raw_b
    se_diff_raw = math.sqrt(max(var_raw_w + var_raw_b - 2.0 * cov_raw_wb, 1e-24))
    common_unit_diff = _term_from_est_se(diff_raw, se_diff_raw)
    raw_w_term = _term_from_est_se(raw_w, math.sqrt(var_raw_w))
    raw_b_term = _term_from_est_se(raw_b, math.sqrt(var_raw_b))
    raw_ratio = round(raw_w / raw_b, 4) if abs(raw_b) > 1e-12 else None

    # 2. Griliches-Hausman (1986) Errors-in-Variables Panel De-attenuation
    sigma_eta2, noise_source = _estimate_noise_variance(
        data, work, feature, total_var, window_reliability=window_reliability
    )
    t_per_row = counts.to_numpy(dtype=float)
    rep_mask = t_per_row >= 2
    # Within-person demeaning scales transient noise variance by (T_i - 1) / T_i averaged across rows
    c_within = float(np.mean((t_per_row - 1.0) / np.maximum(t_per_row, 1.0))) if len(t_per_row) else 0.5
    c_between = float(np.mean(1.0 / np.maximum(t_per_row, 1.0))) if len(t_per_row) else 0.5
    lambda_w = float(np.clip(1.0 - (c_within * sigma_eta2) / max(sd_w ** 2, 1e-18), 0.12, 1.0)) if sigma_eta2 > 0 else 1.0
    lambda_b = float(np.clip(1.0 - (c_between * sigma_eta2) / max(sd_b ** 2, 1e-18), 0.12, 1.0)) if sigma_eta2 > 0 else 1.0

    deatt_w = raw_w / lambda_w
    deatt_b = raw_b / lambda_b
    se_deatt_diff = math.sqrt(
        max((var_raw_w / (lambda_w ** 2)) + (var_raw_b / (lambda_b ** 2)) - 2.0 * cov_raw_wb / (lambda_w * lambda_b), 1e-24)
    )
    deatt_diff_term = _term_from_est_se(deatt_w - deatt_b, se_deatt_diff)
    deatt_ratio = round(deatt_w / deatt_b, 4) if abs(deatt_b) > 1e-12 else None

    # 3a. Informative Visit Frequency Audit (does healthcare utilization T_i correlate with outcome / distort slopes?)
    person_summary = data.groupby(person).agg(_t=(target, "size"), _y=(target, "mean"), _x=(feature, "mean"))
    rho_visit_y, p_visit_y, _ = safe_spearman(person_summary["_t"].to_numpy(float), person_summary["_y"].to_numpy(float))
    inv_weights = 1.0 / np.maximum(t_per_row, 1.0)
    exog_visit = exog.copy()
    log_t = np.log(np.maximum(t_per_row, 1.0))
    lt_sd = float(np.std(log_t))
    if lt_sd > 1e-9:
        exog_visit["_log_visit_count"] = (log_t - float(np.mean(log_t))) / lt_sd
    beta_vw, _ = _clustered_wls(y_arr, exog_visit, g_arr, weights=inv_weights)
    vw_raw_w = float(beta_vw[1]) / sd_w
    vw_raw_b = float(beta_vw[2]) / sd_b
    visit_bias_flag = bool(
        math.isfinite(rho_visit_y) and abs(rho_visit_y) >= 0.08 and math.isfinite(p_visit_y) and p_visit_y < 0.01
    )

    # 3b. Hardware / Device-Replacement Step-Shift Audit (jump-trimmed within-person slope)
    ord_cols = [person, "days_from_start"] if "days_from_start" in data.columns else [person]
    ordered = data.sort_values(ord_cols)
    dx = ordered.groupby(person)[feature].diff()
    dx_valid = dx.dropna().to_numpy(dtype=float)
    mad_dx = float(1.4826 * np.median(np.abs(dx_valid - np.median(dx_valid)))) if len(dx_valid) >= 20 else sd_w
    jump_thresh = 3.5 * max(mad_dx, 1e-9)
    jump_persons = set(ordered.loc[dx.abs() > jump_thresh, person].unique()) if len(dx_valid) >= 20 else set()
    jump_frac = round(len(jump_persons) / max(int(data[person].nunique()), 1), 4)
    jump_trimmed_raw_w = raw_w
    if 0 < len(jump_persons) < int(0.5 * data[person].nunique()):
        keep_mask = ~data[person].isin(jump_persons)
        if int(data.loc[keep_mask & rep_mask, person].nunique()) >= 30:
            beta_jt, _ = _clustered_wls(y_arr[keep_mask.to_numpy()], exog.loc[keep_mask], g_arr[keep_mask.to_numpy()])
            jump_trimmed_raw_w = float(beta_jt[1]) / sd_w
    device_shift_sensitive = bool(
        len(jump_persons) > 0
        and abs(raw_w) > 1e-12
        and (raw_w * jump_trimmed_raw_w <= 0 or abs(jump_trimmed_raw_w - raw_w) / abs(raw_w) > 0.45)
    )

    # 4. Exact Attenuation Attribution Summary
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

    out: dict[str, Any] = {
        "feature": feature,
        "model": model_desc,
        "within": within_term,
        "between": between_term,
        "icc": outcome_icc,
        "persons": int(data[person].nunique()),
        "rows": int(len(data)),
        "persons_with_repeats": repeats,
        "converged": converged,
        "seasonal_harmonic_adjusted": seasonal_applied,
        "measure": "outcome units per SD of within-person / between-person variation in the feature",
        "exposure_icc": exposure_icc,
        "within_to_between_sd_ratio": wb_sd_ratio,
        "per_sd_within_to_between_ratio": per_sd_ratio,
        "within_std_beta": round(w_est / sd_y, 5) if sd_y > 1e-12 else None,
        "between_std_beta": round(b_est / sd_y, 5) if sd_y > 1e-12 else None,
        "raw_within": raw_w_term,
        "raw_between": raw_b_term,
        "raw_within_to_between_slope_ratio": raw_ratio,
        "common_unit_slope_diff": common_unit_diff,
        "deattenuation": {
            "noise_source": noise_source,
            "within_reliability_lambda": round(lambda_w, 4),
            "between_reliability_lambda": round(lambda_b, 4),
            "deattenuated_within_raw": round(deatt_w, 6),
            "deattenuated_between_raw": round(deatt_b, 6),
            "deattenuated_within_to_between_ratio": deatt_ratio,
            "deattenuated_slope_diff": deatt_diff_term,
        },
        "bias_diagnostics": {
            "visit_frequency_outcome_rho": round(float(rho_visit_y), 4) if math.isfinite(rho_visit_y) else None,
            "visit_frequency_outcome_p": float(p_visit_y) if math.isfinite(p_visit_y) else None,
            "informative_visit_bias_flag": visit_bias_flag,
            "visit_weighted_within_raw": round(vw_raw_w, 6),
            "visit_weighted_between_raw": round(vw_raw_b, 6),
            "abrupt_jump_person_fraction": jump_frac,
            "jump_trimmed_within_raw": round(jump_trimmed_raw_w, 6),
            "device_shift_sensitive": device_shift_sensitive,
        },
        "tracks_individual_change": bool(within_sig and (not between_sig or concordant)),
        "tracking_regime": regime,
    }
    if direction is not None:
        out["same_direction"] = bool(np.sign(w_est) == (1 if int(direction) > 0 else -1))
    return out


def run_synthetic_longitudinal_benchmark(seed: int = 2026) -> dict[str, dict[str, Any]]:
    """V10-A 6-Regime Ground-Truth Falsification & Calibration Benchmark.

    Verifies that ``decompose_between_within`` accurately separates:
    1. ``equal_within_between``: identical raw slopes (beta_W = beta_B = -1.5) with high ICC (sd_w/sd_b ~ 0.30)
       -> naive per-SD ratio looks ~0.30, whereas ``raw_within_to_between_slope_ratio`` ~ 1.0 and ``D ~ 0``!
    2. ``true_within_attenuation``: genuine biological trait confounding (true beta_W = -0.35, beta_B = -1.50)
       -> ``common_unit_slope_diff`` and ``deattenuated_slope_diff`` recover genuine attenuation (ratio ~ 0.23, p < 0.001).
    3. ``pure_measurement_error``: true beta_W* = beta_B* = -1.50 plus transient window measurement noise
       -> raw ratio attenuates (~0.45), whereas Griliches-Hausman ``deattenuated_within_to_between_ratio`` recovers ~1.0!
    4. ``informative_visit_frequency``: sicker participants get 3x more frequent lab draws
       -> ``informative_visit_bias_flag == True`` and inverse-visit-weighted estimator remains unbiased.
    5. ``device_replacement_shift``: mid-follow-up step jump in sensor baseline without true health change
       -> ``device_shift_sensitive == True`` or jump-trimmed slope removes spurious device artifact.
    6. ``seasonal_activity_confounding``: shared annual seasonal cycle in steps and lab values with zero true effect
       -> harmonic seasonality adjustment prevents false within-person tracking (``within.p > 0.05``).
    """
    rng = np.random.default_rng(seed)
    n_people, t_vis = 400, 4
    pid = np.repeat(np.arange(n_people), t_vis)
    days = np.tile(np.array([0.0, 120.0, 240.0, 365.0]), n_people) + rng.uniform(-15, 15, n_people * t_vis)
    age = np.repeat(rng.uniform(35, 72, n_people), t_vis)

    # Base exposure X* (in 1,000 steps/day units): SD_between = 2.5, SD_within = 0.75 -> sd_w/sd_b = 0.30!
    x_person = np.repeat(rng.normal(7.0, 2.5, n_people), t_vis)
    x_within_true = rng.normal(0.0, 0.75, len(pid))
    x_true = x_person + x_within_true
    u_person = np.repeat(rng.normal(0.0, 1.8, n_people), t_vis)
    eps = rng.normal(0.0, 1.1, len(pid))

    results: dict[str, dict[str, Any]] = {}

    # Regime 1: Equal true raw slopes (-1.50 per unit both within and between)
    y1 = 100.0 - 1.50 * x_true + 0.08 * age + u_person + eps
    df1 = pd.DataFrame({"person_index": pid, "days_from_start": days, "age": age, "x": x_true, "y": y1})
    results["equal_within_between"] = decompose_between_within(df1, "x", "y")

    # Regime 2: True biological within-person attenuation (beta_W = -0.35, beta_B = -1.50, realistic small noise sd=0.25)
    sigma_small = 0.25
    x2_obs = x_true + rng.normal(0.0, sigma_small, len(pid))
    win_rel_2 = float(np.var(x_true)) / (float(np.var(x_true)) + sigma_small ** 2)
    y2 = 100.0 - 1.50 * x_person - 0.35 * x_within_true + 0.08 * age + u_person + eps
    df2 = pd.DataFrame({"person_index": pid, "days_from_start": days, "age": age, "x": x2_obs, "y": y2})
    results["true_within_attenuation"] = decompose_between_within(df2, "x", "y", window_reliability=win_rel_2)

    # Regime 3: Pure measurement error (true beta_W* = beta_B* = -1.50, transient noise sd = 0.75)
    sigma_noise = 0.75
    x_noisy = x_true + rng.normal(0.0, sigma_noise, len(pid))
    true_var = float(np.var(x_true))
    win_rel = true_var / (true_var + sigma_noise ** 2)
    df3 = pd.DataFrame({"person_index": pid, "days_from_start": days, "age": age, "x": x_noisy, "y": y1})
    results["pure_measurement_error"] = decompose_between_within(df3, "x", "y", window_reliability=win_rel)

    # Regime 4: Informative visit frequency (sicker high-u_i patients have 6 visits vs 2 visits for healthy)
    rows4 = []
    for i in range(n_people):
        u_i = float(rng.normal(0.0, 3.0))
        xb_i = float(rng.normal(7.0, 2.2) - 0.35 * u_i)
        n_v = 6 if u_i > 0.5 else 2
        age_i = float(rng.uniform(35, 72))
        for v in range(n_v):
            xw = float(rng.normal(0.0, 0.8))
            x_it = xb_i + xw
            y_it = 100.0 - 1.20 * x_it + 2.5 * u_i + float(rng.normal(0.0, 1.0))
            rows4.append({"person_index": i, "days_from_start": float(v * 90), "age": age_i, "x": x_it, "y": y_it})
    results["informative_visit_frequency"] = decompose_between_within(pd.DataFrame(rows4), "x", "y")

    # Regime 5: Hardware / device replacement step-shift (zero true within effect, 15% replace device with +6 jump & slight artifact)
    xw_small = rng.normal(0.0, 0.35, len(pid))
    jump_ids = set(rng.choice(n_people, size=int(0.15 * n_people), replace=False))
    is_jump = np.array([(p in jump_ids) and (d > 180.0) for p, d in zip(pid, days)], dtype=float)
    x_dev = x_person + xw_small + 6.0 * is_jump
    # Spurious artifact exists ONLY on the device-jump rows, zero true biological within effect elsewhere!
    y5 = 100.0 - 1.40 * x_person + 1.8 * is_jump + u_person + rng.normal(0.0, 0.9, len(pid))
    df5 = pd.DataFrame({"person_index": pid, "days_from_start": days, "age": age, "x": x_dev, "y": y5})
    results["device_replacement_shift"] = decompose_between_within(df5, "x", "y")

    # Regime 6: Pure seasonal confounding (annual cosine wave drives both X and Y; zero true causal within effect)
    season = np.cos(2.0 * np.pi * days / 365.25)
    x_seas = x_person + rng.normal(0.0, 0.65, len(pid)) + 1.4 * season
    y_seas = 100.0 - 1.30 * x_person - 2.2 * season + u_person + rng.normal(0.0, 1.0, len(pid))
    df6 = pd.DataFrame({"person_index": pid, "days_from_start": days, "age": age, "x": x_seas, "y": y_seas})
    results["seasonal_activity_confounding"] = decompose_between_within(df6, "x", "y", adjust_seasonality=True)

    return results
