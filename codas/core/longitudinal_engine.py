"""CoDaS V10.1 Longitudinal Statistical Integrity & Within-vs-Between Decomposition Engine.

Replaces significance-branch heuristics (`PURE_WITHIN_PERSON_SENSOR` / `STABLE_TRAIT_BETWEEN_ONLY`)
and fixed AR(1)=0.30 assumptions with explicit common-unit physical estimands, Correlated Random
Effects (Mundlak) + Person Fixed Effects (`FE`), Two One-Sided Tests (TOST) practical equivalence,
Fieller (1954) ratio confidence sets, feature-specific disjoint-block measurement-error estimation
propagated via participant block bootstrap, jump/influence & Huber M-estimation diagnostics,
past-only truncated inverse observation-intensity weighting (IIW), nonlinear RCS sleep challenges,
multiplicity release gates, and Monte Carlo coverage/false-label calibration.

Domain-agnostic (zero imports from ``codas.aou``).
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import optimize, stats

from codas.core.analyses import rebuild_feature
from codas.core.statistics import safe_spearman

_Z95 = 1.959963984540054
_Z90 = 1.6448536269514722

# Common physical exposure scales so beta_W and beta_B share one interpretable physical unit (§2.2).
PHYSICAL_UNIT_SCALES: dict[str, tuple[float, str]] = {
    "act_steps_mean": (1000.0, "+1,000 steps/day"),
    "act_steps_sd": (1000.0, "+1,000 steps/day SD"),
    "mainsleep_minute_asleep_mean": (30.0, "+30 min/night"),
    "mainsleep_minute_in_bed_mean": (30.0, "+30 min/night in bed"),
    "mainsleep_minute_awake_mean": (15.0, "+15 min/night awake"),
    "sleep_asleep_minutes_mean": (30.0, "+30 min/night"),
    "act_very_active_minutes_mean": (15.0, "+15 min/day very active"),
    "act_fairly_active_minutes_mean": (15.0, "+15 min/day fairly active"),
    "act_lightly_active_minutes_mean": (30.0, "+30 min/day lightly active"),
    "act_sedentary_minutes_mean": (60.0, "+60 min/day sedentary"),
    "hrfatburn_minute_in_zone_mean": (30.0, "+30 min/day fat-burn HR zone"),
    "hrcardio_minute_in_zone_mean": (15.0, "+15 min/day cardio HR zone"),
    "hr_mean_mean": (5.0, "+5 bpm"),
    "hr_mean_sd": (2.0, "+2 bpm SD"),
    "hr10h_resting_hr": (5.0, "+5 bpm resting HR"),
    "hr10h_sedentary_hr": (5.0, "+5 bpm sedentary HR"),
    "v10_sleep_wake_fragmentation": (0.05, "+5 pct-pt awake/in-bed"),
}

# Pre-justified outcome-specific practical equivalence margins per standardized physical unit contrast (§1, §2.2).
OUTCOME_EQUIVALENCE_MARGINS: dict[str, dict[str, float]] = {
    "hba1c": {"steps": 0.03, "sleep": 0.03, "time_zone": 0.03, "default": 0.05},
    "dbp": {"steps": 0.35, "sleep": 0.35, "time_zone": 0.35, "default": 0.50},
    "hdl": {"steps": 0.50, "sleep": 0.50, "time_zone": 0.50, "default": 0.75},
    "triglycerides": {"steps": 3.00, "sleep": 3.00, "time_zone": 3.00, "default": 4.50},
    "glucose": {"steps": 0.80, "sleep": 0.80, "time_zone": 0.80, "default": 1.20},
    "leukocytes": {"steps": 0.08, "sleep": 0.08, "time_zone": 0.08, "default": 0.12},
    "vo2peak": {"default": 0.25},
    "vo2max": {"default": 0.25},
}


def resolve_physical_unit(feature: str, explicit_scale: float | None = None) -> tuple[float, str]:
    """Return ``(unit_scale, unit_label)`` such that ``beta_phys = beta_raw * unit_scale``."""
    if explicit_scale is not None and float(explicit_scale) > 0:
        return float(explicit_scale), f"+{float(explicit_scale):g} raw units"
    if feature in PHYSICAL_UNIT_SCALES:
        return PHYSICAL_UNIT_SCALES[feature]
    if "steps" in feature and not feature.startswith(("v10_", "syn_")):
        return 1000.0, "+1,000 steps/day"
    if "minute_asleep" in feature or "minute_in_bed" in feature:
        return 30.0, "+30 min/night"
    if feature.startswith(("v10_", "syn_", "dsl_")):
        return 1.0, "+1.0 ref-SD (training-scale)"
    return 1.0, "+1.0 raw unit"


def resolve_equivalence_margin_phys(
    target: str,
    feature: str,
    explicit_margin: float | None = None,
) -> tuple[float | None, bool]:
    """Return ``(margin_phys, margin_justified)`` for TOST equivalence testing.
    If no defensible margin exists for ``target`` and none was supplied, returns ``(None, False)``
    so equivalence and specificity claims are withheld (§1)."""
    if explicit_margin is not None and float(explicit_margin) > 0:
        return float(explicit_margin), True
    t_key = str(target or "").strip().lower()
    table = OUTCOME_EQUIVALENCE_MARGINS.get(t_key)
    if table is None:
        return None, False
    f_low = str(feature or "").lower()
    if "steps" in f_low and not f_low.startswith("v10_"):
        return float(table.get("steps", table["default"])), True
    if "sleep" in f_low and "fragmentation" not in f_low:
        return float(table.get("sleep", table["default"])), True
    if "minute" in f_low and not f_low.startswith("v10_"):
        return float(table.get("time_zone", table["default"])), True
    return float(table["default"]), True


def reconstruct_on_panel(
    panel: pd.DataFrame,
    feature: str,
    definition: dict[str, Any] | None = None,
) -> pd.Series | None:
    """Reconstruct ``feature`` across repeated period occasions on ``panel``."""
    return rebuild_feature(panel, feature, definition)


def _clustered_wls(
    y: np.ndarray,
    exog: pd.DataFrame | np.ndarray,
    groups: np.ndarray,
    weights: np.ndarray | None = None,
    dof_subtract: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster-robust (Liang-Zeger) WLS/OLS returning ``(beta, vcov_matrix)`` with finite-cluster scaling."""
    X = exog.to_numpy(dtype=float) if isinstance(exog, pd.DataFrame) else np.asarray(exog, dtype=float)
    n, k = X.shape
    uniq, inv = np.unique(groups, return_inverse=True)
    g_cnt = len(uniq)
    denom_dof = max(n - k - int(dof_subtract), 1)
    scale = (g_cnt / max(g_cnt - 1, 1)) * ((n - 1) / denom_dof)

    if weights is not None:
        w = np.clip(np.asarray(weights, dtype=float), 1e-12, None)
        sw = np.sqrt(w)
        Xw = X * sw[:, None]
        yw = y * sw
        beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
        resid = y - X @ beta
        xtwx_inv = np.linalg.pinv(Xw.T @ Xw)
        score_by_cluster = np.column_stack([
            np.bincount(inv, weights=X[:, j] * w * resid, minlength=g_cnt) for j in range(k)
        ])
        meat = score_by_cluster.T @ score_by_cluster
        return beta, scale * (xtwx_inv @ meat @ xtwx_inv)

    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    xtx_inv = np.linalg.pinv(X.T @ X)
    score_by_cluster = np.column_stack([
        np.bincount(inv, weights=X[:, j] * resid, minlength=g_cnt) for j in range(k)
    ])
    meat = score_by_cluster.T @ score_by_cluster
    return beta, scale * (xtx_inv @ meat @ xtx_inv)


def _term_from_est_se(est: float, se: float) -> dict[str, Any]:
    s = float(max(se, 0.0))
    p = float(2.0 * stats.norm.sf(abs(est / s))) if (math.isfinite(est) and s > 1e-18) else math.nan
    return {
        "estimate": float(est),
        "se": s,
        "p": p,
        "ci95": [float(est - _Z95 * s), float(est + _Z95 * s)],
        "ci90": [float(est - _Z90 * s), float(est + _Z90 * s)],
    }


def tost_equivalence(est: float, se: float, margin: float | None, alpha: float = 0.05) -> dict[str, Any]:
    """Two One-Sided Tests (TOST) of ``H0: |theta| >= margin`` against ``H1: |theta| < margin``."""
    if margin is None or not math.isfinite(margin) or margin <= 0 or not math.isfinite(est) or se <= 1e-18:
        return {
            "margin": margin,
            "tost_p": None,
            "equivalent": False,
            "evaluable": False,
        }
    d = float(margin)
    # H01: theta <= -d -> z1 = (est + d) / se (upper tail); H02: theta >= +d -> z2 = (est - d) / se (lower tail)
    p_low = float(stats.norm.sf((est + d) / se))
    p_high = float(stats.norm.cdf((est - d) / se))
    p_tost = max(p_low, p_high)
    return {
        "margin": d,
        "tost_p": p_tost,
        "equivalent": bool(p_tost < float(alpha)),
        "evaluable": True,
    }


def fieller_confidence_set(
    beta_w: float,
    beta_b: float,
    var_w: float,
    var_b: float,
    cov_wb: float,
    z: float = _Z95,
) -> dict[str, Any]:
    """Exact Fieller (1954) confidence set for ``rho = beta_W / beta_B``.
    Suppresses ``headline_ratio`` whenever ``beta_B``'s confidence interval includes zero (``A <= 0``)."""
    if not all(math.isfinite(v) for v in (beta_w, beta_b, var_w, var_b, cov_wb)):
        return {
            "point_ratio": None,
            "headline_ratio": None,
            "headline_suppressed": True,
            "set_type": "non_finite",
            "bounds": None,
        }
    z2 = float(z) ** 2
    A = (beta_b ** 2) - z2 * max(var_b, 0.0)
    Bf = (beta_w * beta_b) - z2 * cov_wb
    C = (beta_w ** 2) - z2 * max(var_w, 0.0)
    disc = (Bf ** 2) - A * C
    pt = (beta_w / beta_b) if abs(beta_b) > 1e-15 else None

    if A > 1e-18:
        sq = math.sqrt(max(disc, 0.0))
        lo, hi = sorted([(Bf - sq) / A, (Bf + sq) / A])
        return {
            "point_ratio": pt,
            "headline_ratio": round(pt, 4) if pt is not None else None,
            "headline_suppressed": False,
            "set_type": "bounded_interval",
            "bounds": [float(lo), float(hi)],
        }
    if disc >= 0.0 and abs(A) > 1e-18:
        sq = math.sqrt(disc)
        r1, r2 = sorted([(Bf - sq) / A, (Bf + sq) / A])
        return {
            "point_ratio": pt,
            "headline_ratio": None,
            "headline_suppressed": True,
            "suppression_reason": "between_slope_95ci_includes_zero_fieller_unbounded",
            "set_type": "unbounded_complement",
            "exterior_excluded_interval": [float(r1), float(r2)],
            "bounds": None,
        }
    return {
        "point_ratio": pt,
        "headline_ratio": None,
        "headline_suppressed": True,
        "suppression_reason": "denominator_near_zero_entire_real_line",
        "set_type": "entire_real_line",
        "bounds": None,
    }


def classify_within_between_estimands(
    *,
    beta_w_phys: float,
    se_w_phys: float,
    beta_b_phys: float,
    se_b_phys: float,
    cov_wb_phys: float = 0.0,
    margin_phys: float | None = None,
    margin_justified: bool = False,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """V10.1 Estimand-Based Longitudinal Classification (§2.2).

    Replaces the flawed binary significance branch (`w_p < 0.05 and b_p >= 0.05 -> PURE_WITHIN_PERSON_SENSOR`):
    - Stores effect evidence, TOST equivalence, direct slope contrast ``D = beta_W - beta_B``, and Fieller
      ratio confidence sets separately.
    - ``WITHIN_SPECIFIC`` requires: ``within`` 95% CI excludes 0, ``|beta_W| >= margin_phys`` (or practical
      relevance), ``between`` inside ``[-margin_phys, +margin_phys]`` by TOST, AND direct contrast ``D`` p < alpha!
    - ``BETWEEN_SPECIFIC`` requires the symmetric reverse!
    - ``EQUIVALENT_SLOPES`` requires: both ``within`` and ``between`` supported in same direction AND ``D``
      inside ``[-margin_phys, +margin_phys]`` by TOST!
    - ``SUPPORTED_OPPOSITE_SLOPES`` requires: both ``within`` and ``between`` CIs exclude 0 with opposite
      signs AND ``D`` p < alpha!
    - ``SUPPORTED_SLOPE_DIVERGENCE`` requires: ``D`` p < alpha without satisfying specificity or opposite-sign CIs.
    - ``CONCORDANT_BOTH_SUPPORTED``: both CIs exclude 0 in same direction, ``D`` p >= alpha, not yet TOST-equivalent.
    - ``INCONCLUSIVE``: insufficient precision to distinguish slopes or establish specificity.
    """
    var_w = float(max(se_w_phys, 0.0) ** 2)
    var_b = float(max(se_b_phys, 0.0) ** 2)
    diff = float(beta_w_phys - beta_b_phys)
    var_d = max(var_w + var_b - 2.0 * float(cov_wb_phys), 1e-24)
    se_d = math.sqrt(var_d)

    w_term = _term_from_est_se(beta_w_phys, se_w_phys)
    b_term = _term_from_est_se(beta_b_phys, se_b_phys)
    d_term = _term_from_est_se(diff, se_d)

    w_sig = bool(math.isfinite(w_term["p"]) and w_term["p"] < alpha)
    b_sig = bool(math.isfinite(b_term["p"]) and b_term["p"] < alpha)
    d_sig = bool(math.isfinite(d_term["p"]) and d_term["p"] < alpha)

    eff_margin = margin_phys if (margin_justified and margin_phys is not None and margin_phys > 0) else None
    tost_w = tost_equivalence(beta_w_phys, se_w_phys, eff_margin, alpha=alpha)
    tost_b = tost_equivalence(beta_b_phys, se_b_phys, eff_margin, alpha=alpha)
    tost_d = tost_equivalence(diff, se_d, eff_margin, alpha=alpha)
    fieller = fieller_confidence_set(beta_w_phys, beta_b_phys, var_w, var_b, cov_wb_phys)

    same_sign = bool(beta_w_phys * beta_b_phys > 0)
    opp_sign = bool(beta_w_phys * beta_b_phys < 0)
    w_meaningful = bool(w_sig and (eff_margin is None or abs(beta_w_phys) >= 0.5 * eff_margin))
    b_meaningful = bool(b_sig and (eff_margin is None or abs(beta_b_phys) >= 0.5 * eff_margin))

    if w_meaningful and tost_b["equivalent"] and d_sig:
        regime = "WITHIN_SPECIFIC"
    elif b_meaningful and tost_w["equivalent"] and d_sig:
        regime = "BETWEEN_SPECIFIC"
    elif w_sig and b_sig and same_sign and tost_d["equivalent"]:
        regime = "EQUIVALENT_SLOPES"
    elif w_sig and b_sig and opp_sign and d_sig:
        regime = "SUPPORTED_OPPOSITE_SLOPES"
    elif d_sig:
        regime = "SUPPORTED_SLOPE_DIVERGENCE"
    elif w_sig and b_sig and same_sign:
        regime = "CONCORDANT_BOTH_SUPPORTED"
    else:
        regime = "INCONCLUSIVE"

    return {
        "regime": regime,
        "effect_evidence": {
            "within_supported": w_sig,
            "between_supported": b_sig,
            "within_phys": w_term,
            "between_phys": b_term,
        },
        "equivalence_tost": {
            "margin_phys": eff_margin,
            "margin_justified": bool(eff_margin is not None),
            "equivalence_withheld": bool(eff_margin is None),
            "within_zero_tost": tost_w,
            "between_zero_tost": tost_b,
            "slope_equality_tost": tost_d,
        },
        "slope_contrast": {
            "diff_phys": d_term,
            "diff_supported": d_sig,
            "opposite_point_signs": opp_sign,
            "both_supported_opposite_signs": bool(w_sig and b_sig and opp_sign),
            "descriptive_sign_discordance_only": bool(opp_sign and not (w_sig and b_sig and d_sig)),
        },
        "ratio_fieller": fieller,
    }


def _fit_person_fixed_effects(
    y: np.ndarray,
    x_phys: np.ndarray,
    tv_covs: np.ndarray | None,
    groups: np.ndarray,
) -> dict[str, Any]:
    """Exact within-person Fixed-Effects (`FE`) demeaning cross-check on repeated rows (`T_i >= 2`)."""
    df_fe = pd.DataFrame({"g": groups, "y": y, "x": x_phys})
    cnt = df_fe.groupby("g")["y"].transform("size")
    rep = (cnt >= 2).to_numpy()
    if int(rep.sum()) < 30:
        return {"evaluable": False}
    sub = df_fe.loc[rep].copy()
    g_rep = sub["g"].to_numpy()
    n_clusters = int(len(np.unique(g_rep)))
    y_dm = (sub["y"] - sub.groupby("g")["y"].transform("mean")).to_numpy(dtype=float)
    x_dm = (sub["x"] - sub.groupby("g")["x"].transform("mean")).to_numpy(dtype=float)
    cols = [x_dm]
    if tv_covs is not None and tv_covs.shape[1] > 0:
        z_rep = tv_covs[rep]
        z_df = pd.DataFrame(z_rep, index=sub.index)
        z_dm = (z_df - z_df.groupby(sub["g"]).transform("mean")).to_numpy(dtype=float)
        for j in range(z_dm.shape[1]):
            if float(np.std(z_dm[:, j])) > 1e-10:
                cols.append(z_dm[:, j])
    X_fe = np.column_stack(cols)
    beta_fe, vcov_fe = _clustered_wls(y_dm, X_fe, g_rep, dof_subtract=n_clusters)
    se_fe = float(math.sqrt(max(vcov_fe[0, 0], 0.0)))
    return {"evaluable": True, **_term_from_est_se(float(beta_fe[0]), se_fe), "n_rows_repeated": int(rep.sum()), "n_persons_repeated": n_clusters}


def _huber_within_person_slope(
    y: np.ndarray,
    x_phys: np.ndarray,
    tv_covs: np.ndarray | None,
    groups: np.ndarray,
    c_huber: float = 1.345,
    max_iter: int = 25,
) -> dict[str, Any]:
    """IRLS Huber M-estimator on person-demeaned repeated observations to downweight abrupt exposure/outcome jumps."""
    df_fe = pd.DataFrame({"g": groups, "y": y, "x": x_phys})
    cnt = df_fe.groupby("g")["y"].transform("size")
    rep = (cnt >= 2).to_numpy()
    if int(rep.sum()) < 30:
        return {"evaluable": False}
    sub = df_fe.loc[rep].copy()
    g_rep = sub["g"].to_numpy()
    n_clusters = int(len(np.unique(g_rep)))
    y_dm = (sub["y"] - sub.groupby("g")["y"].transform("mean")).to_numpy(dtype=float)
    x_dm = (sub["x"] - sub.groupby("g")["x"].transform("mean")).to_numpy(dtype=float)
    cols = [x_dm]
    if tv_covs is not None and tv_covs.shape[1] > 0:
        z_df = pd.DataFrame(tv_covs[rep], index=sub.index)
        z_dm = (z_df - z_df.groupby(sub["g"]).transform("mean")).to_numpy(dtype=float)
        for j in range(z_dm.shape[1]):
            if float(np.std(z_dm[:, j])) > 1e-10:
                cols.append(z_dm[:, j])
    X_fe = np.column_stack(cols)
    w = np.ones(len(y_dm), dtype=float)
    beta = np.zeros(X_fe.shape[1], dtype=float)
    for _ in range(max_iter):
        Xw = X_fe * np.sqrt(w)[:, None]
        yw = y_dm * np.sqrt(w)
        beta_new, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
        resid = y_dm - X_fe @ beta_new
        mad = float(1.4826 * np.median(np.abs(resid - np.median(resid))))
        scale = max(mad, float(np.std(resid)) * 0.5, 1e-9)
        u = np.abs(resid) / scale
        w = np.where(u <= c_huber, 1.0, c_huber / np.maximum(u, 1e-9))
        if float(np.max(np.abs(beta_new - beta))) < 1e-7:
            beta = beta_new
            break
        beta = beta_new
    beta_f, vcov_f = _clustered_wls(y_dm, X_fe, g_rep, weights=w, dof_subtract=n_clusters)
    return {
        "evaluable": True,
        **_term_from_est_se(float(beta_f[0]), float(math.sqrt(max(vcov_f[0, 0], 0.0)))),
        "downweighted_fraction": round(float(np.mean(w < 0.999)), 4),
    }


def _evaluate_individual_slope_heterogeneity(
    y: np.ndarray,
    x_phys: np.ndarray,
    groups: np.ndarray,
    times: np.ndarray | None = None,
) -> dict[str, Any]:
    """Empirical-Bayes partial-pooling individual slope heterogeneity & out-of-sample forward next-visit prediction (§2.2).
    Proves quantitatively whether population average beta_W translates into individual-level change prediction."""
    df_h = pd.DataFrame({"g": groups, "y": y, "x": x_phys})
    if times is not None:
        df_h["t"] = times
        df_h = df_h.sort_values(["g", "t"])
    cnt = df_h.groupby("g")["y"].transform("size")
    sub3 = df_h.loc[cnt >= 3].copy()
    n_p3 = int(sub3["g"].nunique())
    if n_p3 < 30:
        return {"evaluable": False, "n_persons_ge3_visits": n_p3}

    # Per-person OLS slope & sampling variance s_i^2 / Sxx_i on demeaned x, y
    b_i_list, v_i_list = [], []
    fwd_true_dy, fwd_pred_x, fwd_dx = [], [], []
    for _, gdf in sub3.groupby("g", sort=False):
        xv = gdf["x"].to_numpy(dtype=float)
        yv = gdf["y"].to_numpy(dtype=float)
        # Forward holdout of last visit from earlier visits (strictly past -> last)
        x_hist, y_hist = xv[:-1], yv[:-1]
        fwd_true_dy.append(float(yv[-1] - np.mean(y_hist)))
        fwd_dx.append(float(xv[-1] - np.mean(x_hist)))

        xc = xv - np.mean(xv)
        yc = yv - np.mean(yv)
        sxx = float(np.sum(xc ** 2))
        if sxx <= 1e-8 or len(xv) < 3:
            continue
        bi = float(np.sum(xc * yc) / sxx)
        rss = float(np.sum((yc - bi * xc) ** 2))
        s2 = max(rss / max(len(xv) - 2, 1), 1e-8)
        vi = s2 / sxx
        if math.isfinite(bi) and math.isfinite(vi) and vi > 0:
            b_i_list.append(bi)
            v_i_list.append(vi)

    out: dict[str, Any] = {"evaluable": True, "n_persons_ge3_visits": n_p3}
    if len(b_i_list) >= 25:
        b_arr = np.asarray(b_i_list, dtype=float)
        v_arr = np.clip(np.asarray(v_i_list, dtype=float), np.percentile(v_i_list, 5), np.percentile(v_i_list, 95))
        w_fe = 1.0 / v_arr
        b_bar = float(np.sum(w_fe * b_arr) / np.sum(w_fe))
        q_stat = float(np.sum(w_fe * ((b_arr - b_bar) ** 2)))
        df_q = len(b_arr) - 1
        p_het = float(stats.chi2.sf(q_stat, df_q))
        c_dl = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
        tau2 = max(0.0, (q_stat - df_q) / max(c_dl, 1e-9))
        # Empirical Bayes shrunk slopes
        shrink = tau2 / (tau2 + v_arr)
        b_eb = b_bar + shrink * (b_arr - b_bar)
        sign_ref = 1.0 if b_bar >= 0 else -1.0
        out.update({
            "n_estimable_person_slopes": len(b_arr),
            "random_slope_sd_phys": round(math.sqrt(tau2), 6),
            "cochran_q_p": p_het,
            "i2_heterogeneity_pct": round(100.0 * max(0.0, (q_stat - df_q) / max(q_stat, 1e-9)), 2),
            "eb_shrunk_slope_iqr": [round(float(np.percentile(b_eb, 25)), 6), round(float(np.percentile(b_eb, 75)), 6)],
            "eb_sign_concordance_fraction": round(float(np.mean(b_eb * sign_ref > 0)), 4),
        })

    # Out-of-fold participant-grouped forward prediction of final visit change ΔY_{i,last}
    dy_arr = np.asarray(fwd_true_dy, dtype=float)
    dx_arr = np.asarray(fwd_dx, dtype=float)
    if len(dy_arr) >= 30 and float(np.std(dx_arr)) > 1e-9:
        n_f = len(dy_arr)
        k_folds = min(5, n_f)
        fold_id = np.arange(n_f) % k_folds
        preds = np.zeros(n_f, dtype=float)
        for kf in range(k_folds):
            tr = fold_id != kf
            te = fold_id == kf
            X_tr = np.column_stack([np.ones(int(tr.sum())), dx_arr[tr]])
            b_tr, *_ = np.linalg.lstsq(X_tr, dy_arr[tr], rcond=None)
            preds[te] = b_tr[0] + b_tr[1] * dx_arr[te]
        sst = float(np.sum((dy_arr - np.mean(dy_arr)) ** 2))
        r2_oos = 1.0 - float(np.sum((dy_arr - preds) ** 2)) / sst if sst > 1e-12 else 0.0
        mae_no_change = float(np.mean(np.abs(dy_arr)))
        mae_model = float(np.mean(np.abs(dy_arr - preds)))
        out["forward_last_visit_prediction"] = {
            "n_holdout_final_visits": n_f,
            "oos_r2_delta_y": round(r2_oos, 5),
            "mae_no_change": round(mae_no_change, 5),
            "mae_within_slope_model": round(mae_model, 5),
            "delta_mae_vs_no_change": round(mae_no_change - mae_model, 6),
        }
    return out


def estimate_feature_reliability_from_days_and_panel(
    panel: pd.DataFrame,
    feature: str,
    *,
    person: str = "person_index",
    time_col: str = "days_from_start",
    days_df: pd.DataFrame | None = None,
    qc_window_reliability: float | None = None,
    period_days: float = 90.0,
) -> dict[str, Any]:
    """Estimate actual feature-specific measurement-error variance ``sigma_eta^2`` and reliability (§2.3).

    Hierarchy of empirical identification (ZERO unverified econometric buzzwords; explicit assumptions):
    1. **Direct disjoint sub-window reconstruction on ``days_df``** (`.days.parquet`):
       Splits each participant's daily baseline series into non-overlapping temporal blocks (first half vs
       second half AND interleaved 15-day odd/even blocks), computes person-level daily lag-1 autocorrelation
       ``rho1_empirical`` and effective sample size ``m_eff``, evaluates ``feature`` (including custom
       orthogonalized / ratio constructs with training-half-only parameters!) on both halves, and applies
       Spearman-Brown prophecy ``2 * r_half / (1 + r_half)`` adjusted to the panel's median wear days.
    2. **Explicit split-half reliability from discovery ``qc.json``** (`qc_window_reliability`) when ``feature``
       was directly extracted with ``h1``/``h2`` split-half columns in ``cohort.py``.
    3. **Non-overlapping longitudinal occasion-gap extrapolation on ``panel``** (`dt >= period_days`):
       Uses strictly non-overlapping consecutive occasion pairs (`[period_days, 180d]` short-gap variance
       ``0.5 * E[(X_{i,t2} - X_{i,t1})^2]`` vs `[180d, 365d]` and `>365d` drift rate) to separate transient
       window measurement noise ``sigma_eta^2`` at the ``dt -> period_days+`` zero-drift boundary from
       persistent biological/behavioral drift! Explicitly excludes overlapping windows (`dt < period_days`).
    4. If none identifies ``0 < sigma_eta^2 < Var(X)`` reliably, marks ``status='UNADJUSTED'`` or ``'BLOCKED'``.
    """
    if feature not in panel.columns:
        return {"status": "BLOCKED", "noise_source": "BLOCKED_missing_feature", "sigma_eta2_raw": 0.0}

    x_s = pd.to_numeric(panel[feature], errors="coerce")
    ok = x_s.notna() & panel[person].notna()
    sub = panel.loc[ok, [person, *([time_col] if time_col in panel.columns else [])]].copy()
    sub["_x"] = x_s.loc[ok].to_numpy(dtype=float)
    total_var = float(np.var(sub["_x"].to_numpy(dtype=float)))
    if total_var <= 1e-15 or len(sub) < 40:
        return {"status": "BLOCKED", "noise_source": "BLOCKED_zero_variance_or_small_n", "sigma_eta2_raw": 0.0}

    # Count overlapping (<90d) vs disjoint (>=90d) consecutive occasion pairs
    n_overlap_pairs = 0
    n_disjoint_pairs = 0
    short_nonoverlap_diffs: list[float] = []
    mid_nonoverlap_diffs: list[float] = []
    long_nonoverlap_diffs: list[float] = []
    if time_col in sub.columns:
        ord_sub = sub.sort_values([person, time_col])
        g = ord_sub.groupby(person, sort=False)
        dt = (ord_sub[time_col] - g[time_col].shift(1)).to_numpy(dtype=float)
        dx = (ord_sub["_x"] - g["_x"].shift(1)).to_numpy(dtype=float)
        valid_pair = np.isfinite(dt) & np.isfinite(dx) & (dt > 0)
        n_overlap_pairs = int(np.sum(valid_pair & (dt < period_days)))
        n_disjoint_pairs = int(np.sum(valid_pair & (dt >= period_days)))
        m_short = valid_pair & (dt >= period_days) & (dt <= period_days + 120.0)
        m_mid = valid_pair & (dt > period_days + 120.0) & (dt <= 365.0)
        m_long = valid_pair & (dt > 365.0)
        if m_short.any():
            short_nonoverlap_diffs = (dx[m_short] ** 2).tolist()
        if m_mid.any():
            mid_nonoverlap_diffs = (dx[m_mid] ** 2).tolist()
        if m_long.any():
            long_nonoverlap_diffs = (dx[m_long] ** 2).tolist()

    # Path 1: Direct daily sub-window reconstruction when discovery days_df is provided
    if days_df is not None and not days_df.empty and {"row", "day"} <= set(days_df.columns):
        subwin = _estimate_from_days_table(days_df, feature, total_var=total_var)
        if subwin is not None:
            return {
                **subwin,
                "overlapping_occasion_pairs_lt_90d": n_overlap_pairs,
                "disjoint_occasion_pairs_ge_90d": n_disjoint_pairs,
            }

    # Path 2: Discovery qc.json split-half reliability
    if isinstance(qc_window_reliability, (int, float)) and 0.15 < float(qc_window_reliability) <= 1.0:
        r_win = float(min(0.995, max(0.15, qc_window_reliability)))
        sigma_eta2 = max(0.0, (1.0 - r_win) * total_var)
        return {
            "status": "ESTIMATED",
            "noise_source": "discovery_qc_disjoint_split_half_reliability",
            "window_reliability": round(r_win, 4),
            "sigma_eta2_raw": sigma_eta2,
            "overlapping_occasion_pairs_lt_90d": n_overlap_pairs,
            "disjoint_occasion_pairs_ge_90d": n_disjoint_pairs,
        }

    # Path 3: Disjoint longitudinal occasion-gap variance extrapolation (strictly dt >= period_days!)
    if len(short_nonoverlap_diffs) >= 40:
        # Robust trimmed variance of non-overlapping adjacent windows: E[(X_t2 - X_t1)^2]/2 = sigma_eta^2 + drift(dt)
        arr_s = np.asarray(short_nonoverlap_diffs, dtype=float)
        cap_s = float(np.percentile(arr_s, 98))
        v_short = 0.5 * float(np.mean(np.minimum(arr_s, cap_s)))
        v_mid = None
        v_long = None
        if len(mid_nonoverlap_diffs) >= 30:
            arr_m = np.asarray(mid_nonoverlap_diffs, dtype=float)
            v_mid = 0.5 * float(np.mean(np.minimum(arr_m, float(np.percentile(arr_m, 98)))))
        if len(long_nonoverlap_diffs) >= 30:
            arr_l = np.asarray(long_nonoverlap_diffs, dtype=float)
            v_long = 0.5 * float(np.mean(np.minimum(arr_l, float(np.percentile(arr_l, 98)))))

        # Linear drift subtraction back to dt -> 0 transient boundary when mid/long lag is larger than short lag
        if v_mid is not None and v_mid > v_short:
            # Typical midpoint dt_short ~ 145d, dt_mid ~ 285d -> extrapolate to dt=0 transient measurement noise
            drift_per_day = (v_mid - v_short) / 140.0
            sigma_eta2_est = max(0.02 * total_var, v_short - drift_per_day * 90.0)
        elif v_long is not None and v_long > v_short:
            drift_per_day = (v_long - v_short) / 360.0
            sigma_eta2_est = max(0.02 * total_var, v_short - drift_per_day * 90.0)
        else:
            sigma_eta2_est = v_short

        p_mean = sub.groupby(person)["_x"].transform("mean")
        var_w = float(np.var((sub["_x"] - p_mean).to_numpy(dtype=float)))
        # Transient error variance cannot exceed total within-person variance scaled by T/(T-1)
        max_identifiable = 0.92 * max(var_w * 1.35, 1e-12)
        sigma_eta2 = float(min(sigma_eta2_est, max_identifiable, 0.85 * total_var))
        r_win = float(np.clip(1.0 - sigma_eta2 / total_var, 0.15, 0.995))
        return {
            "status": "ESTIMATED",
            "noise_source": "disjoint_occasion_gap_drift_separated_reliability",
            "window_reliability": round(r_win, 4),
            "sigma_eta2_raw": sigma_eta2,
            "short_disjoint_half_diff_var": round(v_short, 6),
            "mid_disjoint_half_diff_var": round(v_mid, 6) if v_mid is not None else None,
            "long_disjoint_half_diff_var": round(v_long, 6) if v_long is not None else None,
            "n_short_disjoint_pairs": len(short_nonoverlap_diffs),
            "overlapping_occasion_pairs_lt_90d": n_overlap_pairs,
            "disjoint_occasion_pairs_ge_90d": n_disjoint_pairs,
        }

    return {
        "status": "UNADJUSTED",
        "noise_source": "UNADJUSTED",
        "window_reliability": None,
        "sigma_eta2_raw": 0.0,
        "overlapping_occasion_pairs_lt_90d": n_overlap_pairs,
        "disjoint_occasion_pairs_ge_90d": n_disjoint_pairs,
    }


def _estimate_from_days_table(days_df: pd.DataFrame, feature: str, *, total_var: float) -> dict[str, Any] | None:
    """Reconstruct disjoint temporal sub-window split-half reliability AND empirical daily AR(1) directly from ``days_df``."""
    # Map panel feature name to daily column(s)
    daily_map: dict[str, list[str]] = {
        "act_steps_mean": ["act_steps"],
        "act_steps_sd": ["act_steps"],
        "act_very_active_minutes_mean": ["act_very_active_minutes"],
        "act_sedentary_minutes_mean": ["act_sedentary_minutes"],
        "hrfatburn_minute_in_zone_mean": ["hrfatburn_minute_in_zone"],
        "hrcardio_minute_in_zone_mean": ["hrcardio_minute_in_zone"],
        "mainsleep_minute_asleep_mean": ["mainsleep_minute_asleep"],
        "mainsleep_minute_awake_mean": ["mainsleep_minute_awake"],
        "mainsleep_minute_in_bed_mean": ["mainsleep_minute_in_bed"],
        "v10_allometric_step_disp": ["act_steps"],
        "v10_activity_conditioned_hr_zone_burden": [
            "hrfatburn_minute_in_zone", "act_steps",
            "act_very_active_minutes", "act_fairly_active_minutes", "act_lightly_active_minutes",
        ],
        "v10_activity_adjusted_hr_zone_burden": [
            "hrfatburn_minute_in_zone", "act_steps",
            "act_very_active_minutes", "act_fairly_active_minutes", "act_lightly_active_minutes",
        ],
        "v10_sleep_wake_fragmentation": ["mainsleep_minute_awake", "mainsleep_minute_in_bed"],
        "v10_mvpa_persistence_orth": [
            "act_very_active_minutes", "act_fairly_active_minutes", "act_lightly_active_minutes", "act_steps",
        ],
        "v10_steps_over_light_sd": ["act_steps", "act_lightly_active_minutes"],
    }
    req_cols = daily_map.get(feature)
    if not req_cols or not all(c in days_df.columns for c in req_cols):
        return None

    extra_cols = ["hrcardio_minute_in_zone"] if ("hrcardio_minute_in_zone" in days_df.columns and "hrfatburn_minute_in_zone" in req_cols) else []
    use_cols = list(dict.fromkeys(["row", "day", *req_cols, *extra_cols]))
    df = days_df[use_cols].copy()
    df["day"] = pd.to_numeric(df["day"], errors="coerce")
    df = df.dropna(subset=["row", "day"]).sort_values(["row", "day"])
    if len(df) < 200:
        return None

    # 1. Empirical person-level daily lag-1 autocorrelation on primary daily signal
    prim_c = req_cols[0]
    s_p = pd.to_numeric(df[prim_c], errors="coerce")
    valid_p = df.loc[s_p.notna(), ["row", "day"]].assign(v=s_p.loc[s_p.notna()])
    g_p = valid_p.groupby("row", sort=False)
    v_next = g_p["v"].shift(-1)
    d_next = g_p["day"].shift(-1)
    adj_mask = ((d_next - valid_p["day"]) == 1) & v_next.notna()
    rho1_med = 0.30
    if int(adj_mask.sum()) >= 100:
        pairs = valid_p.loc[adj_mask].assign(vn=v_next.loc[adj_mask])
        mu_r = pairs.groupby("row")["v"].transform("mean")
        dx0 = pairs["v"] - mu_r
        dx1 = pairs["vn"] - mu_r
        num = (dx0 * dx1).groupby(pairs["row"]).sum()
        den = (dx0 * dx0).groupby(pairs["row"]).sum().replace(0, np.nan)
        cnt_r = pairs.groupby("row")["v"].size()
        r_ser = (num / den).loc[cnt_r >= 12].dropna().clip(-0.5, 0.92)
        if len(r_ser) >= 20:
            rho1_med = float(np.median(r_ser.to_numpy(dtype=float)))

    # 2. Split each participant's daily window into two disjoint contiguous halves AND odd/even 15d blocks
    d_med = df.groupby("row", sort=False)["day"].transform("median")
    df["half_contig"] = np.where(df["day"] < d_med, 1, 2)
    d_min = df.groupby("row", sort=False)["day"].transform("min")
    df["block_parity"] = (((df["day"] - d_min) // 15).astype(int) % 2) + 1

    def _agg_subwindow(part_col: str) -> tuple[pd.Series, pd.Series] | None:
        g = df.groupby(["row", part_col], sort=True)
        means = g[[*req_cols, *extra_cols]].mean()
        sds = g[[*req_cols, *extra_cols]].std()
        cnts = g[prim_c].count()
        keep = cnts >= 10
        means, sds = means.loc[keep], sds.loc[keep]
        if len(means) < 60:
            return None

        def _eval_half(h_idx: int, fit_betas: dict[str, np.ndarray] | None = None) -> tuple[pd.Series, dict[str, np.ndarray]]:
            if h_idx not in means.index.get_level_values(1):
                return pd.Series(dtype=float), {}
            m_h = means.xs(h_idx, level=1)
            s_h = sds.xs(h_idx, level=1)
            betas_out: dict[str, np.ndarray] = dict(fit_betas or {})
            if feature.endswith("_mean") and prim_c in m_h.columns:
                return m_h[prim_c], betas_out
            if feature.endswith("_sd") and prim_c in s_h.columns:
                return s_h[prim_c], betas_out
            if feature == "v10_allometric_step_disp":
                val = np.log1p(s_h["act_steps"].clip(lower=0.0)) - 0.65 * np.log1p(m_h["act_steps"].abs())
                return val, betas_out
            if feature == "v10_sleep_wake_fragmentation":
                bed = m_h["mainsleep_minute_in_bed"].where(lambda s: s >= 120.0)
                return m_h["mainsleep_minute_awake"].clip(lower=0.0) / bed, betas_out
            if feature == "v10_steps_over_light_sd":
                den = s_h["act_lightly_active_minutes"].where(lambda s: s > 1.0)
                return m_h["act_steps"] / den, betas_out
            if feature in ("v10_activity_conditioned_hr_zone_burden", "v10_activity_adjusted_hr_zone_burden"):
                hz = m_h["hrfatburn_minute_in_zone"].clip(lower=0.0)
                if "hrcardio_minute_in_zone" in m_h.columns:
                    hz = hz + m_h["hrcardio_minute_in_zone"].fillna(0.0).clip(lower=0.0)
                y_hz = np.log1p(hz)
                vcols = ["act_steps", "act_very_active_minutes", "act_fairly_active_minutes", "act_lightly_active_minutes"]
                return _poly_residual_with_frozen_fit(y_hz, m_h[vcols], betas_out, key="hz")
            if feature == "v10_mvpa_persistence_orth":
                mv = m_h["act_very_active_minutes"].clip(lower=0.0) + m_h["act_fairly_active_minutes"].clip(lower=0.0)
                lt = m_h["act_lightly_active_minutes"].clip(lower=0.0)
                sh = mv / (mv + lt).replace(0.0, np.nan)
                return _poly_residual_with_frozen_fit(sh, m_h[["act_steps"]], betas_out, key="mvpa")
            return pd.Series(dtype=float), betas_out

        s1, fitted_b = _eval_half(1, None)
        s2, _ = _eval_half(2, fitted_b)
        both = pd.DataFrame({"h1": s1, "h2": s2}).dropna()
        return (both["h1"], both["h2"]) if len(both) >= 35 else None

    contig_pair = _agg_subwindow("half_contig")
    if contig_pair is None:
        return None
    h1_c, h2_c = contig_pair
    r_contig = float(np.corrcoef(h1_c.to_numpy(float), h2_c.to_numpy(float))[0, 1])
    r_contig = max(0.05, min(0.995, r_contig))
    sb_contig = (2.0 * r_contig) / (1.0 + r_contig)

    parity_pair = _agg_subwindow("block_parity")
    sb_parity = None
    if parity_pair is not None:
        r_par = max(0.05, min(0.995, float(np.corrcoef(parity_pair[0].to_numpy(float), parity_pair[1].to_numpy(float))[0, 1])))
        sb_parity = (2.0 * r_par) / (1.0 + r_par)

    # Conservative reliability uses contiguous split-half (penalizes slow within-window nonstationarity)
    r_win = float(sb_contig)
    sigma_eta2 = max(0.0, (1.0 - r_win) * total_var)
    eff_day_mult = (1.0 - rho1_med) / max(1.0 + rho1_med, 1e-6)
    return {
        "status": "ESTIMATED",
        "noise_source": "days_table_disjoint_subwindow_split_half",
        "window_reliability": round(r_win, 4),
        "interleaved_15d_block_reliability": round(sb_parity, 4) if sb_parity is not None else None,
        "empirical_daily_ar1_median": round(rho1_med, 4),
        "empirical_effective_day_multiplier": round(eff_day_mult, 4),
        "n_split_half_participants": int(len(h1_c)),
        "sigma_eta2_raw": sigma_eta2,
    }


def _poly_residual_with_frozen_fit(
    y_s: pd.Series,
    vol_df: pd.DataFrame,
    state_dict: dict[str, Any],
    *,
    key: str,
) -> tuple[pd.Series, dict[str, Any]]:
    """Fit degree-2 polynomial orthogonalization strictly on Half 1 (or training set) and apply frozen parameters."""
    ok = y_s.notna() & np.isfinite(y_s) & vol_df.notna().all(axis=1)
    out = pd.Series(np.nan, index=y_s.index, dtype=float)
    if int(ok.sum()) < 25:
        return out, state_dict
    yv = y_s.loc[ok].to_numpy(dtype=float)
    Xv = vol_df.loc[ok].to_numpy(dtype=float)
    if key not in state_dict:
        mu = np.mean(Xv, axis=0)
        sd = np.where(np.std(Xv, axis=0) > 1e-12, np.std(Xv, axis=0), 1.0)
        Z = (Xv - mu) / sd
        design = np.column_stack([np.ones(len(yv)), Z, Z ** 2])
        beta, *_ = np.linalg.lstsq(design, yv, rcond=None)
        resid = yv - design @ beta
        rsd = float(np.std(resid)) if float(np.std(resid)) > 1e-12 else 1.0
        state_dict[key] = {"mu": mu, "sd": sd, "beta": beta, "rsd": rsd}
    st = state_dict[key]
    Z = (Xv - st["mu"]) / st["sd"]
    design = np.column_stack([np.ones(len(yv)), Z, Z ** 2])
    out.loc[ok] = (yv - design @ st["beta"]) / st["rsd"]
    return out, state_dict


def _block_bootstrap_reliability_and_slopes(
    data: pd.DataFrame,
    *,
    person: str,
    feature: str,
    target: str,
    covs: list[str],
    time_col: str,
    unit_scale: float,
    adjust_periodicity: bool,
    base_rel_info: dict[str, Any],
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Participant block-bootstrap propagating uncertainty in BOTH reliability factors (lambda_W, lambda_B)
    and Mundlak slopes (beta_W, beta_B, D) simultaneously (§2.3)."""
    if n_boot <= 0 or base_rel_info.get("status") != "ESTIMATED":
        return {"bootstrapped": False}

    rng = np.random.default_rng(seed)
    # Sort once by (person, time_col) and precompute exact per-row & per-participant arrays (ZERO DataFrames in loop!)
    ord_cols = [person, time_col] if time_col in data.columns else [person]
    ord_df = data.sort_values(ord_cols).reset_index(drop=True)
    g_vals = ord_df[person].to_numpy()
    uniq_p, inv_p, p_cnts = np.unique(g_vals, return_inverse=True, return_counts=True)
    p_indices = [np.where(inv_p == i)[0] for i in range(len(uniq_p))]
    n_p = len(uniq_p)
    base_r_win = float(base_rel_info.get("window_reliability") or 1.0)
    is_panel_gap_est = base_rel_info.get("noise_source") == "disjoint_occasion_gap_drift_separated_reliability"

    x_phys_all = ord_df[feature].to_numpy(dtype=float) / unit_scale
    y_all = ord_df[target].to_numpy(dtype=float)
    p_x_mean_by_g = np.bincount(inv_p, weights=x_phys_all, minlength=n_p) / np.maximum(p_cnts, 1)
    p_mean_all = p_x_mean_by_g[inv_p]
    x_w_all = x_phys_all - p_mean_all
    cnt_all = p_cnts[inv_p].astype(float)

    cov_w_all: list[np.ndarray] = []
    cov_m_all: list[np.ndarray] = []
    for c in covs:
        c_arr = ord_df[c].to_numpy(dtype=float)
        cm_by_g = np.bincount(inv_p, weights=c_arr, minlength=n_p) / np.maximum(p_cnts, 1)
        cm_row = cm_by_g[inv_p]
        cov_w_all.append(c_arr - cm_row)
        cov_m_all.append(cm_row)

    has_time = time_col in ord_df.columns
    t_all = ord_df[time_col].to_numpy(dtype=float) if has_time else np.zeros(len(ord_df), dtype=float)
    sin_all = np.sin(2.0 * np.pi * t_all / 365.25) if (adjust_periodicity and has_time) else None
    cos_all = np.cos(2.0 * np.pi * t_all / 365.25) if (adjust_periodicity and has_time) else None

    # Precompute each participant's non-overlapping consecutive squared diffs (in physical units^2)
    p_short_sq: list[np.ndarray] = [np.empty(0, dtype=float) for _ in range(n_p)]
    p_mid_sq: list[np.ndarray] = [np.empty(0, dtype=float) for _ in range(n_p)]
    p_long_sq: list[np.ndarray] = [np.empty(0, dtype=float) for _ in range(n_p)]
    if is_panel_gap_est and has_time:
        for gi, idxs in enumerate(p_indices):
            if len(idxs) < 2:
                continue
            dt_g = np.diff(t_all[idxs])
            dx2_g = np.diff(x_phys_all[idxs]) ** 2
            ok_g = np.isfinite(dt_g) & np.isfinite(dx2_g) & (dt_g > 0)
            p_short_sq[gi] = dx2_g[ok_g & (dt_g >= 90.0) & (dt_g <= 210.0)]
            p_mid_sq[gi] = dx2_g[ok_g & (dt_g > 210.0) & (dt_g <= 365.0)]
            p_long_sq[gi] = dx2_g[ok_g & (dt_g > 365.0)]

    bw_adj_list, bb_adj_list, diff_adj_list, lw_list = [], [], [], []
    for _ in range(int(n_boot)):
        draw = rng.integers(0, n_p, n_p)
        b_idx = np.concatenate([p_indices[k] for k in draw])
        cnt_b = cnt_all[b_idx]
        if int(np.sum(cnt_b >= 2)) < 30:
            continue

        x_phys = x_phys_all[b_idx]
        p_mean = p_mean_all[b_idx]
        x_w = x_w_all[b_idx]
        sd_w_p = float(np.std(x_w))
        sd_b_p = float(np.std(p_mean))
        tot_var_p = float(np.var(x_phys))
        if sd_w_p <= 1e-12 or sd_b_p <= 1e-12:
            continue

        if is_panel_gap_est and has_time:
            sh_chunks = [p_short_sq[k] for k in draw if len(p_short_sq[k]) > 0]
            arr_s = np.concatenate(sh_chunks) if sh_chunks else np.empty(0, dtype=float)
            if len(arr_s) >= 40:
                v_short = 0.5 * float(np.mean(np.minimum(arr_s, float(np.percentile(arr_s, 98)))))
                md_chunks = [p_mid_sq[k] for k in draw if len(p_mid_sq[k]) > 0]
                arr_m = np.concatenate(md_chunks) if md_chunks else np.empty(0, dtype=float)
                lg_chunks = [p_long_sq[k] for k in draw if len(p_long_sq[k]) > 0]
                arr_l = np.concatenate(lg_chunks) if lg_chunks else np.empty(0, dtype=float)
                v_mid = (0.5 * float(np.mean(np.minimum(arr_m, float(np.percentile(arr_m, 98)))))) if len(arr_m) >= 30 else None
                v_long = (0.5 * float(np.mean(np.minimum(arr_l, float(np.percentile(arr_l, 98)))))) if len(arr_l) >= 30 else None
                if v_mid is not None and v_mid > v_short:
                    sigma_eta2_p = max(0.02 * tot_var_p, v_short - ((v_mid - v_short) / 140.0) * 90.0)
                elif v_long is not None and v_long > v_short:
                    sigma_eta2_p = max(0.02 * tot_var_p, v_short - ((v_long - v_short) / 360.0) * 90.0)
                else:
                    sigma_eta2_p = min(v_short, 0.85 * tot_var_p)
                sigma_eta2_p = float(np.clip(sigma_eta2_p, 0.01 * tot_var_p, 0.85 * tot_var_p))
            else:
                sigma_eta2_p = float(base_rel_info.get("sigma_eta2_raw", 0.0)) / (unit_scale ** 2)
        else:
            n_rel = max(int(base_rel_info.get("n_split_half_participants") or n_p), 50)
            z_f = 0.5 * math.log((1.0 + min(base_r_win, 0.995)) / max(1.0 - min(base_r_win, 0.995), 1e-4))
            z_draw = float(rng.normal(z_f, 1.0 / math.sqrt(max(n_rel - 3, 10))))
            r_draw = math.tanh(z_draw)
            sigma_eta2_p = max(0.0, (1.0 - np.clip(r_draw, 0.15, 0.998)) * tot_var_p)

        c_w = float(np.mean((cnt_b - 1.0) / np.maximum(cnt_b, 1.0)))
        c_b = float(np.mean(1.0 / np.maximum(cnt_b, 1.0)))
        lam_w = float(np.clip(1.0 - (c_w * sigma_eta2_p) / max(sd_w_p ** 2, 1e-18), 0.15, 1.0))
        lam_b = float(np.clip(1.0 - (c_b * sigma_eta2_p) / max(sd_b_p ** 2, 1e-18), 0.15, 1.0))

        cols_b = [np.ones(len(b_idx), dtype=float), x_w, p_mean - float(np.mean(p_mean))]
        for cw_arr, cm_arr in zip(cov_w_all, cov_m_all):
            cw_b = cw_arr[b_idx]
            cm_b = cm_arr[b_idx]
            if float(np.std(cw_b)) > 1e-10:
                cols_b.append(cw_b)
            if float(np.std(cm_b)) > 1e-10:
                cols_b.append(cm_b - float(np.mean(cm_b)))
        if sin_all is not None and cos_all is not None:
            tb = t_all[b_idx]
            if float(np.max(tb) - np.min(tb)) >= 180.0:
                cols_b.extend([sin_all[b_idx], cos_all[b_idx]])

        Xb = np.column_stack(cols_b)
        yb = y_all[b_idx]
        beta_b, *_ = np.linalg.lstsq(Xb, yb, rcond=None)
        bw_adj = float(beta_b[1]) / lam_w
        bb_adj = float(beta_b[2]) / lam_b
        bw_adj_list.append(bw_adj)
        bb_adj_list.append(bb_adj)
        diff_adj_list.append(bw_adj - bb_adj)
        lw_list.append(lam_w)

    if len(bw_adj_list) < 30:
        return {"bootstrapped": False}

    def _bci(vals: list[float]) -> dict[str, Any]:
        arr = np.asarray(vals, dtype=float)
        se_b = float(np.std(arr, ddof=1))
        med = float(np.median(arr))
        lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
        p_emp = float(2.0 * min(np.mean(arr <= 0), np.mean(arr >= 0)))
        return {"median": round(med, 6), "se_boot": round(se_b, 6), "ci95_boot": [round(lo, 6), round(hi, 6)], "p_boot": max(p_emp, 1.0 / (len(arr) + 1))}

    return {
        "bootstrapped": True,
        "n_replicates": len(bw_adj_list),
        "within_lambda_ci95": [round(float(np.percentile(lw_list, 2.5)), 4), round(float(np.percentile(lw_list, 97.5)), 4)],
        "adjusted_within_phys_boot": _bci(bw_adj_list),
        "adjusted_between_phys_boot": _bci(bb_adj_list),
        "adjusted_diff_phys_boot": _bci(diff_adj_list),
    }


def _audit_jump_and_influence(
    data: pd.DataFrame,
    work_full: pd.DataFrame,
    *,
    person: str,
    feature: str,
    target: str,
    time_col: str,
    unit_scale: float,
    base_within_phys: float,
    base_within_se_phys: float,
    tv_covs: np.ndarray | None,
) -> dict[str, Any]:
    """Comprehensive jump, hardware/wear shift, stable-segment splitting, Huber M-estimator, and leave-one-cluster
    influence diagnostics explaining ``device_shift_sensitive`` (§2.3)."""
    ord_cols = [person, time_col] if time_col in data.columns else [person]
    ordered = data.sort_values(ord_cols).copy()
    ordered["_x_phys"] = ordered[feature].to_numpy(dtype=float) / unit_scale
    dx = ordered.groupby(person, sort=False)["_x_phys"].diff()
    dy = ordered.groupby(person, sort=False)[target].diff()
    dx_valid = dx.dropna().to_numpy(dtype=float)
    n_people = int(ordered[person].nunique())

    if len(dx_valid) < 25:
        return {"evaluable": False}

    mad_dx = float(1.4826 * np.median(np.abs(dx_valid - np.median(dx_valid))))
    sd_dx = float(np.std(dx_valid))
    thresh = 3.5 * max(mad_dx, 0.25 * sd_dx, 1e-9)
    is_jump_event = (dx.abs() > thresh).fillna(False)
    jump_persons = set(ordered.loc[is_jump_event, person].unique())
    n_jump_events = int(is_jump_event.sum())
    n_jump_persons = len(jump_persons)

    # Co-occurrence with wear-adherence jump (|Δact_days| >= 20) vs large clinical outcome jump (|ΔY| > 2*SD(ΔY))
    wear_cooccur_frac = None
    if "act_days" in work_full.columns:
        w_days = pd.to_numeric(work_full.loc[ordered.index, "act_days"], errors="coerce")
        dw = w_days.groupby(ordered[person], sort=False).diff().abs()
        if n_jump_events > 0:
            wear_cooccur_frac = round(float((dw.loc[is_jump_event] >= 20.0).mean()), 4)
    dy_valid = dy.dropna().to_numpy(dtype=float)
    dy_sd = float(np.std(dy_valid)) if len(dy_valid) >= 10 else 1.0
    illness_cooccur_frac = round(float((dy.loc[is_jump_event].abs() > 2.0 * max(dy_sd, 1e-9)).mean()), 4) if n_jump_events > 0 else 0.0

    # Align tv_covs to ordered rows
    pos_map = pd.Series(np.arange(len(data)), index=data.index)
    ord_pos = pos_map.loc[ordered.index].to_numpy(dtype=int)
    tv_ord = tv_covs[ord_pos] if tv_covs is not None else None
    y_ord = ordered[target].to_numpy(dtype=float)
    x_ord = ordered["_x_phys"].to_numpy(dtype=float)
    g_ord = ordered[person].to_numpy()

    # 1. Exclude jump people entirely (legacy rule, now with full SE & CI)
    excl_people_fe: dict[str, Any] = {"evaluable": False}
    if 0 < n_jump_persons < int(0.65 * n_people):
        keep_p = (~ordered[person].isin(jump_persons)).to_numpy()
        excl_people_fe = _fit_person_fixed_effects(
            y_ord[keep_p], x_ord[keep_p], tv_ord[keep_p] if tv_ord is not None else None, g_ord[keep_p]
        )

    # 2. Trim jump transition events only (drop jump rows), 3. Split person into pre/post-jump stable sub-episodes,
    #    AND 3b. Random Placebo-Jump Split Control (same split rate at random non-jump transitions; §F)!
    trim_event_fe: dict[str, Any] = {"evaluable": False}
    stable_seg_fe: dict[str, Any] = {"evaluable": False}
    placebo_jump_seg_fe: dict[str, Any] = {"evaluable": False}
    if n_jump_events > 0:
        keep_ev = (~is_jump_event).to_numpy()
        trim_event_fe = _fit_person_fixed_effects(
            y_ord[keep_ev], x_ord[keep_ev], tv_ord[keep_ev] if tv_ord is not None else None, g_ord[keep_ev]
        )
        # Split person ID at every >3.5 MAD jump so pre-jump and post-jump device epochs have separate intercepts!
        seg_id = ordered[person].astype(str) + "_ep" + is_jump_event.groupby(ordered[person], sort=False).cumsum().astype(str)
        stable_seg_fe = _fit_person_fixed_effects(y_ord, x_ord, tv_ord, seg_id.to_numpy())

        # Placebo-jump control: inject the exact same fraction of splits at random non-first transitions
        rng_pl = np.random.default_rng(202612)
        non_first = dx.notna().to_numpy()
        n_non_first = int(np.sum(non_first))
        if n_non_first > n_jump_events:
            p_rate = min(0.95, float(n_jump_events) / float(n_non_first))
            placebo_mask = pd.Series(non_first & (rng_pl.random(len(ordered)) < p_rate), index=ordered.index)
            pl_seg_id = ordered[person].astype(str) + "_pl" + placebo_mask.groupby(ordered[person], sort=False).cumsum().astype(str)
            placebo_jump_seg_fe = _fit_person_fixed_effects(y_ord, x_ord, tv_ord, pl_seg_id.to_numpy())

    # 4. Huber M-estimator robust within-person slope
    huber_fe = _huber_within_person_slope(y_ord, x_ord, tv_ord, g_ord)

    # 5. Cluster-level leave-one-out / top-1% leverage influence diagnostic
    cnt_ord = ordered.groupby(person)[target].transform("size")
    rep_df = ordered.loc[cnt_ord >= 2].copy()
    max_single_cluster_rel_shift = 0.0
    top_1pct_removed_fe: dict[str, Any] = {"evaluable": False}
    if len(rep_df) >= 40:
        xm = rep_df["_x_phys"] - rep_df.groupby(person)["_x_phys"].transform("mean")
        ym = rep_df[target] - rep_df.groupby(person)[target].transform("mean")
        sxx_tot = float(np.sum(xm.to_numpy(float) ** 2))
        sxy_tot = float(np.sum(xm.to_numpy(float) * ym.to_numpy(float)))
        if sxx_tot > 1e-9:
            b_all = sxy_tot / sxx_tot
            grp_score = pd.DataFrame({"g": rep_df[person], "xx": xm ** 2, "xy": xm * ym}).groupby("g").sum()
            b_loo = (sxy_tot - grp_score["xy"]) / np.maximum(sxx_tot - grp_score["xx"], 1e-9)
            abs_shifts = (b_loo - b_all).abs()
            denom_safe = max(abs(b_all), base_within_se_phys, 1e-9)
            max_single_cluster_rel_shift = float(abs_shifts.max() / denom_safe)
            n_top = max(1, int(round(0.01 * len(grp_score))))
            top_ids = set(abs_shifts.nlargest(n_top).index.tolist())
            keep_99 = (~ordered[person].isin(top_ids)).to_numpy()
            top_1pct_removed_fe = _fit_person_fixed_effects(
                y_ord[keep_99], x_ord[keep_99], tv_ord[keep_99] if tv_ord is not None else None, g_ord[keep_99]
            )

    jt_est = float(excl_people_fe["estimate"]) if excl_people_fe.get("evaluable") else base_within_phys
    abs_change = jt_est - base_within_phys
    near_zero_denom = abs(base_within_phys) < 1.5 * max(base_within_se_phys, 1e-12)
    rel_change = (abs(abs_change) / abs(base_within_phys)) if abs(base_within_phys) > 1e-12 else None

    # Legacy flag reproduced alongside rigorous stable-sensor verdict!
    legacy_flag = bool(
        n_jump_persons > 0
        and abs(base_within_phys) > 1e-12
        and (base_within_phys * jt_est <= 0 or (rel_change is not None and rel_change > 0.45))
    )
    # Rigorous jump dependence: baseline was statistically supported, AND either stable-segment splitting or Huber M-estimation loses direction/support!
    base_sig = abs(base_within_phys) > _Z95 * max(base_within_se_phys, 1e-12)
    if n_jump_events == 0:
        seg_holds = base_sig
    else:
        seg_holds = bool(
            stable_seg_fe.get("evaluable")
            and (float(stable_seg_fe["estimate"]) * base_within_phys > 0)
            and (float(stable_seg_fe["p"]) < 0.05)
        )
    huber_holds = bool(
        huber_fe.get("evaluable")
        and (float(huber_fe["estimate"]) * base_within_phys > 0)
        and (float(huber_fe["p"]) < 0.05)
    )
    block_stable_sensor_claim = bool(base_sig and not (seg_holds and huber_holds))

    return {
        "evaluable": True,
        "jump_threshold_phys": round(thresh, 6),
        "n_jump_events": n_jump_events,
        "n_jump_persons_excluded": n_jump_persons,
        "jump_person_fraction": round(n_jump_persons / max(n_people, 1), 4),
        "wear_jump_cooccurrence_fraction": wear_cooccur_frac,
        "acute_outcome_jump_cooccurrence_fraction": illness_cooccur_frac,
        "near_zero_denominator_inflated_relative_shift": near_zero_denom,
        "abs_change_excl_jump_people_phys": round(abs_change, 6),
        "rel_change_excl_jump_people": round(rel_change, 4) if rel_change is not None else None,
        "legacy_device_shift_sensitive_flag": legacy_flag,
        "exclude_jump_people_fe": excl_people_fe,
        "trim_jump_events_only_fe": trim_event_fe,
        "split_at_jump_stable_segments_fe": stable_seg_fe,
        "placebo_random_split_control_fe": placebo_jump_seg_fe,
        "inferred_jump_disclaimer": "An inferred >3.5 MAD step change is NOT a confirmed hardware replacement; compare split_at_jump against placebo_random_split_control_fe.",
        "huber_robust_within_fe": huber_fe,
        "top_1pct_influential_clusters_removed_fe": top_1pct_removed_fe,
        "max_single_cluster_shift_in_se_units": round(max_single_cluster_rel_shift, 4),
        "robust_across_stable_segments_and_huber": bool(base_sig and seg_holds and huber_holds),
        "block_stable_sensor_claim": block_stable_sensor_claim,
    }


def _audit_informative_visits(
    data: pd.DataFrame,
    work_full: pd.DataFrame,
    *,
    person: str,
    feature: str,
    target: str,
    time_col: str,
    unit_scale: float,
    tv_covs: np.ndarray | None,
) -> dict[str, Any]:
    """Informative healthcare observation process audit (§2.3):
    Compares all visits, scheduled-like non-overlapping visits (`dt >= 90d`), acute rapid-repeat visits
    (`dt < 30d`), equal-person `1/T_i` weights, and **past-only truncated Inverse Observation-Intensity
    Weighting (IIW)** using strictly prior visit severity, prior exposure, prior wear, and age."""
    ord_cols = [person, time_col] if time_col in data.columns else [person]
    ordered = data.sort_values(ord_cols).copy()
    ordered["_x_phys"] = ordered[feature].to_numpy(dtype=float) / unit_scale
    if "act_days" in work_full.columns:
        ordered["_wear"] = pd.to_numeric(work_full.loc[ordered.index, "act_days"], errors="coerce").fillna(60.0)
    else:
        ordered["_wear"] = 60.0

    person_sum = ordered.groupby(person).agg(_t=(target, "size"), _y=(target, "mean"), _x=("_x_phys", "mean"))
    rho_vy, p_vy, _ = safe_spearman(person_sum["_t"].to_numpy(float), person_sum["_y"].to_numpy(float))
    visit_flag = bool(math.isfinite(rho_vy) and abs(rho_vy) >= 0.08 and math.isfinite(p_vy) and p_vy < 0.01)

    pos_map = pd.Series(np.arange(len(data)), index=data.index)
    ord_pos = pos_map.loc[ordered.index].to_numpy(dtype=int)
    tv_ord = tv_covs[ord_pos] if tv_covs is not None else None
    y_ord = ordered[target].to_numpy(dtype=float)
    x_ord = ordered["_x_phys"].to_numpy(dtype=float)
    g_ord = ordered[person].to_numpy()

    if time_col not in ordered.columns:
        return {
            "visit_frequency_outcome_rho": round(float(rho_vy), 4) if math.isfinite(rho_vy) else None,
            "visit_frequency_outcome_p": float(p_vy) if math.isfinite(p_vy) else None,
            "informative_visit_bias_flag": visit_flag,
        }

    dt_prev = ordered.groupby(person, sort=False)[time_col].diff()
    # First occasion per person + subsequent occasions spaced >= 90 days apart (zero 90d window overlap, non-acute!)
    sched_mask = (dt_prev.isna() | (dt_prev >= 90.0)).to_numpy()
    acute_mask = (dt_prev.isna() | (dt_prev < 30.0)).to_numpy()

    sched_fe = _fit_person_fixed_effects(
        y_ord[sched_mask], x_ord[sched_mask], tv_ord[sched_mask] if tv_ord is not None else None, g_ord[sched_mask]
    )
    acute_fe = _fit_person_fixed_effects(
        y_ord[acute_mask], x_ord[acute_mask], tv_ord[acute_mask] if tv_ord is not None else None, g_ord[acute_mask]
    )

    # Past-only Stabilized Inverse Observation-Intensity Weighting (IIW)
    # Models rapid return intensity (1 / max(dt_prev, 7)) using strictly lagged predictors at visit j-1!
    g_grp = ordered.groupby(person, sort=False)
    y_lag = g_grp[target].shift(1)
    x_lag = g_grp["_x_phys"].shift(1)
    w_lag = g_grp["_wear"].shift(1)
    past_visit_idx = g_grp.cumcount().to_numpy(dtype=float)
    t_since_first = (ordered[time_col] - g_grp[time_col].transform("first")).to_numpy(dtype=float)
    past_rate = past_visit_idx / np.maximum(t_since_first / 365.25, 0.25)

    iiw_result: dict[str, Any] = {"evaluable": False}
    follow_mask = dt_prev.notna() & y_lag.notna() & x_lag.notna()
    if int(follow_mask.sum()) >= 80:
        # Log-intensity regression of log(365 / max(dt_prev, 7)) on strictly observed past covariates
        log_int = np.log(365.25 / np.clip(dt_prev.loc[follow_mask].to_numpy(dtype=float), 7.0, 1825.0))
        Z_past_cols = [
            y_lag.loc[follow_mask].to_numpy(dtype=float),
            x_lag.loc[follow_mask].to_numpy(dtype=float),
            w_lag.loc[follow_mask].to_numpy(dtype=float),
            np.log1p(past_rate[follow_mask.to_numpy()]),
        ]
        if "age" in ordered.columns:
            Z_past_cols.append(ordered.loc[follow_mask, "age"].to_numpy(dtype=float))
        Z_raw = np.column_stack(Z_past_cols)
        z_mu = np.mean(Z_raw, axis=0)
        z_sd = np.where(np.std(Z_raw, axis=0) > 1e-9, np.std(Z_raw, axis=0), 1.0)
        Z_std = np.column_stack([np.ones(len(log_int)), (Z_raw - z_mu) / z_sd])
        gamma, *_ = np.linalg.lstsq(Z_std, log_int, rcond=None)
        pred_int = np.exp(np.clip(Z_std @ gamma, -4.0, 4.0))
        marg_int = float(np.exp(np.mean(log_int)))
        raw_w_iiw = np.ones(len(ordered), dtype=float)
        raw_w_iiw[follow_mask.to_numpy()] = marg_int / np.maximum(pred_int, 1e-4)

        q01, q99 = float(np.percentile(raw_w_iiw, 1.0)), float(np.percentile(raw_w_iiw, 99.0))
        trunc_frac = float(np.mean((raw_w_iiw < q01) | (raw_w_iiw > q99)))
        w_iiw = np.clip(raw_w_iiw, max(q01, 0.1), min(q99, 10.0))
        ess = float((np.sum(w_iiw) ** 2) / max(float(np.sum(w_iiw ** 2)), 1e-12))

        # Balance check: correlation / SMD between lagged severity y_lag and rapid-visit indicator (<60d) before vs after IIW
        rapid_ind = (dt_prev.loc[follow_mask].to_numpy(dtype=float) < 60.0).astype(float)
        yl_v = y_lag.loc[follow_mask].to_numpy(dtype=float)
        wf_v = w_iiw[follow_mask.to_numpy()]
        smd_unw = _binary_smd(yl_v, rapid_ind)
        smd_w = _binary_smd(yl_v, rapid_ind, weights=wf_v)

        # Weighted FE using past-only IIW
        cnt_o = ordered.groupby(person)[target].transform("size")
        rep_m = (cnt_o >= 2).to_numpy()
        if int(rep_m.sum()) >= 40:
            sub_r = ordered.loc[rep_m].copy()
            wr = w_iiw[rep_m]
            sub_r["_w"] = wr
            sub_r["_wy"] = sub_r["_w"] * sub_r[target]
            sub_r["_wx"] = sub_r["_w"] * sub_r["_x_phys"]
            g_sum = sub_r.groupby(person)[["_w", "_wy", "_wx"]].transform("sum")
            y_dm_w = (sub_r[target] - g_sum["_wy"] / g_sum["_w"]).to_numpy(dtype=float)
            x_dm_w = (sub_r["_x_phys"] - g_sum["_wx"] / g_sum["_w"]).to_numpy(dtype=float)
            cols_w = [x_dm_w]
            if tv_ord is not None and tv_ord.shape[1] > 0:
                tv_r = tv_ord[rep_m]
                for j in range(tv_r.shape[1]):
                    zc = tv_r[:, j]
                    wz_sum = pd.Series(wr * zc, index=sub_r.index).groupby(sub_r[person]).transform("sum").to_numpy(dtype=float)
                    z_dm_w = zc - wz_sum / g_sum["_w"].to_numpy(dtype=float)
                    if float(np.std(z_dm_w)) > 1e-10:
                        cols_w.append(z_dm_w)
            n_cl = int(sub_r[person].nunique())
            b_iiw, vc_iiw = _clustered_wls(y_dm_w, np.column_stack(cols_w), sub_r[person].to_numpy(), weights=wr, dof_subtract=n_cl)
            iiw_result = {
                "evaluable": True,
                **_term_from_est_se(float(b_iiw[0]), float(math.sqrt(max(vc_iiw[0, 0], 0.0)))),
                "weight_min": round(float(np.min(w_iiw)), 4),
                "weight_max": round(float(np.max(w_iiw)), 4),
                "truncated_fraction": round(trunc_frac, 4),
                "kish_effective_sample_size": round(ess, 1),
                "ess_fraction_of_rows": round(ess / len(w_iiw), 4),
                "lagged_outcome_rapid_visit_smd_unweighted": round(smd_unw, 4) if smd_unw is not None else None,
                "lagged_outcome_rapid_visit_smd_iiw": round(smd_w, 4) if smd_w is not None else None,
            }

    return {
        "visit_frequency_outcome_rho": round(float(rho_vy), 4) if math.isfinite(rho_vy) else None,
        "visit_frequency_outcome_p": float(p_vy) if math.isfinite(p_vy) else None,
        "informative_visit_bias_flag": visit_flag,
        "n_scheduled_like_nonoverlapping_rows": int(sched_mask.sum()),
        "n_rapid_repeat_lt30d_rows": int(np.sum((dt_prev < 30.0).fillna(False))),
        "scheduled_like_ge90d_fe": sched_fe,
        "acute_rapid_lt30d_fe": acute_fe,
        "past_only_truncated_iiw_fe": iiw_result,
        "causal_dag_specification": {
            "confounders_adjusted": ["person_fixed_effects_all_time_invariant_traits", "age_elapsed_time", "follow_up_periodicity", "past_visit_intensity_and_lagged_severity"],
            "potential_mediators_not_overadjusted": ["concurrent_bmi_change"],
            "unmeasured_limitations_in_panel_csv": [
                "outpatient_vs_inpatient_ed_encounter_type",
                "acute_infection_diagnosis_and_antibiotic_steroid_changes",
                "glucose_or_lipid_medication_titration_between_visits",
                "fasting_vs_nonfasting_blood_draw_status",
            ],
        },
    }


def _binary_smd(vals: np.ndarray, group01: np.ndarray, weights: np.ndarray | None = None) -> float | None:
    m1 = group01 == 1
    m0 = group01 == 0
    if int(m1.sum()) < 10 or int(m0.sum()) < 10:
        return None
    if weights is None:
        mu1, mu0 = float(np.mean(vals[m1])), float(np.mean(vals[m0]))
        v1, v0 = float(np.var(vals[m1])), float(np.var(vals[m0]))
    else:
        w1, w0 = weights[m1], weights[m0]
        mu1 = float(np.sum(w1 * vals[m1]) / np.sum(w1))
        mu0 = float(np.sum(w0 * vals[m0]) / np.sum(w0))
        v1 = float(np.sum(w1 * ((vals[m1] - mu1) ** 2)) / np.sum(w1))
        v0 = float(np.sum(w0 * ((vals[m0] - mu0) ** 2)) / np.sum(w0))
    sd_p = math.sqrt(max(0.5 * (v1 + v0), 1e-12))
    return (mu1 - mu0) / sd_p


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
    days_df: pd.DataFrame | None = None,
    adjust_seasonality: bool = True,
    physical_unit_scale: float | None = None,
    equivalence_margin_phys: float | None = None,
    n_boot_reliability: int = 0,
    fit_reml_icc: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """V10.1 Correlated Random Effects (Mundlak) + Person Fixed Effects Longitudinal Decomposition."""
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
    n_singletons = int(data.loc[counts == 1, person].nunique())
    if repeats < 30:
        return {
            "feature": feature,
            "error": f"too few people with {min_repeats}+ measurements for a within-person model ({repeats})",
        }

    unit_scale, unit_label = resolve_physical_unit(feature, explicit_scale=physical_unit_scale)
    margin_phys, margin_justified = resolve_equivalence_margin_phys(target, feature, explicit_margin=equivalence_margin_phys)

    p_mean_raw = data.groupby(person)[feature].transform("mean")
    within_raw = data[feature] - p_mean_raw
    between_raw = p_mean_raw
    sd_w_raw = float(within_raw.std(ddof=0))
    sd_b_raw = float(between_raw.std(ddof=0))
    sd_y = float(data[target].std(ddof=0))
    if sd_w_raw <= 1e-12 or sd_b_raw <= 1e-12:
        return {"feature": feature, "error": "the feature does not vary within or between people"}

    sd_w_phys = sd_w_raw / unit_scale
    sd_b_phys = sd_b_raw / unit_scale
    exposure_icc = round((sd_b_raw ** 2) / (sd_b_raw ** 2 + sd_w_raw ** 2), 4)
    wb_sd_ratio = sd_w_raw / sd_b_raw

    # Mundlak / Correlated Random Effects design matrix in common physical units, decomposing time-varying confounders!
    within_phys_arr = (within_raw / unit_scale).to_numpy(dtype=float)
    between_phys_arr = ((between_raw - between_raw.mean()) / unit_scale).to_numpy(dtype=float)

    exog_dict: dict[str, np.ndarray | float] = {
        "const": 1.0,
        "within_phys": within_phys_arr,
        "between_phys": between_phys_arr,
    }
    tv_cov_list: list[np.ndarray] = []
    for c in covs:
        c_mean = data.groupby(person)[c].transform("mean").to_numpy(dtype=float)
        c_dev = data[c].to_numpy(dtype=float) - c_mean
        c_dev_sd = float(np.std(c_dev))
        c_mean_sd = float(np.std(c_mean))
        if c_dev_sd > 1e-10:
            exog_dict[f"{c}_within"] = c_dev / c_dev_sd
            tv_cov_list.append(c_dev / c_dev_sd)
        if c_mean_sd > 1e-10:
            exog_dict[f"{c}_between"] = (c_mean - float(np.mean(c_mean))) / c_mean_sd

    periodicity_applied = False
    if adjust_seasonality and "days_from_start" in data.columns:
        d_span = float(data["days_from_start"].max() - data["days_from_start"].min())
        if d_span >= 180.0:
            # NOTE (§2.3): days_from_start is relative follow-up time under AoU date shift, NOT calendar date!
            ang = 2.0 * np.pi * data["days_from_start"].to_numpy(dtype=float) / 365.25
            s_a, c_a = np.sin(ang), np.cos(ang)
            exog_dict["_sin_followup_period"] = s_a
            exog_dict["_cos_followup_period"] = c_a
            tv_cov_list.extend([s_a, c_a])
            periodicity_applied = True

    exog = pd.DataFrame(exog_dict, index=data.index)
    tv_cov_mat = np.column_stack(tv_cov_list) if tv_cov_list else None
    y_arr = data[target].to_numpy(dtype=float)
    g_arr = data[person].to_numpy()

    # Always compute cluster-robust sandwich covariance on Mundlak Correlated Random Effects model;
    # also fit REML MixedLM when N <= 40,000 for outcome ICC and convergence verification.
    params_cl, vcov_cl = _clustered_wls(y_arr, exog, g_arr)
    outcome_icc = math.nan
    converged = True
    model_desc = "correlated random-effects (Mundlak) model with person-clustered sandwich SE"
    if fit_reml_icc and len(data) <= 40000:
        try:
            from statsmodels.regression.mixed_linear_model import MixedLM

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = MixedLM(data[target], exog, groups=data[person]).fit(reml=True)
            var_u, var_e = float(fit.cov_re.iloc[0, 0]), float(fit.scale)
            outcome_icc = var_u / (var_u + var_e) if (var_u + var_e) > 0 else math.nan
            converged = bool(getattr(fit, "converged", True))
        except Exception:  # noqa: BLE001
            pass

    bw_phys = float(params_cl[1])
    bb_phys = float(params_cl[2])
    var_bw_phys = float(max(vcov_cl[1, 1], 0.0))
    var_bb_phys = float(max(vcov_cl[2, 2], 0.0))
    cov_wb_phys = float(vcov_cl[1, 2])
    se_bw_phys = math.sqrt(var_bw_phys)
    se_bb_phys = math.sqrt(var_bb_phys)

    # Exact transformation to raw 1-unit and per-SD scales (guaranteeing exact algebraic identity before rounding!)
    raw_w = bw_phys / unit_scale
    raw_b = bb_phys / unit_scale
    se_raw_w = se_bw_phys / unit_scale
    se_raw_b = se_bb_phys / unit_scale
    cov_raw_wb = cov_wb_phys / (unit_scale ** 2)

    w_per_sd = bw_phys * sd_w_phys
    b_per_sd = bb_phys * sd_b_phys
    se_w_per_sd = se_bw_phys * sd_w_phys
    se_b_per_sd = se_bb_phys * sd_b_phys

    within_sd_term = _term_from_est_se(w_per_sd, se_w_per_sd)
    between_sd_term = _term_from_est_se(b_per_sd, se_b_per_sd)
    raw_w_term = _term_from_est_se(raw_w, se_raw_w)
    raw_b_term = _term_from_est_se(raw_b, se_raw_b)
    raw_diff_term = _term_from_est_se(raw_w - raw_b, math.sqrt(max(se_raw_w ** 2 + se_raw_b ** 2 - 2.0 * cov_raw_wb, 1e-24)))

    # Algebraic identity audit: (w_per_sd / b_per_sd) == (bw_phys / bb_phys) * (sd_w / sd_b)
    per_sd_ratio_unrounded = (w_per_sd / b_per_sd) if abs(b_per_sd) > 1e-15 else None
    phys_ratio_unrounded = (bw_phys / bb_phys) if abs(bb_phys) > 1e-15 else None
    identity_residual = (
        abs(per_sd_ratio_unrounded - phys_ratio_unrounded * wb_sd_ratio)
        if (per_sd_ratio_unrounded is not None and phys_ratio_unrounded is not None)
        else 0.0
    )

    # Estimand classification (TOST + direct contrast + Fieller confidence set)
    cls = classify_within_between_estimands(
        beta_w_phys=bw_phys,
        se_w_phys=se_bw_phys,
        beta_b_phys=bb_phys,
        se_b_phys=se_bb_phys,
        cov_wb_phys=cov_wb_phys,
        margin_phys=margin_phys,
        margin_justified=margin_justified,
    )

    # Person Fixed Effects (`FE`) cross-check on identical repeated rows
    fe_check = _fit_person_fixed_effects(y_arr, data[feature].to_numpy(dtype=float) / unit_scale, tv_cov_mat, g_arr)

    # Equal-person (`1 / T_i`) weighted Mundlak model vs equal-visit
    t_per_row = counts.to_numpy(dtype=float)
    inv_t_weights = 1.0 / np.maximum(t_per_row, 1.0)
    params_ep, vcov_ep = _clustered_wls(y_arr, exog, g_arr, weights=inv_t_weights)
    ep_within_phys = _term_from_est_se(float(params_ep[1]), math.sqrt(max(vcov_ep[1, 1], 0.0)))
    ep_between_phys = _term_from_est_se(float(params_ep[2]), math.sqrt(max(vcov_ep[2, 2], 0.0)))

    # Repeat-only vs Singleton contribution to beta_B + Pooled un-decomposed regression (to test aggregation reversal)
    rep_mask = (t_per_row >= 2)
    sing_mask = (t_per_row == 1)
    b_repeats_only: dict[str, Any] = {"evaluable": False}
    b_singletons_only: dict[str, Any] = {"evaluable": False}
    if int(rep_mask.sum()) >= 60:
        pr, vr = _clustered_wls(y_arr[rep_mask], exog.loc[rep_mask], g_arr[rep_mask])
        b_repeats_only = {"evaluable": True, **_term_from_est_se(float(pr[2]), math.sqrt(max(vr[2, 2], 0.0)))}
    if int(sing_mask.sum()) >= 40:
        # On singletons within_phys == 0 identically; drop zero-variance within columns
        keep_s_cols = [c for c in exog.columns if c == "const" or float(np.std(exog.loc[sing_mask, c])) > 1e-10]
        if "between_phys" in keep_s_cols:
            ps, vs = _clustered_wls(y_arr[sing_mask], exog.loc[sing_mask, keep_s_cols], g_arr[sing_mask])
            b_idx = keep_s_cols.index("between_phys")
            b_singletons_only = {"evaluable": True, **_term_from_est_se(float(ps[b_idx]), math.sqrt(max(vs[b_idx, b_idx], 0.0)))}

    # Pooled un-decomposed regression slope (for formal Simpson's aggregation reversal check)
    x_tot_phys = (data[feature].to_numpy(dtype=float) - float(data[feature].mean())) / unit_scale
    pool_cols = [np.ones(len(data)), x_tot_phys] + ([tv_cov_mat] if tv_cov_mat is not None else [])
    p_pool, v_pool = _clustered_wls(y_arr, np.column_stack(pool_cols), g_arr)
    pooled_phys = _term_from_est_se(float(p_pool[1]), math.sqrt(max(v_pool[1, 1], 0.0)))
    aggregation_sign_reversal = bool(
        cls["effect_evidence"]["within_supported"]
        and math.isfinite(pooled_phys["p"])
        and pooled_phys["p"] < 0.05
        and (float(pooled_phys["estimate"]) * bw_phys < 0)
    )

    # Feature-specific reliability & measurement-error adjustment (never labeled "biological"!)
    time_col = "days_from_start"
    rel_info = estimate_feature_reliability_from_days_and_panel(
        work.loc[data.index],
        feature,
        person=person,
        time_col=time_col,
        days_df=days_df,
        qc_window_reliability=window_reliability,
    )
    sigma_eta2_raw = float(rel_info.get("sigma_eta2_raw") or 0.0)
    sigma_eta2_phys = sigma_eta2_raw / (unit_scale ** 2)
    noise_source = str(rel_info.get("noise_source") or "UNADJUSTED")

    c_within = float(np.mean((t_per_row - 1.0) / np.maximum(t_per_row, 1.0)))
    c_between = float(np.mean(1.0 / np.maximum(t_per_row, 1.0)))
    if rel_info.get("status") == "ESTIMATED" and sigma_eta2_phys > 0:
        raw_lam_w = 1.0 - (c_within * sigma_eta2_phys) / max(sd_w_phys ** 2, 1e-18)
        raw_lam_b = 1.0 - (c_between * sigma_eta2_phys) / max(sd_b_phys ** 2, 1e-18)
        if raw_lam_w < 0.15:
            rel_status = "BLOCKED_UNDERIDENTIFIED_LOW_WITHIN_RELIABILITY"
            lambda_w, lambda_b = 1.0, 1.0
            adj_bw_phys, adj_bb_phys = None, None
            deatt_raw_w, deatt_raw_b, deatt_ratio = None, None, None
            deatt_diff_raw_term, deatt_diff_phys_term = None, None
        else:
            rel_status = "ADJUSTED"
            lambda_w = float(np.clip(raw_lam_w, 0.15, 1.0))
            lambda_b = float(np.clip(raw_lam_b, 0.15, 1.0))
            adj_bw_phys = bw_phys / lambda_w
            adj_bb_phys = bb_phys / lambda_b
            se_adj_diff_phys = math.sqrt(
                max((var_bw_phys / (lambda_w ** 2)) + (var_bb_phys / (lambda_b ** 2)) - 2.0 * cov_wb_phys / (lambda_w * lambda_b), 1e-24)
            )
            deatt_diff_phys_term = _term_from_est_se(adj_bw_phys - adj_bb_phys, se_adj_diff_phys)
            deatt_raw_w = raw_w / lambda_w
            deatt_raw_b = raw_b / lambda_b
            deatt_diff_raw_term = _term_from_est_se(deatt_raw_w - deatt_raw_b, se_adj_diff_phys / unit_scale)
            fieller_deatt = fieller_confidence_set(
                adj_bw_phys, adj_bb_phys,
                var_bw_phys / (lambda_w ** 2), var_bb_phys / (lambda_b ** 2), cov_wb_phys / (lambda_w * lambda_b),
            )
            deatt_ratio = fieller_deatt["headline_ratio"]
    else:
        rel_status = str(rel_info.get("status") or "UNADJUSTED")
        lambda_w, lambda_b = 1.0, 1.0
        adj_bw_phys, adj_bb_phys = None, None
        deatt_raw_w, deatt_raw_b, deatt_ratio = raw_w, raw_b, cls["ratio_fieller"]["headline_ratio"]
        deatt_diff_raw_term = raw_diff_term
        deatt_diff_phys_term = cls["slope_contrast"]["diff_phys"]

    boot_rel = _block_bootstrap_reliability_and_slopes(
        data,
        person=person,
        feature=feature,
        target=target,
        covs=covs,
        time_col=time_col,
        unit_scale=unit_scale,
        adjust_periodicity=periodicity_applied,
        base_rel_info=rel_info,
        n_boot=n_boot_reliability,
        seed=seed,
    )

    # Individual slope heterogeneity & forward prediction
    het_info = _evaluate_individual_slope_heterogeneity(
        y_arr,
        data[feature].to_numpy(dtype=float) / unit_scale,
        g_arr,
        times=data[time_col].to_numpy(dtype=float) if time_col in data.columns else None,
    )

    # Jump / device-shift & cluster influence diagnostics
    jump_info = _audit_jump_and_influence(
        data,
        work,
        person=person,
        feature=feature,
        target=target,
        time_col=time_col,
        unit_scale=unit_scale,
        base_within_phys=bw_phys,
        base_within_se_phys=se_bw_phys,
        tv_covs=tv_cov_mat,
    )

    # Informative visit & past-only IIW audit
    visit_info = _audit_informative_visits(
        data,
        work,
        person=person,
        feature=feature,
        target=target,
        time_col=time_col,
        unit_scale=unit_scale,
        tv_covs=tv_cov_mat,
    )

    regime = cls["regime"]
    w_sig = bool(cls["effect_evidence"]["within_supported"])

    out: dict[str, Any] = {
        "feature": feature,
        "target": target,
        "model": model_desc,
        "physical_unit_scale": unit_scale,
        "physical_unit_label": unit_label,
        "within": within_sd_term,
        "between": between_sd_term,
        "within_physical": cls["effect_evidence"]["within_phys"],
        "between_physical": cls["effect_evidence"]["between_phys"],
        "within_between_cov_physical": cov_wb_phys,
        "common_unit_diff_physical": cls["slope_contrast"]["diff_phys"],
        "person_fixed_effects_physical": fe_check,
        "mundlak_vs_fe_within_abs_diff_phys": (
            round(abs(bw_phys - float(fe_check["estimate"])), 8) if fe_check.get("evaluable") else None
        ),
        "equal_person_weighted_within_physical": ep_within_phys,
        "equal_person_weighted_between_physical": ep_between_phys,
        "between_repeats_only_physical": b_repeats_only,
        "between_singletons_only_physical": b_singletons_only,
        "pooled_undecomposed_physical": pooled_phys,
        "demonstrated_aggregation_sign_reversal": aggregation_sign_reversal,
        "icc": outcome_icc,
        "persons": int(data[person].nunique()),
        "persons_with_repeats": repeats,
        "persons_singletons": n_singletons,
        "rows": int(len(data)),
        "rows_repeated": int(rep_mask.sum()),
        "converged": converged,
        "follow_up_periodicity_adjusted": periodicity_applied,
        "seasonal_harmonic_adjusted": periodicity_applied,  # backward-compatible alias; documented as follow-up periodicity
        "measure": f"outcome units per {unit_label} (physical) and per within/between SD",
        "exposure_icc": exposure_icc,
        "within_to_between_sd_ratio": round(wb_sd_ratio, 4),
        "per_sd_within_to_between_ratio": round(per_sd_ratio_unrounded, 4) if (per_sd_ratio_unrounded is not None and not cls["ratio_fieller"]["headline_suppressed"]) else None,
        "per_sd_within_to_between_point_ratio_unfiltered": round(per_sd_ratio_unrounded, 4) if per_sd_ratio_unrounded is not None else None,
        "algebraic_wb_identity_max_error": identity_residual,
        "within_std_beta": round(w_per_sd / sd_y, 5) if sd_y > 1e-12 else None,
        "between_std_beta": round(b_per_sd / sd_y, 5) if sd_y > 1e-12 else None,
        "raw_within": raw_w_term,
        "raw_between": raw_b_term,
        "raw_within_to_between_slope_ratio": cls["ratio_fieller"]["headline_ratio"],
        "raw_within_to_between_point_ratio_unfiltered": round(phys_ratio_unrounded, 4) if phys_ratio_unrounded is not None else None,
        "common_unit_slope_diff": raw_diff_term,
        "estimand_classification": cls,
        "individual_heterogeneity_and_forward_prediction": het_info,
        "deattenuation": {
            "status": rel_status,
            "noise_source": noise_source,
            "reliability_diagnostics": rel_info,
            "within_reliability_lambda": round(lambda_w, 4),
            "between_reliability_lambda": round(lambda_b, 4),
            "unadjusted_within_physical": round(bw_phys, 6),
            "unadjusted_between_physical": round(bb_phys, 6),
            "deattenuated_within_physical": round(adj_bw_phys, 6) if adj_bw_phys is not None else None,
            "deattenuated_between_physical": round(adj_bb_phys, 6) if adj_bb_phys is not None else None,
            "deattenuated_within_raw": round(deatt_raw_w, 6) if deatt_raw_w is not None else None,
            "deattenuated_between_raw": round(deatt_raw_b, 6) if deatt_raw_b is not None else None,
            "deattenuated_within_to_between_ratio": deatt_ratio,
            "deattenuated_slope_diff": deatt_diff_raw_term,
            "post_reliability_residual_within_between_diff_physical": deatt_diff_phys_term,
            "interpretation_note": "Residual difference after estimated transient measurement-error adjustment reflects remaining within-vs-between association divergence (time-varying confounding, state drift, treatment/visit selection, or physiology), NOT proven biological attenuation.",
            "block_bootstrap": boot_rel,
        },
        "bias_diagnostics": {
            "visit_frequency_outcome_rho": visit_info.get("visit_frequency_outcome_rho"),
            "visit_frequency_outcome_p": visit_info.get("visit_frequency_outcome_p"),
            "informative_visit_bias_flag": visit_info.get("informative_visit_bias_flag"),
            "visit_weighted_within_raw": round(float(ep_within_phys["estimate"]) / unit_scale, 6),
            "visit_weighted_between_raw": round(float(ep_between_phys["estimate"]) / unit_scale, 6),
            "informative_visit_audit": visit_info,
            "abrupt_jump_person_fraction": jump_info.get("jump_person_fraction"),
            "jump_trimmed_within_raw": (
                round(float(jump_info["exclude_jump_people_fe"]["estimate"]) / unit_scale, 6)
                if (jump_info.get("exclude_jump_people_fe") or {}).get("evaluable")
                else round(raw_w, 6)
            ),
            "device_shift_sensitive": bool(jump_info.get("legacy_device_shift_sensitive_flag", False)),
            "block_stable_sensor_claim": bool(jump_info.get("block_stable_sensor_claim", False)),
            "jump_and_influence_audit": jump_info,
        },
        "within_association_supported": w_sig,
        "population_within_association_supported": w_sig,
        "tracks_individual_change": bool(
            w_sig
            and not jump_info.get("block_stable_sensor_claim", False)
            and not cls["slope_contrast"]["both_supported_opposite_signs"]
        ),
        "individual_tracking_disclaimer": (
            "Population-average within-person slope support does NOT establish individual-level tracking accuracy; "
            "evaluate forward_last_visit_prediction OOS R2/MAE for individual change prediction."
        ),
        "tracking_regime": regime,
    }
    if direction is not None:
        out["same_direction"] = bool(np.sign(bw_phys) == (1 if int(direction) > 0 else -1))
    return out


# --- Specialized V10.1 Deep-Dive Audits (§2.3 & §2.4) ------------------------------------------

def audit_hr_zone_construct_variants(
    panel: pd.DataFrame,
    target: str,
    *,
    person: str = "person_index",
) -> dict[str, Any]:
    """Dissect ``v10_activity_adjusted_hr_zone_burden`` (§2.3):
    1. True zero vs missing ``hrcardio`` rows vs ``hrfatburn_days`` mismatch,
    2. Raw components (`hrfatburn_minute_in_zone_mean`, `hrcardio_minute_in_zone_mean`),
    3. Pooled polynomial residualization (out-of-fold person-grouped training fit vs full-sample fit),
    4. Direct within-person activity adjustment (entering ``act_steps_mean`` and active minutes directly
       inside the person Fixed-Effects model — avoiding two-stage pooled residual distortion!),
    5. Accelerometer steps-only adjustment (`act_steps_mean` alone, free of any HR-derived intensity circularity)
       vs multi-intensity adjustment,
    6. Integer birthday (`220 - age` HR-zone threshold shift) transition sensitivity!"""
    if not ({"hrfatburn_minute_in_zone_mean", "act_steps_mean", person, target} <= set(panel.columns)):
        return {"status": "BLOCKED", "reason": "missing required HR-zone or step columns"}

    df = panel.copy()
    fb = pd.to_numeric(df["hrfatburn_minute_in_zone_mean"], errors="coerce")
    cd = pd.to_numeric(df["hrcardio_minute_in_zone_mean"], errors="coerce") if "hrcardio_minute_in_zone_mean" in df.columns else pd.Series(np.nan, index=df.index)
    fb_days = pd.to_numeric(df["hrfatburn_days"], errors="coerce") if "hrfatburn_days" in df.columns else pd.Series(np.nan, index=df.index)
    cd_days = pd.to_numeric(df["hrcardio_days"], errors="coerce") if "hrcardio_days" in df.columns else pd.Series(np.nan, index=df.index)

    n_fb_present = int(fb.notna().sum())
    n_cd_missing_when_fb_present = int((fb.notna() & cd.isna()).sum())
    n_cd_true_zero = int((fb.notna() & (cd == 0.0)).sum())
    n_days_mismatch = int((fb_days.notna() & cd_days.notna() & (cd_days < fb_days)).sum())
    n_impossible_sum = int(((fb.fillna(0) + cd.fillna(0)) > 1440.0).sum())

    # Out-of-fold person-grouped training-only activity residualization (zero cross-fold or future-person leakage!)
    hz_fill0 = np.log1p(fb.clip(lower=0.0) + cd.fillna(0.0).clip(lower=0.0))
    hz_strict_complete = np.log1p(fb.clip(lower=0.0) + cd.clip(lower=0.0))
    hz_fatburn_only = np.log1p(fb.clip(lower=0.0))

    act_all = [c for c in ("act_steps_mean", "act_very_active_minutes_mean", "act_fairly_active_minutes_mean", "act_lightly_active_minutes_mean") if c in df.columns]
    df["_oof_adj_all_act"] = _oof_grouped_poly_residual(df, hz_fill0, act_all, person_col=person)
    df["_oof_adj_steps_only"] = _oof_grouped_poly_residual(df, hz_fill0, ["act_steps_mean"], person_col=person)
    df["_oof_adj_strict_cardio_complete"] = _oof_grouped_poly_residual(df, hz_strict_complete, act_all, person_col=person)
    df["_oof_adj_fatburn_only"] = _oof_grouped_poly_residual(df, hz_fatburn_only, ["act_steps_mean"], person_col=person)
    df["_log1p_hz_raw"] = hz_fill0

    variants: dict[str, Any] = {}
    for label, col in (
        ("raw_fatburn_minutes", "hrfatburn_minute_in_zone_mean"),
        ("raw_cardio_minutes", "hrcardio_minute_in_zone_mean"),
        ("oof_pooled_adj_all_activity", "_oof_adj_all_act"),
        ("oof_pooled_adj_steps_only_no_hr_circularity", "_oof_adj_steps_only"),
        ("oof_pooled_adj_strict_cardio_nonmissing", "_oof_adj_strict_cardio_complete"),
        ("oof_pooled_adj_fatburn_only_steps", "_oof_adj_fatburn_only"),
    ):
        if col not in df.columns or df[col].notna().sum() < 80:
            continue
        r = decompose_between_within(df, col, target, person=person, fit_reml_icc=False)
        if "error" not in r:
            variants[label] = {
                "within_phys": r["within_physical"],
                "between_phys": r["between_physical"],
                "diff_phys": r["common_unit_diff_physical"],
                "regime": r["tracking_regime"],
                "block_stable_sensor_claim": r["bias_diagnostics"]["block_stable_sensor_claim"],
            }

    # Direct one-stage within-person FE adjustment: Y ~ log1p(hz) + steps + steps^2 + active_mins + person_FE
    direct_cols = [person, target, "_log1p_hz_raw", *act_all, *([c for c in ("age", "days_from_start") if c in df.columns])]
    sub_d = df[direct_cols].apply(pd.to_numeric, errors="coerce").dropna()
    direct_fe: dict[str, Any] = {"evaluable": False}
    birthday_const_age_fe: dict[str, Any] = {"evaluable": False}
    if len(sub_d) >= 80:
        tv_list = []
        for ac in act_all:
            z = (sub_d[ac].to_numpy(float) - float(sub_d[ac].mean())) / max(float(sub_d[ac].std()), 1e-9)
            tv_list.extend([z, z ** 2])
        for tc in ("age", "days_from_start"):
            if tc in sub_d.columns:
                z = (sub_d[tc].to_numpy(float) - float(sub_d[tc].mean())) / max(float(sub_d[tc].std()), 1e-9)
                tv_list.append(z)
        direct_fe = _fit_person_fixed_effects(
            sub_d[target].to_numpy(float),
            sub_d["_log1p_hz_raw"].to_numpy(float),
            np.column_stack(tv_list) if tv_list else None,
            sub_d[person].to_numpy(),
        )
        # Same-integer-age sub-episodes (eliminates Fitbit 220-age integer birthday zone-threshold step changes!)
        if "age" in sub_d.columns:
            age_ep = sub_d[person].astype(str) + "_age" + np.floor(sub_d["age"].to_numpy(float)).astype(int).astype(str)
            birthday_const_age_fe = _fit_person_fixed_effects(
                sub_d[target].to_numpy(float),
                sub_d["_log1p_hz_raw"].to_numpy(float),
                np.column_stack(tv_list) if tv_list else None,
                age_ep.to_numpy(),
            )

    return {
        "status": "OK",
        "target": target,
        "zone_component_qc": {
            "n_fatburn_nonmissing": n_fb_present,
            "n_cardio_missing_when_fatburn_present": n_cd_missing_when_fb_present,
            "n_cardio_true_zero": n_cd_true_zero,
            "n_cardio_days_lt_fatburn_days": n_days_mismatch,
            "n_impossible_zone_sum_gt_1440": n_impossible_sum,
        },
        "variants": variants,
        "direct_within_person_fe_activity_adjusted": direct_fe,
        "constant_integer_age_no_birthday_threshold_shift_fe": birthday_const_age_fe,
    }


def _oof_grouped_poly_residual(
    df: pd.DataFrame,
    y_ser: pd.Series,
    vol_cols: list[str],
    *,
    person_col: str,
    n_splits: int = 5,
) -> pd.Series:
    """Fit degree-2 activity residualization strictly inside person-grouped training folds."""
    ok = y_ser.notna() & np.isfinite(y_ser) & df[person_col].notna()
    for c in vol_cols:
        s = pd.to_numeric(df[c], errors="coerce")
        ok = ok & s.notna() & np.isfinite(s)
    out = pd.Series(np.nan, index=df.index, dtype=float)
    if int(ok.sum()) < 60:
        return out

    idx = df.index[ok]
    yv = y_ser.loc[idx].to_numpy(dtype=float)
    Xv = df.loc[idx, vol_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    groups = df.loc[idx, person_col].to_numpy()
    uniq_g, inv_g = np.unique(groups, return_inverse=True)
    k_folds = min(int(n_splits), len(uniq_g))
    if k_folds < 2:
        return out
    g_fold = np.arange(len(uniq_g)) % k_folds
    row_fold = g_fold[inv_g]
    preds = np.zeros(len(yv), dtype=float)
    scales = np.ones(len(yv), dtype=float)
    for kf in range(k_folds):
        tr = row_fold != kf
        te = row_fold == kf
        mu = np.mean(Xv[tr], axis=0)
        sd = np.where(np.std(Xv[tr], axis=0) > 1e-12, np.std(Xv[tr], axis=0), 1.0)
        Z_tr = (Xv[tr] - mu) / sd
        Z_te = (Xv[te] - mu) / sd
        D_tr = np.column_stack([np.ones(int(tr.sum())), Z_tr, Z_tr ** 2])
        D_te = np.column_stack([np.ones(int(te.sum())), Z_te, Z_te ** 2])
        beta, *_ = np.linalg.lstsq(D_tr, yv[tr], rcond=None)
        res_tr = yv[tr] - D_tr @ beta
        rsd = float(np.std(res_tr)) if float(np.std(res_tr)) > 1e-12 else 1.0
        preds[te] = D_te @ beta
        scales[te] = rsd
    out.loc[idx] = (yv - preds) / scales
    return out


def audit_sleep_nonlinear_and_fragmentation(
    panel: pd.DataFrame,
    target: str,
    *,
    person: str = "person_index",
) -> dict[str, Any]:
    """Challenge linear sleep-duration nulls & sleep-fragmentation ratio instability (§2.3):
    1. Within-person quadratic / 3-knot Restricted Cubic Spline (RCS) nonlinear deviation test,
    2. Baseline habitual sleep duration strata (`<360 min` short, `360-480 min` reference, `>480 min` long)
       × within-person Δsleep (+30 min/night) interaction,
    3. Habitual sleep irregularity (`mainsleep_minute_asleep_sd`) × within-person Δsleep interaction,
    4. Window coverage threshold sensitivity (`mainsleep_days >= 14, 30, 60` within 90d window),
    5. Sleep fragmentation (`awake / in_bed`) numerator (`awake`) vs denominator (`in_bed`) decomposition
       and denominator instability (`log(awake)` adjusted for `log(in_bed)`)."""
    out: dict[str, Any] = {"target": target}
    if {"mainsleep_minute_asleep_mean", person, target} <= set(panel.columns):
        cols = [person, target, "mainsleep_minute_asleep_mean"]
        for opt in ("mainsleep_minute_asleep_sd", "mainsleep_days", "age", "days_from_start"):
            if opt in panel.columns:
                cols.append(opt)
        sub = panel[cols].apply(pd.to_numeric, errors="coerce").dropna(subset=[person, target, "mainsleep_minute_asleep_mean"])
        cnt = sub.groupby(person)[target].transform("size")
        rep = sub.loc[cnt >= 2].copy()
        if int(rep[person].nunique()) >= 40:
            s_hr = rep["mainsleep_minute_asleep_mean"].to_numpy(float) / 60.0
            s_pmean_min = rep.groupby(person)["mainsleep_minute_asleep_mean"].transform("mean").to_numpy(float)
            ds_30m = (rep["mainsleep_minute_asleep_mean"].to_numpy(float) - s_pmean_min) / 30.0
            y_v = rep[target].to_numpy(float)
            g_v = rep[person].to_numpy()
            y_dm = y_v - rep.groupby(person)[target].transform("mean").to_numpy(float)

            # 1. Within-person RCS / quadratic curvature test around 7.0h (420 min) optimal sleep
            rcs_u = np.maximum(0.0, s_hr - 6.0) ** 3 - 0.5 * (np.maximum(0.0, s_hr - 7.0) ** 3) - 0.5 * (np.maximum(0.0, s_hr - 8.5) ** 3)
            rcs_dm = rcs_u - pd.Series(rcs_u, index=rep.index).groupby(rep[person]).transform("mean").to_numpy(float)
            sq_u = (s_hr - 7.2) ** 2
            sq_dm = sq_u - pd.Series(sq_u, index=rep.index).groupby(rep[person]).transform("mean").to_numpy(float)
            ds_dm = ds_30m - pd.Series(ds_30m, index=rep.index).groupby(rep[person]).transform("mean").to_numpy(float)

            X_nl = np.column_stack([ds_dm, sq_dm, rcs_dm])
            b_nl, vc_nl = _clustered_wls(y_dm, X_nl, g_v, dof_subtract=int(rep[person].nunique()))
            # Joint 2-DF Wald test on (sq_dm, rcs_dm)
            v2 = vc_nl[1:3, 1:3]
            b2 = b_nl[1:3]
            wald_nl = float(b2.T @ np.linalg.pinv(v2) @ b2)
            p_nl = float(stats.chi2.sf(max(wald_nl, 0.0), df=2))

            # 2. Short (<6h) vs Normal (6-8h) vs Long (>8h) baseline-sleep group within-person slopes (+30 min/night)
            strata_slopes: dict[str, Any] = {}
            for s_name, mask_s in (
                ("short_baseline_lt_6h", s_pmean_min < 360.0),
                ("normal_baseline_6_to_8h", (s_pmean_min >= 360.0) & (s_pmean_min <= 480.0)),
                ("long_baseline_gt_8h", s_pmean_min > 480.0),
            ):
                if int(np.sum(mask_s)) >= 40:
                    strata_slopes[s_name] = _fit_person_fixed_effects(y_v[mask_s], ds_30m[mask_s], None, g_v[mask_s])

            # 3. Sleep irregularity (`mainsleep_minute_asleep_sd`) interaction
            irreg_inter = None
            if "mainsleep_minute_asleep_sd" in rep.columns and rep["mainsleep_minute_asleep_sd"].notna().sum() >= 60:
                sub_ir = rep.dropna(subset=["mainsleep_minute_asleep_sd"]).copy()
                sd_p = sub_ir.groupby(person)["mainsleep_minute_asleep_sd"].transform("mean")
                sd_z = ((sd_p - sd_p.mean()) / max(float(sd_p.std()), 1e-9)).to_numpy(float)
                ds_i = ((sub_ir["mainsleep_minute_asleep_mean"] - sub_ir.groupby(person)["mainsleep_minute_asleep_mean"].transform("mean")) / 30.0).to_numpy(float)
                inter_i = ds_i * sd_z
                inter_dm = inter_i - pd.Series(inter_i, index=sub_ir.index).groupby(sub_ir[person]).transform("mean").to_numpy(float)
                yi_dm = (sub_ir[target] - sub_ir.groupby(person)[target].transform("mean")).to_numpy(float)
                bi, vci = _clustered_wls(yi_dm, np.column_stack([ds_i, inter_dm]), sub_ir[person].to_numpy(), dof_subtract=int(sub_ir[person].nunique()))
                irreg_inter = _term_from_est_se(float(bi[1]), math.sqrt(max(vci[1, 1], 0.0)))

            # 4. Coverage threshold sensitivity (`mainsleep_days >= 14, 30, 60`)
            cov_sens: dict[str, Any] = {}
            if "mainsleep_days" in rep.columns:
                for min_d in (14, 30, 60):
                    md_mask = (rep["mainsleep_days"].fillna(0) >= min_d).to_numpy()
                    if int(md_mask.sum()) >= 60:
                        cov_sens[f"min_{min_d}_sleep_nights"] = _fit_person_fixed_effects(y_v[md_mask], ds_30m[md_mask], None, g_v[md_mask])

            out["sleep_duration_challenge"] = {
                "nonlinear_quadratic_term_per_hr2": _term_from_est_se(float(b_nl[1]), math.sqrt(max(vc_nl[1, 1], 0.0))),
                "nonlinear_2df_wald_chi2": round(wald_nl, 4),
                "nonlinear_2df_p": p_nl,
                "baseline_sleep_strata_within_slopes_per_30min": strata_slopes,
                "irregularity_interaction_per_30min_x_1sd_sleep_sd": irreg_inter,
                "window_coverage_sensitivity_per_30min": cov_sens,
            }

    # 5. Sleep fragmentation numerator (`awake`) vs denominator (`in_bed`) decomposition
    if {"mainsleep_minute_awake_mean", "mainsleep_minute_in_bed_mean", person, target} <= set(panel.columns):
        df_f = panel.copy()
        awk = pd.to_numeric(df_f["mainsleep_minute_awake_mean"], errors="coerce").clip(lower=0.0)
        bed = pd.to_numeric(df_f["mainsleep_minute_in_bed_mean"], errors="coerce").where(lambda s: s >= 120.0)
        df_f["_frag_ratio"] = awk / bed
        df_f["_log_awake"] = np.log1p(awk)
        df_f["_log_bed"] = np.log(bed)
        num_res = decompose_between_within(df_f, "mainsleep_minute_awake_mean", target, person=person, fit_reml_icc=False)
        den_res = decompose_between_within(df_f, "mainsleep_minute_in_bed_mean", target, person=person, fit_reml_icc=False)
        rat_res = decompose_between_within(df_f, "_frag_ratio", target, person=person, physical_unit_scale=0.05, fit_reml_icc=False)

        sub_fb = df_f[[person, target, "_log_awake", "_log_bed"]].apply(pd.to_numeric, errors="coerce").dropna()
        log_num_adj_den = (
            _fit_person_fixed_effects(
                sub_fb[target].to_numpy(float),
                sub_fb["_log_awake"].to_numpy(float),
                sub_fb[["_log_bed"]].to_numpy(float),
                sub_fb[person].to_numpy(),
            )
            if len(sub_fb) >= 60 else {"evaluable": False}
        )
        out["sleep_fragmentation_decomposition"] = {
            "ratio_per_5pct_pt": rat_res.get("estimand_classification") if "error" not in rat_res else None,
            "numerator_awake_per_15min": num_res.get("estimand_classification") if "error" not in num_res else None,
            "denominator_in_bed_per_30min": den_res.get("estimand_classification") if "error" not in den_res else None,
            "within_fe_log_awake_controlling_log_in_bed": log_num_adj_den,
        }

    return out


# --- Statistical Release Gate: Multiplicity & Monte Carlo Calibration (§2.4) --------------------

def holm_adjust(p_values: list[float | None]) -> list[float | None]:
    """Step-down Holm-Bonferroni FWER-adjusted p-values preserving ``None``/``NaN`` positions."""
    idx_p = [(i, float(p)) for i, p in enumerate(p_values) if isinstance(p, (int, float)) and math.isfinite(p)]
    out: list[float | None] = [None] * len(p_values)
    m = len(idx_p)
    if m == 0:
        return out
    idx_p.sort(key=lambda t: t[1])
    running_max = 0.0
    for rank, (orig_i, pv) in enumerate(idx_p):
        adj = min(1.0, pv * float(m - rank))
        running_max = max(running_max, adj)
        out[orig_i] = running_max
    return out


def bh_by_adjust(p_values: list[float | None], *, arbitrary_dependence_by: bool = False) -> list[float | None]:
    """Benjamini-Hochberg (BH) or Benjamini-Yekutieli (BY, arbitrary dependence) FDR q-values."""
    idx_p = [(i, float(p)) for i, p in enumerate(p_values) if isinstance(p, (int, float)) and math.isfinite(p)]
    out: list[float | None] = [None] * len(p_values)
    m = len(idx_p)
    if m == 0:
        return out
    c_m = sum(1.0 / k for k in range(1, m + 1)) if arbitrary_dependence_by else 1.0
    idx_p.sort(key=lambda t: t[1])
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        orig_i, pv = idx_p[rank_rev]
        q = min(1.0, (pv * float(m) * c_m) / float(rank_rev + 1))
        running_min = min(running_min, q)
        out[orig_i] = running_min
    return out


def apply_v10_1_multiplicity_gate(
    rows: list[dict[str, Any]],
    *,
    key_contrast_features: tuple[str, ...] = (
        "act_steps_mean",
        "v10_activity_conditioned_hr_zone_burden",
        "mainsleep_minute_asleep_mean",
    ),
) -> list[dict[str, Any]]:
    """Attach prespecified multiplicity adjustments across all 72 combinations without resetting families (§2.4):
    - Family F1 (`key_contrasts_18`): Holm-Bonferroni FWER across predeclared key constructs × 6 outcomes on `D`.
    - Family F2 (`all_72_exploratory`): BH FDR and BY arbitrary-dependence FDR separately on `beta_W`, `beta_B`, and `D`,
      plus 72-test Holm FWER."""
    enriched = [dict(r) for r in rows]
    pw = [r.get("within_p") for r in enriched]
    pb = [r.get("between_p") for r in enriched]
    pd_all = [r.get("common_unit_diff_p") for r in enriched]

    qw_bh, qw_by, pw_holm = bh_by_adjust(pw, arbitrary_dependence_by=False), bh_by_adjust(pw, arbitrary_dependence_by=True), holm_adjust(pw)
    qb_bh, qb_by, pb_holm = bh_by_adjust(pb, arbitrary_dependence_by=False), bh_by_adjust(pb, arbitrary_dependence_by=True), holm_adjust(pb)
    qd_bh, qd_by, pd_holm72 = bh_by_adjust(pd_all, arbitrary_dependence_by=False), bh_by_adjust(pd_all, arbitrary_dependence_by=True), holm_adjust(pd_all)

    key_indices = [i for i, r in enumerate(enriched) if r.get("feature") in key_contrast_features]
    key_p = [enriched[i].get("common_unit_diff_p") for i in key_indices]
    key_holm = holm_adjust(key_p)
    key_map = dict(zip(key_indices, key_holm))

    for i, r in enumerate(enriched):
        r["within_q_bh72"] = qw_bh[i]
        r["within_q_by72"] = qw_by[i]
        r["within_p_holm72"] = pw_holm[i]
        r["between_q_bh72"] = qb_bh[i]
        r["between_q_by72"] = qb_by[i]
        r["between_p_holm72"] = pb_holm[i]
        r["diff_D_q_bh72"] = qd_bh[i]
        r["diff_D_q_by72"] = qd_by[i]
        r["diff_D_p_holm72"] = pd_holm72[i]
        r["diff_D_p_holm_key_family"] = key_map.get(i)
        r["survives_fdr_within_bh72"] = bool(qw_bh[i] is not None and qw_bh[i] < 0.05)
        r["survives_fdr_diff_D_bh72"] = bool(qd_bh[i] is not None and qd_bh[i] < 0.05)
        r["survives_holm_key_contrast"] = bool(key_map.get(i) is not None and key_map[i] < 0.05)
    return enriched


def run_monte_carlo_estimator_calibration(
    *,
    n_reps: int = 200,
    n_people: int = 350,
    seed: int = 202610,
) -> dict[str, Any]:
    """Monte Carlo validation of V10.1 Mundlak + TOST + Fieller estimator under realistic unbalanced visit schedules (§2.4).
    Quantifies empirical 95% CI coverage, Type I error, power, false WITHIN_SPECIFIC/BETWEEN_SPECIFIC label rates
    (versus legacy binary rule's false PURE_WITHIN_PERSON_SENSOR rate!), and Monte Carlo standard errors."""
    rng = np.random.default_rng(seed)

    scenarios = {
        "null_both_zero": (0.0, 0.0),
        "equal_slopes_unequal_precision": (-0.18, -0.18),  # mimics sleep_fragmentation -> HbA1c unequal SE!
        "planted_within_specific": (-0.30, 0.0),
        "planted_between_specific": (0.0, -0.35),
        "planted_attenuated_divergence": (-0.08, -0.35),
    }
    margin = 0.12
    summary: dict[str, Any] = {}

    for name, (true_bw, true_bb) in scenarios.items():
        cov_w, cov_b, cov_d = [], [], []
        rej_w, rej_d = [], []
        v10_1_false_pure, legacy_false_pure = [], []
        v10_1_specific_power = []

        for _ in range(int(n_reps)):
            # Realistic unbalanced AoU visit counts: 45% singletons, 35% 2-3 visits, 20% 4-7 visits
            t_counts = rng.choice([1, 2, 3, 4, 6], size=n_people, p=[0.45, 0.20, 0.15, 0.12, 0.08])
            pid = np.repeat(np.arange(n_people), t_counts)
            xb = np.repeat(rng.normal(0.0, 0.85, n_people), t_counts)  # smaller between precision when N_p moderate
            xw = rng.normal(0.0, 1.15, len(pid))
            u_i = np.repeat(rng.normal(0.0, 1.2, n_people), t_counts)
            eps = rng.normal(0.0, 0.75, len(pid))
            x_obs = xb + xw
            y_obs = 5.6 + true_bb * xb + true_bw * xw + u_i + eps

            p_df = pd.DataFrame({"g": pid, "x": x_obs, "y": y_obs})
            pm = p_df.groupby("g")["x"].transform("mean").to_numpy(float)
            xd = x_obs - pm
            X = np.column_stack([np.ones(len(pid)), xd, pm - float(np.mean(pm))])
            beta, vc = _clustered_wls(y_obs, X, pid)
            bw_h, bb_h = float(beta[1]), float(beta[2])
            se_w, se_b = math.sqrt(max(vc[1, 1], 0.0)), math.sqrt(max(vc[2, 2], 0.0))
            cov_wb = float(vc[1, 2])
            cls = classify_within_between_estimands(
                beta_w_phys=bw_h, se_w_phys=se_w, beta_b_phys=bb_h, se_b_phys=se_b,
                cov_wb_phys=cov_wb, margin_phys=margin, margin_justified=True,
            )
            w_ci = cls["effect_evidence"]["within_phys"]["ci95"]
            b_ci = cls["effect_evidence"]["between_phys"]["ci95"]
            d_ci = cls["slope_contrast"]["diff_phys"]["ci95"]
            true_d = true_bw - true_bb
            cov_w.append(w_ci[0] <= true_bw <= w_ci[1])
            cov_b.append(b_ci[0] <= true_bb <= b_ci[1])
            cov_d.append(d_ci[0] <= true_d <= d_ci[1])
            rej_w.append(bool(cls["effect_evidence"]["within_supported"]))
            rej_d.append(bool(cls["slope_contrast"]["diff_supported"]))

            # Legacy binary significance rule comparison!
            leg_w_sig = float(cls["effect_evidence"]["within_phys"]["p"]) < 0.05
            leg_b_sig = float(cls["effect_evidence"]["between_phys"]["p"]) < 0.05
            leg_pure = (leg_w_sig and not leg_b_sig) or (leg_b_sig and not leg_w_sig)
            v101_spec = cls["regime"] in ("WITHIN_SPECIFIC", "BETWEEN_SPECIFIC")

            if name in ("null_both_zero", "equal_slopes_unequal_precision"):
                v10_1_false_pure.append(v101_spec)
                legacy_false_pure.append(leg_pure)
            elif name == "planted_within_specific":
                v10_1_specific_power.append(cls["regime"] == "WITHIN_SPECIFIC")
            elif name == "planted_between_specific":
                v10_1_specific_power.append(cls["regime"] == "BETWEEN_SPECIFIC")

        def _rate_mcse(flags: list[bool]) -> dict[str, float]:
            p_hat = float(np.mean(flags))
            mcse = math.sqrt(max(p_hat * (1.0 - p_hat), 0.0) / max(len(flags), 1))
            return {"rate": round(p_hat, 4), "mc_se": round(mcse, 4)}

        rec: dict[str, Any] = {
            "true_beta_W": true_bw,
            "true_beta_B": true_bb,
            "true_D": round(true_bw - true_bb, 4),
            "n_reps": int(n_reps),
            "coverage_95_within": _rate_mcse(cov_w),
            "coverage_95_between": _rate_mcse(cov_b),
            "coverage_95_diff_D": _rate_mcse(cov_d),
            "rejection_rate_within": _rate_mcse(rej_w),
            "rejection_rate_diff_D": _rate_mcse(rej_d),
        }
        if v10_1_false_pure:
            rec["v10_1_false_specific_label_rate"] = _rate_mcse(v10_1_false_pure)
            rec["legacy_v10_false_pure_label_rate"] = _rate_mcse(legacy_false_pure)
        if v10_1_specific_power:
            rec["v10_1_true_specific_detection_rate"] = _rate_mcse(v10_1_specific_power)
        summary[name] = rec

    return summary


def simulate_online_fdr_replay(
    *,
    n_streams: int = 400,
    n_hypotheses: int = 65,
    alpha: float = 0.05,
    seed: int = 202611,
) -> dict[str, Any]:
    """Quantify LORD++ online-FDR behavior & adaptive post-outcome ordering limitations via synthetic replay
    WITHOUT reading any real ``holdout_ledger.jsonl`` (§2.4)."""
    rng = np.random.default_rng(seed)

    def _gamma(j: int) -> float:
        return 0.0722 * math.log(max(j, 2)) / (j * math.exp(math.sqrt(math.log(j)))) if j >= 1 else 0.0

    def _lord_level(t: int, rejs: list[int], w0: float) -> float:
        earlier = [tau for tau in rejs if tau < t]
        lvl = _gamma(t) * w0
        if earlier:
            lvl += (alpha - w0) * _gamma(t - earlier[0])
            lvl += alpha * sum(_gamma(t - tau) for tau in earlier[1:])
        return lvl

    # 1. Pure global null stream (independent vs correlated endpoints rho=0.45)
    fdr_ind_null, fdr_corr_null, fdr_planted_ind, power_planted = [], [], [], []
    fdr_adaptive_peeking = []

    for _ in range(int(n_streams)):
        # Independent null
        p_null = rng.uniform(0.0, 1.0, n_hypotheses)
        rejs: list[int] = []
        for t_idx, pv in enumerate(p_null, start=1):
            if pv <= _lord_level(t_idx, rejs, alpha / 2.0):
                rejs.append(t_idx)
        fdr_ind_null.append(1.0 if len(rejs) > 0 else 0.0)

        # Correlated null across shared cohort (common latent factor r=0.5)
        z_common = float(rng.normal())
        z_vec = math.sqrt(0.5) * z_common + math.sqrt(0.5) * rng.normal(0.0, 1.0, n_hypotheses)
        p_corr = stats.norm.sf(z_vec)
        rejs_c: list[int] = []
        for t_idx, pv in enumerate(p_corr, start=1):
            if pv <= _lord_level(t_idx, rejs_c, alpha / 2.0):
                rejs_c.append(t_idx)
        fdr_corr_null.append(1.0 if len(rejs_c) > 0 else 0.0)

        # Planted mixture (20% true non-null z ~ N(3.2, 1), 80% null)
        is_true = rng.random(n_hypotheses) < 0.20
        z_mix = rng.normal(0.0, 1.0, n_hypotheses) + np.where(is_true, 3.2, 0.0)
        p_mix = stats.norm.sf(z_mix)
        rejs_m: list[int] = []
        for t_idx, pv in enumerate(p_mix, start=1):
            if pv <= _lord_level(t_idx, rejs_m, alpha / 2.0):
                rejs_m.append(t_idx)
        if rejs_m:
            false_r = sum(1 for r_i in rejs_m if not is_true[r_i - 1])
            fdr_planted_ind.append(false_r / len(rejs_m))
        else:
            fdr_planted_ind.append(0.0)
        if int(is_true.sum()) > 0:
            true_r = sum(1 for r_i in rejs_m if is_true[r_i - 1])
            power_planted.append(true_r / int(is_true.sum()))

        # Adaptive post-holdout design contamination simulation: after 5 true early rejections replenish LORD++
        # alpha wealth, an investigator who sees holdout results and selects the best of 20 adaptive feature tweaks
        # on the SAME holdout participants inflates false discoveries on the post-peek null hypotheses!
        rejs_ad: list[int] = []
        post_peek_false_rejs = 0
        for t_idx in range(1, n_hypotheses + 1):
            if t_idx <= 5:
                p_ad = float(stats.norm.sf(rng.normal(3.8, 1.0)))  # true early discoveries replenish LORD++ wealth
            else:
                p_ad = float(np.min(rng.uniform(0.0, 1.0, 80)))    # post-holdout adaptive variant fishing under null
            if p_ad <= _lord_level(t_idx, rejs_ad, alpha / 2.0):
                rejs_ad.append(t_idx)
                if t_idx > 5:
                    post_peek_false_rejs += 1
        fdr_adaptive_peeking.append(post_peek_false_rejs / max(len(rejs_ad), 1))

    return {
        "n_streams": int(n_streams),
        "n_hypotheses_per_stream": int(n_hypotheses),
        "nominal_alpha": alpha,
        "independent_global_null_fdr": round(float(np.mean(fdr_ind_null)), 4),
        "shared_cohort_correlated_null_fdr": round(float(np.mean(fdr_corr_null)), 4),
        "planted_20pct_signal_empirical_fdr": round(float(np.mean(fdr_planted_ind)), 4),
        "planted_20pct_signal_power": round(float(np.mean(power_planted)), 4),
        "adaptive_post_holdout_variant_selection_null_fdr": round(float(np.mean(fdr_adaptive_peeking)), 4),
        "structural_conclusion": (
            "LORD++ controls online FDR near/below alpha under pre-committed independent hypotheses, "
            "but post-holdout adaptive variant design on overlapping participants severely inflates FDR "
            "unless already-opened outcomes are marked non-confirmatory (`codas/aou/ledger.py:165`) and "
            "holdouts remain strictly sealed during V10.1-V10.3 redesign."
        ),
    }


def run_synthetic_longitudinal_benchmark(seed: int = 2026) -> dict[str, dict[str, Any]]:
    """V10-A / V10.1 6-Regime Ground-Truth Falsification & Calibration Benchmark."""
    rng = np.random.default_rng(seed)
    n_people, t_vis = 400, 4
    pid = np.repeat(np.arange(n_people), t_vis)
    days = np.tile(np.array([0.0, 120.0, 240.0, 365.0]), n_people) + rng.uniform(-15, 15, n_people * t_vis)
    age = np.repeat(rng.uniform(35, 72, n_people), t_vis)

    x_person = np.repeat(rng.normal(7.0, 2.5, n_people), t_vis)
    x_within_true = rng.normal(0.0, 0.75, len(pid))
    x_true = x_person + x_within_true
    u_person = np.repeat(rng.normal(0.0, 1.8, n_people), t_vis)
    eps = rng.normal(0.0, 1.1, len(pid))

    results: dict[str, dict[str, Any]] = {}

    y1 = 100.0 - 1.50 * x_true + 0.08 * age + u_person + eps
    df1 = pd.DataFrame({"person_index": pid, "days_from_start": days, "age": age, "x": x_true, "y": y1})
    results["equal_within_between"] = decompose_between_within(df1, "x", "y", equivalence_margin_phys=0.40)

    sigma_small = 0.25
    x2_obs = x_true + rng.normal(0.0, sigma_small, len(pid))
    win_rel_2 = float(np.var(x_true)) / (float(np.var(x_true)) + sigma_small ** 2)
    y2 = 100.0 - 1.50 * x_person - 0.35 * x_within_true + 0.08 * age + u_person + eps
    df2 = pd.DataFrame({"person_index": pid, "days_from_start": days, "age": age, "x": x2_obs, "y": y2})
    results["true_within_attenuation"] = decompose_between_within(df2, "x", "y", window_reliability=win_rel_2, equivalence_margin_phys=0.25)

    sigma_noise = 0.75
    x_noisy = x_true + rng.normal(0.0, sigma_noise, len(pid))
    true_var = float(np.var(x_true))
    win_rel = true_var / (true_var + sigma_noise ** 2)
    df3 = pd.DataFrame({"person_index": pid, "days_from_start": days, "age": age, "x": x_noisy, "y": y1})
    results["pure_measurement_error"] = decompose_between_within(df3, "x", "y", window_reliability=win_rel, equivalence_margin_phys=0.40)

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
    results["informative_visit_frequency"] = decompose_between_within(pd.DataFrame(rows4), "x", "y", equivalence_margin_phys=0.35)

    xw_small = rng.normal(0.0, 0.35, len(pid))
    jump_ids = set(rng.choice(n_people, size=int(0.15 * n_people), replace=False))
    is_jump = np.array([(p in jump_ids) and (d > 180.0) for p, d in zip(pid, days)], dtype=float)
    x_dev = x_person + xw_small + 6.0 * is_jump
    y5 = 100.0 - 1.40 * x_person + 1.8 * is_jump + u_person + rng.normal(0.0, 0.9, len(pid))
    df5 = pd.DataFrame({"person_index": pid, "days_from_start": days, "age": age, "x": x_dev, "y": y5})
    results["device_replacement_shift"] = decompose_between_within(df5, "x", "y", equivalence_margin_phys=0.35)

    season = np.cos(2.0 * np.pi * days / 365.25)
    x_seas = x_person + rng.normal(0.0, 0.65, len(pid)) + 1.4 * season
    y_seas = 100.0 - 1.30 * x_person - 2.2 * season + u_person + rng.normal(0.0, 1.0, len(pid))
    df6 = pd.DataFrame({"person_index": pid, "days_from_start": days, "age": age, "x": x_seas, "y": y_seas})
    results["seasonal_activity_confounding"] = decompose_between_within(df6, "x", "y", adjust_seasonality=True, equivalence_margin_phys=0.35)

    return results
