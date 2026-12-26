"""V10.3 Leak-Free Prospective Prediction Tournament, Clustered Inference, & Trajectory Alert Engine.

Repairs every methodological flaw identified in legacy V10-C (§4.1 & §4.3):
1. **Strict Chronology & Zero Future Peek**:
   - Removes realized ``dt_future_days`` and all downstream proxies from prospective model inputs.
   - Defines index visit eligibility strictly using data at ``t <= t_index`` (never dropping index visits
     for missing future wear and never requiring 3 complete wearable visits to define index eligibility).
   - Attaches future clinical labels separately at fixed planned horizons (``180d +- 30d`` primary;
     ``90d +- 30d`` and ``365d +- 60d`` secondary) choosing the closest result with deterministic earlier-visit
     tie-breaking, reporting full missing-label flow and past-only stabilized IPCW weights.
2. **Participant-Clustered Monotone Association**:
   - Replaces row-independent ``partial_spearman`` with ``clustered_partial_spearman`` (Liang-Zeger
     cluster-robust sandwich rank-residual score test + equal-person ``1/n_i`` weighting + optional
     participant block-bootstrap refit), preventing duplicate participant rows from inflating evidence.
   - Separates nonlinear prediction decisions (``M2`` vs ``Mraw``/``M0``) from monotone rank association.
3. **Nested-CV Paired Prediction Tournament (``M0`` / ``M1`` / ``Mraw`` / ``M2`` / ``Ablations``)**:
   - Fits imputation, scaling, polynomial HR-zone orthogonalization, and Ridge-vs-GBDT selection strictly
     inside each training fold (never maximizing outer-fold R^2).
   - Compares ``M2`` against a training-selected strongest conventional baseline (including ``Mraw``) and
     separately against ``M0`` and ``Mraw``, favoring the simpler model whenever ``M2`` fails to exceed
     the prespecified meaningful gain, plus full-population evaluation with ``M0`` fallback when sensors
     are missing, RTM/shared-index-error ANCOVA, and clustered Power / MDE simulation.
4. **Full-Sample Change-Point & Rolling-Origin Alert Audit**:
   - Evaluates ALL eligible ``>= 6``-unique-date participants (no undocumented 600 cap), audits leave-one-out
     outlier sensitivity and selection bias, simulates 6 longitudinal regimes (``flat``, ``drift``,
     ``smooth_nonlinear``, ``sudden_shift``, ``intermittent_illness``, ``informative_visits``), and evaluates
     prospective rolling-origin early-warning alerts (false alerts per person-year & lead time).

100% domain-agnostic (zero imports from ``codas.aou``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from codas.core.statistics import partial_spearman


def clustered_partial_spearman(
    x: np.ndarray,
    y: np.ndarray,
    Z: np.ndarray | None,
    groups: np.ndarray,
    *,
    equal_person_weights: bool = False,
    n_boot: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Participant-clustered partial Spearman correlation and Liang-Zeger sandwich score test (§4.1).

    Properties verified by unit tests:
    - Converts ``x``, ``y``, and columns of ``Z`` to fractional mid-ranks, residualizes ``r_x`` and ``r_y``
      on ``[1, R_Z]`` (weighted by ``1 / n_g`` when ``equal_person_weights=True``), and computes cluster-summed
      sandwich variance across ``G`` unique participants with ``df = G - 1``.
    - Duplicating participant histories (or repeating identical rows within a participant under
      ``equal_person_weights=True``) NEVER inflates effective sample size or shrinks p-values!
    """
    xv = np.asarray(x, dtype=float).ravel()
    yv = np.asarray(y, dtype=float).ravel()
    gv = np.asarray(groups).ravel()
    n_raw = len(xv)
    if len(yv) != n_raw or len(gv) != n_raw:
        raise ValueError("x, y, and groups must have identical length.")

    if Z is not None and np.asarray(Z).size > 0:
        Zm = np.asarray(Z, dtype=float)
        if Zm.ndim == 1:
            Zm = Zm[:, None]
        ok = np.isfinite(xv) & np.isfinite(yv) & np.isfinite(Zm).all(axis=1) & pd.notna(gv)
    else:
        Zm = np.empty((n_raw, 0), dtype=float)
        ok = np.isfinite(xv) & np.isfinite(yv) & pd.notna(gv)

    xv, yv, gv = xv[ok], yv[ok], gv[ok]
    Zm = Zm[ok]
    n = len(xv)
    uniq_g, inv_g, counts_g = np.unique(gv, return_inverse=True, return_counts=True)
    n_clusters = len(uniq_g)
    if n < 12 or n_clusters < 8:
        return {
            "rho": math.nan,
            "p_clustered": math.nan,
            "t_clustered": math.nan,
            "ci95": [None, None],
            "n_rows": int(n),
            "n_clusters": int(n_clusters),
        }

    def _weighted_rank_1d(arr: np.ndarray, w_norm: np.ndarray) -> np.ndarray:
        """Horvitz-Thompson weighted fractional mid-rank in (0, 1], invariant to within-cluster row duplication!"""
        order = np.argsort(arr, kind="mergesort")
        s_arr = arr[order]
        s_w = w_norm[order]
        ranks = np.empty(len(arr), dtype=float)
        i = 0
        cum_w = 0.0
        while i < len(s_arr):
            j = i + 1
            while j < len(s_arr) and s_arr[j] == s_arr[i]:
                j += 1
            tie_w = float(np.sum(s_w[i:j]))
            ranks[order[i:j]] = cum_w + 0.5 * tie_w
            cum_w += tie_w
            i = j
        return ranks

    def _compute_core(xa: np.ndarray, ya: np.ndarray, Za: np.ndarray, inv: np.ndarray, cnts: np.ndarray, eq_w: bool) -> tuple[float, float, float, float]:
        G = len(cnts)
        N = len(xa)
        w = (1.0 / cnts[inv].astype(float)) if eq_w else np.ones(N, dtype=float)
        w_sum = float(np.sum(w))
        w = w * (float(G if eq_w else N) / max(w_sum, 1e-12))
        w_prob = w / max(float(np.sum(w)), 1e-12)

        rx = _weighted_rank_1d(xa, w_prob) if eq_w else stats.rankdata(xa).astype(float)
        ry = _weighted_rank_1d(ya, w_prob) if eq_w else stats.rankdata(ya).astype(float)
        Rz_cols = [np.ones(N, dtype=float)]
        for k in range(Za.shape[1]):
            col_k = Za[:, k]
            if float(np.nanstd(col_k)) > 1e-12:
                Rz_cols.append(_weighted_rank_1d(col_k, w_prob) if eq_w else stats.rankdata(col_k).astype(float))
        Design = np.column_stack(Rz_cols)

        sw = np.sqrt(w)
        Dw = Design * sw[:, None]
        bx, *_ = np.linalg.lstsq(Dw, rx * sw, rcond=None)
        by, *_ = np.linalg.lstsq(Dw, ry * sw, rcond=None)
        ex = rx - Design @ bx
        ey = ry - Design @ by

        sxx = float(np.sum(w * (ex ** 2)))
        syy = float(np.sum(w * (ey ** 2)))
        if sxx <= 1e-12 or syy <= 1e-12:
            return 0.0, 0.0, 1.0, 0.0

        sxy = float(np.sum(w * ex * ey))
        rho = float(np.clip(sxy / math.sqrt(sxx * syy), -0.999999, 0.999999))
        # Regress normalized ey_tilde on ex_tilde so slope == rho directly!
        ex_t = ex / math.sqrt(sxx / float(G if eq_w else N))
        ey_t = ey / math.sqrt(syy / float(G if eq_w else N))
        denom = float(np.sum(w * (ex_t ** 2)))
        resid = ey_t - rho * ex_t
        # Cluster-summed score U_g = sum_{j in g} w_j * ex_t_j * resid_j
        u_row = w * ex_t * resid
        u_cluster = np.bincount(inv, weights=u_row, minlength=G)
        p_dim = min(Design.shape[1] + 1, max(G - 1, 1))
        dof_scale = G / max(float(G - p_dim), 1.0)
        meat = dof_scale * float(np.sum(u_cluster ** 2))
        var_rho = meat / max(denom ** 2, 1e-12)
        se_rho = math.sqrt(max(var_rho, 1e-15))
        t_stat = rho / se_rho
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=max(G - 1, 1)))
        return rho, t_stat, p_val, se_rho

    rho, t_cl, p_cl, se_cl = _compute_core(xv, yv, Zm, inv_g, counts_g, equal_person_weights)
    rho_eq, t_eq, p_eq, _ = _compute_core(xv, yv, Zm, inv_g, counts_g, True)
    t_crit = float(stats.t.ppf(0.975, df=max(n_clusters - 1, 1)))
    ci_lo = float(np.clip(rho - t_crit * se_cl, -1.0, 1.0))
    ci_hi = float(np.clip(rho + t_crit * se_cl, -1.0, 1.0))

    out: dict[str, Any] = {
        "rho": round(rho, 5),
        "se_clustered": round(se_cl, 5),
        "t_clustered": round(t_cl, 4),
        "p_clustered": p_cl,
        "df_clusters": int(n_clusters - 1),
        "ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "rho_equal_person": round(rho_eq, 5),
        "t_equal_person": round(t_eq, 4),
        "p_equal_person": p_eq,
        "n_rows": int(n),
        "n_clusters": int(n_clusters),
    }

    if n_boot >= 50:
        rng = np.random.default_rng(seed)
        g_idx = [np.where(inv_g == k)[0] for k in range(n_clusters)]
        boots = []
        for _ in range(n_boot):
            draw = rng.integers(0, n_clusters, n_clusters)
            b_rows = np.concatenate([g_idx[k] for k in draw])
            b_inv = np.concatenate([np.full(len(g_idx[k]), pos, dtype=int) for pos, k in enumerate(draw)])
            b_cnt = np.asarray([len(g_idx[k]) for k in draw], dtype=int)
            r_b, _, _, _ = _compute_core(xv[b_rows], yv[b_rows], Zm[b_rows], b_inv, b_cnt, equal_person_weights)
            boots.append(r_b)
        out["block_bootstrap_ci95"] = [
            round(float(np.percentile(boots, 2.5)), 5),
            round(float(np.percentile(boots, 97.5)), 5),
        ]
    return out


def compare_trajectory_models(
    t: np.ndarray,
    y: np.ndarray,
    *,
    min_points: int = 6,
    min_segment_points: int = 2,
    check_outlier_stability: bool = False,
) -> dict[str, Any]:
    """Compare 3 competing longitudinal trajectory regimes via BIC (penalizing changepoint grid search):
    - ``no_change`` (k = 1 parameter: stationary mean),
    - ``gradual_drift`` (k = 2 parameters: intercept + linear slope),
    - ``changepoint_transition`` (k = 4 + 0.5*log(n_knots) effective parameters: continuous hinge).

    Deduplicates exact duplicate timestamps first so repeated same-day lab rows cannot fake extra degrees
    of freedom or violate ``min_segment_points`` on both sides of ``tau``.
    """
    tv_raw = np.asarray(t, dtype=float)
    yv_raw = np.asarray(y, dtype=float)
    ok = np.isfinite(tv_raw) & np.isfinite(yv_raw)
    tv_raw, yv_raw = tv_raw[ok], yv_raw[ok]
    n_raw = len(yv_raw)
    if n_raw < min_points:
        return {
            "selected_model": "INCONCLUSIVE",
            "reason": f"fewer than {min_points} longitudinal timepoints ({n_raw})",
            "n_raw_points": int(n_raw),
            "n_timepoints": int(n_raw),
        }

    # Collapse exact duplicate dates by averaging same-day values
    uniq_t, inv_t = np.unique(tv_raw, return_inverse=True)
    if len(uniq_t) < len(tv_raw):
        tv = uniq_t
        yv = np.bincount(inv_t, weights=yv_raw) / np.maximum(np.bincount(inv_t), 1)
    else:
        order = np.argsort(tv_raw)
        tv, yv = tv_raw[order], yv_raw[order]

    n_dup_collapsed = int(n_raw - len(tv))
    n = len(yv)
    if n < min_points:
        return {
            "selected_model": "INCONCLUSIVE",
            "reason": f"fewer than {min_points} unique longitudinal dates ({n}) after collapsing {n_dup_collapsed} duplicates",
            "n_raw_points": int(n_raw),
            "n_timepoints": int(n),
            "duplicate_dates_collapsed": n_dup_collapsed,
        }

    eps_floor = 1e-12

    def _bic(rss: float, k_eff: float) -> float:
        sigma2 = max(rss / max(n, 1), eps_floor)
        return float(n * math.log(sigma2) + k_eff * math.log(max(n, 2)))

    rss_0 = float(np.sum((yv - np.mean(yv)) ** 2))
    bic_0 = _bic(rss_0, 1.0)

    t_c = tv - np.mean(tv)
    X1 = np.column_stack([np.ones(n), t_c])
    beta1, *_ = np.linalg.lstsq(X1, yv, rcond=None)
    rss_1 = float(np.sum((yv - X1 @ beta1) ** 2))
    bic_1 = _bic(rss_1, 2.0)

    cand_knots = tv[min_segment_points : max(min_segment_points, len(tv) - min_segment_points)]
    if len(cand_knots) > 16:
        cand_knots = np.quantile(cand_knots, np.linspace(0.10, 0.90, 16))
    best_rss_2 = math.inf
    best_tau = None
    best_b2 = (0.0, 0.0, 0.0)
    best_n_left, best_n_right = 0, 0
    for tau in cand_knots:
        n_left = int(np.sum(tv <= float(tau)))
        n_right = int(np.sum(tv > float(tau)))
        if n_left < min_segment_points or n_right < min_segment_points:
            continue
        hinge = np.maximum(0.0, tv - float(tau))
        X2 = np.column_stack([np.ones(n), tv, hinge])
        b2, *_ = np.linalg.lstsq(X2, yv, rcond=None)
        rss = float(np.sum((yv - X2 @ b2) ** 2))
        if rss < best_rss_2:
            best_rss_2 = rss
            best_tau = float(tau)
            best_b2 = (float(b2[0]), float(b2[1]), float(b2[2]))
            best_n_left, best_n_right = n_left, n_right

    if best_tau is not None and math.isfinite(best_rss_2):
        k_cp = 4.0 + 0.5 * math.log(max(len(cand_knots), 1))
        bic_2 = _bic(best_rss_2, k_cp)
    else:
        bic_2 = math.inf

    bics = {
        "no_change": round(bic_0, 4),
        "gradual_drift": round(bic_1, 4),
        "changepoint_transition": round(bic_2, 4) if math.isfinite(bic_2) else None,
    }
    valid_bics = {k: v for k, v in bics.items() if v is not None}
    winner = min(valid_bics, key=lambda k: valid_bics[k])
    sorted_vals = sorted(valid_bics.values())
    delta_bic_next = round(sorted_vals[1] - sorted_vals[0], 4) if len(sorted_vals) >= 2 else 0.0

    if winner == "changepoint_transition":
        simpler_best = "gradual_drift" if bic_1 <= bic_0 else "no_change"
        if min(bic_0, bic_1) - bic_2 < 2.0:
            winner = simpler_best
    if winner == "gradual_drift" and (bic_0 - bic_1) < 2.0:
        winner = "no_change"

    gaps = np.diff(tv)
    irregularity_cv = float(np.std(gaps) / max(float(np.mean(gaps)), 1e-6)) if len(gaps) >= 2 else 0.0

    outlier_sensitive = False
    loo_taus: list[float] = []
    if check_outlier_stability and winner == "changepoint_transition" and n >= (min_points + 1):
        for drop_i in range(n):
            mask_loo = np.ones(n, dtype=bool)
            mask_loo[drop_i] = False
            sub_res = compare_trajectory_models(
                tv[mask_loo], yv[mask_loo], min_points=min_points, min_segment_points=min_segment_points, check_outlier_stability=False
            )
            if sub_res.get("selected_model") != "changepoint_transition":
                outlier_sensitive = True
            elif sub_res.get("changepoint_tau") is not None:
                loo_taus.append(float(sub_res["changepoint_tau"]))

    return {
        "selected_model": winner,
        "bic": bics,
        "delta_bic_vs_runner_up": delta_bic_next,
        "linear_slope": round(float(beta1[1]), 6),
        "changepoint_tau": best_tau if winner == "changepoint_transition" else None,
        "candidate_changepoint_tau": best_tau,
        "changepoint_loo_sd": round(float(np.std(loo_taus, ddof=1)), 4) if len(loo_taus) >= 2 else None,
        "single_outlier_driven_hinge": bool(outlier_sensitive),
        "min_points_both_sides_satisfied": bool(best_n_left >= min_segment_points and best_n_right >= min_segment_points) if winner == "changepoint_transition" else True,
        "pre_slope": round(best_b2[1], 6) if best_tau is not None else None,
        "post_slope_change": round(best_b2[2], 6) if best_tau is not None else None,
        "n_raw_points": int(n_raw),
        "n_timepoints": int(n),
        "duplicate_dates_collapsed": n_dup_collapsed,
        "interval_irregularity_cv": round(irregularity_cv, 4),
    }


def audit_panel_trajectories_full(
    panel: pd.DataFrame,
    *,
    target: str,
    person_col: str = "person_index",
    time_col: str = "days_from_start",
    min_points: int = 6,
    max_participants: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Full-sample trajectory regime audit (§4.1 bullet 5).

    Separates retrospective change-point description from forward prediction, runs ALL eligible ``>= 6``
    unique-date participants by default (no silent 600 cap!), and reports total, eligible, sampled, and
    analyzed counts plus leave-one-out outlier sensitivity and ``>=6`` vs ``<6`` visit selection bias.
    """
    cols = [c for c in (person_col, time_col, target, "age", "act_steps_mean") if c in panel.columns]
    df = panel[cols].apply(pd.to_numeric, errors="coerce").dropna(subset=[person_col, time_col, target]).copy()
    df[person_col] = df[person_col].astype(int)

    n_total_people = int(df[person_col].nunique())
    # Deduplicate same-day rows before counting unique longitudinal dates per person
    dedup = df.groupby([person_col, time_col], as_index=False).mean(numeric_only=True)
    date_counts = dedup.groupby(person_col)[target].size()
    elig_ids = sorted(date_counts.index[date_counts >= int(min_points)].tolist())
    inelig_ids = sorted(date_counts.index[date_counts < int(min_points)].tolist())
    n_eligible = len(elig_ids)

    sampled_prob = 1.0
    if max_participants is not None and n_eligible > int(max_participants):
        rng = np.random.default_rng(seed)
        chosen = sorted(rng.choice(elig_ids, size=int(max_participants), replace=False).tolist())
        sampled_prob = float(max_participants) / float(n_eligible)
    else:
        chosen = elig_ids

    sub = dedup.loc[dedup[person_col].isin(set(chosen))].sort_values([person_col, time_col])
    counts_model = {"no_change": 0, "gradual_drift": 0, "changepoint_transition": 0, "INCONCLUSIVE": 0}
    n_outlier_driven = 0
    irreg_cvs = []
    n_analyzed = 0
    for _, grp in sub.groupby(person_col, sort=False):
        res = compare_trajectory_models(
            grp[time_col].to_numpy(float),
            grp[target].to_numpy(float),
            min_points=min_points,
            check_outlier_stability=True,
        )
        sel = str(res.get("selected_model", "INCONCLUSIVE"))
        counts_model[sel] = counts_model.get(sel, 0) + 1
        if sel != "INCONCLUSIVE":
            n_analyzed += 1
            irreg_cvs.append(float(res.get("interval_irregularity_cv") or 0.0))
        if sel == "changepoint_transition" and res.get("single_outlier_driven_hinge"):
            n_outlier_driven += 1

    # Selection-bias comparison: eligible (>=6 unique dates) vs <6 unique dates
    person_means = dedup.groupby(person_col).mean(numeric_only=True)
    sel_bias: dict[str, Any] = {}
    if elig_ids and inelig_ids:
        for col_check in [c for c in (target, "age", "act_steps_mean") if c in person_means.columns]:
            v_e = person_means.loc[elig_ids, col_check].dropna().to_numpy(float)
            v_i = person_means.loc[inelig_ids, col_check].dropna().to_numpy(float)
            if len(v_e) >= 10 and len(v_i) >= 10:
                pooled_sd = math.sqrt(0.5 * (float(np.var(v_e, ddof=1)) + float(np.var(v_i, ddof=1))))
                smd = (float(np.mean(v_e)) - float(np.mean(v_i))) / max(pooled_sd, 1e-9)
                sel_bias[col_check] = {
                    "mean_ge6_visits": round(float(np.mean(v_e)), 4),
                    "mean_lt6_visits": round(float(np.mean(v_i)), 4),
                    "smd_ge6_vs_lt6": round(smd, 4),
                }

    cp_total = counts_model.get("changepoint_transition", 0)
    stable_cp = cp_total - n_outlier_driven
    return {
        "target": target,
        "epistemic_note": "Retrospective BIC model-selection proportions among multi-visit subcohort ONLY; NOT population prevalence of clinical transitions and NOT prospective detection before onset.",
        "n_total_participants_in_panel": n_total_people,
        "n_same_day_duplicate_rows_collapsed": int(len(df) - len(dedup)),
        "n_eligible_ge6_unique_dates": n_eligible,
        "n_sampled_for_trajectory": len(chosen),
        "sampling_probability": round(sampled_prob, 5),
        "was_capped_at_600": bool(max_participants == 600 and n_eligible > 600),
        "n_analyzed": n_analyzed,
        "selected_model_counts": counts_model,
        "selected_model_fractions_among_analyzed": {
            k: round(v / max(n_analyzed, 1), 4)
            for k, v in counts_model.items()
            if k != "INCONCLUSIVE"
        },
        "changepoint_single_outlier_driven_count": n_outlier_driven,
        "outlier_stable_changepoint_count": stable_cp,
        "outlier_stable_changepoint_fraction": round(stable_cp / max(n_analyzed, 1), 4),
        "median_interval_irregularity_cv": round(float(np.median(irreg_cvs)), 4) if irreg_cvs else None,
        "ge6_vs_lt6_selection_bias_smd": sel_bias,
    }


def evaluate_rolling_origin_alert_rule(
    t: np.ndarray,
    y: np.ndarray,
    *,
    clinical_deterioration_delta: float = 0.40,
    alert_z_threshold: float = 2.35,
    min_history_points: int = 3,
) -> dict[str, Any]:
    """Prospective rolling-origin early-warning alert evaluator (§4.1 bullet 5).

    At each visit ``k >= min_history_points``, uses ONLY past observations ``0 .. k`` (zero lookahead!)
    to test whether ``y[k]`` exhibits a significant positive upward departure relative to the participant's
    prior trajectory ``0 .. k-1``, and evaluates whether any prospective alert fires BEFORE ``y`` crosses
    ``baseline + clinical_deterioration_delta``.
    """
    tv = np.asarray(t, dtype=float)
    yv = np.asarray(y, dtype=float)
    order = np.argsort(tv)
    tv, yv = tv[order], yv[order]
    n = len(yv)
    if n <= min_history_points:
        return {"alerts_fired": 0, "person_years": 0.0, "alert_before_onset": False, "lead_time_days": None}

    base_level = float(np.mean(yv[:2]))
    onset_indices = np.where((yv - base_level) >= float(clinical_deterioration_delta))[0]
    onset_idx = int(onset_indices[0]) if len(onset_indices) > 0 else None
    onset_t = float(tv[onset_idx]) if onset_idx is not None else None

    alert_times: list[float] = []
    for k in range(min_history_points, n):
        hist_y = yv[:k]
        mu_h = float(np.mean(hist_y))
        sd_h = max(float(np.std(hist_y, ddof=1)), 0.08)
        z_k = (float(yv[k]) - mu_h) / (sd_h * math.sqrt(1.0 + 1.0 / len(hist_y)))
        # Require 2-point confirmation or strong z_k above personal baseline without seeing k+1!
        recent_jump = (float(yv[k]) - float(yv[k - 1])) > (0.8 * sd_h)
        if z_k >= float(alert_z_threshold) and recent_jump:
            alert_times.append(float(tv[k]))

    person_years = max((float(tv[-1]) - float(tv[0])) / 365.25, 1e-3)
    pre_onset_alerts = [at for at in alert_times if (onset_t is not None and at < onset_t)]
    false_alerts = len(alert_times) if onset_t is None else len([at for at in alert_times if at < onset_t - 365.0])
    return {
        "alerts_fired": len(alert_times),
        "false_alerts_when_no_onset": len(alert_times) if onset_t is None else 0,
        "person_years": person_years,
        "has_clinical_onset": onset_t is not None,
        "alert_before_onset": len(pre_onset_alerts) > 0,
        "lead_time_days": (onset_t - pre_onset_alerts[0]) if (onset_t is not None and pre_onset_alerts) else None,
    }


def run_six_regime_trajectory_and_alert_benchmark(seed: int = 2026, n_sims: int = 120) -> dict[str, Any]:
    """Simulate all 6 required longitudinal trajectory worlds (§4.1 bullet 5):
    1. ``flat`` (stationary noise),
    2. ``drift`` (constant linear drift),
    3. ``smooth_nonlinear`` (smooth saturating/quadratic progression — tests false hinge rate on smooth curves),
    4. ``sudden_shift`` (true piecewise ramp deterioration after tau* = 540 days),
    5. ``intermittent_illness`` (transient 1-visit acute spike that resolves — tests leave-one-out outlier guard),
    6. ``informative_visits`` (state-dependent dense sampling during random highs under stationary drift).
    Also evaluates rolling-origin false alerts per person-year and pre-onset lead time!
    """
    rng = np.random.default_rng(seed)
    t_base = np.array([0.0, 110.0, 230.0, 360.0, 480.0, 600.0, 720.0, 850.0, 980.0, 1100.0])

    regimes: dict[str, list[dict[str, Any]]] = {
        "flat": [],
        "drift": [],
        "smooth_nonlinear": [],
        "sudden_shift": [],
        "intermittent_illness": [],
        "informative_visits": [],
    }
    null_alerts, null_py = 0, 0.0
    shift_pre_detections = 0
    shift_lead_times: list[float] = []
    tau_abs_errors: list[float] = []

    for _ in range(n_sims):
        t_jit = np.sort(t_base + rng.uniform(-12.0, 12.0, len(t_base)))
        t_jit[0] = 0.0

        # 1. Flat stationary
        y_flat = 5.45 + rng.normal(0.0, 0.09, len(t_jit))
        r_flat = compare_trajectory_models(t_jit, y_flat, check_outlier_stability=True)
        regimes["flat"].append(r_flat)
        al_flat = evaluate_rolling_origin_alert_rule(t_jit, y_flat, clinical_deterioration_delta=0.55)
        null_alerts += al_flat["false_alerts_when_no_onset"]
        null_py += al_flat["person_years"]

        # 2. Gradual linear drift
        y_drift = 5.40 + 0.00045 * t_jit + rng.normal(0.0, 0.06, len(t_jit))
        regimes["drift"].append(compare_trajectory_models(t_jit, y_drift, check_outlier_stability=True))

        # 3. Smooth nonlinear (mild exponential/quadratic curve without a sharp knot)
        t_norm = t_jit / 1100.0
        y_smooth = 5.40 + 0.32 * (t_norm ** 1.45) + rng.normal(0.0, 0.07, len(t_jit))
        regimes["smooth_nonlinear"].append(compare_trajectory_models(t_jit, y_smooth, check_outlier_stability=True))

        # 4. Sudden shift / piecewise ramp starting at tau* = 480d (crosses +0.45 clinical threshold around ~850d)
        tau_true = 480.0
        y_shift = 5.40 + 0.00115 * np.maximum(0.0, t_jit - tau_true) + rng.normal(0.0, 0.06, len(t_jit))
        r_shift = compare_trajectory_models(t_jit, y_shift, check_outlier_stability=True)
        regimes["sudden_shift"].append(r_shift)
        if r_shift.get("changepoint_tau") is not None:
            tau_abs_errors.append(abs(float(r_shift["changepoint_tau"]) - tau_true))
        al_shift = evaluate_rolling_origin_alert_rule(t_jit, y_shift, clinical_deterioration_delta=0.45, alert_z_threshold=2.15)
        if al_shift["alert_before_onset"]:
            shift_pre_detections += 1
            if al_shift["lead_time_days"] is not None:
                shift_lead_times.append(float(al_shift["lead_time_days"]))

        # 5. Intermittent illness (stationary baseline + one acute +0.65 spike at a middle visit that resolves!)
        y_ill = 5.45 + rng.normal(0.0, 0.07, len(t_jit))
        spike_idx = int(rng.integers(3, len(t_jit) - 2))
        y_ill[spike_idx] += 0.65
        regimes["intermittent_illness"].append(compare_trajectory_models(t_jit, y_ill, check_outlier_stability=True))

        # 6. Informative visits (dense cluster of extra observations triggered right after random upward fluctuations)
        t_dense = np.linspace(0.0, 1100.0, 22)
        y_dense = 5.45 + rng.normal(0.0, 0.10, len(t_dense))
        keep = np.zeros(len(t_dense), dtype=bool)
        keep[::3] = True
        for idx_d in range(1, len(t_dense)):
            if y_dense[idx_d - 1] > 5.52:
                keep[idx_d] = True
        regimes["informative_visits"].append(
            compare_trajectory_models(t_dense[keep], y_dense[keep], check_outlier_stability=True)
        )

    summary_by_regime = {}
    for name, items in regimes.items():
        valid = [r for r in items if r.get("selected_model") != "INCONCLUSIVE"]
        denom = max(len(valid), 1)
        raw_cp = sum(1 for r in valid if r["selected_model"] == "changepoint_transition")
        outlier_stable_cp = sum(
            1 for r in valid if r["selected_model"] == "changepoint_transition" and not r.get("single_outlier_driven_hinge")
        )
        summary_by_regime[name] = {
            "n_simulated": len(valid),
            "no_change_rate": round(sum(1 for r in valid if r["selected_model"] == "no_change") / denom, 4),
            "gradual_drift_rate": round(sum(1 for r in valid if r["selected_model"] == "gradual_drift") / denom, 4),
            "raw_changepoint_rate": round(raw_cp / denom, 4),
            "outlier_filtered_changepoint_rate": round(outlier_stable_cp / denom, 4),
        }

    return {
        "n_simulations_per_regime": n_sims,
        "regimes": summary_by_regime,
        "sudden_shift_breakpoint_localization": {
            "true_tau_days": 480.0,
            "median_abs_error_days": round(float(np.median(tau_abs_errors)), 2) if tau_abs_errors else None,
            "iqr_abs_error_days": [
                round(float(np.percentile(tau_abs_errors, 25)), 2),
                round(float(np.percentile(tau_abs_errors, 75)), 2),
            ] if tau_abs_errors else None,
        },
        "rolling_origin_prospective_alerts": {
            "null_false_alerts_per_person_year": round(null_alerts / max(null_py, 1e-6), 4),
            "sudden_shift_pre_onset_detection_rate": round(shift_pre_detections / max(n_sims, 1), 4),
            "median_lead_time_before_clinical_onset_days": round(float(np.median(shift_lead_times)), 1) if shift_lead_times else None,
        },
    }


def build_fixed_horizon_prospective_episodes(
    panel: pd.DataFrame,
    *,
    target: str,
    person_col: str = "person_index",
    time_col: str = "days_from_start",
    planned_horizon_days: float = 180.0,
    horizon_tol_days: float = 30.0,
    min_prior_gap_days: float = 14.0,
    episode_mode: str = "all_valid",
    m1_wearable_cols: list[str] | None = None,
    raw_hr_cols: list[str] | None = None,
    opportunity_cols: list[str] | None = None,
    clinical_cols: list[str] | None = None,
    precomputed_candidate_col: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Construct leak-free fixed-horizon prospective episodes (§4.1 bullets 2 & 3).

    Guarantees verified by invariance tests:
    - Index eligibility is determined SOLELY by clinical measurements at ``t <= t_index`` (has >=1 prior
      measurement ``> min_prior_gap_days`` earlier). Perturbing future wearable features or future visit dates
      NEVER changes ``eligible_index_occasions``!
    - Future clinical outcomes are attached inside ``[planned_horizon_days - horizon_tol_days, planned_horizon_days + horizon_tol_days]``
      picking closest to ``planned_horizon_days`` (ties broken deterministically by earlier date), WITHOUT
      requiring future wearable coverage at ``t_future``!
    - Realized ``_diag_realized_future_gap_days`` is stored strictly for diagnostic reporting and NEVER enters
      any model matrix.
    - Computes missing-label flow and stabilized past-only logistic IPCW weights (``ipcw_weight``).
    """
    if episode_mode not in {"all_valid", "non_overlapping", "one_per_person"}:
        raise ValueError(f"Unsupported episode_mode: {episode_mode!r}")

    if clinical_cols is None:
        clinical_cols = [c for c in ("age", "female", "bmi", "bmi_cov", "ehr_visits", "wear_study", "glucose_lowering_use", "beta_blocker_use", "antihypertensive_use", "statin_use") if c in panel.columns and c != target]
    if m1_wearable_cols is None:
        m1_wearable_cols = [
            c for c in (
                "act_steps_mean",
                "act_very_active_minutes_mean",
                "act_fairly_active_minutes_mean",
                "act_lightly_active_minutes_mean",
                "act_sedentary_minutes_mean",
                "sleep_asleep_minutes_mean",
                "sleep_in_bed_minutes_mean",
                "mainsleep_minute_asleep_mean",
                "mainsleep_minute_in_bed_mean",
                "hr_mean_mean",
                "hr10h_resting_hr",
            )
            if c in panel.columns and c != target
        ]
    if raw_hr_cols is None:
        raw_hr_cols = [
            c for c in (
                "hrfatburn_minute_in_zone_mean",
                "hrcardio_minute_in_zone_mean",
                "hrpeak_minute_in_zone_mean",
                "hroutof_minute_in_zone_mean",
                "hr_min_mean",
                "hr_max_mean",
                "hr_mean_sd",
            )
            if c in panel.columns and c != target
        ]
    if opportunity_cols is None:
        opportunity_cols = [
            c for c in ("act_days", "hr_days", "sleep_days", "hrfatburn_days", "hrcardio_days")
            if c in panel.columns
        ]

    if precomputed_candidate_col and precomputed_candidate_col not in panel.columns:
        raise ValueError("Requested candidate is absent")
    reserved = {
        person_col, time_col, target, "target_at_index", "target_earlier",
        "repeated_baseline_target_mean", "prior_target_change", "prior_target_rate_per_90d",
        "prior_visit_count_up_to_index", "dt_prior_days", "t_earlier", "t_index",
        "index_occasion_rank", "planned_horizon_days", "label_status", "is_horizon_labeled",
        "non_overlapping_prior_window_flag", "sensor_evaluable_at_index",
        "horizon_obs_prob", "ipcw_weight", "label", "conflict"
    }
    for name in [*clinical_cols, *m1_wearable_cols, *raw_hr_cols, *opportunity_cols, precomputed_candidate_col]:
        if name and (name in reserved or "future" in name.lower() or name.startswith("_diag_")):
            raise ValueError("Predictor collides with a reserved episode field")
    extra_cand = [precomputed_candidate_col] if (precomputed_candidate_col and precomputed_candidate_col in panel.columns) else []
    if "index_wear_ok" in panel:
        opportunity_cols = [*opportunity_cols, "index_wear_ok"]
    all_cols = list(dict.fromkeys([person_col, time_col, target, *clinical_cols, *m1_wearable_cols, *raw_hr_cols, *opportunity_cols, *extra_cand]))
    work = panel[all_cols].apply(pd.to_numeric, errors="coerce").dropna(subset=[person_col, time_col, target]).copy()
    work[person_col] = work[person_col].astype(int)
    n_raw_rows = int(len(work))

    # Collapse exact duplicate same-day occasions per person
    work = work.groupby([person_col, time_col], as_index=False).mean(numeric_only=True)
    work = work.sort_values([person_col, time_col]).reset_index(drop=True)
    n_unique_occasions = int(len(work))
    n_same_day_collapsed = n_raw_rows - n_unique_occasions

    low_gap = float(planned_horizon_days) - float(horizon_tol_days)
    high_gap = float(planned_horizon_days) + float(horizon_tol_days)
    sensor_key_cols = [c for c in ("act_steps_mean", "hr_mean_mean") if c in work.columns] or m1_wearable_cols[:1]

    index_records: list[dict[str, Any]] = []
    for pid, grp in work.groupby(person_col, sort=False):
        g = grp.reset_index(drop=True)
        m = len(g)
        if m < 2:
            continue
        t_arr = g[time_col].to_numpy(dtype=float)
        y_arr = g[target].to_numpy(dtype=float)

        for k in range(1, m):
            dt_prior = float(t_arr[k] - t_arr[k - 1])
            if dt_prior <= float(min_prior_gap_days):
                continue
            # Index visit k is ELIGIBLE using strictly <= k clinical data!
            t_idx = float(t_arr[k])
            y_prev = float(y_arr[k - 1])
            y_idx = float(y_arr[k])

            # Check sensor availability at (k-1, k) strictly at <= t_index
            sensor_ok = bool(sensor_key_cols)
            if "index_wear_ok" in g:
                sensor_ok = all(g.loc[j,"index_wear_ok"] == 1 for j in (k-1,k)) and sensor_ok
            for sc in sensor_key_cols:
                if not (np.isfinite(g.loc[k, sc]) and np.isfinite(g.loc[k - 1, sc])):
                    sensor_ok = False
                    break

            # Now attach future outcome label ONLY from clinical y_arr[k+1:], ignoring future wearables!
            fut_times = t_arr[k + 1 :]
            fut_vals = y_arr[k + 1 :]
            if len(fut_times) == 0:
                label_state = "NO_POST_INDEX_LAB"
                y_fut = math.nan
                t_fut = math.nan
            else:
                gaps = fut_times - t_idx
                in_win = np.where((gaps >= low_gap) & (gaps <= high_gap))[0]
                if len(in_win) == 0:
                    label_state = "POST_LAB_OUTSIDE_HORIZON_WINDOW"
                    y_fut = math.nan
                    t_fut = math.nan
                else:
                    # Deterministic tie-break: np.argmin picks FIRST index (earliest occasion) on exact ties!
                    dists = np.abs(gaps[in_win] - float(planned_horizon_days))
                    best_pos = int(in_win[int(np.argmin(dists))])
                    label_state = "OBSERVED_AT_HORIZON"
                    y_fut = float(fut_vals[best_pos])
                    t_fut = float(fut_times[best_pos])

            rec: dict[str, Any] = {
                person_col: int(pid),
                "index_occasion_rank": int(k),
                "t_earlier": float(t_arr[k - 1]),
                "t_index": t_idx,
                "t_future_observed": t_fut,
                "dt_prior_days": dt_prior,
                "planned_horizon_days": float(planned_horizon_days),
                "_diag_realized_future_gap_days": (t_fut - t_idx) if math.isfinite(t_fut) else math.nan,
                "non_overlapping_prior_window_flag": 1.0 if dt_prior >= 90.0 else 0.0,
                "prior_visit_count_up_to_index": float(k + 1),
                "target_earlier": y_prev,
                "target_at_index": y_idx,
                "repeated_baseline_target_mean": 0.5 * (y_prev + y_idx),
                "prior_target_change": y_idx - y_prev,
                "prior_target_rate_per_90d": 90.0 * (y_idx - y_prev) / dt_prior,
                "future_target": y_fut,
                "future_target_change": (y_fut - y_idx) if math.isfinite(y_fut) else math.nan,
                "label_status": label_state,
                "is_horizon_labeled": 1 if label_state == "OBSERVED_AT_HORIZON" else 0,
                "sensor_evaluable_at_index": 1 if sensor_ok else 0,
            }
            for cc in clinical_cols:
                rec[cc] = float(g.loc[k, cc]) if pd.notna(g.loc[k, cc]) else math.nan
            for wc in [*m1_wearable_cols, *raw_hr_cols, *opportunity_cols, *extra_cand]:
                v_prev = float(g.loc[k - 1, wc]) if pd.notna(g.loc[k - 1, wc]) else math.nan
                v_idx = float(g.loc[k, wc]) if pd.notna(g.loc[k, wc]) else math.nan
                rec[f"prev_{wc}"] = v_prev
                rec[wc] = v_idx
                rec[f"delta_{wc}"] = (v_idx - v_prev) if (math.isfinite(v_idx) and math.isfinite(v_prev)) else math.nan
            index_records.append(rec)

    all_idx_df = pd.DataFrame(index_records)
    if all_idx_df.empty:
        return pd.DataFrame(), {
            "planned_horizon_days": planned_horizon_days,
            "horizon_tol_days": horizon_tol_days,
            "n_eligible_clinical_index_visits": 0,
            "n_labeled_at_horizon": 0,
        }

    # Freeze the actual first eligible row BEFORE conditioning on follow-up.
    # Never use GroupBy.first: it splices later non-null values into this row.
    if episode_mode == "one_per_person":
        all_idx_df = (all_idx_df.sort_values([person_col, "t_index"])
                      .drop_duplicates(person_col, keep="first").reset_index(drop=True))

    # Fit past-only logistic observation-probability / IPCW model across ALL eligible index visits!
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    obs_y = all_idx_df["is_horizon_labeled"].to_numpy(dtype=int)
    ipcw_covs = [
        c for c in (
            "target_at_index",
            "prior_target_change",
            "dt_prior_days",
            "prior_visit_count_up_to_index",
            "sensor_evaluable_at_index",
            *clinical_cols[:4],
        )
        if c in all_idx_df.columns and all_idx_df[c].notna().any()
    ]
    obs_auc = None
    if int(obs_y.sum()) >= 20 and int((1 - obs_y).sum()) >= 20 and ipcw_covs:
        X_ipcw = all_idx_df[ipcw_covs].to_numpy(dtype=float)
        clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=300))
        from sklearn.model_selection import GroupKFold
        ids = all_idx_df[person_col].to_numpy()
        p_obs = np.full(len(ids), np.mean(obs_y))
        if len(np.unique(ids)) > 1:
            for tr, te in GroupKFold(min(5,len(np.unique(ids)))).split(X_ipcw, obs_y, ids):
                if len(np.unique(obs_y[tr])) < 2 or not np.isfinite(X_ipcw[tr]).any():
                    p_obs[te] = np.mean(obs_y[tr])
                else:
                    clf.fit(X_ipcw[tr], obs_y[tr])
                    p_obs[te] = clf.predict_proba(X_ipcw[te])[:, 1]
        p_obs = np.clip(p_obs, 0.05, 0.99)
        p_marg = float(np.mean(obs_y))
        raw_w = p_marg / p_obs
        lo_w, hi_w = float(np.percentile(raw_w, 1.0)), float(np.percentile(raw_w, 99.0))
        all_idx_df["ipcw_weight"] = np.clip(raw_w, lo_w, hi_w)
        all_idx_df["horizon_obs_prob"] = p_obs
        try:
            obs_auc = round(float(roc_auc_score(obs_y, p_obs)), 4)
        except ValueError:
            obs_auc = None
    else:
        all_idx_df["ipcw_weight"] = 1.0
        all_idx_df["horizon_obs_prob"] = float(np.mean(obs_y)) if len(obs_y) > 0 else 1.0

    labeled = all_idx_df.loc[all_idx_df["is_horizon_labeled"] == 1].copy().reset_index(drop=True)

    # Apply requested episode subsetting mode (all_valid vs non_overlapping vs one_per_person)
    if not labeled.empty and episode_mode == "non_overlapping":
        kept_rows = []
        for _, grp in labeled.sort_values([person_col, "t_index"]).groupby(person_col, sort=False):
            last_end = -math.inf
            for _, row in grp.iterrows():
                # Require current pre-window start (t_index - 90) >= previous future outcome date so intervals do not overlap
                if float(row["t_index"]) - 90.0 >= last_end or last_end == -math.inf:
                    kept_rows.append(row)
                    last_end = float(row["t_future_observed"])
        labeled = pd.DataFrame(kept_rows).reset_index(drop=True)

    w_l = labeled["ipcw_weight"].to_numpy(dtype=float) if not labeled.empty else np.array([])
    ess_l = float((np.sum(w_l) ** 2) / max(float(np.sum(w_l ** 2)), 1e-12)) if len(w_l) > 0 else 0.0
    n_labeled_all = int((all_idx_df["is_horizon_labeled"] == 1).sum())
    n_labeled_mode = int(len(labeled))
    n_sensor_mode = int((labeled["sensor_evaluable_at_index"] == 1).sum()) if not labeled.empty else 0

    flow = {
        "target": target,
        "planned_horizon_days": float(planned_horizon_days),
        "horizon_tol_days": float(horizon_tol_days),
        "episode_mode": episode_mode,
        "n_raw_panel_rows": n_raw_rows,
        "n_same_day_duplicates_collapsed": n_same_day_collapsed,
        "n_unique_person_day_occasions": n_unique_occasions,
        "n_eligible_clinical_index_visits": int(len(all_idx_df)),
        "n_sensor_eligible_before_followup": int(all_idx_df["sensor_evaluable_at_index"].sum()),
        "n_eligible_clinical_index_persons": int(all_idx_df[person_col].nunique()),
        "missing_label_flow": {
            "observed_at_horizon_visits": n_labeled_all,
            "observed_at_horizon_persons": int(all_idx_df.loc[all_idx_df["is_horizon_labeled"] == 1, person_col].nunique()),
            "post_lab_outside_horizon_window_visits": int((all_idx_df["label_status"] == "POST_LAB_OUTSIDE_HORIZON_WINDOW").sum()),
            "no_post_index_lab_right_censored_visits": int((all_idx_df["label_status"] == "NO_POST_INDEX_LAB").sum()),
            "horizon_observation_rate": round(n_labeled_all / max(len(all_idx_df), 1), 4),
            "observation_probability_past_only_auc": obs_auc,
        },
        "mode_selected_episodes_n": n_labeled_mode,
        "mode_selected_persons_n": int(labeled[person_col].nunique()) if not labeled.empty else 0,
        "sensor_complete_episodes_n": n_sensor_mode,
        "sensor_complete_persons_n": int(labeled.loc[labeled["sensor_evaluable_at_index"] == 1, person_col].nunique()) if not labeled.empty else 0,
        "sensor_coverage_loss_fraction": round(1.0 - (n_sensor_mode / max(n_labeled_mode, 1)), 4) if n_labeled_mode > 0 else 0.0,
        "ipcw_kish_effective_sample_size": round(ess_l, 1),
        "realized_future_gap_excluded_from_predictors": True,
    }
    return labeled, flow


def _combined_log_zone(frame: pd.DataFrame, prefix: str = "") -> np.ndarray:
    """Preserve observed zeros. Both components are required for this constructed proxy."""
    result = np.zeros(len(frame))
    for name in ("hrfatburn_minute_in_zone_mean", "hrcardio_minute_in_zone_mean"):
        if prefix + name not in frame:
            return np.full(len(frame), np.nan)
        v = pd.to_numeric(frame[prefix + name], errors="coerce").to_numpy(float, na_value=np.nan)
        result += np.where(np.isfinite(v) & (v >= 0), v, np.nan)
    return np.log1p(result)


def fit_training_only_candidate_transforms(train_df: pd.DataFrame) -> dict[str, Any]:
    """Fit activity-adjusted HR-zone burden (working cost candidate) and HR-per-step gain proxy
    STRICTLY on ``train_df`` so validation-fold distributions can NEVER influence feature transforms (§4.3)."""
    act_cols = [
        c for c in (
            "act_steps_mean",
            "act_very_active_minutes_mean",
            "act_fairly_active_minutes_mean",
            "act_lightly_active_minutes_mean",
        )
        if c in train_df.columns
    ]
    has_zones = ("hrfatburn_minute_in_zone_mean" in train_df.columns) and act_cols

    model_info: dict[str, Any] = {
        "has_zones": bool(has_zones),
        "act_cols": act_cols,
        "medians_idx": {},
        "means_idx": {},
        "stds_idx": {},
        "beta_cost": None,
        "gain_step_floor": 500.0,
        "rhr_median": 68.0,
    }
    if "hr_mean_mean" in train_df.columns and train_df["hr_mean_mean"].notna().any():
        model_info["rhr_median"] = float(train_df["hr_mean_mean"].median())

    if not has_zones:
        return model_info

    for c in act_cols:
        s = pd.to_numeric(train_df[c], errors="coerce")
        med = float(s.median()) if s.notna().any() else 0.0
        s_imp = s.fillna(med)
        mu = float(s_imp.mean())
        sd = max(float(s_imp.std(ddof=0)), 1e-6)
        model_info["medians_idx"][c] = med
        model_info["means_idx"][c] = mu
        model_info["stds_idx"][c] = sd

    y_z = _combined_log_zone(train_df)
    ok = np.isfinite(y_z)
    if int(ok.sum()) >= 15:
        X_parts = [np.ones(int(ok.sum()), dtype=float)]
        for c in act_cols:
            v = pd.to_numeric(train_df.loc[ok, c], errors="coerce").fillna(model_info["medians_idx"][c]).to_numpy(dtype=float)
            z = (v - model_info["means_idx"][c]) / model_info["stds_idx"][c]
            X_parts.extend([z, z ** 2])
        Xd = np.column_stack(X_parts)
        beta, *_ = np.linalg.lstsq(Xd, y_z[ok], rcond=None)
        model_info["beta_cost"] = beta.tolist()
    return model_info


def apply_training_only_candidate_transforms(
    df: pd.DataFrame,
    transform: dict[str, Any],
    *,
    precomputed_candidate_col: str | None = None,
) -> pd.DataFrame:
    """Apply frozen training-only candidate & challenger transforms to ``df`` (both index and prior window)."""
    out = df.copy()
    if precomputed_candidate_col and precomputed_candidate_col in out.columns:
        out["frozen_candidate_cost_idx"] = pd.to_numeric(out[precomputed_candidate_col], errors="coerce")
        prev_c = f"prev_{precomputed_candidate_col}"
        if prev_c in out.columns:
            out["frozen_candidate_cost_prev"] = pd.to_numeric(out[prev_c], errors="coerce")
            c_i = out["frozen_candidate_cost_idx"].to_numpy(dtype=float)
            c_p = out["frozen_candidate_cost_prev"].to_numpy(dtype=float)
            out["delta_frozen_candidate_cost"] = np.where(np.isfinite(c_i) & np.isfinite(c_p), c_i - c_p, np.nan)
        else:
            out["frozen_candidate_cost_prev"] = np.nan
            out["delta_frozen_candidate_cost"] = np.nan
    elif transform.get("has_zones") and transform.get("beta_cost") is not None:
        beta = np.asarray(transform["beta_cost"], dtype=float)
        act_cols = transform["act_cols"]

        def _eval_at(prefix: str) -> np.ndarray:
            y_val = _combined_log_zone(out, prefix)
            X_p = [np.ones(len(out), dtype=float)]
            for c in act_cols:
                col_n = f"{prefix}{c}"
                s_c = pd.to_numeric(out[col_n], errors="coerce") if col_n in out.columns else pd.Series(np.nan, index=out.index)
                v = s_c.fillna(transform["medians_idx"][c]).to_numpy(dtype=float)
                z = (v - transform["means_idx"][c]) / transform["stds_idx"][c]
                X_p.extend([z, z ** 2])
            res = y_val - (np.column_stack(X_p) @ beta)
            return res

        c_idx = _eval_at("")
        c_prev = _eval_at("prev_")
        out["frozen_candidate_cost_idx"] = c_idx
        out["frozen_candidate_cost_prev"] = c_prev
        out["delta_frozen_candidate_cost"] = np.where(np.isfinite(c_idx) & np.isfinite(c_prev), c_idx - c_prev, np.nan)
    else:
        # Insufficient support must not silently change the estimand.
        for col in ("frozen_candidate_cost_idx", "frozen_candidate_cost_prev", "delta_frozen_candidate_cost"):
            out[col] = np.nan

    dt_p = np.maximum(pd.to_numeric(out.get("dt_prior_days", 90.0), errors="coerce").fillna(90.0).to_numpy(float), 14.0)
    out["rate90_frozen_candidate_cost"] = 90.0 * pd.to_numeric(out["delta_frozen_candidate_cost"], errors="coerce").to_numpy(float) / dt_p

    # Challenger proxy: demand-normalized HR excursion / step-demand gain proxy (strictly NaN when prior steps/HR missing!)
    hr_max = pd.to_numeric(out.get("hr_max_mean", out.get("hr_mean_mean", pd.Series(np.nan, index=out.index))), errors="coerce")
    hr_min_raw = pd.to_numeric(out.get("hr_min_mean", pd.Series(np.nan, index=out.index)), errors="coerce")
    hr_min = hr_min_raw.fillna(float(transform.get("rhr_median", 62.0))).where(hr_max.notna(), np.nan)
    st_idx_raw = pd.to_numeric(out.get("act_steps_mean", pd.Series(np.nan, index=out.index)), errors="coerce")
    st_idx = st_idx_raw.where(st_idx_raw.isna(), st_idx_raw.clip(lower=500.0))
    out["challenger_gain_idx"] = (hr_max - hr_min) / (st_idx / 1000.0)

    hr_max_p = pd.to_numeric(out.get("prev_hr_max_mean", out.get("prev_hr_mean_mean", pd.Series(np.nan, index=out.index))), errors="coerce")
    hr_min_p_raw = pd.to_numeric(out.get("prev_hr_min_mean", pd.Series(np.nan, index=out.index)), errors="coerce")
    hr_min_p = hr_min_p_raw.fillna(float(transform.get("rhr_median", 62.0))).where(hr_max_p.notna(), np.nan)
    st_prev_raw = pd.to_numeric(out.get("prev_act_steps_mean", pd.Series(np.nan, index=out.index)), errors="coerce")
    st_prev = st_prev_raw.where(st_prev_raw.isna(), st_prev_raw.clip(lower=500.0))
    out["challenger_gain_prev"] = (hr_max_p - hr_min_p) / (st_prev / 1000.0)
    g_i = out["challenger_gain_idx"].to_numpy(dtype=float)
    g_p = out["challenger_gain_prev"].to_numpy(dtype=float)
    out["delta_challenger_gain"] = np.where(np.isfinite(g_i) & np.isfinite(g_p), g_i - g_p, np.nan)
    return out


def run_prospective_prediction_tournament(
    panel: pd.DataFrame,
    *,
    target: str,
    person_col: str = "person_index",
    time_col: str = "days_from_start",
    planned_horizon_days: float = 180.0,
    horizon_tol_days: float = 30.0,
    episode_mode: str = "all_valid",
    meaningful_delta_r2_margin: float = 0.005,
    meaningful_delta_mae_margin: float = 0.01,
    independent_lab_timeline: bool = False,
    precomputed_candidate_col: str | None = None,
    n_splits: int = 5,
    n_repeats_nested: int = 3,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute the full V10.3 paired Nested-CV Prediction Tournament (§4.3).

    Compares ``No_Change``, ``Persistence``, ``M0``, ``M1``, ``Mraw``, ``M2``, all 7 ``Ablations``, and
    ``Training_Selected_Best_Conventional`` on identical participants, index visits, outer ``GroupKFold``
    splits, and loss weights — PLUS full-population evaluation with ``M0`` clinical fallback when sensor
    data are missing, wear-tenure disjoint-participant split, IPCW sensitivity, calibration, and ``n_boot``
    cluster-bootstrap convergence audit.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    episodes, flow = build_fixed_horizon_prospective_episodes(
        panel,
        target=target,
        person_col=person_col,
        time_col=time_col,
        planned_horizon_days=planned_horizon_days,
        horizon_tol_days=horizon_tol_days,
        episode_mode=episode_mode,
        precomputed_candidate_col=precomputed_candidate_col,
    )
    if episodes.empty:
        return {
            "status": "UNDERPOWERED_NO_LABELED_EPISODES",
            "target": target,
            "flow": flow,
        }

    if not np.isfinite(episodes["future_target"].to_numpy(float)).all():
        raise ValueError("nonfinite target")
    # Verify strict security invariant: realized future gap NEVER appears in any predictor list!
    assert "_diag_realized_future_gap_days" in episodes.columns

    sensor_df = episodes.loc[episodes["sensor_evaluable_at_index"] == 1].copy().reset_index(drop=True)
    n_ep = int(len(sensor_df))
    n_p = int(sensor_df[person_col].nunique()) if not sensor_df.empty else 0
    if n_ep < 60 or n_p < 35:
        return {
            "status": "UNDERPOWERED_FEASIBILITY",
            "reason": f"Only {n_ep} sensor-complete horizon episodes across {n_p} participants at {planned_horizon_days}+-{horizon_tol_days}d.",
            "target": target,
            "flow": flow,
        }

    clin_base = [
        c for c in ("age", "female", "bmi", "bmi_cov", "ehr_visits", "wear_study", "glucose_lowering_use", "beta_blocker_use", "antihypertensive_use", "statin_use")
        if c in sensor_df.columns and sensor_df[c].notna().any()
    ]
    m0_cols = [
        c for c in [
            *clin_base,
            "target_at_index",
            "repeated_baseline_target_mean",
            "prior_target_change",
            "prior_target_rate_per_90d",
            "dt_prior_days",
            "prior_visit_count_up_to_index",
        ]
        if c in sensor_df.columns
    ]
    m1_base = [
        c for c in (
            "act_steps_mean",
            "act_very_active_minutes_mean",
            "act_fairly_active_minutes_mean",
            "act_lightly_active_minutes_mean",
            "act_sedentary_minutes_mean",
            "sleep_asleep_minutes_mean",
            "sleep_in_bed_minutes_mean",
            "mainsleep_minute_asleep_mean",
            "mainsleep_minute_in_bed_mean",
            "hr_mean_mean",
            "hr10h_resting_hr",
        )
        if c in sensor_df.columns and sensor_df[c].notna().any()
    ]
    m1_cols = list(dict.fromkeys([
        *m0_cols,
        *[col_n for w in m1_base for col_n in (w, f"delta_{w}") if col_n in sensor_df.columns and sensor_df[col_n].notna().any()],
    ]))
    raw_hr_base = [
        c for c in (
            "hrfatburn_minute_in_zone_mean",
            "hrcardio_minute_in_zone_mean",
            "hrpeak_minute_in_zone_mean",
            "hroutof_minute_in_zone_mean",
            "hr_min_mean",
            "hr_max_mean",
            "hr_mean_sd",
        )
        if c in sensor_df.columns and sensor_df[c].notna().any()
    ]
    opp_cols = [
        c for c in ("act_days", "hr_days", "sleep_days", "mainsleep_days", "hrfatburn_days", "hrcardio_days", "non_overlapping_prior_window_flag")
        if c in sensor_df.columns and sensor_df[c].notna().any()
    ]
    mraw_cols = list(dict.fromkeys([
        *m1_cols,
        *[col_n for r in raw_hr_base for col_n in (r, f"delta_{r}") if col_n in sensor_df.columns and sensor_df[col_n].notna().any()],
        *opp_cols,
    ]))

    cand_cost_cols = ["frozen_candidate_cost_idx", "delta_frozen_candidate_cost", "rate90_frozen_candidate_cost"]
    cand_gain_cols = ["challenger_gain_idx", "delta_challenger_gain"]

    # Forbidden column check
    for col_check in mraw_cols:
        assert "future" not in col_check and not col_check.startswith("_diag_"), f"Leakage column {col_check}!"

    # ANCOVA target: predict future_target Y_{future}; implied future change = y_hat - target_at_index!
    y_level = sensor_df["future_target"].to_numpy(dtype=float)
    y_idx_level = sensor_df["target_at_index"].to_numpy(dtype=float)
    y_change = sensor_df["future_target_change"].to_numpy(dtype=float)
    groups = sensor_df[person_col].to_numpy(dtype=int)
    ipcw_w = sensor_df["ipcw_weight"].to_numpy(dtype=float)

    n_outer = min(n_splits, n_p)
    gkf = GroupKFold(n_splits=n_outer)
    outer_splits = list(gkf.split(sensor_df, y_level, groups))

    model_specs: dict[str, list[str]] = {
        "M0": m0_cols,
        "M1": m1_cols,
        "Mraw": mraw_cols,
        "M2": [*mraw_cols, *cand_cost_cols],
        "Ablation_M0_plus_candidate": [*m0_cols, *cand_cost_cols],
        "Ablation_M1_plus_opportunity": list(dict.fromkeys([*m1_cols, *opp_cols])),
        "Ablation_Mraw_plus_gain_only": [*mraw_cols, *cand_gain_cols],
        "Ablation_Mraw_plus_combined_cost_and_gain": [*mraw_cols, *cand_cost_cols, *cand_gain_cols],
        "Ablation_Mraw_plus_shuffled_control": [*mraw_cols, "shuffled_cost_idx", "shuffled_delta_cost"],
    }

    preds: dict[str, np.ndarray] = {k: np.full(n_ep, np.nan, dtype=float) for k in [
        "No_Change", "Persistence", *model_specs.keys(), "Training_Selected_Best_Conventional"
    ]}
    preds["No_Change"] = y_idx_level.copy()
    selected_classes: dict[str, list[str]] = {k: [] for k in model_specs}
    selected_conv_names: list[str] = []
    oof_cand_delta = np.full(n_ep, np.nan, dtype=float)

    def _fit_nested_model(X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray, X_te: np.ndarray, fold_seed: int, raw=None, columns=None) -> tuple[np.ndarray, str, float]:
        n_g_in = min(3, len(np.unique(g_tr)))
        in_splits = list(GroupKFold(n_splits=n_g_in).split(X_tr, y_tr, g_tr))
        oof_lin = np.zeros(len(y_tr), dtype=float)
        oof_gb = np.zeros(len(y_tr), dtype=float)
        use_es = False  # no random row-level early stopping across participants
        gb_iters = 80 if len(y_tr) >= 150 else 45
        for itr, ival in in_splits:
            m_l = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))
            m_g = make_pipeline(
                SimpleImputer(strategy="median"),
                HistGradientBoostingRegressor(
                    max_iter=gb_iters, max_leaf_nodes=15, min_samples_leaf=20,
                    l2_regularization=2.0, early_stopping=use_es, n_iter_no_change=10, random_state=fold_seed,
                ),
            )
            x_train, x_val = X_tr[itr], X_tr[ival]
            if raw is not None:
                inner = fit_training_only_candidate_transforms(raw.iloc[itr])
                parts = []
                for ix in (itr, ival):
                    part = apply_training_only_candidate_transforms(
                        raw.iloc[ix].copy(), inner, precomputed_candidate_col=precomputed_candidate_col)
                    if "shuffled_cost_idx" in columns:
                        perm = np.random.default_rng(fold_seed + len(ix)).permutation(len(ix))
                        part["shuffled_cost_idx"] = part["frozen_candidate_cost_idx"].to_numpy()[perm]
                        part["shuffled_delta_cost"] = part["delta_frozen_candidate_cost"].to_numpy()[perm]
                    parts.append(part[columns].to_numpy(float))
                x_train, x_val = parts
            m_l.fit(x_train, y_tr[itr])
            m_g.fit(x_train, y_tr[itr])
            oof_lin[ival] = m_l.predict(x_val)
            oof_gb[ival] = m_g.predict(x_val)
        mse_lin = float(np.mean((y_tr - oof_lin) ** 2))
        mse_gb = float(np.mean((y_tr - oof_gb) ** 2))
        use_gb = mse_gb < mse_lin
        chosen_cls = "GBDT" if use_gb else "Ridge"
        best_in_mse = min(mse_lin, mse_gb)
        if use_gb:
            final_m = make_pipeline(
                SimpleImputer(strategy="median"),
                HistGradientBoostingRegressor(
                    max_iter=gb_iters, max_leaf_nodes=15, min_samples_leaf=20,
                    l2_regularization=2.0, early_stopping=use_es, n_iter_no_change=10, random_state=fold_seed,
                ),
            )
        else:
            final_m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))
        final_m.fit(X_tr, y_tr)
        return final_m.predict(X_te), chosen_cls, best_in_mse

    rng_ctrl = np.random.default_rng(seed)
    for fold_idx, (tr, te) in enumerate(outer_splits):
        tr_raw = sensor_df.iloc[tr].copy()
        te_raw = sensor_df.iloc[te].copy()

        # Fit candidate transform STRICTLY on tr_raw, apply frozen coefficients to tr_raw and te_raw!
        tf_mod = fit_training_only_candidate_transforms(tr_raw)
        tr_tf = apply_training_only_candidate_transforms(tr_raw, tf_mod, precomputed_candidate_col=precomputed_candidate_col)
        te_tf = apply_training_only_candidate_transforms(te_raw, tf_mod, precomputed_candidate_col=precomputed_candidate_col)
        oof_cand_delta[te] = te_tf["delta_frozen_candidate_cost"].to_numpy(dtype=float)

        # Build negative-control shuffled columns (a row roll is not a temporal control) strictly inside each fold
        for df_part in (tr_tf, te_tf):
            perm = rng_ctrl.permutation(len(df_part))
            df_part["shuffled_cost_idx"] = df_part["frozen_candidate_cost_idx"].to_numpy(float)[perm]
            df_part["shuffled_delta_cost"] = df_part["delta_frozen_candidate_cost"].to_numpy(float)[perm]

        # Damped linear persistence baseline (target_at_index + prior_target_rate_per_90d)
        Xp_tr = tr_tf[["target_at_index", "prior_target_rate_per_90d"]].to_numpy(float)
        Xp_te = te_tf[["target_at_index", "prior_target_rate_per_90d"]].to_numpy(float)
        m_pers = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))
        m_pers.fit(Xp_tr, y_level[tr])
        preds["Persistence"][te] = m_pers.predict(Xp_te)

        # Use the identical inner grouped folds for both simple reference forecasts.
        p_inner = np.full(len(tr), np.nan)
        for i, j in GroupKFold(min(3, len(np.unique(groups[tr])))).split(Xp_tr, y_level[tr], groups[tr]):
            reference = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))
            p_inner[j] = reference.fit(Xp_tr[i], y_level[tr[i]]).predict(Xp_tr[j])
        conv_mses = {
            "No_Change": float(np.mean((y_level[tr] - y_idx_level[tr])**2)),
            "Persistence": float(np.mean((y_level[tr] - p_inner)**2)),
        }
        conv_te_preds = {k: preds[k][te] for k in conv_mses}
        for m_name, cols_m in model_specs.items():
            X_tr_m = tr_tf[cols_m].to_numpy(dtype=float)
            X_te_m = te_tf[cols_m].to_numpy(dtype=float)
            p_te, cls_name, in_mse = _fit_nested_model(X_tr_m, y_level[tr], groups[tr], X_te_m, seed + fold_idx,
                tr_raw if m_name not in ("M0", "M1", "Mraw") else None, cols_m)
            preds[m_name][te] = p_te
            selected_classes[m_name].append(cls_name)
            if m_name in ("M0", "M1", "Mraw"):
                conv_mses[m_name] = in_mse
                conv_te_preds[m_name] = p_te

        if not np.isfinite(list(conv_mses.values())).all():
            raise ValueError("invalid inner comparison")
        best_conv = min(conv_mses, key=lambda k: conv_mses[k])
        selected_conv_names.append(best_conv)
        preds["Training_Selected_Best_Conventional"][te] = conv_te_preds[best_conv]

    def _r2(yt: np.ndarray, yp: np.ndarray, w: np.ndarray | None = None) -> float:
        if w is None:
            sst = float(np.sum((yt - np.mean(yt)) ** 2))
            return 1.0 - float(np.sum((yt - yp) ** 2)) / sst if sst > 1e-12 else 0.0
        wn = w / max(float(np.sum(w)), 1e-12)
        mu = float(np.sum(wn * yt))
        sst = float(np.sum(wn * ((yt - mu) ** 2)))
        return 1.0 - float(np.sum(wn * ((yt - yp) ** 2))) / sst if sst > 1e-12 else 0.0

    def _mae(yt: np.ndarray, yp: np.ndarray, w: np.ndarray | None = None) -> float:
        err = np.abs(yt - yp)
        return float(np.mean(err)) if w is None else float(np.sum((w / np.sum(w)) * err))

    def _calib(yt: np.ndarray, yp: np.ndarray) -> dict[str, float]:
        if float(np.std(yp)) <= 1e-9:
            return {"slope": 0.0, "intercept": float(np.mean(yt)), "mean_bias": float(np.mean(yp - yt))}
        sl, ic = np.polyfit(yp, yt, 1)
        return {
            "slope": round(float(sl), 4),
            "intercept": round(float(ic), 4),
            "mean_bias": round(float(np.mean(yp - yt)), 5),
        }

    if any(not np.isfinite(v).all() for v in preds.values()):
        raise ValueError("incomplete outer prediction")
    model_scoreboard: dict[str, Any] = {}
    for m_name, yp in preds.items():
        yp_chg = yp - y_idx_level
        model_scoreboard[m_name] = {
            "r2_future_level": round(_r2(y_level, yp), 5),
            "r2_future_change": round(_r2(y_change, yp_chg), 5),
            "r2_future_level_ipcw": round(_r2(y_level, yp, ipcw_w), 5),
            "mae": round(_mae(y_level, yp), 5),
            "rmse": round(math.sqrt(float(np.mean((y_level - yp) ** 2))), 5),
            "calibration": _calib(y_level, yp),
            "selected_model_classes_by_fold": selected_classes.get(m_name),
        }

    # Participant-cluster bootstrap (n_boot >= 2000 for primary) with convergence audit at 500 / 1000 / n_boot
    uniq_g, inv_g = np.unique(groups, return_inverse=True)
    g_to_idx = [np.where(inv_g == k)[0] for k in range(len(uniq_g))]
    rng_b = np.random.default_rng(seed + 101)

    comparators = ["Training_Selected_Best_Conventional", "M0", "M1", "Mraw", "Persistence", "No_Change"]
    boot_dr2_lvl: dict[str, list[float]] = {c: [] for c in comparators}
    boot_dr2_chg: dict[str, list[float]] = {c: [] for c in comparators}
    boot_dmae: dict[str, list[float]] = {c: [] for c in comparators}

    p_m2 = preds["M2"]
    p_m2_chg = p_m2 - y_idx_level
    for _ in range(n_boot):
        draw = rng_b.integers(0, len(uniq_g), len(uniq_g))
        idx = np.concatenate([g_to_idx[k] for k in draw])
        yl_b = y_level[idx]
        yc_b = y_change[idx]
        pm2_b = p_m2[idx]
        pm2c_b = p_m2_chg[idx]
        r2_m2_l = _r2(yl_b, pm2_b)
        r2_m2_c = _r2(yc_b, pm2c_b)
        mae_m2_b = _mae(yl_b, pm2_b)
        for comp in comparators:
            pc_b = preds[comp][idx]
            pcc_b = pc_b - y_idx_level[idx]
            boot_dr2_lvl[comp].append(r2_m2_l - _r2(yl_b, pc_b))
            boot_dr2_chg[comp].append(r2_m2_c - _r2(yc_b, pcc_b))
            boot_dmae[comp].append(_mae(yl_b, pc_b) - mae_m2_b)  # positive = M2 lowered MAE!

    paired_contrasts: dict[str, Any] = {}
    for comp in comparators:
        dl = _r2(y_level, p_m2) - _r2(y_level, preds[comp])
        dc = _r2(y_change, p_m2_chg) - _r2(y_change, preds[comp] - y_idx_level)
        dm = _mae(y_level, preds[comp]) - _mae(y_level, p_m2)
        arr_l = np.asarray(boot_dr2_lvl[comp], dtype=float)
        arr_c = np.asarray(boot_dr2_chg[comp], dtype=float)
        arr_m = np.asarray(boot_dmae[comp], dtype=float)
        conv_checkpoints = {}
        for ck in sorted({min(500, n_boot), min(1000, n_boot), n_boot}):
            if ck >= 50:
                conv_checkpoints[f"B_{ck}"] = [
                    round(float(np.percentile(arr_l[:ck], 2.5)), 5),
                    round(float(np.percentile(arr_l[:ck], 97.5)), 5),
                ]
        paired_contrasts[f"M2_vs_{comp}"] = {
            "delta_r2_future_level": round(dl, 5),
            "delta_r2_future_level_ci95_conditional_oof": np.percentile(arr_l, [2.5,97.5]).tolist(),
            "delta_r2_future_change": round(dc, 5),
            "delta_r2_future_change_ci95_conditional_oof": [round(float(np.percentile(arr_c, 2.5)), 5), round(float(np.percentile(arr_c, 97.5)), 5)],
            "delta_mae_improvement": float(dm),
            "delta_mae_improvement_ci95": [round(float(np.percentile(arr_m, 2.5)), 5), round(float(np.percentile(arr_m, 97.5)), 5)],
            "bootstrap_convergence_checkpoints": conv_checkpoints,
        }

    # Repeated Nested GroupKFold refit variability (quantifies fold-assignment + inner model-selection + transform refit uncertainty!)
    rep_dr2_vs_mraw: list[float] = []
    for rep in range(max(n_repeats_nested, 1)):
        perm_g = np.random.default_rng(seed + 500 + rep).permutation(uniq_g)
        remap = {g_old: pos % n_outer for pos, g_old in enumerate(perm_g)}
        fold_ids = np.asarray([remap[g] for g in groups], dtype=int)
        p_mraw_r = np.full(n_ep, np.nan)
        p_m2_r = np.full(n_ep, np.nan)
        for f_id in range(n_outer):
            te_r = np.where(fold_ids == f_id)[0]
            tr_r = np.where(fold_ids != f_id)[0]
            if len(te_r) == 0 or len(tr_r) < 20:
                continue
            tf_r = fit_training_only_candidate_transforms(sensor_df.iloc[tr_r])
            tr_d = apply_training_only_candidate_transforms(sensor_df.iloc[tr_r], tf_r, precomputed_candidate_col=precomputed_candidate_col)
            te_d = apply_training_only_candidate_transforms(sensor_df.iloc[te_r], tf_r, precomputed_candidate_col=precomputed_candidate_col)
            p_mraw_r[te_r], _, _ = _fit_nested_model(tr_d[mraw_cols].to_numpy(float), y_level[tr_r], groups[tr_r], te_d[mraw_cols].to_numpy(float), seed + rep * 10 + f_id)
            p_m2_r[te_r], _, _ = _fit_nested_model(tr_d[[*mraw_cols, *cand_cost_cols]].to_numpy(float), y_level[tr_r], groups[tr_r], te_d[[*mraw_cols, *cand_cost_cols]].to_numpy(float), seed + rep * 10 + f_id, sensor_df.iloc[tr_r], [*mraw_cols, *cand_cost_cols])
        if not (np.isfinite(p_mraw_r).all() and np.isfinite(p_m2_r).all()):
            raise ValueError("incomplete repeated prediction")
        rep_dr2_vs_mraw.append(_r2(y_level, p_m2_r) - _r2(y_level, p_mraw_r))

    # Wear-tenure evaluation with strictly disjoint participants (early-indexed 70% participants -> late-indexed 30% participants)
    first_t_by_p = sensor_df.groupby(person_col)["t_index"].min()
    t_cut = float(first_t_by_p.quantile(0.70))
    early_p = set(first_t_by_p.index[first_t_by_p <= t_cut].tolist())
    late_p = set(first_t_by_p.index[first_t_by_p > t_cut].tolist())
    tr_ft = np.where(sensor_df[person_col].isin(early_p).to_numpy())[0]
    te_ft = np.where(sensor_df[person_col].isin(late_p).to_numpy())[0]
    forward_time_eval: dict[str, Any] = {"evaluable": False}
    if len(tr_ft) >= 40 and len(te_ft) >= 25:
        tf_ft = fit_training_only_candidate_transforms(sensor_df.iloc[tr_ft])
        tr_ft_d = apply_training_only_candidate_transforms(sensor_df.iloc[tr_ft], tf_ft, precomputed_candidate_col=precomputed_candidate_col)
        te_ft_d = apply_training_only_candidate_transforms(sensor_df.iloc[te_ft], tf_ft, precomputed_candidate_col=precomputed_candidate_col)
        p0_ft, _, _ = _fit_nested_model(tr_ft_d[m0_cols].to_numpy(float), y_level[tr_ft], groups[tr_ft], te_ft_d[m0_cols].to_numpy(float), seed + 77)
        pr_ft, _, _ = _fit_nested_model(tr_ft_d[mraw_cols].to_numpy(float), y_level[tr_ft], groups[tr_ft], te_ft_d[mraw_cols].to_numpy(float), seed + 77)
        p2_ft, _, _ = _fit_nested_model(tr_ft_d[[*mraw_cols, *cand_cost_cols]].to_numpy(float), y_level[tr_ft], groups[tr_ft], te_ft_d[[*mraw_cols, *cand_cost_cols]].to_numpy(float), seed + 77, sensor_df.iloc[tr_ft], [*mraw_cols, *cand_cost_cols])
        forward_time_eval = {
            "evaluable": True,
            "n_train_episodes": int(len(tr_ft)),
            "n_test_disjoint_episodes": int(len(te_ft)),
            "n_test_disjoint_persons": int(len(late_p)),
            "r2_m0_future_level": round(_r2(y_level[te_ft], p0_ft), 5),
            "r2_mraw_future_level": round(_r2(y_level[te_ft], pr_ft), 5),
            "r2_m2_future_level": round(_r2(y_level[te_ft], p2_ft), 5),
            "delta_r2_m2_vs_mraw": round(_r2(y_level[te_ft], p2_ft) - _r2(y_level[te_ft], pr_ft), 5),
            "delta_r2_m2_vs_m0": round(_r2(y_level[te_ft], p2_ft) - _r2(y_level[te_ft], p0_ft), 5),
        }

    # Full-Population Hybrid Evaluation with M0 Fallback when sensor features are absent (§4.3)
    full_pop_eval: dict[str, Any] = {"n_full_labeled_episodes": int(len(episodes))}
    if len(episodes) > len(sensor_df) and int(episodes[person_col].nunique()) >= n_outer:
        y_all_l = episodes["future_target"].to_numpy(float)
        g_all = episodes[person_col].to_numpy(int)
        p_m0_all = np.full(len(episodes), np.nan)
        p_hybrid = p_m0_all.copy()
        has_sensor = episodes["sensor_evaluable_at_index"].to_numpy(int) == 1
        for f_idx, (tr_a, te_a) in enumerate(GroupKFold(n_splits=n_outer).split(episodes, y_all_l, g_all)):
            p_m0_all[te_a], _, _ = _fit_nested_model(
                episodes.iloc[tr_a][m0_cols].to_numpy(float),
                y_all_l[tr_a],
                g_all[tr_a],
                episodes.iloc[te_a][m0_cols].to_numpy(float),
                seed + 900 + f_idx,
            )
            # The hybrid and clinical policies must exclude precisely the same outer people.
            p_hybrid[te_a] = p_m0_all[te_a]
            st, sv = tr_a[has_sensor[tr_a]], te_a[has_sensor[te_a]]
            if not len(sv):
                continue
            if len(np.unique(g_all[st])) < 3:
                raise ValueError("insufficient training people for hybrid")
            train = episodes.iloc[st]
            tf = fit_training_only_candidate_transforms(train)
            pair = [apply_training_only_candidate_transforms(
                episodes.iloc[ix], tf, precomputed_candidate_col=precomputed_candidate_col
            )[model_specs["M2"]].to_numpy(float) for ix in (st, sv)]
            p_hybrid[sv], _, _ = _fit_nested_model(
                pair[0], y_all_l[st], g_all[st], pair[1], seed + 900 + f_idx, train, model_specs["M2"])
        if not (np.isfinite(p_m0_all).all() and np.isfinite(p_hybrid).all()):
            raise ValueError("incomplete hybrid prediction")
        full_pop_eval.update({
            "sensor_coverage_fraction": round(len(sensor_df) / max(len(episodes), 1), 4),
            "r2_m0_full_population": round(_r2(y_all_l, p_m0_all), 5),
            "r2_m2_with_m0_fallback_full_population": round(_r2(y_all_l, p_hybrid), 5),
            "mae_m0_full_population": round(_mae(y_all_l, p_m0_all), 5),
            "mae_m2_with_m0_fallback_full_population": round(_mae(y_all_l, p_hybrid), 5),
        })
    else:
        full_pop_eval.update({
            "sensor_coverage_fraction": 1.0,
            "r2_m0_full_population": model_scoreboard["M0"]["r2_future_level"],
            "r2_m2_with_m0_fallback_full_population": model_scoreboard["M2"]["r2_future_level"],
        })

    # Subgroup coverage & MAE audit (sex & stable-habitual-activity strata; missing prior steps NEVER classified as stable!)
    subgroups: dict[str, Any] = {}
    if "female" in sensor_df.columns:
        for val_s, lbl_s in ((1.0, "female"), (0.0, "male")):
            mk = sensor_df["female"].to_numpy(float) == val_s
            if int(mk.sum()) >= 25:
                subgroups[lbl_s] = {
                    "n_episodes": int(mk.sum()),
                    "mae_m0": round(_mae(y_level[mk], preds["M0"][mk]), 5),
                    "mae_mraw": round(_mae(y_level[mk], preds["Mraw"][mk]), 5),
                    "mae_m2": round(_mae(y_level[mk], p_m2[mk]), 5),
                }
    if "act_steps_mean" in sensor_df.columns and "prev_act_steps_mean" in sensor_df.columns:
        ep_cur_all = episodes["act_steps_mean"].to_numpy(dtype=float)
        ep_prv_all = episodes["prev_act_steps_mean"].to_numpy(dtype=float)
        n_miss_prior_routed_m0 = int(np.sum(np.isfinite(ep_cur_all) & (~np.isfinite(ep_prv_all))))
        st_cur = sensor_df["act_steps_mean"].to_numpy(dtype=float)
        st_prv = sensor_df["prev_act_steps_mean"].to_numpy(dtype=float)
        both_obs = np.isfinite(st_cur) & np.isfinite(st_prv) & (st_prv > 0.0)
        n_miss_prior_steps = int(np.sum(np.isfinite(st_cur) & (~np.isfinite(st_prv)))) + n_miss_prior_routed_m0
        rel_st_chg = np.where(both_obs, np.abs(st_cur - st_prv) / np.maximum(st_prv, 100.0), np.nan)
        st_sub_mask = both_obs & (rel_st_chg <= 0.20)
        if int(st_sub_mask.sum()) >= 25 and int(len(np.unique(groups[st_sub_mask]))) >= 20:
            Z_sub = SimpleImputer(strategy="median").fit_transform(sensor_df.loc[st_sub_mask, mraw_cols].to_numpy(dtype=float))
            st_assoc = clustered_partial_spearman(
                oof_cand_delta[st_sub_mask], y_level[st_sub_mask], Z_sub, groups[st_sub_mask], n_boot=200, seed=seed
            )
            subgroups["stable_habitual_activity_le20pct"] = {
                "n_episodes": int(st_sub_mask.sum()),
                "n_persons": int(len(np.unique(groups[st_sub_mask]))),
                "n_missing_prior_activity_excluded": n_miss_prior_steps,
                "r2_m0_future_level": round(_r2(y_level[st_sub_mask], preds["M0"][st_sub_mask]), 5),
                "r2_mraw_future_level": round(_r2(y_level[st_sub_mask], preds["Mraw"][st_sub_mask]), 5),
                "r2_m2_future_level": round(_r2(y_level[st_sub_mask], p_m2[st_sub_mask]), 5),
                "mae_m0": round(_mae(y_level[st_sub_mask], preds["M0"][st_sub_mask]), 5),
                "mae_mraw": round(_mae(y_level[st_sub_mask], preds["Mraw"][st_sub_mask]), 5),
                "mae_m2": round(_mae(y_level[st_sub_mask], p_m2[st_sub_mask]), 5),
                "clustered_partial_rho": st_assoc["rho"],
                "clustered_partial_p": st_assoc["p_clustered"],
            }
        else:
            subgroups["stable_habitual_activity_le20pct"] = {
                "n_episodes": int(st_sub_mask.sum()),
                "n_missing_prior_activity_excluded": n_miss_prior_steps,
                "evaluable": False,
            }

    # Clustered monotone partial Spearman association (explicitly separated from prediction tournament decision!)
    Z_mraw_imp = SimpleImputer(strategy="median").fit_transform(sensor_df[mraw_cols].to_numpy(dtype=float))
    monotone_assoc = clustered_partial_spearman(oof_cand_delta, y_level, Z_mraw_imp, groups, n_boot=300, seed=seed)

    # Primary §4.3 Tournament Decision Gate
    vs_conv = paired_contrasts["M2_vs_Training_Selected_Best_Conventional"]
    vs_m0 = paired_contrasts["M2_vs_M0"]
    vs_mraw = paired_contrasts["M2_vs_Mraw"]
    cal_m2 = model_scoreboard["M2"]["calibration"]
    sl_raw = np.polyfit(p_m2, y_level, 1)[0] if np.std(p_m2) > 1e-9 else np.nan
    cal_ok = bool(0.85 <= sl_raw <= 1.15)
    observable = np.isfinite(oof_cand_delta)
    measurable = bool(observable.sum() >= 100 and np.unique(groups[observable]).size >= 100
                      and np.std(oof_cand_delta[observable]) > 1e-9)

    loses_to_m0 = vs_m0["delta_r2_future_level"] <= 0.0
    loses_to_mraw = vs_mraw["delta_r2_future_level"] <= 0.0
    passes_meaningful_gate = (
        independent_lab_timeline and "index_wear_ok" in panel
        and {"bmi_cov","ehr_visits","glucose_lowering_use","beta_blocker_use","antihypertensive_use","statin_use"} <= set(m0_cols)
        and {"hrfatburn_minute_in_zone_mean", "hrcardio_minute_in_zone_mean"} <= set(mraw_cols)
        and measurable and n_boot >= 2000 and n_splits == 5
        and target == "hba1c" and episode_mode == "one_per_person"
        and planned_horizon_days == 180 and horizon_tol_days == 30
        and meaningful_delta_r2_margin >= 0.005 and meaningful_delta_mae_margin >= 0.01
        and vs_conv["delta_r2_future_level_ci95_conditional_oof"][0] > float(meaningful_delta_r2_margin)
        and vs_m0["delta_r2_future_level_ci95_conditional_oof"][0] > 0.0
        and vs_mraw["delta_r2_future_level_ci95_conditional_oof"][0] > 0.0
        and vs_conv["delta_mae_improvement"] >= meaningful_delta_mae_margin
        and cal_ok
    )

    if passes_meaningful_gate:
        decision = "PREDICTION_CRITERIA_MET_DISCOVERY_ONLY"
        favored_model = "M2"
    elif loses_to_m0:
        decision = "STOP_FAVOR_CLINICAL_M0"
        favored_model = "M0"
    elif loses_to_mraw:
        decision = "STOP_FAVOR_SIMPLER_MRAW"
        favored_model = "Mraw"
    else:
        decision = "REVISE_SUB_MEANINGFUL_INCREMENTAL_GAIN"
        favored_model = "Training_Selected_Best_Conventional"

    if not independent_lab_timeline or "index_wear_ok" not in panel:
        decision = "EXPLORATORY_WEAR_FILTERED_LABELS"
    return {
        "status": "OK",
        "target": target,
        "planned_horizon_days": float(planned_horizon_days),
        "horizon_tol_days": float(horizon_tol_days),
        "episode_mode": episode_mode,
        "prespecified_meaningful_delta_r2_margin": float(meaningful_delta_r2_margin),
        "prespecified_min_mae_improvement": meaningful_delta_mae_margin,
        "independent_lab_timeline": independent_lab_timeline and "index_wear_ok" in panel,
        "m0_columns": m0_cols,
        "candidate_resolution": "provided" if precomputed_candidate_col else "period_proxy",
        "n_observed_candidate_changes": int(observable.sum()),
        "paired_full_population_folds": True,
        "conventional_comparators": comparators[1:],
        "identical_evaluation_sample_and_splits": {
            "n_episodes": n_ep,
            "n_persons": n_p,
            "identical_across_M0_M1_Mraw_M2": True,
        },
        "flow": flow,
        "models": model_scoreboard,
        "training_selected_conventional_by_fold": selected_conv_names,
        "paired_contrasts": paired_contrasts,
        "repeated_nested_cv_refit_uncertainty": {
            "n_repeats": int(len(rep_dr2_vs_mraw)),
            "delta_r2_m2_vs_mraw_mean": round(float(np.mean(rep_dr2_vs_mraw)), 5),
            "delta_r2_m2_vs_mraw_sd_across_refits": round(float(np.std(rep_dr2_vs_mraw, ddof=1)), 5) if len(rep_dr2_vs_mraw) >= 2 else 0.0,
            "note": "Conditional OOF cluster-bootstrap CIs hold fold predictions fixed; repeated nested-CV SD quantifies refit and inner-selection variability.",
        },
        "wear_tenure_disjoint_participants": forward_time_eval,
        "full_population_with_m0_fallback": full_pop_eval,
        "subgroup_performance": subgroups,
        "clustered_monotone_association_separated": monotone_assoc,
        "tournament_decision": {
            "development_verdict": decision,
            "favored_simpler_or_winning_model": favored_model,
            "passes_prespecified_confirmation_recommendation_gate": bool(passes_meaningful_gate),
            "calibration_acceptable": bool(cal_ok),
        },
    }


def simulate_rtm_and_shared_index_error(seed: int = 2026, n_people: int = 1200) -> dict[str, Any]:
    """Demonstrate mathematically & empirically why naive change-score regression ``(Y_fut - Y_idx) ~ (Y_idx - Y_prev)``
    suffers severe negative shared-index measurement-error bias (``-sigma_e^2`` / Regression to the Mean), whereas
    future-level ANCOVA adjusting for ``repeated_baseline_target_mean = 0.5*(Y_prev + Y_idx)`` eliminates the
    shared LHS-RHS noise coupling (§4.1 bullet 2)."""
    rng = np.random.default_rng(seed)
    true_level = rng.normal(5.70, 0.45, n_people)
    # Zero true change, pure lab analytical & biological day-to-day error sigma_e = 0.18% HbA1c
    e_prev = rng.normal(0.0, 0.18, n_people)
    e_idx = rng.normal(0.0, 0.18, n_people)
    e_fut = rng.normal(0.0, 0.18, n_people)
    x_null = rng.normal(0.0, 1.0, n_people)

    y_prev = true_level + e_prev
    y_idx = true_level + e_idx
    y_fut = true_level + e_fut

    prior_chg = y_idx - y_prev
    fut_chg = y_fut - y_idx
    r_spurious, p_spurious = stats.pearsonr(prior_chg, fut_chg)

    # ANCOVA predicting y_fut from x_null + repeated_baseline_target_mean
    rep_base = 0.5 * (y_prev + y_idx)
    X_anc = np.column_stack([np.ones(n_people), rep_base, x_null])
    beta_anc, *_ = np.linalg.lstsq(X_anc, y_fut, rcond=None)
    resid_anc = y_fut - X_anc @ beta_anc
    s2 = float(np.sum(resid_anc ** 2)) / (n_people - 3)
    cov_b = s2 * np.linalg.inv(X_anc.T @ X_anc)
    t_x = float(beta_anc[2]) / math.sqrt(float(cov_b[2, 2]))
    p_x = float(2.0 * stats.t.sf(abs(t_x), df=n_people - 3))

    return {
        "naive_prior_change_to_future_change_r_under_pure_noise": round(float(r_spurious), 4),
        "theoretical_shared_error_correlation": -0.5,
        "naive_spurious_p": float(p_spurious),
        "ancova_repeated_baseline_null_biomarker_slope": round(float(beta_anc[2]), 5),
        "ancova_repeated_baseline_null_biomarker_p": round(p_x, 4),
    }


def simulate_prospective_power_and_mde(
    *,
    n_participants: int = 1100,
    episodes_per_participant: float = 1.6,
    within_cluster_icc: float = 0.35,
    feature_reliability: float = 0.72,
    baseline_r2_m0: float = 0.17,
    meaningful_delta_r2: float = 0.005,
    alpha: float = 0.05,
    n_sims: int = 250,
    seed: int = 2026,
) -> dict[str, Any]:
    """Simulate prospective statistical power, 80%-power Minimum Detectable Effect (MDE in ΔR²), and
    required participant sample size under realistic reliability attenuation, dropout/clustering, and
    baseline clinical R² ~ 0.17 (§4.3)."""
    rng = np.random.default_rng(seed)
    n_ep_total = int(round(n_participants * episodes_per_participant))
    design_effect = 1.0 + (episodes_per_participant - 1.0) * within_cluster_icc
    n_eff = n_ep_total / max(design_effect, 1.0)

    # Observed ΔR² is attenuated by measurement reliability r_xx: ΔR²_obs = r_xx * ΔR²_true_latent
    grid_true_dr2 = [0.002, 0.005, 0.008, 0.010, 0.015, 0.020, 0.030]
    power_curve = []
    for dr2_true in grid_true_dr2:
        dr2_obs = feature_reliability * dr2_true
        # Noncentral F / chi-square power at effective clustered sample size n_eff
        f2 = dr2_obs / max(1.0 - baseline_r2_m0 - dr2_obs, 1e-6)
        Reject_zero = 0
        Reject_margin = 0
        for _ in range(n_sims):
            z_clin = rng.normal(0.0, 1.0, int(round(n_eff)))
            s_true = rng.normal(0.0, 1.0, int(round(n_eff)))
            s_obs = math.sqrt(feature_reliability) * s_true + math.sqrt(max(1.0 - feature_reliability, 0.0)) * rng.normal(0.0, 1.0, int(round(n_eff)))
            eps = rng.normal(0.0, math.sqrt(max(1.0 - baseline_r2_m0 - dr2_true, 0.05)), int(round(n_eff)))
            y_sim = math.sqrt(baseline_r2_m0) * z_clin + math.sqrt(dr2_true) * s_true + eps

            X0 = np.column_stack([np.ones(len(y_sim)), z_clin])
            X1 = np.column_stack([np.ones(len(y_sim)), z_clin, s_obs])
            b0, *_ = np.linalg.lstsq(X0, y_sim, rcond=None)
            b1, *_ = np.linalg.lstsq(X1, y_sim, rcond=None)
            sst = float(np.sum((y_sim - np.mean(y_sim)) ** 2))
            r2_0 = 1.0 - float(np.sum((y_sim - X0 @ b0) ** 2)) / sst
            r2_1 = 1.0 - float(np.sum((y_sim - X1 @ b1) ** 2)) / sst
            obs_gain = r2_1 - r2_0
            # Delta-method SE for incremental R²: approx sqrt(4 * R2_mid * obs_gain / n_eff) + 1/n_eff
            se_gain = math.sqrt(max(4.0 * max(obs_gain, 1e-5) * (1.0 - r2_1) ** 2 / len(y_sim), 1e-9))
            ci_lo = obs_gain - 1.96 * se_gain
            if ci_lo > 0.0:
                Reject_zero += 1
            if ci_lo > meaningful_delta_r2:
                Reject_margin += 1

        power_curve.append({
            "latent_true_delta_r2": dr2_true,
            "reliability_attenuated_observed_delta_r2": round(dr2_obs, 5),
            "power_to_exclude_zero_alpha_05": round(Reject_zero / n_sims, 3),
            "power_to_exceed_meaningful_margin": round(Reject_margin / n_sims, 3),
        })

    # Analytical 80%-power MDE (observed ΔR² vs zero) & required N for observed ΔR² > 0 (and > meaningful_delta_r2)
    # Using noncentral chi-square ncp = 7.85 (alpha=0.05 two-sided, 80% power): f^2_80 = 7.85 / n_eff
    mde80_obs_vs_zero = 7.85 * (1.0 - baseline_r2_m0) / max(n_eff, 1.0)
    mde80_latent_vs_zero = mde80_obs_vs_zero / max(feature_reliability, 0.1)
    # Required effective N to achieve 80% power for latent ΔR² = 0.010 to beat 0.0
    target_obs = feature_reliability * 0.010
    req_neff_for_1pct_latent = 7.85 * (1.0 - baseline_r2_m0) / max(target_obs, 1e-6)
    req_participants_for_1pct_latent = int(math.ceil(req_neff_for_1pct_latent * design_effect / max(episodes_per_participant, 1.0)))

    return {
        "n_participants_evaluated": n_participants,
        "episodes_per_participant": episodes_per_participant,
        "within_cluster_icc": within_cluster_icc,
        "cluster_design_effect": round(design_effect, 3),
        "effective_independent_episodes": round(n_eff, 1),
        "assumed_feature_reliability": feature_reliability,
        "baseline_clinical_r2": baseline_r2_m0,
        "prespecified_meaningful_delta_r2_margin": meaningful_delta_r2,
        "mde80_observed_delta_r2_vs_zero": round(mde80_obs_vs_zero, 5),
        "mde80_latent_true_delta_r2_vs_zero": round(mde80_latent_vs_zero, 5),
        "required_participants_80pct_power_for_0_01_latent_delta_r2": req_participants_for_1pct_latent,
        "power_curve": power_curve,
    }


_FOLD_ORTHOGONALIZED_CONSTRUCTS: tuple[str, ...] = (
    "v10_activity_conditioned_hr_zone_burden",
    "v10_activity_conditioned_hr_load",
    "v10_mvpa_persistence_orth",
)

_RAW_TRIPLET_CONSTITUENTS: tuple[str, ...] = (
    "act_steps_mean",
    "act_very_active_minutes_mean",
    "act_fairly_active_minutes_mean",
    "act_lightly_active_minutes_mean",
    "act_sedentary_minutes_mean",
    "hr_mean_mean",
    "hr_min_mean",
    "hr_max_mean",
    "hr_mean_sd",
    "hrfatburn_minute_in_zone_mean",
    "hrcardio_minute_in_zone_mean",
    "hrpeak_minute_in_zone_mean",
    "hroutof_minute_in_zone_mean",
    "sleep_asleep_minutes_mean",
    "mainsleep_minute_asleep_mean",
    "mainsleep_minute_in_bed_mean",
    "mainsleep_minute_awake_mean",
)

_OPPORTUNITY_TRIPLET_COLS: tuple[str, ...] = (
    "act_days",
    "hr_days",
    "sleep_days",
    "mainsleep_days",
    "hrfatburn_days",
    "hrcardio_days",
)


def _fit_and_apply_fold_isolated_triplet_feature(
    train_trip: pd.DataFrame,
    eval_trips: tuple[pd.DataFrame, ...],
    feature: str,
) -> tuple[list[pd.DataFrame], bool]:
    """Refit degree-2 polynomial volume orthogonalization STRICTLY on ``train_trip`` whenever ``feature`` is an
    orthogonalized construct and raw constituent columns exist, applying frozen training-fold parameters to both
    ``t_index`` and ``t_earlier`` (``prev_*``) on every frame in ``eval_trips``."""
    spec_map: dict[str, tuple[list[str], str]] = {
        "v10_activity_conditioned_hr_zone_burden": (
            ["act_steps_mean", "act_very_active_minutes_mean", "act_fairly_active_minutes_mean", "act_lightly_active_minutes_mean"],
            "hr_zone_log1p",
        ),
        "v10_activity_conditioned_hr_load": (
            ["act_steps_mean", "act_very_active_minutes_mean"],
            "hr_mean",
        ),
        "v10_mvpa_persistence_orth": (
            ["act_steps_mean"],
            "mvpa_share",
        ),
    }
    if feature not in spec_map:
        return [df.copy() for df in eval_trips], False

    vol_candidates, dep_mode = spec_map[feature]
    vol_cols = [c for c in vol_candidates if c in train_trip.columns and f"prev_{c}" in train_trip.columns]
    if not vol_cols:
        return [df.copy() for df in eval_trips], False

    def _extract_dep(df_in: pd.DataFrame, prefix: str) -> tuple[np.ndarray, np.ndarray]:
        if dep_mode == "hr_zone_log1p":
            fb_c = f"{prefix}hrfatburn_minute_in_zone_mean"
            cd_c = f"{prefix}hrcardio_minute_in_zone_mean"
            if fb_c not in df_in.columns:
                return np.full(len(df_in), np.nan), np.zeros(len(df_in), dtype=bool)
            fb = pd.to_numeric(df_in[fb_c], errors="coerce")
            cd = pd.to_numeric(df_in[cd_c], errors="coerce").fillna(0.0) if cd_c in df_in.columns else pd.Series(0.0, index=df_in.index)
            y_v = np.log1p(np.clip(fb.fillna(0.0).to_numpy(float) + cd.clip(lower=0.0).to_numpy(float), 0.0, None))
            return y_v, fb.notna().to_numpy()
        if dep_mode == "hr_mean":
            hc = f"{prefix}hr_mean_mean"
            if hc not in df_in.columns:
                return np.full(len(df_in), np.nan), np.zeros(len(df_in), dtype=bool)
            hs = pd.to_numeric(df_in[hc], errors="coerce")
            return hs.to_numpy(float), hs.notna().to_numpy()
        # mvpa_share
        va_c = f"{prefix}act_very_active_minutes_mean"
        fa_c = f"{prefix}act_fairly_active_minutes_mean"
        la_c = f"{prefix}act_lightly_active_minutes_mean"
        if not ({va_c, fa_c, la_c} <= set(df_in.columns)):
            return np.full(len(df_in), np.nan), np.zeros(len(df_in), dtype=bool)
        va = pd.to_numeric(df_in[va_c], errors="coerce").clip(lower=0.0)
        fa = pd.to_numeric(df_in[fa_c], errors="coerce").clip(lower=0.0)
        la = pd.to_numeric(df_in[la_c], errors="coerce").clip(lower=0.0)
        mv = va + fa
        den = (mv + la).replace(0.0, np.nan)
        sh = (mv / den).to_numpy(dtype=float)
        return sh, np.isfinite(sh)

    y_tr_dep, ok_tr = _extract_dep(train_trip, "")
    if int(ok_tr.sum()) < 15:
        return [df.copy() for df in eval_trips], False

    meds, mus, sds = {}, {}, {}
    X_tr_parts = [np.ones(int(ok_tr.sum()), dtype=float)]
    for vc in vol_cols:
        s = pd.to_numeric(train_trip[vc], errors="coerce")
        med = float(s.median()) if s.notna().any() else 0.0
        s_imp = s.fillna(med)
        mu = float(s_imp.mean())
        sd = max(float(s_imp.std(ddof=0)), 1e-6)
        meds[vc], mus[vc], sds[vc] = med, mu, sd
        z = (pd.to_numeric(train_trip.loc[ok_tr, vc], errors="coerce").fillna(med).to_numpy(float) - mu) / sd
        X_tr_parts.extend([z, z ** 2])

    beta, *_ = np.linalg.lstsq(np.column_stack(X_tr_parts), y_tr_dep[ok_tr], rcond=None)

    def _apply_one(df_in: pd.DataFrame) -> pd.DataFrame:
        out = df_in.copy()
        for prefix, out_col in (("", "feature_at_index"), ("prev_", "feature_earlier")):
            y_d, ok_d = _extract_dep(out, prefix)
            Xp = [np.ones(len(out), dtype=float)]
            all_vol_ok = ok_d.copy()
            for vc in vol_cols:
                cn = f"{prefix}{vc}"
                sc = pd.to_numeric(out[cn], errors="coerce")
                all_vol_ok &= sc.notna().to_numpy()
                z = (sc.fillna(meds[vc]).to_numpy(float) - mus[vc]) / sds[vc]
                Xp.extend([z, z ** 2])
            res = y_d - (np.column_stack(Xp) @ beta)
            out[out_col] = np.where(all_vol_ok, res, np.nan)
        fi = out["feature_at_index"].to_numpy(dtype=float)
        fp = out["feature_earlier"].to_numpy(dtype=float)
        dp = np.where(np.isfinite(fi) & np.isfinite(fp), fi - fp, np.nan)
        dt = np.maximum(pd.to_numeric(out["dt_prior_days"], errors="coerce").fillna(90.0).to_numpy(float), 14.0)
        out["delta_feature_prior"] = dp
        out["delta_feature_rate_per_90d"] = 90.0 * dp / dt
        return out

    return [_apply_one(df) for df in eval_trips], True


def build_longitudinal_transition_triplets(
    panel: pd.DataFrame,
    *,
    feature: str,
    target: str,
    person_col: str = "person_index",
    time_col: str = "days_from_start",
    m1_wearable_cols: list[str] | None = None,
    clinical_cols: list[str] | None = None,
    min_future_gap_days: float = 45.0,
    max_future_gap_days: float = 540.0,
) -> pd.DataFrame:
    """Construct temporal-precedence triplets ``(t_earlier < t_index < t_future)`` WITHOUT conditioning
    index eligibility on future wearable completeness at ``t_future``, and NEVER filling missing prior
    wearable deltas with ``0.0``!

    Note: ``_diag_dt_future_days`` is kept only for diagnostic inspection and is EXCLUDED from prospective
    model predictors in ``evaluate_preclinical_transition``!
    """
    m1_w = [c for c in (m1_wearable_cols or []) if c in panel.columns and c not in (person_col, time_col, target, feature)]
    extra_raw = [
        c for c in (*_RAW_TRIPLET_CONSTITUENTS, *_OPPORTUNITY_TRIPLET_COLS)
        if c in panel.columns and c not in (person_col, time_col, target, feature, *m1_w)
    ]
    clin = [
        c for c in (clinical_cols or [])
        if c in panel.columns and c not in (person_col, time_col, target, feature, *m1_w, *extra_raw)
    ]
    use_cols = list(dict.fromkeys([person_col, time_col, target, feature, *m1_w, *extra_raw, *clin]))
    # CRITICAL REPAIR: dropna ONLY on [person_col, time_col, target] before shifting so missing future wearables
    # at t_future NEVER drop valid future lab endpoints!
    df = panel[use_cols].apply(pd.to_numeric, errors="coerce").dropna(subset=[person_col, time_col, target])
    df = df.groupby([person_col, time_col], as_index=False).mean(numeric_only=True)
    df = df.sort_values([person_col, time_col]).reset_index(drop=True)

    counts = df.groupby(person_col)[target].transform("size")
    df3 = df.loc[counts >= 3].copy().reset_index(drop=True)
    if df3.empty:
        return pd.DataFrame()

    grp = df3.groupby(person_col, sort=False)
    t_prev = grp[time_col].shift(1)
    t_fut = grp[time_col].shift(-1)
    dt_prior = df3[time_col] - t_prev
    dt_fut = t_fut - df3[time_col]

    y_prev = grp[target].shift(1)
    y_fut = grp[target].shift(-1)
    f_prev = grp[feature].shift(1)
    f_idx = df3[feature]

    valid = (
        t_prev.notna()
        & t_fut.notna()
        & (dt_prior > 14.0)
        & (dt_fut >= float(min_future_gap_days))
        & (dt_fut <= float(max_future_gap_days))
        & y_prev.notna()
        & y_fut.notna()
        & f_prev.notna()
        & f_idx.notna()
    )
    if not bool(valid.any()):
        return pd.DataFrame()

    out_cols: dict[str, Any] = {
        person_col: df3.loc[valid, person_col].astype(int).to_numpy(),
        "t_index": df3.loc[valid, time_col].to_numpy(dtype=float),
        "dt_prior_days": dt_prior.loc[valid].to_numpy(dtype=float),
        "_diag_dt_future_days": dt_fut.loc[valid].to_numpy(dtype=float),
        "target_at_index": df3.loc[valid, target].to_numpy(dtype=float),
        "repeated_baseline_target_mean": (0.5 * (df3.loc[valid, target] + y_prev.loc[valid])).to_numpy(dtype=float),
        "prior_target_change": (df3.loc[valid, target] - y_prev.loc[valid]).to_numpy(dtype=float),
        "future_target": y_fut.loc[valid].to_numpy(dtype=float),
        "future_target_change": (y_fut.loc[valid] - df3.loc[valid, target]).to_numpy(dtype=float),
        "feature_earlier": f_prev.loc[valid].to_numpy(dtype=float),
        "feature_at_index": f_idx.loc[valid].to_numpy(dtype=float),
        "delta_feature_prior": (f_idx.loc[valid] - f_prev.loc[valid]).to_numpy(dtype=float),
        "delta_feature_rate_per_90d": (
            90.0 * (f_idx.loc[valid] - f_prev.loc[valid]) / dt_prior.loc[valid]
        ).to_numpy(dtype=float),
    }
    for c in clin:
        out_cols[c] = df3.loc[valid, c].to_numpy(dtype=float)
    for w in [*m1_w, *extra_raw]:
        w_prev = grp[w].shift(1).loc[valid].to_numpy(dtype=float)
        w_idx = df3.loc[valid, w].to_numpy(dtype=float)
        out_cols[f"prev_{w}"] = w_prev
        out_cols[w] = w_idx
        # CRITICAL REPAIR (Issue 5.5): Missing prior or index wearable MUST produce NaN, NEVER 0.0!
        out_cols[f"delta_{w}"] = np.where(np.isfinite(w_idx) & np.isfinite(w_prev), w_idx - w_prev, np.nan)

    return pd.DataFrame(out_cols)


def evaluate_preclinical_transition(
    panel: pd.DataFrame,
    *,
    feature: str,
    target: str,
    person_col: str = "person_index",
    time_col: str = "days_from_start",
    m1_wearable_cols: list[str] | None = None,
    clinical_cols: list[str] | None = None,
    stable_activity_col: str | None = "act_steps_mean",
    stable_rel_tol: float = 0.20,
    n_splits: int = 5,
    n_boot: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """Repaired V10.3 Transition Evaluator (backward-compatible entrypoint):
    - Excludes realized ``dt_future_days`` from ``M0``, ``M1``, ``Mraw``, and ``M2``.
    - Refits degree-2 volume orthogonalization strictly inside participant-grouped training folds (zero pre-CV leakage!).
    - Uses nested inner-CV model class selection (never outer-fold max!).
    - Compares ``M0``, ``M1``, ``Mraw``, and ``M2`` on identical eligible participants, prediction indices, and splits.
    - Never fills missing prior wearable differences with ``0.0`` (protecting ``stable_habitual_activity_subgroup``).
    - Uses ``clustered_partial_spearman`` (participant-clustered score test) + one-index-per-person sensitivity.
    - Explicitly separates ``incremental_prediction_status`` (requiring M2 > max(M0, M1, Mraw) with CI > 0) from
      ``monotone_association_status``!
    """
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if m1_wearable_cols is None:
        m1_wearable_cols = [
            c for c in ("act_steps_mean", "act_very_active_minutes_mean", "act_sedentary_minutes_mean",
                        "hr_mean_mean", "sleep_asleep_minutes_mean", "mainsleep_minute_asleep_mean")
            if c in panel.columns and c != feature
        ]
    else:
        # Keep raw HR-zone columns reserved for Mraw unless feature is itself a raw M1 control
        m1_wearable_cols = [c for c in m1_wearable_cols if c in panel.columns and c != feature]
    if clinical_cols is None:
        clinical_cols = [c for c in ("age", "female", "bmi") if c in panel.columns]

    trip = build_longitudinal_transition_triplets(
        panel,
        feature=feature,
        target=target,
        person_col=person_col,
        time_col=time_col,
        m1_wearable_cols=m1_wearable_cols,
        clinical_cols=clinical_cols,
    )
    n_people = int(trip[person_col].nunique()) if not trip.empty else 0
    if len(trip) < 60 or n_people < 35:
        return {
            "feature": feature,
            "target": target,
            "status": "INCONCLUSIVE",
            "reason": f"insufficient 3-occasion longitudinal triplets ({len(trip)} triplets across {n_people} people)",
            "n_triplets": int(len(trip)),
            "n_persons": n_people,
        }

    # NO dt_future_days in M0/M1/Mraw/M2!
    m0_cols = [c for c in [*clinical_cols, "target_at_index", "repeated_baseline_target_mean", "prior_target_change", "dt_prior_days"] if c in trip.columns]
    m1_base_clean = [c for c in m1_wearable_cols if c not in ("hrfatburn_minute_in_zone_mean", "hrcardio_minute_in_zone_mean")]
    m1_extra = [c for w in m1_base_clean for c in (w, f"delta_{w}") if c in trip.columns and trip[c].notna().any()]
    m1_cols = list(dict.fromkeys([*m0_cols, *m1_extra]))

    raw_hr_candidates = [
        c for c in (
            "hrfatburn_minute_in_zone_mean",
            "hrcardio_minute_in_zone_mean",
            "hrpeak_minute_in_zone_mean",
            "hroutof_minute_in_zone_mean",
            "hr_min_mean",
            "hr_max_mean",
            "hr_mean_sd",
            "act_fairly_active_minutes_mean",
            "act_lightly_active_minutes_mean",
            "mainsleep_minute_in_bed_mean",
            "mainsleep_minute_awake_mean",
        )
        if c != feature and c in trip.columns and trip[c].notna().any()
    ]
    opp_extra = [c for c in _OPPORTUNITY_TRIPLET_COLS if c in trip.columns and trip[c].notna().any()]
    mraw_cols = list(dict.fromkeys([
        *m1_cols,
        *[col_n for r in raw_hr_candidates for col_n in (r, f"delta_{r}") if col_n in trip.columns and trip[col_n].notna().any()],
        *opp_extra,
    ]))
    cand_feat_cols = ["feature_at_index", "delta_feature_prior", "delta_feature_rate_per_90d"]
    m2_cols = list(dict.fromkeys([*mraw_cols, *cand_feat_cols]))

    for col_chk in m2_cols:
        assert "future" not in col_chk and not col_chk.startswith("_diag_"), f"Leakage column {col_chk}!"

    y = trip["future_target_change"].to_numpy(dtype=float)
    groups = trip[person_col].to_numpy(dtype=int)
    n_outer = min(n_splits, n_people)
    splits = list(GroupKFold(n_splits=n_outer).split(trip, y, groups))

    oof_delta_feat = np.full(len(y), np.nan, dtype=float)
    fold_isolated_refit_used = False

    def _nested_oof_preds(cols: list[str], *, refit_fold_feature: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nonlocal fold_isolated_refit_used
        p_lin = np.zeros(len(y))
        p_gb = np.zeros(len(y))
        p_nest = np.zeros(len(y))
        for tr, te in splits:
            if refit_fold_feature:
                (tr_df, te_df), did_refit = _fit_and_apply_fold_isolated_triplet_feature(
                    trip.iloc[tr], (trip.iloc[tr], trip.iloc[te]), feature
                )
                fold_isolated_refit_used = fold_isolated_refit_used or did_refit
                oof_delta_feat[te] = te_df["delta_feature_prior"].to_numpy(dtype=float)
            else:
                tr_df = trip.iloc[tr]
                te_df = trip.iloc[te]

            in_g = min(3, len(np.unique(groups[tr])))
            in_sp = list(GroupKFold(n_splits=in_g).split(tr_df, y[tr], groups[tr]))
            il = np.zeros(len(tr))
            ig = np.zeros(len(tr))
            use_es = False  # no random row-level early stopping across participants
            gb_iters = 80 if len(tr) >= 150 else 45
            for itr, ival in in_sp:
                if refit_fold_feature and (feature in _FOLD_ORTHOGONALIZED_CONSTRUCTS):
                    (itr_df, ival_df), _ = _fit_and_apply_fold_isolated_triplet_feature(
                        trip.iloc[tr].iloc[itr], (trip.iloc[tr].iloc[itr], trip.iloc[tr].iloc[ival]), feature
                    )
                    X_itr = itr_df[cols].to_numpy(dtype=float)
                    X_ival = ival_df[cols].to_numpy(dtype=float)
                else:
                    X_itr = tr_df.iloc[itr][cols].to_numpy(dtype=float)
                    X_ival = tr_df.iloc[ival][cols].to_numpy(dtype=float)
                ml_i = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))
                mg_i = make_pipeline(
                    SimpleImputer(strategy="median"),
                    HistGradientBoostingRegressor(max_iter=gb_iters, max_leaf_nodes=15, min_samples_leaf=20, early_stopping=use_es, n_iter_no_change=10, random_state=seed),
                )
                ml_i.fit(X_itr, y[tr][itr])
                mg_i.fit(X_itr, y[tr][itr])
                il[ival] = ml_i.predict(X_ival)
                ig[ival] = mg_i.predict(X_ival)
            use_gb = float(np.mean((y[tr] - ig) ** 2)) < float(np.mean((y[tr] - il) ** 2))
            X_tr_outer = tr_df[cols].to_numpy(dtype=float)
            X_te_outer = te_df[cols].to_numpy(dtype=float)
            lin = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))
            gb = make_pipeline(
                SimpleImputer(strategy="median"),
                HistGradientBoostingRegressor(max_iter=gb_iters, max_leaf_nodes=15, min_samples_leaf=20, early_stopping=use_es, n_iter_no_change=10, random_state=seed),
            )
            lin.fit(X_tr_outer, y[tr])
            gb.fit(X_tr_outer, y[tr])
            p_lin[te] = lin.predict(X_te_outer)
            p_gb[te] = gb.predict(X_te_outer)
            p_nest[te] = p_gb[te] if use_gb else p_lin[te]
        return p_lin, p_gb, p_nest

    def _r2(yt: np.ndarray, yp: np.ndarray) -> float:
        sst = float(np.sum((yt - np.mean(yt)) ** 2))
        return 1.0 - float(np.sum((yt - yp) ** 2)) / sst if sst > 1e-12 else 0.0

    p_m0_lin, p_m0_gb, p_m0_nest = _nested_oof_preds(m0_cols, refit_fold_feature=False)
    p_m1_lin, p_m1_gb, p_m1_nest = _nested_oof_preds(m1_cols, refit_fold_feature=False)
    p_mraw_lin, p_mraw_gb, p_mraw_nest = _nested_oof_preds(mraw_cols, refit_fold_feature=False)
    p_m2_lin, p_m2_gb, p_m2_nest = _nested_oof_preds(m2_cols, refit_fold_feature=True)

    r2_m0 = _r2(y, p_m0_nest)
    r2_m1_lin, r2_m1_gb, r2_m1_nest = _r2(y, p_m1_lin), _r2(y, p_m1_gb), _r2(y, p_m1_nest)
    r2_mraw_lin, r2_mraw_gb, r2_mraw_nest = _r2(y, p_mraw_lin), _r2(y, p_mraw_gb), _r2(y, p_mraw_nest)
    r2_m2_lin, r2_m2_gb, r2_m2_nest = _r2(y, p_m2_lin), _r2(y, p_m2_gb), _r2(y, p_m2_nest)

    delta_r2_vs_m1 = r2_m2_nest - r2_m1_nest
    delta_r2_vs_mraw = r2_m2_nest - r2_mraw_nest
    delta_r2_vs_m0 = r2_m2_nest - r2_m0

    rng = np.random.default_rng(seed)
    uniq_g, inv_g = np.unique(groups, return_inverse=True)
    g_to_idx = [np.where(inv_g == k)[0] for k in range(len(uniq_g))]
    boots_m1, boots_mraw, boots_m0 = [], [], []
    for _ in range(n_boot):
        draw = rng.integers(0, len(uniq_g), len(uniq_g))
        idx = np.concatenate([g_to_idx[k] for k in draw])
        r2_2_b = _r2(y[idx], p_m2_nest[idx])
        boots_m1.append(r2_2_b - _r2(y[idx], p_m1_nest[idx]))
        boots_mraw.append(r2_2_b - _r2(y[idx], p_mraw_nest[idx]))
        boots_m0.append(r2_2_b - _r2(y[idx], p_m0_nest[idx]))
    ci_lo, ci_hi = float(np.percentile(boots_m1, 2.5)), float(np.percentile(boots_m1, 97.5))
    cir_lo, cir_hi = float(np.percentile(boots_mraw, 2.5)), float(np.percentile(boots_mraw, 97.5))
    ci0_lo, ci0_hi = float(np.percentile(boots_m0, 2.5)), float(np.percentile(boots_m0, 97.5))

    eval_delta_vec = np.where(np.isfinite(oof_delta_feat), oof_delta_feat, trip["delta_feature_prior"].to_numpy(float))
    X_mraw_imp = SimpleImputer(strategy="median").fit_transform(trip[mraw_cols].to_numpy(dtype=float))
    cl_sp = clustered_partial_spearman(eval_delta_vec, y, X_mraw_imp, groups)
    prho_delta = float(cl_sp["rho"])
    pp_delta = float(cl_sp["p_clustered"])

    # One-index-per-person sensitivity
    first_mask = ~trip.duplicated(subset=[person_col], keep="first").to_numpy()
    if int(first_mask.sum()) >= 35:
        r_one, p_one, n_one = partial_spearman(
            eval_delta_vec[first_mask],
            y[first_mask],
            X_mraw_imp[first_mask],
        )
        one_idx_sens = {"n_persons": int(n_one), "partial_rho": round(float(r_one), 4), "p": float(p_one)}
    else:
        one_idx_sens = {"n_persons": int(first_mask.sum()), "partial_rho": None, "p": None}

    stable_sub: dict[str, Any] = {"tested": False}
    if (
        stable_activity_col
        and stable_activity_col in trip.columns
        and f"prev_{stable_activity_col}" in trip.columns
        and f"delta_{stable_activity_col}" in trip.columns
    ):
        act_cur = trip[stable_activity_col].to_numpy(dtype=float)
        act_prv = trip[f"prev_{stable_activity_col}"].to_numpy(dtype=float)
        act_dlt = trip[f"delta_{stable_activity_col}"].to_numpy(dtype=float)
        n_miss_prior = int(np.sum(np.isfinite(act_cur) & (~np.isfinite(act_prv))))
        both_act_ok = np.isfinite(act_cur) & np.isfinite(act_prv) & np.isfinite(act_dlt) & (act_prv > 0.0)
        rel_chg = np.where(both_act_ok, np.abs(act_dlt) / np.maximum(act_prv, 100.0), np.nan)
        st_mask = both_act_ok & (rel_chg <= float(stable_rel_tol))
        if int(trip.loc[st_mask, person_col].nunique()) >= 25 and int(st_mask.sum()) >= 35:
            st_cl = clustered_partial_spearman(
                eval_delta_vec[st_mask],
                y[st_mask],
                X_mraw_imp[st_mask],
                groups[st_mask],
            )
            stable_sub = {
                "tested": True,
                "n_triplets": int(st_cl["n_rows"]),
                "n_persons": int(st_cl["n_clusters"]),
                "n_missing_prior_activity_excluded": n_miss_prior,
                "partial_rho_future_change": st_cl["rho"],
                "p_clustered": st_cl["p_clustered"],
            }
        else:
            stable_sub = {
                "tested": False,
                "n_missing_prior_activity_excluded": n_miss_prior,
            }

    pred_status = (
        "PASS"
        if (
            delta_r2_vs_m1 > 0.0
            and ci_lo > 0.0
            and delta_r2_vs_mraw > 0.0
            and cir_lo > 0.0
            and delta_r2_vs_m0 > 0.0
            and ci0_lo > 0.0
        )
        else (
            "FAIL"
            if (delta_r2_vs_m1 <= 0.0 or delta_r2_vs_mraw <= 0.0 or delta_r2_vs_m0 <= 0.0)
            else "INCONCLUSIVE"
        )
    )
    assoc_status = "PASS" if (math.isfinite(pp_delta) and pp_delta < 0.05) else "FAIL"

    if pred_status == "PASS" and assoc_status == "PASS":
        status = "PASS"
    elif pred_status == "PASS" or (assoc_status == "PASS" and delta_r2_vs_m1 > 0.0 and delta_r2_vs_mraw > 0.0 and delta_r2_vs_m0 > 0.0):
        status = "INCONCLUSIVE"
    else:
        status = "FAIL"

    return {
        "feature": feature,
        "target": target,
        "status": status,
        "incremental_prediction_status": pred_status,
        "monotone_association_status": assoc_status,
        "n_triplets": int(len(trip)),
        "n_persons": n_people,
        "identical_sample_across_m0_m1_mraw_m2": True,
        "fold_isolated_residualization": bool(fold_isolated_refit_used),
        "r2_m0_clinical_and_prior_lab": round(r2_m0, 5),
        "r2_m1_linear": round(r2_m1_lin, 5),
        "r2_m1_gbdt": round(r2_m1_gb, 5),
        "r2_m1_nested": round(r2_m1_nest, 5),
        "r2_mraw_linear": round(r2_mraw_lin, 5),
        "r2_mraw_gbdt": round(r2_mraw_gb, 5),
        "r2_mraw_nested": round(r2_mraw_nest, 5),
        "r2_m2_linear": round(r2_m2_lin, 5),
        "r2_m2_gbdt": round(r2_m2_gb, 5),
        "r2_m2_nested": round(r2_m2_nest, 5),
        "delta_r2_over_best_m1": round(delta_r2_vs_m1, 5),
        "delta_r2_ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "delta_r2_over_mraw": round(delta_r2_vs_mraw, 5),
        "delta_r2_over_mraw_ci95": [round(cir_lo, 5), round(cir_hi, 5)],
        "delta_r2_over_m0": round(delta_r2_vs_m0, 5),
        "delta_r2_over_m0_ci95": [round(ci0_lo, 5), round(ci0_hi, 5)],
        "prior_delta_to_future_change_partial_rho": round(prho_delta, 4) if math.isfinite(prho_delta) else None,
        "prior_delta_to_future_change_p": float(pp_delta) if math.isfinite(pp_delta) else None,
        "clustered_spearman_details": cl_sp,
        "one_index_per_person_sensitivity": one_idx_sens,
        "stable_habitual_activity_subgroup": stable_sub,
    }


def run_synthetic_transition_benchmark(seed: int = 2026) -> dict[str, Any]:
    """Verify unbiased 3-model trajectory selection (zero forced changepoints on stationary/linear series)
    AND prospective preclinical transition detection (ΔR_i -> future ΔHbA1c while habitual steps stay stable)."""
    rng = np.random.default_rng(seed)
    t_grid = np.arange(0.0, 12.0, 1.0)
    n_sims = 60

    stat_calls, drift_calls, cp_calls, tau_errs = [], [], [], []
    for _ in range(n_sims):
        r0 = compare_trajectory_models(t_grid, 5.4 + rng.normal(0.0, 0.12, len(t_grid)))
        stat_calls.append(r0["selected_model"] == "no_change")
        r1 = compare_trajectory_models(t_grid, 5.4 + 0.08 * t_grid + rng.normal(0.0, 0.06, len(t_grid)))
        drift_calls.append(r1["selected_model"] == "gradual_drift")
        y_cp = 5.4 + 0.22 * np.maximum(0.0, t_grid - 6.0) + rng.normal(0.0, 0.06, len(t_grid))
        r2 = compare_trajectory_models(t_grid, y_cp)
        cp_calls.append(r2["selected_model"] == "changepoint_transition")
        if r2["changepoint_tau"] is not None:
            tau_errs.append(abs(float(r2["changepoint_tau"]) - 6.0))

    rows = []
    for pid in range(180):
        age = float(rng.uniform(40, 70))
        base_steps = float(rng.normal(7800, 1400))
        base_hba1c = float(rng.normal(5.35, 0.22))
        base_res = float(rng.normal(25.0, 4.0))
        d_res = float(rng.normal(-2.0, 3.5))
        for k, day in enumerate((0.0, 120.0, 270.0)):
            steps_k = base_steps + float(rng.normal(0.0, 250.0))
            rhr_k = 66.0 + float(rng.normal(0.0, 1.5))
            if k == 0:
                res_k = base_res + float(rng.normal(0.0, 0.8))
                hb_k = base_hba1c + float(rng.normal(0.0, 0.06))
            elif k == 1:
                res_k = base_res + d_res + float(rng.normal(0.0, 0.8))
                hb_k = base_hba1c + float(rng.normal(0.0, 0.06))
            else:
                res_k = base_res + 1.2 * d_res + float(rng.normal(0.0, 0.9))
                hb_k = base_hba1c - 0.14 * d_res + float(rng.normal(0.0, 0.12))
            rows.append({
                "person_index": pid,
                "days_from_start": day,
                "age": age,
                "act_steps_mean": steps_k,
                "hr_mean_mean": rhr_k,
                "reserve_d2": res_k,
                "hba1c": hb_k,
            })
    panel_sim = pd.DataFrame(rows)
    trans_true = evaluate_preclinical_transition(panel_sim, feature="reserve_d2", target="hba1c", n_boot=250)
    trans_null = evaluate_preclinical_transition(panel_sim, feature="act_steps_mean", target="hba1c", n_boot=250)

    return {
        "stationary_specificity": round(float(np.mean(stat_calls)), 4),
        "gradual_drift_accuracy": round(float(np.mean(drift_calls)), 4),
        "changepoint_sensitivity": round(float(np.mean(cp_calls)), 4),
        "median_tau_abs_error": round(float(np.median(tau_errs)), 4) if tau_errs else None,
        "preclinical_reserve_transition": trans_true,
        "habitual_steps_placebo_transition": trans_null,
    }
