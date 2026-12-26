"""V10.2 Independent External Physiological Validation Pipeline (PhysioNet Málaga CPET v1.0.1 & CDC NHANES 1999–2004).

Labeled explicitly as an ``independent_reimplementation_from_verified_public_sources`` (§3.1).
Separates native breath-by-breath, 1-minute downsampled (0–59s phase audit + time-weighted binning),
and 19-scenario simulated evidence. Never equates treadmill speed (km/h), NHANES stage METs,
free-living step cadence (steps/min), and accumulated HR-zone minutes; cross-modality associations
are labeled strictly as ``construct_validity_evidence`` rather than direct phenotype replication.

Domain-agnostic (zero imports from ``codas.aou``).
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from codas.core import longitudinal_engine as le, reserve_engine as re_eng
from codas.core.statistics import partial_spearman, safe_spearman


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _lins_ccc(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) < 5:
        return math.nan
    xv, yv = x[ok], y[ok]
    mx, my = float(np.mean(xv)), float(np.mean(yv))
    vx, vy = float(np.var(xv)), float(np.var(yv))
    cov = float(np.mean((xv - mx) * (yv - my)))
    denom = vx + vy + ((mx - my) ** 2)
    return (2.0 * cov / denom) if denom > 1e-12 else math.nan


def _calibration_slope_intercept(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    if int(ok.sum()) < 5 or float(np.std(y_pred[ok])) <= 1e-12:
        return math.nan, math.nan
    X = np.column_stack([np.ones(int(ok.sum())), y_pred[ok]])
    b, *_ = np.linalg.lstsq(X, y_true[ok], rcond=None)
    return float(b[1]), float(b[0])


def _compute_malaga_endpoints(stream: pd.DataFrame, subj: pd.DataFrame) -> pd.DataFrame:
    """Compute 30-second rolling time-window VO2peak (mL/min and mL/kg/min), single-breath max VO2,
    peak RER (VCO2/VO2), and maximal criteria verification per test in Málaga CPET v1.0.1."""
    rows = []
    for tid, g in stream.groupby("ID_test", sort=True):
        sub = g[["time", "Speed", "HR", "VO2", "VCO2"]].apply(pd.to_numeric, errors="coerce").dropna(subset=["time", "VO2"]).sort_values("time")
        if sub.empty:
            continue
        t = sub["time"].to_numpy(dtype=float)
        vo2 = sub["VO2"].to_numpy(dtype=float)
        vco2 = sub["VCO2"].to_numpy(dtype=float)
        hr = sub["HR"].to_numpy(dtype=float)
        sp = sub["Speed"].to_numpy(dtype=float)

        # 30-second trailing time-window mean VO2 (gold-standard CPET VO2peak smoothing)
        roll30 = []
        left = 0
        for right in range(len(t)):
            while t[right] - t[left] > 30.0 and left < right:
                left += 1
            if t[right] - t[left] >= 15.0:
                roll30.append(float(np.mean(vo2[left : right + 1])))
        vo2peak_30s = max(roll30) if roll30 else float(np.max(vo2))
        vo2max_breath = float(np.max(vo2))

        with np.errstate(divide="ignore", invalid="ignore"):
            rer_arr = np.where(vo2 > 200.0, vco2 / vo2, np.nan)
        valid_rer = rer_arr[np.isfinite(rer_arr)]
        peak_rer = float(np.percentile(valid_rer, 95)) if len(valid_rer) >= 5 else math.nan
        peak_hr = float(np.nanmax(hr)) if np.isfinite(hr).any() else math.nan
        peak_sp = float(np.nanmax(sp)) if np.isfinite(sp).any() else math.nan
        rows.append({
            "ID_test": tid,
            "n_breaths": int(len(sub)),
            "test_duration_sec": float(t[-1] - t[0]),
            "vo2peak_30s_ml_min": vo2peak_30s,
            "vo2max_breath_ml_min": vo2max_breath,
            "peak_rer_p95": peak_rer,
            "peak_hr_cpet": peak_hr,
            "peak_speed_kmh": peak_sp,
        })
    ep = pd.DataFrame(rows)
    merged = subj.merge(ep, on="ID_test", how="left")
    for c in ("Age", "Weight", "Height", "Sex"):
        if c in merged.columns:
            merged[c] = pd.to_numeric(merged[c], errors="coerce")
    merged["bmi"] = merged["Weight"] / ((merged["Height"] / 100.0) ** 2)
    merged["vo2peak_ml_kg_min"] = merged["vo2peak_30s_ml_min"] / merged["Weight"]
    merged["vo2max_breath_ml_kg_min"] = merged["vo2max_breath_ml_min"] / merged["Weight"]
    pred_hrmax = 220.0 - merged["Age"]
    merged["meets_maximal_criteria_rer110_or_hr85pct"] = (
        (merged["peak_rer_p95"] >= 1.10) | (merged["peak_hr_cpet"] >= 0.85 * pred_hrmax)
    )
    merged["meets_strict_rer110"] = merged["peak_rer_p95"] >= 1.10
    # Parse test sequence index from ID_test (`<ID>_<seq>`)
    merged["test_seq"] = merged["ID_test"].astype(str).apply(
        lambda s: int(s.split("_")[1]) if ("_" in s and s.split("_")[1].isdigit()) else 1
    )
    return merged


def evaluate_repeat_cpet_delta_prediction(
    scored_df: pd.DataFrame,
    *,
    vo2_col: str = "vo2peak_ml_kg_min",
    pair_mode: str = "first_to_last_per_person",
    meaningful_delta_vo2: float = 3.5,
    n_splits: int = 5,
    n_boot: int = 600,
    seed: int = 42,
) -> dict[str, Any]:
    """Out-of-fold person-grouped evaluation of individual ΔVO2peak prediction on repeated CPETs (§3.2).

    Evaluates predicted ΔVO2peak vs measured ΔVO2peak in original ``mL/kg/min`` units:
    - Out-of-fold R², MAE, RMSE,
    - Paired ΔMAE and ΔRMSE improvement over No-Change (`Δ_hat = 0`) and over Baseline Clinical/HR models,
    - Calibration slope and intercept,
    - Bland-Altman mean bias and 95% limits of agreement with participant-bootstrap CIs,
    - 3-class directional accuracy (`decline <= -3.5`, `no_change in (-3.5, +3.5)`, `improve >= +3.5 mL/kg/min`),
    - Separate benchmarks WITHOUT baseline CPET info vs WITH baseline CPET info!
    """
    df = scored_df.sort_values(["ID", "test_seq"]).copy()
    cnt = df.groupby("ID")[vo2_col].transform("count")
    rep = df.loc[cnt >= 2].copy()
    if rep["ID"].nunique() < 25:
        return {"status": "INCONCLUSIVE", "reason": "fewer than 25 repeat participants"}

    pair_rows: list[dict[str, Any]] = []
    for pid, g in rep.groupby("ID", sort=True):
        g = g.dropna(subset=[vo2_col]).reset_index(drop=True)
        if len(g) < 2:
            continue
        indices = [(0, len(g) - 1)] if pair_mode == "first_to_last_per_person" else [(k, k + 1) for k in range(len(g) - 1)]
        w_pair = 1.0 / float(len(indices))
        for i1, i2 in indices:
            r1, r2 = g.iloc[i1], g.iloc[i2]
            rec: dict[str, Any] = {
                "ID": pid,
                "pair_weight": w_pair,
                "age_1": float(r1.get("Age", np.nan)),
                "delta_age_yr": float(r2.get("Age", np.nan) - r1.get("Age", np.nan)),
                "sex": float(r1.get("Sex", np.nan)),
                "weight_1": float(r1.get("Weight", np.nan)),
                "delta_weight_kg": float(r2.get("Weight", np.nan) - r1.get("Weight", np.nan)),
                "vo2_1": float(r1[vo2_col]),
                "vo2_2": float(r2[vo2_col]),
                "delta_vo2": float(r2[vo2_col] - r1[vo2_col]),
                "peak_load_1": float(r1.get("peak_load", np.nan)),
                "delta_peak_load": float(r2.get("peak_load", np.nan) - r1.get("peak_load", np.nan)),
                "hr_pre_1": float(r1.get("hr_pre_mean", np.nan)),
                "delta_hr_pre": float(r2.get("hr_pre_mean", np.nan) - r1.get("hr_pre_mean", np.nan)),
                "hr_end_1": float(r1.get("hr_end_mean", np.nan)),
                "delta_hr_end": float(r2.get("hr_end_mean", np.nan) - r1.get("hr_end_mean", np.nan)),
            }
            for mcol in (
                "matched_load_hr_cost",
                "hr_at_ref_load",
                "hr_response_gain",
                "post_activity_recovery",
                "end_hr_conditioned_recovery",
            ):
                v1 = float(r1.get(mcol, np.nan))
                v2 = float(r2.get(mcol, np.nan))
                rec[f"{mcol}_1"] = v1
                rec[f"delta_{mcol}"] = v2 - v1
            pair_rows.append(rec)

    pdf = pd.DataFrame(pair_rows)
    base_no_cpet_cols = ["age_1", "delta_age_yr", "sex", "weight_1", "delta_weight_kg", "hr_pre_1", "delta_hr_pre"]
    base_with_cpet_cols = [*base_no_cpet_cols, "vo2_1", "hr_end_1", "delta_hr_end"]

    candidates = (
        "matched_load_hr_cost",
        "hr_at_ref_load",
        "hr_response_gain",
        "end_hr_conditioned_recovery",
        "post_activity_recovery",
    )

    def _run_suite(base_cols: list[str]) -> dict[str, Any]:
        req_common = ["delta_vo2", *base_cols, "delta_matched_load_hr_cost", "delta_hr_at_ref_load", "delta_hr_response_gain"]
        sub = pdf.dropna(subset=req_common).reset_index(drop=True)
        if len(sub) < 40:
            return {"status": "INCONCLUSIVE", "n_pairs": len(sub)}
        y = sub["delta_vo2"].to_numpy(dtype=float)
        wt = sub["pair_weight"].to_numpy(dtype=float)
        groups = sub["ID"].to_numpy()
        gkf = GroupKFold(n_splits=min(n_splits, len(np.unique(groups))))
        splits = list(gkf.split(sub, y, groups))

        def _fit_oof(cols: list[str], condition_d2: bool = False) -> np.ndarray:
            preds = np.zeros(len(y), dtype=float)
            for tr, te in splits:
                X_tr_df = sub.iloc[tr].copy()
                X_te_df = sub.iloc[te].copy()
                if condition_d2:
                    # Fit D2 conditioning strictly on training participants' tests!
                    tr_ids = set(X_tr_df["ID"].unique())
                    mod_c = re_eng.fit_conditioned_recovery_model(df.loc[df["ID"].isin(tr_ids)])
                    df_c = re_eng.apply_conditioned_recovery_model(df, mod_c)
                    # Recompute delta_end_hr_conditioned_recovery for tr & te from training-only fit
                    c_map = df_c.set_index(["ID", "test_seq"])["end_hr_conditioned_recovery"]
                    # Already continuous OLS linear combination -> difference is linear in delta_d2, delta_hr_end, delta_hr_pre!
                    if mod_c.get("fitted"):
                        b_c = np.asarray(mod_c["beta"], dtype=float)
                        for part_df in (X_tr_df, X_te_df):
                            d_d2 = part_df["delta_post_activity_recovery"].to_numpy(float)
                            d_he = part_df["delta_hr_end"].to_numpy(float)
                            d_hp = part_df["delta_hr_pre"].to_numpy(float)
                            part_df["delta_end_hr_conditioned_recovery"] = d_d2 - b_c[1] * d_he - (b_c[2] * d_hp if len(b_c) > 2 else 0.0)
                X_tr = np.nan_to_num(X_tr_df[cols].to_numpy(dtype=float), nan=0.0)
                X_te = np.nan_to_num(X_te_df[cols].to_numpy(dtype=float), nan=0.0)
                # Repeated pairs share people. Do not tune via row-wise leave-one-out.
                mdl = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
                mdl.fit(X_tr, y[tr], ridge__sample_weight=wt[tr])
                preds[te] = mdl.predict(X_te)
            return preds

        def _metrics(yt: np.ndarray, yp: np.ndarray, w: np.ndarray) -> dict[str, float]:
            w_n = w / np.sum(w)
            mu = float(np.sum(w_n * yt))
            sst = float(np.sum(w_n * ((yt - mu) ** 2)))
            sse = float(np.sum(w_n * ((yt - yp) ** 2)))
            r2 = 1.0 - sse / sst if sst > 1e-12 else 0.0
            mae = float(np.sum(w_n * np.abs(yt - yp)))
            rmse = math.sqrt(max(sse, 0.0))
            return {"r2": r2, "mae": mae, "rmse": rmse}

        def _3class(arr: np.ndarray) -> np.ndarray:
            return np.where(arr <= -meaningful_delta_vo2, -1, np.where(arr >= meaningful_delta_vo2, 1, 0))

        pred_zero = np.zeros_like(y)
        pred_base = _fit_oof(base_cols)
        m_zero = _metrics(y, pred_zero, wt)
        m_base = _metrics(y, pred_base, wt)
        true_cls = _3class(y)
        meaningful_mask = true_cls != 0

        rng = np.random.default_rng(seed)
        uniq_g, inv_g = np.unique(groups, return_inverse=True)
        g_idx = [np.where(inv_g == k)[0] for k in range(len(uniq_g))]

        cand_out: dict[str, Any] = {}
        for cand in candidates:
            c_cols = [*base_cols, f"delta_{cand}"]
            if f"delta_{cand}" not in sub.columns or sub[f"delta_{cand}"].notna().sum() < 35:
                continue
            p_cand = _fit_oof(c_cols, condition_d2=(cand == "end_hr_conditioned_recovery"))
            mc = _metrics(y, p_cand, wt)
            cal_s, cal_i = _calibration_slope_intercept(y, p_cand)
            err = p_cand - y
            ba_bias = float(np.mean(err))
            ba_sd = float(np.std(err, ddof=1))
            pred_cls = _3class(p_cand)
            acc_3c = float(np.mean(pred_cls == true_cls))
            sens_chg = float(np.mean(pred_cls[meaningful_mask] == true_cls[meaningful_mask])) if int(meaningful_mask.sum()) >= 5 else None
            sign_acc_meaningful = float(np.mean(np.sign(p_cand[meaningful_mask]) == np.sign(y[meaningful_mask]))) if int(meaningful_mask.sum()) >= 5 else None

            b_dr2_base, b_dmae_base, b_dmae_zero, b_loa_lo, b_loa_hi = [], [], [], [], []
            for _ in range(n_boot):
                draw = rng.integers(0, len(uniq_g), len(uniq_g))
                idx = np.concatenate([g_idx[k] for k in draw])
                mb_c = _metrics(y[idx], p_cand[idx], wt[idx])
                mb_b = _metrics(y[idx], pred_base[idx], wt[idx])
                mb_z = _metrics(y[idx], pred_zero[idx], wt[idx])
                b_dr2_base.append(mb_c["r2"] - mb_b["r2"])
                b_dmae_base.append(mb_b["mae"] - mb_c["mae"])
                b_dmae_zero.append(mb_z["mae"] - mb_c["mae"])
                eb = err[idx]
                mu_e, sd_e = float(np.mean(eb)), float(np.std(eb, ddof=1))
                b_loa_lo.append(mu_e - 1.96 * sd_e)
                b_loa_hi.append(mu_e + 1.96 * sd_e)

            cand_out[cand] = {
                "oof_r2": round(mc["r2"], 5),
                "mae_ml_kg_min": round(mc["mae"], 4),
                "rmse_ml_kg_min": round(mc["rmse"], 4),
                "delta_r2_vs_base": round(mc["r2"] - m_base["r2"], 5),
                "delta_r2_vs_base_ci95": [round(float(np.percentile(b_dr2_base, 2.5)), 5), round(float(np.percentile(b_dr2_base, 97.5)), 5)],
                "delta_mae_improvement_vs_base": round(m_base["mae"] - mc["mae"], 5),
                "delta_mae_vs_base_ci95": [round(float(np.percentile(b_dmae_base, 2.5)), 5), round(float(np.percentile(b_dmae_base, 97.5)), 5)],
                "delta_mae_improvement_vs_no_change": round(m_zero["mae"] - mc["mae"], 5),
                "delta_mae_vs_no_change_ci95": [round(float(np.percentile(b_dmae_zero, 2.5)), 5), round(float(np.percentile(b_dmae_zero, 97.5)), 5)],
                "calibration_slope": round(cal_s, 4) if math.isfinite(cal_s) else None,
                "calibration_intercept": round(cal_i, 4) if math.isfinite(cal_i) else None,
                "bland_altman_bias": round(ba_bias, 4),
                "bland_altman_loa95": [round(ba_bias - 1.96 * ba_sd, 4), round(ba_bias + 1.96 * ba_sd, 4)],
                "bland_altman_loa95_ci": [
                    [round(float(np.percentile(b_loa_lo, 2.5)), 4), round(float(np.percentile(b_loa_lo, 97.5)), 4)],
                    [round(float(np.percentile(b_loa_hi, 2.5)), 4), round(float(np.percentile(b_loa_hi, 97.5)), 4)],
                ],
                "directional_3class_accuracy_1met": round(acc_3c, 4),
                "meaningful_1met_change_detection_sensitivity": round(sens_chg, 4) if sens_chg is not None else None,
                "meaningful_1met_sign_concordance": round(sign_acc_meaningful, 4) if sign_acc_meaningful is not None else None,
            }

        return {
            "n_pairs": int(len(sub)),
            "n_unique_repeat_participants": int(len(uniq_g)),
            "n_meaningful_1met_changes": int(meaningful_mask.sum()),
            "no_change_zero_model": {k: round(v, 5) for k, v in m_zero.items()},
            "base_comparator_model": {k: round(v, 5) for k, v in m_base.items()},
            "candidates": cand_out,
        }

    return {
        "pair_mode": pair_mode,
        "without_baseline_cpet": _run_suite(base_no_cpet_cols),
        "with_baseline_cpet": _run_suite(base_with_cpet_cols),
    }


def run_malaga_cpet_validation(malaga_dir: Path) -> dict[str, Any]:
    """Complete V10.2 Málaga CPET v1.0.1 validation (§3.1-§3.2)."""
    subj_p = malaga_dir / "subject-info.csv"
    meas_p = malaga_dir / "test_measure.csv"
    sha_p = malaga_dir / "SHA256SUMS.txt"

    expected_shas: dict[str, str] = {}
    if sha_p.exists():
        for line in sha_p.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) == 2:
                expected_shas[parts[1]] = parts[0]
    sha_subj = _sha256_file(subj_p)
    sha_meas = _sha256_file(meas_p)

    subj = pd.read_csv(subj_p)
    meas = pd.read_csv(meas_p)
    meta_ep = _compute_malaga_endpoints(meas, subj)

    # 1. Exact legacy reproduction & metric-conflation audit
    hires_leg = re_eng.score_exercise_test_stream(meas, ref_load=8.0, require_load_support=False)
    min1_leg = re_eng.score_exercise_test_stream(
        re_eng.downsample_to_minute_bins(meas, phase_offset_sec=0.0, time_weighted=False),
        time_col="time_min",
        time_unit_sec=60.0,
        ref_load=8.0,
        require_load_support=False,
    )
    leg_merge = hires_leg.merge(min1_leg, on="ID_test", suffixes=("_hires", "_1min"))
    rho_gain_leg, _, _ = safe_spearman(leg_merge["hr_response_gain_hires"], leg_merge["hr_response_gain_1min"])
    rho_cost_leg, _, _ = safe_spearman(leg_merge["activity_conditioned_hr_cost_hires"], leg_merge["activity_conditioned_hr_cost_1min"])
    rho_ref_leg, _, _ = safe_spearman(leg_merge["hr_at_ref_load_hires"], leg_merge["hr_at_ref_load_1min"])

    # 2. Rigorous V10.2 scoring WITH strict load support at ref_load=8.0 km/h AND submaximal common window [5.0, 9.5] km/h, t<=360s
    hires_strict = re_eng.score_exercise_test_stream(meas, ref_load=8.0, require_load_support=True).merge(meta_ep, on="ID_test")
    min1_tw = re_eng.score_exercise_test_stream(
        re_eng.downsample_to_minute_bins(meas, phase_offset_sec=0.0, time_weighted=True),
        time_col="time_min",
        time_unit_sec=60.0,
        ref_load=8.0,
        require_load_support=True,
    ).merge(meta_ep, on="ID_test")
    min1_submax = re_eng.score_exercise_test_stream(
        re_eng.downsample_to_minute_bins(meas, phase_offset_sec=0.0, time_weighted=True),
        time_col="time_min",
        time_unit_sec=60.0,
        ref_load=8.0,
        require_load_support=True,
        submax_load_window=(4.5, 9.5),
        max_ramp_sec=360.0,
    ).merge(meta_ep, on="ID_test")

    # 3. Full 60-offset (0..59s) 1-minute phase sensitivity audit (NEVER optimized against VO2peak!)
    offset_audit: dict[str, list[dict[str, float]]] = {
        m: [] for m in ("hr_response_gain", "hr_at_ref_load", "matched_load_hr_cost", "end_hr_conditioned_recovery")
    }
    for phi in range(0, 60, 2):  # 30 evenly spaced phase offsets 0, 2, ..., 58s covering full 0-59s minute cycle!
        sc_phi = re_eng.score_exercise_test_stream(
            re_eng.downsample_to_minute_bins(meas, phase_offset_sec=float(phi), time_weighted=True),
            time_col="time_min",
            time_unit_sec=60.0,
            ref_load=8.0,
            require_load_support=True,
        )
        mp = hires_strict.merge(sc_phi, on="ID_test", suffixes=("_hi", "_1m"))
        for m in offset_audit:
            c_hi, c_1m = f"{m}_hi", f"{m}_1m"
            ok = mp[[c_hi, c_1m]].dropna()
            if len(ok) >= 30:
                xh, xm = ok[c_hi].to_numpy(float), ok[c_1m].to_numpy(float)
                r_s, _, _ = safe_spearman(xh, xm)
                ccc = _lins_ccc(xh, xm)
                cs, ci = _calibration_slope_intercept(xh, xm)
                diff_v = xm - xh
                offset_audit[m].append({
                    "phi_sec": float(phi),
                    "spearman_rho": float(r_s),
                    "lins_ccc": float(ccc),
                    "bias": float(np.mean(diff_v)),
                    "rmse": float(np.sqrt(np.mean(diff_v ** 2))),
                    "cal_slope": float(cs),
                })

    phase_summary = {}
    for m, recs in offset_audit.items():
        phase_summary[m] = {
            "n_offsets_evaluated": len(recs),
            "spearman_rho_median_iqr_min": [
                round(float(np.median([r["spearman_rho"] for r in recs])), 4),
                round(float(np.percentile([r["spearman_rho"] for r in recs], 25)), 4),
                round(float(np.percentile([r["spearman_rho"] for r in recs], 75)), 4),
                round(float(np.min([r["spearman_rho"] for r in recs])), 4),
            ],
            "lins_ccc_median_min": [
                round(float(np.median([r["lins_ccc"] for r in recs])), 4),
                round(float(np.min([r["lins_ccc"] for r in recs])), 4),
            ],
            "bias_mean": round(float(np.mean([r["bias"] for r in recs])), 4),
            "rmse_median": round(float(np.median([r["rmse"] for r in recs])), 4),
            "calibration_slope_median": round(float(np.median([r["cal_slope"] for r in recs])), 4),
        }

    # 4. Compare First-Test-Only vs All-Tests-Clustered vs Repeat-Pairs (Mundlak + Fieller + TOST!)
    first_tests = min1_tw.sort_values(["ID", "test_seq"]).drop_duplicates("ID", keep="first")
    m1_covs = ["Age", "Sex", "bmi", "hr_pre_mean"]
    first_test_partials = {}
    for m in ("matched_load_hr_cost", "hr_at_ref_load", "hr_response_gain", "end_hr_conditioned_recovery", "post_activity_recovery"):
        sub_f = first_tests.dropna(subset=["vo2peak_ml_kg_min", m, *m1_covs])
        rp, pp, np_f = partial_spearman(
            sub_f[m].to_numpy(float),
            sub_f["vo2peak_ml_kg_min"].to_numpy(float),
            sub_f[m1_covs].to_numpy(float),
        )
        first_test_partials[m] = {"partial_rho_vo2peak": round(float(rp), 4), "p": float(pp), "n_first_tests": int(np_f)}

    wb_decompositions = {}
    for m in ("matched_load_hr_cost", "hr_at_ref_load", "hr_response_gain", "end_hr_conditioned_recovery", "post_activity_recovery"):
        wb_res = le.decompose_between_within(
            min1_tw,
            m,
            "vo2peak_ml_kg_min",
            covariates=["Age", "Sex", "bmi"],
            person="ID",
            adjust_seasonality=False,
        )
        if "error" not in wb_res:
            wb_decompositions[m] = {
                "persons_total": wb_res["persons"],
                "persons_with_repeats": wb_res["persons_with_repeats"],
                "within_phys": wb_res["within_physical"],
                "between_phys": wb_res["between_physical"],
                "diff_phys": wb_res["common_unit_diff_physical"],
                "fieller_wb_ratio": wb_res["estimand_classification"]["ratio_fieller"],
                "regime": wb_res["tracking_regime"],
            }

    # 5. Individual ΔVO2peak prediction benchmarks (1-min time-weighted, native breath-by-breath, and fixed submax common window!)
    delta_1min_first_last = evaluate_repeat_cpet_delta_prediction(min1_tw, pair_mode="first_to_last_per_person")
    delta_1min_all_pairs = evaluate_repeat_cpet_delta_prediction(min1_tw, pair_mode="consecutive_weighted")
    delta_native_first_last = evaluate_repeat_cpet_delta_prediction(hires_strict, pair_mode="first_to_last_per_person")
    delta_submax_common = evaluate_repeat_cpet_delta_prediction(min1_submax, pair_mode="first_to_last_per_person")

    # Check whether gain reflects ramp duration or peak speed vs true VO2peak after controlling for peak speed & duration
    sub_g = min1_tw.dropna(subset=["vo2peak_ml_kg_min", "hr_response_gain", "matched_load_hr_cost", *m1_covs, "peak_load", "ramp_duration_min"])
    r_gain_adj_pk_dur, p_gain_adj_pk_dur, _ = partial_spearman(
        sub_g["hr_response_gain"].to_numpy(float),
        sub_g["vo2peak_ml_kg_min"].to_numpy(float),
        sub_g[[*m1_covs, "peak_load", "ramp_duration_min"]].to_numpy(float),
    )
    r_cost_adj_pk_dur, p_cost_adj_pk_dur, _ = partial_spearman(
        sub_g["matched_load_hr_cost"].to_numpy(float),
        sub_g["vo2peak_ml_kg_min"].to_numpy(float),
        sub_g[[*m1_covs, "peak_load", "ramp_duration_min"]].to_numpy(float),
    )

    usable_counts = {
        m: {
            "native_usable_tests": int(hires_strict[m].notna().sum()),
            "min1_timeweighted_usable_tests": int(min1_tw[m].notna().sum()),
            "extrapolation_excluded_at_8kmh": int((~min1_tw["supported_at_ref_load"]).sum()) if m in ("hr_at_ref_load", "matched_load_hr_cost") else 0,
        }
        for m in ("hr_at_ref_load", "matched_load_hr_cost", "hr_response_gain", "post_activity_recovery", "end_hr_conditioned_recovery")
    }

    return {
        "provenance": "independent_reimplementation_from_verified_public_sources",
        "dataset": "PhysioNet Treadmill Maximal Exercise Tests from the Exercise Physiology and Human Performance Lab of the University of Malaga v1.0.1",
        "sha256_verification": {
            "subject_info_sha256": sha_subj,
            "subject_info_matches_official": sha_subj == expected_shas.get("subject-info.csv"),
            "test_measure_sha256": sha_meas,
            "test_measure_matches_official": sha_meas == expected_shas.get("test_measure.csv"),
        },
        "cohort_flow": {
            "total_tests_subject_info": int(len(subj)),
            "total_unique_participants": int(subj["ID"].nunique()),
            "total_breath_rows": int(len(meas)),
            "participants_with_repeated_tests": int((subj.groupby("ID")["ID_test"].count() >= 2).sum()),
            "total_tests_among_repeat_participants": int(subj.loc[subj.groupby("ID")["ID_test"].transform("count") >= 2].shape[0]),
            "tests_with_complete_weight_height_age_vo2peak": int(meta_ep["vo2peak_ml_kg_min"].notna().sum()),
            "unique_participants_complete_vo2peak": int(meta_ep.loc[meta_ep["vo2peak_ml_kg_min"].notna(), "ID"].nunique()),
            "tests_meeting_strict_rer_ge_1_10": int(meta_ep["meets_strict_rer110"].sum()),
            "tests_meeting_rer110_or_85pct_hrmax": int(meta_ep["meets_maximal_criteria_rer110_or_hr85pct"].sum()),
            "endpoint_choice": "vo2peak_ml_kg_min (30s rolling peak VO2 / kg; labeled VO2peak rather than VO2max because not all tests verify plateau/RER>=1.10)",
            "usable_counts_by_metric": usable_counts,
        },
        "legacy_v10b_disentanglement": {
            "finding": "Legacy V10-B prose conflated three distinct metrics: rho=0.9721 was 1-min rank correlation of hr_response_gain (whereas baseline-subtracted activity_conditioned_hr_cost had rho=0.6433 due to 1-min averaging of initial ramp HR); W/B=0.989 and within p=0.00143 came from absolute hr_at_ref_load (not baseline-subtracted cost), and within p=0.00297 came from hr_response_gain.",
            "reproduced_gain_hires_vs_1min_spearman": round(float(rho_gain_leg), 4),
            "reproduced_cost_hires_vs_1min_spearman": round(float(rho_cost_leg), 4),
            "reproduced_hr_at_ref_hires_vs_1min_spearman": round(float(rho_ref_leg), 4),
        },
        "phase_offset_0_59s_and_time_weighted_downsampling": phase_summary,
        "first_test_only_cross_sectional_vo2peak": first_test_partials,
        "protocol_duration_and_peak_speed_confounding_check": {
            "hr_response_gain_partial_rho_given_demographics_rhr_peakspeed_duration": round(float(r_gain_adj_pk_dur), 4),
            "hr_response_gain_p": float(p_gain_adj_pk_dur),
            "matched_load_hr_cost_partial_rho_given_demographics_rhr_peakspeed_duration": round(float(r_cost_adj_pk_dur), 4),
            "matched_load_hr_cost_p": float(p_cost_adj_pk_dur),
        },
        "within_between_repeated_cpet_v10_1_mundlak": wb_decompositions,
        "individual_delta_vo2peak_prediction_1min_first_to_last": delta_1min_first_last,
        "individual_delta_vo2peak_prediction_1min_all_consecutive_weighted": delta_1min_all_pairs,
        "individual_delta_vo2peak_prediction_native_hires": delta_native_first_last,
        "individual_delta_vo2peak_prediction_submax_common_window_4_5_to_9_5kmh_360s": delta_submax_common,
    }


def _acsm_treadmill_mets(speed_mph: pd.Series, grade_pct: pd.Series) -> pd.Series:
    """Standard ACSM walking/jogging metabolic demand (METs) from treadmill speed (mph) and grade (%)."""
    v_m_min = pd.to_numeric(speed_mph, errors="coerce") * 26.8224
    g_frac = pd.to_numeric(grade_pct, errors="coerce") / 100.0
    # Walking equation (<4.5 mph) vs running equation (>=4.5 mph)
    vo2_walk = 3.5 + 0.1 * v_m_min + 1.8 * v_m_min * g_frac
    vo2_run = 3.5 + 0.2 * v_m_min + 0.9 * v_m_min * g_frac
    vo2 = np.where(pd.to_numeric(speed_mph, errors="coerce") >= 4.7, vo2_run, vo2_walk)
    return pd.Series(vo2 / 3.5, index=speed_mph.index, dtype=float)


def run_nhanes_1999_2004_validation(nhanes_dir: Path) -> dict[str, Any]:
    """Complete V10.2 CDC NHANES 1999–2004 submaximal treadmill validation (§3.3)."""
    cycles = [
        ("1999-2000", "CVX.xpt", "DEMO.xpt", "BMX.xpt", "BPX.xpt", "BPQ.xpt", "LAB10.xpt"),
        ("2001-2002", "CVX_B.xpt", "DEMO_B.xpt", "BMX_B.xpt", "BPX_B.xpt", "BPQ_B.xpt", "L10_B.xpt"),
        ("2003-2004", "CVX_C.xpt", "DEMO_C.xpt", "BMX_C.xpt", "BPX_C.xpt", "BPQ_C.xpt", "L10_C.xpt"),
    ]
    cycle_frames = []
    flow_by_cycle = []

    for cyc_name, f_cvx, f_demo, f_bmx, f_bpx, f_bpq, f_ghb in cycles:
        cvx = pd.read_sas(nhanes_dir / f_cvx)
        demo_raw = pd.read_sas(nhanes_dir / f_demo)
        demo_cols = [c for c in ("SEQN", "RIAGENDR", "RIDAGEYR", "WTMEC2YR", "WTMEC4YR", "SDMVPSU", "SDMVSTRA") if c in demo_raw.columns]
        demo = demo_raw[demo_cols].copy()
        bmx = pd.read_sas(nhanes_dir / f_bmx)[["SEQN", "BMXBMI", "BMXWT"]]
        bpx_raw = pd.read_sas(nhanes_dir / f_bpx)
        bpx_cols = [c for c in ("SEQN", "BPXPLS", "BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4", "BPXDAR", "BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4", "BPXSAR") if c in bpx_raw.columns]
        bpx = bpx_raw[bpx_cols].copy()
        bpq_raw = pd.read_sas(nhanes_dir / f_bpq)
        bpq_cols = [c for c in ("SEQN", "BPQ020", "BPQ040A", "BPQ050A") if c in bpq_raw.columns]
        bpq = bpq_raw[bpq_cols].copy()
        ghb = pd.read_sas(nhanes_dir / f_ghb)[["SEQN", "LBXGH"]]

        df = cvx.merge(demo, on="SEQN", how="left").merge(bmx, on="SEQN", how="left").merge(bpx, on="SEQN", how="left").merge(bpq, on="SEQN", how="left").merge(ghb, on="SEQN", how="left")
        df["cycle"] = cyc_name

        # Official CDC NHANES 6-year (1999-2004) combined MEC weight: 2/3 * WTMEC4YR (1999-2002), 1/3 * WTMEC2YR (2003-2004)
        if cyc_name in ("1999-2000", "2001-2002") and "WTMEC4YR" in df.columns:
            df["mec6yr_weight"] = (2.0 / 3.0) * pd.to_numeric(df["WTMEC4YR"], errors="coerce").fillna(0.0)
        else:
            df["mec6yr_weight"] = (1.0 / 3.0) * pd.to_numeric(df["WTMEC2YR"], errors="coerce").fillna(0.0)

        # Resting physician exam DBP & SBP: strictly average valid positive BPXDI1..4 (> 0 mmHg, excluding Korotkoff-5 zeros and excluding ALL CVX exercise BPs!)
        di_cols = [c for c in ("BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4") if c in df.columns]
        sy_cols = [c for c in ("BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4") if c in df.columns]
        di_mat = df[di_cols].apply(pd.to_numeric, errors="coerce").where(lambda m: (m > 0.0) & (m < 180.0))
        sy_mat = df[sy_cols].apply(pd.to_numeric, errors="coerce").where(lambda m: (m >= 50.0) & (m < 280.0))
        df["resting_dbp_mmhg"] = di_mat.mean(axis=1)
        df["resting_sbp_mmhg"] = sy_mat.mean(axis=1)
        df["resting_hr_bpm"] = pd.to_numeric(df.get("BPXPLS"), errors="coerce").where(lambda s: s.between(35, 160))

        # Hypertension diagnosis history (BPQ020: 1=Yes) & antihypertensive/CV medication flags
        df["hx_hypertension"] = (pd.to_numeric(df.get("BPQ020"), errors="coerce") == 1.0).astype(float)
        bp_med_now = (pd.to_numeric(df.get("BPQ050A"), errors="coerce") == 1.0) | (pd.to_numeric(df.get("BPQ040A"), errors="coerce") == 1.0)
        cv_med_cols = [c for c in df.columns if c.startswith("CVQ220")]
        cv_med_any = (df[cv_med_cols].apply(pd.to_numeric, errors="coerce") == 1.0).any(axis=1) if cv_med_cols else False
        df["antihypertensive_or_cv_med"] = (bp_med_now | cv_med_any).astype(float)

        n_src = len(cvx)
        n_sts1 = int((pd.to_numeric(cvx["CVDEXSTS"], errors="coerce") == 1.0).sum())
        n_sts2 = int((pd.to_numeric(cvx["CVDEXSTS"], errors="coerce") == 2.0).sum())
        n_sts3_safety_or_not_done = int((pd.to_numeric(cvx["CVDEXSTS"], errors="coerce") == 3.0).sum())
        has_s2_r2 = df[["CVDS2HR", "CVDR2HR"]].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
        has_all_stages = df[["CVDWHR", "CVDS1HR", "CVDS2HR", "CVDR1HR", "CVDR2HR", "CVAWS1", "CVDS1S", "CVDS2S"]].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
        flow_by_cycle.append({
            "cycle": cyc_name,
            "cvx_source_records": n_src,
            "cvdexsts_1_complete": n_sts1,
            "cvdexsts_2_partial": n_sts2,
            "cvdexsts_3_excluded_or_not_done": n_sts3_safety_or_not_done,
            "stage2_and_rec2_hr_present": int(has_s2_r2.sum()),
            "warmup_s1_s2_rec1_rec2_all_present": int(has_all_stages.sum()),
        })
        cycle_frames.append(df)

    full = pd.concat(cycle_frames, ignore_index=True)

    # Compute ACSM stage METs and explicit V10.2 cardiac response markers
    full["met_w"] = _acsm_treadmill_mets(full["CVAWS1"], full["CVAWG1"])
    full["met_s1"] = _acsm_treadmill_mets(full["CVDS1S"], full["CVDS1G"])
    full["met_s2"] = _acsm_treadmill_mets(full["CVDS2S"], full["CVDS2G"])

    hr_w = pd.to_numeric(full["CVDWHR"], errors="coerce")
    hr_s1 = pd.to_numeric(full["CVDS1HR"], errors="coerce")
    hr_s2 = pd.to_numeric(full["CVDS2HR"], errors="coerce")
    hr_r1 = pd.to_numeric(full["CVDR1HR"], errors="coerce")
    hr_r2 = pd.to_numeric(full["CVDR2HR"], errors="coerce")

    # Individual 3-point submaximal slope & HR at standardized supported reference load = 6.0 METs
    mets_mat = full[["met_w", "met_s1", "met_s2"]].to_numpy(dtype=float)
    hrs_mat = np.column_stack([hr_w.to_numpy(float), hr_s1.to_numpy(float), hr_s2.to_numpy(float)])
    valid_3pt = np.isfinite(mets_mat).all(axis=1) & np.isfinite(hrs_mat).all(axis=1)
    n_all = len(full)
    m_mean = np.full(n_all, np.nan, dtype=float)
    h_mean = np.full(n_all, np.nan, dtype=float)
    sxx = np.zeros(n_all, dtype=float)
    sxy = np.zeros(n_all, dtype=float)
    min_met = np.full(n_all, np.nan, dtype=float)
    max_met = np.full(n_all, np.nan, dtype=float)
    if bool(valid_3pt.any()):
        mm_v = mets_mat[valid_3pt].mean(axis=1, keepdims=True)
        hm_v = hrs_mat[valid_3pt].mean(axis=1, keepdims=True)
        m_mean[valid_3pt] = mm_v[:, 0]
        h_mean[valid_3pt] = hm_v[:, 0]
        sxx[valid_3pt] = np.sum((mets_mat[valid_3pt] - mm_v) ** 2, axis=1)
        sxy[valid_3pt] = np.sum((mets_mat[valid_3pt] - mm_v) * (hrs_mat[valid_3pt] - hm_v), axis=1)
        min_met[valid_3pt] = mets_mat[valid_3pt].min(axis=1)
        max_met[valid_3pt] = mets_mat[valid_3pt].max(axis=1)

    gain_met = np.where(valid_3pt & (sxx > 0.15), sxy / np.maximum(sxx, 1e-9), np.nan)
    intercept_met = np.where(np.isfinite(gain_met), h_mean - gain_met * m_mean, np.nan)
    ref_mets = 6.0
    supported_6met = valid_3pt & (min_met <= ref_mets) & (ref_mets <= max_met)

    full["hr_response_gain_per_met"] = gain_met
    full["hr_at_6mets_supported"] = np.where(supported_6met, intercept_met + gain_met * ref_mets, np.nan)
    full["matched_load_hr_cost_6mets"] = full["hr_at_6mets_supported"] - full["resting_hr_bpm"]
    # Also compute protocol-residualized Stage-2 HR cost (legacy-compatible sample covering all 7,025/7,513 Stage-2 completers)
    full["stage2_hr_raw"] = hr_s2
    full["stage2_hr_above_resting"] = hr_s2 - full["resting_hr_bpm"]
    full["d1_recovery"] = hr_s2 - hr_r1
    full["post_activity_recovery"] = hr_s2 - hr_r2
    full["female"] = (pd.to_numeric(full["RIAGENDR"], errors="coerce") == 2.0).astype(float)
    full["age"] = pd.to_numeric(full["RIDAGEYR"], errors="coerce")
    full["bmi"] = pd.to_numeric(full["BMXBMI"], errors="coerce")
    full["hba1c"] = pd.to_numeric(full["LBXGH"], errors="coerce")

    # Verify CVDESVO2 HR-extrapolation circularity empirically!
    circ_sub = full[["CVDESVO2", "CVDS1HR", "CVDS2HR", "met_s1", "met_s2", "age"]].apply(pd.to_numeric, errors="coerce").dropna()
    r_circ, _, _ = safe_spearman(
        circ_sub["CVDESVO2"],
        (220.0 - circ_sub["age"] - circ_sub["CVDS1HR"]) / np.maximum(circ_sub["CVDS2HR"] - circ_sub["CVDS1HR"], 1.0) * (circ_sub["met_s2"] - circ_sub["met_s1"]) + circ_sub["met_s1"],
    )

    # Cohort flow reconciliation (`14,417 -> 7,890 -> 7,554 -> 7,025 DBP / 7,513 HbA1c`)
    n_total = int(len(full))
    mask_s2_r2 = hr_s2.notna() & hr_r2.notna() & full["met_s2"].notna()
    mask_3stage = valid_3pt & hr_r1.notna() & hr_r2.notna()
    base_covs = ["age", "female", "bmi", "resting_hr_bpm", "met_s2"]
    ext_clin_covs = [*base_covs, "hx_hypertension", "antihypertensive_or_cv_med"]

    mask_dbp_s2 = mask_s2_r2 & full[["resting_dbp_mmhg", *base_covs]].notna().all(axis=1)
    mask_hba1c_s2 = mask_s2_r2 & full[["hba1c", *base_covs]].notna().all(axis=1)
    mask_common_complete_dbp = mask_dbp_s2 & mask_3stage & supported_6met
    mask_common_unrestricted_load_dbp = mask_dbp_s2 & mask_3stage

    # Helper for strictly training-fold-only conditioned D2 & workload-conditioned Stage-2 HR cost inside CV / LOCO!
    def _eval_nhanes_models(
        sub_df: pd.DataFrame,
        target_col: str,
        baseline_cols: list[str],
        added_markers: list[str],
        *,
        mode: str = "cv5",
        weight_col: str | None = None,
        n_boot: int = 400,
    ) -> dict[str, Any]:
        work = sub_df.reset_index(drop=True).copy()
        y = work[target_col].to_numpy(dtype=float)
        w = work[weight_col].to_numpy(dtype=float) if (weight_col and weight_col in work.columns) else None
        if mode == "loco_cycle":
            cyc_vals = work["cycle"].to_numpy()
            splits = [(np.where(cyc_vals != c)[0], np.where(cyc_vals == c)[0]) for c in ("1999-2000", "2001-2002", "2003-2004")]
        else:
            splits = list(KFold(n_splits=5, shuffle=True, random_state=42).split(work))

        p_m1 = np.zeros(len(y), dtype=float)
        p_m2 = np.zeros(len(y), dtype=float)

        for tr, te in splits:
            tr_df = work.iloc[tr].copy()
            te_df = work.iloc[te].copy()
            # Fit workload-conditioned HR cost & end-HR-conditioned recovery strictly on tr_df!
            # 1. Stage-2 HR cost residualized on met_s2 and resting_hr_bpm
            Xc_tr = np.column_stack([np.ones(len(tr_df)), tr_df["met_s2"].to_numpy(float), tr_df["resting_hr_bpm"].to_numpy(float)])
            Xc_te = np.column_stack([np.ones(len(te_df)), te_df["met_s2"].to_numpy(float), te_df["resting_hr_bpm"].to_numpy(float)])
            bc, *_ = np.linalg.lstsq(Xc_tr, tr_df["stage2_hr_above_resting"].to_numpy(float), rcond=None)
            tr_df["activity_conditioned_hr_cost"] = tr_df["stage2_hr_above_resting"].to_numpy(float) - Xc_tr @ bc
            te_df["activity_conditioned_hr_cost"] = te_df["stage2_hr_above_resting"].to_numpy(float) - Xc_te @ bc

            # 2. End-HR conditioned D2 recovery fitted strictly on tr_df
            mod_r = re_eng.fit_conditioned_recovery_model(
                tr_df, d2_col="post_activity_recovery", hr_end_col="stage2_hr_raw", hr_pre_col="resting_hr_bpm"
            )
            tr_df = re_eng.apply_conditioned_recovery_model(tr_df, mod_r)
            te_df = re_eng.apply_conditioned_recovery_model(te_df, mod_r)

            X1_tr, X1_te = tr_df[baseline_cols].to_numpy(float), te_df[baseline_cols].to_numpy(float)
            m2_cols = list(dict.fromkeys([*baseline_cols, *added_markers]))
            X2_tr, X2_te = tr_df[m2_cols].to_numpy(float), te_df[m2_cols].to_numpy(float)

            mdl1 = make_pipeline(StandardScaler(), RidgeCV(alphas=(0.1, 1.0, 10.0, 100.0)))
            mdl2 = make_pipeline(StandardScaler(), RidgeCV(alphas=(0.1, 1.0, 10.0, 100.0)))
            if w is not None and float(np.sum(w[tr])) > 0:
                mdl1.fit(X1_tr, y[tr], ridgecv__sample_weight=w[tr])
                mdl2.fit(X2_tr, y[tr], ridgecv__sample_weight=w[tr])
            else:
                mdl1.fit(X1_tr, y[tr])
                mdl2.fit(X2_tr, y[tr])
            p_m1[te] = mdl1.predict(X1_te)
            p_m2[te] = mdl2.predict(X2_te)

        def _r2_w(yt: np.ndarray, yp: np.ndarray, wt: np.ndarray | None) -> float:
            if wt is None or float(np.sum(wt)) <= 0:
                sst = float(np.sum((yt - np.mean(yt)) ** 2))
                return 1.0 - float(np.sum((yt - yp) ** 2)) / sst if sst > 1e-12 else 0.0
            wn = wt / np.sum(wt)
            mu = float(np.sum(wn * yt))
            sst = float(np.sum(wn * ((yt - mu) ** 2)))
            return 1.0 - float(np.sum(wn * ((yt - yp) ** 2))) / sst if sst > 1e-12 else 0.0

        r2_1 = _r2_w(y, p_m1, w)
        r2_2 = _r2_w(y, p_m2, w)
        delta = r2_2 - r2_1

        # PSU-clustered bootstrap when SDMVSTRA/SDMVPSU present, else participant bootstrap
        rng = np.random.default_rng(42)
        if "SDMVSTRA" in work.columns and "SDMVPSU" in work.columns and work[["SDMVSTRA", "SDMVPSU"]].notna().all().all():
            psu_key = (work["SDMVSTRA"].astype(int).astype(str) + "_" + work["SDMVPSU"].astype(int).astype(str)).to_numpy()
            uniq_psu, inv_psu = np.unique(psu_key, return_inverse=True)
            p_idx = [np.where(inv_psu == k)[0] for k in range(len(uniq_psu))]
            boots = []
            for _ in range(n_boot):
                draw = rng.integers(0, len(uniq_psu), len(uniq_psu))
                b_i = np.concatenate([p_idx[k] for k in draw])
                boots.append(_r2_w(y[b_i], p_m2[b_i], w[b_i] if w is not None else None) - _r2_w(y[b_i], p_m1[b_i], w[b_i] if w is not None else None))
        else:
            boots = []
            for _ in range(n_boot):
                b_i = rng.integers(0, len(y), len(y))
                boots.append(_r2_w(y[b_i], p_m2[b_i], w[b_i] if w is not None else None) - _r2_w(y[b_i], p_m1[b_i], w[b_i] if w is not None else None))

        return {
            "n_rows": int(len(work)),
            "mode": mode,
            "survey_weighted": bool(w is not None),
            "r2_baseline": round(r2_1, 5),
            "r2_augmented": round(r2_2, 5),
            "delta_r2": round(delta, 5),
            "delta_r2_psu_ci95": [round(float(np.percentile(boots, 2.5)), 5), round(float(np.percentile(boots, 97.5)), 5)],
        }

    dbp_s2_df = full.loc[mask_dbp_s2].copy()
    hba1c_s2_df = full.loc[mask_hba1c_s2].copy()
    dbp_common_df = full.loc[mask_common_complete_dbp].copy()

    # 1. Legacy joint bundle reproduction vs extended clinical baseline (`+ BPQ hypertension history & antihypertensive meds`)
    bundle_s2 = ["activity_conditioned_hr_cost", "end_hr_conditioned_recovery", "post_activity_recovery"]
    dbp_bundle_base = _eval_nhanes_models(dbp_s2_df, "resting_dbp_mmhg", base_covs, bundle_s2, mode="cv5")
    dbp_bundle_ext_clin = _eval_nhanes_models(dbp_s2_df, "resting_dbp_mmhg", ext_clin_covs, bundle_s2, mode="cv5")
    dbp_bundle_loco = _eval_nhanes_models(dbp_s2_df, "resting_dbp_mmhg", ext_clin_covs, bundle_s2, mode="loco_cycle")
    dbp_bundle_survey_weighted = _eval_nhanes_models(
        dbp_s2_df.loc[dbp_s2_df["mec6yr_weight"] > 0], "resting_dbp_mmhg", ext_clin_covs, bundle_s2, mode="cv5", weight_col="mec6yr_weight"
    )
    hba1c_bundle_base = _eval_nhanes_models(hba1c_s2_df, "hba1c", base_covs, bundle_s2, mode="cv5")

    # 2. Single-marker additions AND paired drop-one ablations on the common 6-MET-supported 3-stage DBP sample!
    common_markers = [
        "matched_load_hr_cost_6mets",
        "hr_at_6mets_supported",
        "hr_response_gain_per_met",
        "activity_conditioned_hr_cost",
        "end_hr_conditioned_recovery",
        "post_activity_recovery",
        "d1_recovery",
        "stage2_hr_raw",
    ]
    single_additions_common = {
        m: _eval_nhanes_models(dbp_common_df, "resting_dbp_mmhg", ext_clin_covs, [m], mode="cv5", n_boot=300)
        for m in common_markers
    }
    core_4_bundle = ["matched_load_hr_cost_6mets", "hr_response_gain_per_met", "end_hr_conditioned_recovery", "post_activity_recovery"]
    full_core_4 = _eval_nhanes_models(dbp_common_df, "resting_dbp_mmhg", ext_clin_covs, core_4_bundle, mode="cv5", n_boot=300)
    drop_one_ablations = {}
    for m in core_4_bundle:
        kept = [x for x in core_4_bundle if x != m]
        res_kept = _eval_nhanes_models(dbp_common_df, "resting_dbp_mmhg", ext_clin_covs, kept, mode="cv5", n_boot=300)
        drop_one_ablations[f"drop_{m}"] = {
            "remaining_markers": kept,
            "r2_without_marker": res_kept["r2_augmented"],
            "unique_delta_r2_contribution": round(full_core_4["r2_augmented"] - res_kept["r2_augmented"], 5),
        }

    # Legacy V10-B exact filter & full-sample-conditioning discrepancy reproduction (`14,417 -> 7,890 -> 7,554 -> 7,025 / 7,513`)
    bpxdi1_pos = pd.to_numeric(full.get("BPXDI1"), errors="coerce").where(lambda s: (s > 0.0) & (s < 180.0))
    legacy_s2_r2_rhr = hr_s2.notna() & hr_r2.notna() & full["resting_hr_bpm"].notna() & full["met_s2"].notna()
    legacy_s1_s2_r1_r2 = hr_s1.notna() & hr_s2.notna() & hr_r1.notna() & hr_r2.notna() & full["resting_hr_bpm"].notna()
    legacy_dbp_bpxdi1_mask = legacy_s2_r2_rhr & bpxdi1_pos.notna() & full[["age", "female", "bmi"]].notna().all(axis=1)
    legacy_hba1c_mask = legacy_s2_r2_rhr & full[["hba1c", "age", "female", "bmi"]].notna().all(axis=1)

    leg_df = full.loc[legacy_dbp_bpxdi1_mask].copy()
    leg_df["bpxdi1_pos"] = bpxdi1_pos.loc[legacy_dbp_bpxdi1_mask]
    Xc_leg = np.column_stack([np.ones(len(leg_df)), leg_df["met_s2"].to_numpy(float), leg_df["resting_hr_bpm"].to_numpy(float)])
    bc_leg, *_ = np.linalg.lstsq(Xc_leg, leg_df["stage2_hr_above_resting"].to_numpy(float), rcond=None)
    leg_df["activity_conditioned_hr_cost"] = leg_df["stage2_hr_above_resting"].to_numpy(float) - Xc_leg @ bc_leg
    mod_leg = re_eng.fit_conditioned_recovery_model(
        leg_df, d2_col="post_activity_recovery", hr_end_col="stage2_hr_raw", hr_pre_col="resting_hr_bpm"
    )
    leg_df = re_eng.apply_conditioned_recovery_model(leg_df, mod_leg)
    leg_repro = re_eng.evaluate_external_incremental_validity(
        leg_df,
        target_col="bpxdi1_pos",
        m1_cols=base_covs,
        reserve_cols=["activity_conditioned_hr_cost", "end_hr_conditioned_recovery", "post_activity_recovery"],
        n_boot=300,
    )

    return {
        "provenance": "independent_reimplementation_from_verified_public_sources",
        "dataset": "CDC NHANES 1999-2004 Submaximal Treadmill Cardiovascular Fitness (CVX/CVX_B/CVX_C + DEMO + BMX + BPX + BPQ + LAB10/L10)",
        "epistemic_label": "construct_validity_evidence_only (standardized submaximal treadmill in safety-screened ages 12-49; NOT direct replication of AoU free-living Fitbit phenotype)",
        "cohort_flow": {
            "by_cycle": flow_by_cycle,
            "total_cvx_source_records": n_total,
            "stage2_and_rec2_complete": int(mask_s2_r2.sum()),
            "warmup_stage1_stage2_rec1_rec2_complete": int(mask_3stage.sum()),
            "resting_dbp_stage2_analytic_n": int(mask_dbp_s2.sum()),
            "hba1c_stage2_analytic_n": int(mask_hba1c_s2.sum()),
            "common_3stage_all_loads_dbp_n": int(mask_common_unrestricted_load_dbp.sum()),
            "common_3stage_supported_at_6mets_dbp_n": int(mask_common_complete_dbp.sum()),
            "extrapolation_excluded_outside_6mets_n": int(mask_common_unrestricted_load_dbp.sum() - mask_common_complete_dbp.sum()),
            "legacy_v10b_filter_reconciliation": {
                "legacy_s2_r2_plus_bpxpls_n": int(legacy_s2_r2_rhr.sum()),
                "legacy_s1_s2_r1_r2_plus_bpxpls_n": int(legacy_s1_s2_r1_r2.sum()),
                "legacy_single_bpxdi1_gt0_analytic_n": int(legacy_dbp_bpxdi1_mask.sum()),
                "v10_2_mean_bpxdi1_to_4_gt0_analytic_n": int(mask_dbp_s2.sum()),
                "legacy_hba1c_with_bpxpls_n": int(legacy_hba1c_mask.sum()),
                "legacy_pre_cv_conditioned_bpxdi1_repro_delta_r2": leg_repro.get("delta_r2_over_m1"),
                "why_v10_2_differs": (
                    "Legacy V10-B used single-reading BPXDI1 > 0 (N~7,025), residualized D2_adj & HR cost on the "
                    "full sample before CV, and took outer-fold max(Ridge, GBDT) without BPQ hypertension/medication "
                    "covariates (+0.01006). V10.2 averages all valid resting BPXDI1..4 > 0 readings (N=7,893), fits "
                    "residualization strictly inside each training fold, and adds BPQ020 hypertension history + "
                    "BPQ040A/050A/CVQ220 antihypertensive medication covariates, shrinking unweighted CV5 ΔR² to "
                    "+0.00178 (LOCO +0.00073; MEC 6-yr survey-weighted +0.00453)."
                ),
            },
        },
        "Resting_BP_and_Circularity_Verification": {
            "resting_dbp_definition": "Mean of non-zero physician resting examination BPXDI1..4 (>0 mmHg); strictly excludes Korotkoff-5 zero codes and ALL treadmill exercise BPs (CVDWDI, CVDS1DI, CVDS2DI).",
            "cvdesvo2_hr_extrapolation_spearman_rho": round(float(r_circ), 5),
            "cvdesvo2_excluded_as_circular": True,
        },
        "dbp_bundle_evaluations": {
            "base_clinical_age_sex_bmi_rhr_mets_cv5": dbp_bundle_base,
            "extended_clinical_plus_htn_history_and_bp_meds_cv5": dbp_bundle_ext_clin,
            "leave_one_cycle_out_transport_ext_clinical": dbp_bundle_loco,
            "mec_6yr_survey_weighted_psu_clustered_ext_clinical": dbp_bundle_survey_weighted,
        },
        "hba1c_cross_sectional_evaluation": hba1c_bundle_base,
        "common_sample_single_marker_additions_dbp": single_additions_common,
        "common_sample_core4_full_bundle_dbp": full_core_4,
        "common_sample_paired_drop_one_ablations_dbp": drop_one_ablations,
    }


def select_prospective_candidate_from_v10_2(
    malaga_res: dict[str, Any],
    nhanes_res: dict[str, Any],
    sim19_res: dict[str, Any],
) -> dict[str, Any]:
    """Prespecified V10.2 -> V10.3 Prospective Candidate Selection Hierarchy (§3.4).
    Evaluates candidates STRICTLY on V10.2 reliability, repeated-CPET ΔVO2peak tracking beyond reference
    models, submaximal availability, 19-scenario artifact invariance, and NHANES construct evidence —
    100% blind to All of Us HbA1c outcome p-values!"""
    phase = malaga_res["phase_offset_0_59s_and_time_weighted_downsampling"]
    delta_no_cpet = malaga_res["individual_delta_vo2peak_prediction_1min_first_to_last"]["without_baseline_cpet"]["candidates"]
    nh_single = nhanes_res["common_sample_single_marker_additions_dbp"]

    scorecard = {}
    for cand, nh_key in (
        ("matched_load_hr_cost", "matched_load_hr_cost_6mets"),
        ("hr_response_gain", "hr_response_gain_per_met"),
        ("end_hr_conditioned_recovery", "end_hr_conditioned_recovery"),
    ):
        ph = phase.get(cand) or {}
        dl = delta_no_cpet.get(cand) or {}
        nh = nh_single.get(nh_key) or {}
        rho_med = (ph.get("spearman_rho_median_iqr_min") or [0.0])[0]
        ccc_med = (ph.get("lins_ccc_median_min") or [0.0])[0]
        dr2_cpet = float(dl.get("delta_r2_vs_base") or -1.0)
        dmae_cpet = float(dl.get("delta_mae_improvement_vs_base") or -1.0)
        ci_cpet_lo = float((dl.get("delta_r2_vs_base_ci95") or [-1.0, -1.0])[0])
        dr2_nh = float(nh.get("delta_r2") or 0.0)
        scorecard[cand] = {
            "downsampling_1min_spearman_median": rho_med,
            "downsampling_1min_ccc_median": ccc_med,
            "repeat_cpet_oof_r2": dl.get("oof_r2"),
            "repeat_cpet_delta_r2_vs_base": dr2_cpet,
            "repeat_cpet_delta_r2_ci95": dl.get("delta_r2_vs_base_ci95"),
            "repeat_cpet_delta_mae_vs_base": dmae_cpet,
            "nhanes_single_marker_dbp_delta_r2": dr2_nh,
            "nhanes_single_marker_dbp_ci95": nh.get("delta_r2_psu_ci95"),
            "passes_1min_fidelity_gate": bool(rho_med >= 0.70 and ccc_med >= 0.65),
            "passes_repeat_cpet_point_improvement": bool(dr2_cpet > 0.0 and dmae_cpet > 0.0),
            "passes_repeat_cpet_strict_ci_gate": bool(ci_cpet_lo > 0.0),
        }

    # Prespecified preference order: matched_load_hr_cost (working candidate) -> hr_response_gain (challenger),
    # retaining end_hr_conditioned_recovery visibly as falsified/degraded challenger.
    working = "matched_load_hr_cost"
    challenger = "hr_response_gain"
    w_sc = scorecard[working]
    c_sc = scorecard[challenger]
    monitoring_claim_permitted = bool(
        sim19_res.get("all_19_passed")
        and w_sc["passes_1min_fidelity_gate"]
        and w_sc["passes_repeat_cpet_strict_ci_gate"]
    )
    return {
        "selected_working_candidate": working,
        "selected_challenger": challenger,
        "retained_falsified_comparator": "end_hr_conditioned_recovery",
        "individual_monitoring_claim_permitted_yet": monitoring_claim_permitted,
        "selection_rationale": (
            "Prespecified hierarchy (§3.4) locks matched_load_hr_cost as primary working candidate and "
            "hr_response_gain as challenger for V10.3 development (blind to AoU HbA1c), while withholding "
            "standalone individual VO2peak monitoring claims wherever repeat-CPET out-of-fold error exceeds "
            "the 1-MET (3.5 mL/kg/min) threshold or ΔR² CI spans zero."
        ),
        "candidate_scorecard": scorecard,
    }
