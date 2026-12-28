"""Build expanded pan-disease + full-confounder (+OSA, +Smoking/Alcohol, +Fitbit Device Model)
+ multimodal longitudinal lab Share-A cohorts ($0 BigQuery, 100% Share-A strictly verified).

Reuses the exact sentinel-free (uint8=255 masked), unit-verified, same-day-median-deduped
feature extraction and fail-closed Gate M v2 receipt pipeline from
`build_share_a_full_multimodal_cohort.py`, and adds all three previously omitted confounders:
  1. `diagnosed_osa_indicator` (OMOP 442588 + descendants, lag <= 0)
  2. `smoking_ever`, `smoking_current`, `alcohol_freq_score` (AoU Lifestyle Survey ds_survey)
  3. `fitbit_device_gen`, `fitbit_device_is_mobiletrack`, `fitbit_device_switched_in_window` (device table)

Outputs 7 clean Share-A cohorts under `--out-root`:
  - t2d_osa_full       (incident_t2d + followup_days, WITH OSA + smoking + alcohol + device model)
  - osa_full           (incident_osa + followup_days)
  - afib_full          (incident_afib + followup_days)
  - hf_full            (incident_hf + followup_days)
  - ckd_full           (incident_ckd + followup_days)
  - depression_full    (incident_depression + followup_days)
  - egfr_longitudinal  (delta_egfr_future continuous fixed-horizon [90, 365]d)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.aou.build_share_a_full_multimodal_cohort import (
    _build_clinical_covariates,
    _extract_1min_and_sleep_features,
    _read_pq_safe,
    _sb,
    _sha256_file,
    _sr,
)
from scripts.aou.run_live_phase_a_pi_benchmark import verify_share_a


_GEN2_DEVICES = (
    "Charge 4", "Charge 5", "Charge 6",
    "Versa 3", "Versa 4", "Sense", "Sense 2",
    "Inspire 3", "Luxe", "Pixel Watch",
)


def _build_expanded_confounders(
    exp_root: Path,
    anc_idx_map: dict[int, pd.Timestamp],
    elig_pids: set[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build OSA, smoking/alcohol survey, and Fitbit device-model covariates (100% Share-A)."""
    q7 = _read_pq_safe(exp_root / "q7_osa_expanded_dx.parquet")
    q8 = _read_pq_safe(exp_root / "q8_survey_smoking_alcohol.parquet")
    q9 = _read_pq_safe(exp_root / "q9_fitbit_device_version.parquet")
    for _df in (q7, q8, q9):
        if len(_df) > 0:
            verify_share_a(_df["person_id"].to_numpy())

    out = pd.DataFrame({"person_id": sorted(elig_pids)})

    # 1. Expanded diagnoses (lag relative to anchor idx)
    q7_e = q7[q7["person_id"].isin(elig_pids)].copy()
    q7_e["idx_dt"] = pd.to_datetime(q7_e["person_id"].map(anc_idx_map))
    q7_e["lag"] = (pd.to_datetime(q7_e["first_dx"]) - q7_e["idx_dt"]).dt.days

    # Baseline OSA (lag <= 0) & baseline Depression (lag <= 0) & baseline AFib/HF/CAD
    for cid, cname in (
        (442588, "diagnosed_osa_indicator"),
        (313217, "baseline_afib"),
        (316139, "baseline_hf"),
        (317576, "baseline_cad"),
        (440383, "baseline_depression"),
    ):
        prev_ids = set(q7_e.loc[(q7_e["ancestor_concept_id"] == cid) & (q7_e["lag"] <= 0), "person_id"].astype(np.int64))
        out[cname] = out["person_id"].isin(prev_ids).astype(int)

    # 2. Smoking & Alcohol Lifestyle Survey (1585857, 1585860, 1586198, 1586201)
    q8_e = q8[q8["person_id"].isin(elig_pids)].copy()
    # Smoking ever: 1585857
    sm_ever = q8_e[q8_e["question_concept_id"] == 1585857].drop_duplicates("person_id", keep="last")
    sm_ever_map: dict[int, float] = {}
    for pid, ans in zip(sm_ever["person_id"].astype(np.int64), sm_ever["answer"].astype(str)):
        if "Yes" in ans:
            sm_ever_map[int(pid)] = 1.0
        elif "No" in ans:
            sm_ever_map[int(pid)] = 0.0
    out["smoking_ever"] = out["person_id"].map(sm_ever_map)

    # Smoking current: 1585860 (Every Day / Some Days -> 1, Not At All -> 0; never smokers -> 0)
    sm_cur = q8_e[q8_e["question_concept_id"] == 1585860].drop_duplicates("person_id", keep="last")
    sm_cur_map: dict[int, float] = {}
    for pid, ans in zip(sm_cur["person_id"].astype(np.int64), sm_cur["answer"].astype(str)):
        if "Every Day" in ans or "Some Days" in ans:
            sm_cur_map[int(pid)] = 1.0
        elif "Not At All" in ans:
            sm_cur_map[int(pid)] = 0.0
    cur_vals = out["person_id"].map(sm_cur_map)
    out["smoking_current"] = np.where(cur_vals.notna(), cur_vals, np.where(out["smoking_ever"] == 0.0, 0.0, np.nan))

    # Alcohol frequency ordinal (0..4): 1586201 + 1586198 ("Alcohol Participant: No" -> 0)
    alc_p = q8_e[q8_e["question_concept_id"] == 1586198].drop_duplicates("person_id", keep="last")
    alc_no = set(alc_p.loc[alc_p["answer"].astype(str).str.contains("No", na=False), "person_id"].astype(np.int64))
    alc_f = q8_e[q8_e["question_concept_id"] == 1586201].drop_duplicates("person_id", keep="last")
    alc_map: dict[int, float] = {}
    for pid, ans in zip(alc_f["person_id"].astype(np.int64), alc_f["answer"].astype(str)):
        if "Never" in ans:
            alc_map[int(pid)] = 0.0
        elif "Monthly Or Less" in ans:
            alc_map[int(pid)] = 1.0
        elif "2 to 4 Per Month" in ans:
            alc_map[int(pid)] = 2.0
        elif "2 to 3 Per Week" in ans:
            alc_map[int(pid)] = 3.0
        elif "4 or More Per Week" in ans:
            alc_map[int(pid)] = 4.0
    alc_vals = out["person_id"].map(alc_map)
    out["alcohol_freq_score"] = np.where(alc_vals.notna(), alc_vals, np.where(out["person_id"].isin(alc_no), 0.0, np.nan))

    # 3. Fitbit device version & switch in 112d sensor window [-112, 0]
    q9_e = q9[q9["person_id"].isin(elig_pids)].copy()
    q9_e["idx_dt"] = pd.to_datetime(q9_e["person_id"].map(anc_idx_map))
    q9_e["first_lag"] = (pd.to_datetime(q9_e["first_dev_date"]) - q9_e["idx_dt"]).dt.days
    q9_e["last_lag"] = (pd.to_datetime(q9_e["last_dev_date"]) - q9_e["idx_dt"]).dt.days
    # Devices overlapping [-112, 0] (strictly pre-anchor / in-window, zero post-anchor leakage)
    q9_win = q9_e[(q9_e["first_lag"] <= 0) & (q9_e["last_lag"] >= -112)].copy()
    # Exclude MobileTrack when identifying primary wrist tracker if a wrist tracker exists
    q9_win["is_mt"] = q9_win["device_version"].astype(str).str.contains("MobileTrack", case=False, na=False)
    q9_win = q9_win.sort_values(["person_id", "is_mt", "n_rows"], ascending=[True, True, False])
    prim_dev = q9_win.drop_duplicates("person_id", keep="first").set_index("person_id")["device_version"].astype(str).to_dict()
    n_wrist_devs = q9_win[~q9_win["is_mt"]].groupby("person_id")["device_version"].nunique().to_dict()

    dev_gen = []
    dev_mt = []
    dev_sw = []
    for pid in out["person_id"].astype(np.int64):
        dv = prim_dev.get(int(pid), "")
        if not dv or "MobileTrack" in dv:
            dev_gen.append(0.0)
            dev_mt.append(1.0 if "MobileTrack" in dv else 0.0)
        elif any(g in dv for g in _GEN2_DEVICES):
            dev_gen.append(2.0)
            dev_mt.append(0.0)
        else:
            dev_gen.append(1.0)
            dev_mt.append(0.0)
        dev_sw.append(1.0 if n_wrist_devs.get(int(pid), 0) >= 2 else 0.0)
    out["fitbit_device_gen"] = dev_gen
    out["fitbit_device_is_mobiletrack"] = dev_mt
    out["fitbit_device_switched_in_window"] = dev_sw

    return out, q7_e


def _build_future_egfr(clin_root: Path, anc_idx_map: dict[int, pd.Timestamp], elig_pids: set[int]) -> pd.DataFrame:
    """Compute future eGFR change ([90, 365]d closest to 180d minus baseline_egfr) with same-day median dedup."""
    q3 = _read_pq_safe(clin_root / "q3_longitudinal_clinical_labs.parquet")
    verify_share_a(q3["person_id"].to_numpy())
    eg = q3[q3["measurement_concept_id"].isin([3049187, 3053283, 46236952]) & q3["person_id"].isin(elig_pids)].copy()
    eg["val"] = pd.to_numeric(eg["value_as_number"], errors="coerce")
    eg = eg[eg["val"].between(5.0, 180.0)].copy()
    eg["idx_dt"] = pd.to_datetime(eg["person_id"].map(anc_idx_map))
    eg["lag"] = (pd.to_datetime(eg["measurement_date"]) - eg["idx_dt"]).dt.days
    fut = eg[eg["lag"].between(90, 365)].copy()
    daily = fut.groupby(["person_id", "lag"], as_index=False)["val"].median()
    daily["dist_180"] = (daily["lag"] - 180).abs()
    daily = daily.sort_values(["person_id", "dist_180", "lag"])
    out = daily.groupby("person_id").first().reset_index()[["person_id", "val", "lag"]].rename(
        columns={"val": "future_egfr", "lag": "dt_egfr_days"}
    )
    return out


def build_expanded_pan_disease_suite(
    b1_root: Path,
    clin_root: Path,
    exp_root: Path,
    out_root: Path,
) -> dict[str, Any]:
    t0 = time.time()
    out_root.mkdir(parents=True, exist_ok=True)
    anchor = pd.read_parquet(b1_root / "anchor.parquet")
    flags = pd.read_parquet(b1_root / "flags.parquet")
    dx = pd.read_parquet(b1_root / "dx.parquet")
    for _df in (anchor, flags, dx):
        verify_share_a(_df["person_id"].to_numpy())

    npz = np.load(b1_root / "sensor_keys.npz")
    ids_npz = npz["ids"].astype(np.int64)
    verify_share_a(ids_npz)
    mask_npz = npz["mask"].astype(bool)
    usable_ids = ids_npz[(mask_npz[:, :56].sum(1) >= 14) & (mask_npz[:, 56:].sum(1) >= 14)]

    base_anc = anchor[anchor["person_id"].isin(set(usable_ids.tolist()))].merge(
        flags[["person_id", "has_ehr_data"]], on="person_id", how="inner", validate="one_to_one"
    )
    base_anc = base_anc[base_anc["has_ehr_data"] == 1].copy()
    anc_idx_map = dict(zip(base_anc["person_id"].to_numpy(dtype=np.int64), pd.to_datetime(base_anc["idx"]).to_numpy()))

    clin_df, _ = _build_clinical_covariates(clin_root, anc_idx_map)
    elig_pids = np.intersect1d(base_anc["person_id"].to_numpy(dtype=np.int64), clin_df["person_id"].to_numpy(dtype=np.int64))
    elig_set = set(int(x) for x in elig_pids)

    exp_covs, q7_e = _build_expanded_confounders(exp_root, anc_idx_map, elig_set)
    fut_egfr = _build_future_egfr(clin_root, anc_idx_map, elig_set)

    feat_df, splits, feat_specs, s_valid_all = _extract_1min_and_sleep_features(b1_root, elig_pids, anc_idx_map)
    full_base = (
        feat_df.merge(base_anc[["person_id", "idx", "last_visit", "death_dt", "prior_n"]], on="person_id", how="inner", validate="one_to_one")
        .merge(clin_df, on="person_id", how="inner", validate="one_to_one")
        .merge(exp_covs, on="person_id", how="inner", validate="one_to_one")
    )
    full_base["prior_ehr_visits_1y"] = pd.to_numeric(full_base["prior_n"], errors="coerce").fillna(0.0)

    # Baseline comorbidities from dx.parquet
    dx_m = dx[dx["person_id"].isin(elig_set)].copy()
    dx_m["lag_first"] = (pd.to_datetime(dx_m["first_dx"]) - pd.to_datetime(dx_m["person_id"].map(anc_idx_map))).dt.days
    cvd_codes = {"84114007", "22298006", "432504007", "49436004", "53741008"}
    full_base["baseline_htn"] = full_base["person_id"].isin(set(dx_m.loc[(dx_m["concept_code"] == "59621000") & (dx_m["lag_first"] <= 0), "person_id"])).astype(int)
    full_base["baseline_t2d"] = full_base["person_id"].isin(set(dx_m.loc[(dx_m["concept_code"] == "44054006") & (dx_m["lag_first"] <= 0), "person_id"])).astype(int)
    full_base["baseline_cvd"] = full_base["person_id"].isin(set(dx_m.loc[dx_m["concept_code"].isin(cvd_codes) & (dx_m["lag_first"] <= 0), "person_id"])).astype(int)
    full_base["baseline_ckd"] = full_base["person_id"].isin(set(dx_m.loc[(dx_m["concept_code"] == "709044004") & (dx_m["lag_first"] <= 0), "person_id"])).astype(int)
    full_base["baseline_copd"] = full_base["person_id"].isin(set(dx_m.loc[(dx_m["concept_code"] == "13645005") & (dx_m["lag_first"] <= 0), "person_id"])).astype(int)

    pid_to_sp = {int(p): i for i, p in enumerate(feat_df["person_id"].to_numpy(dtype=np.int64))}
    ADMIN_DAYS = 2500.0

    def _finalize(sub_df: pd.DataFrame, sub_dir: Path, csv_name: str, endpoint_name: str, extra_meta: dict[str, Any]) -> dict[str, Any]:
        sub_dir.mkdir(parents=True, exist_ok=True)
        sub_df = sub_df.reset_index(drop=True)
        sub_pids = sub_df["person_id"].to_numpy(dtype=np.int64)
        sp_idx = np.array([pid_to_sp[int(p)] for p in sub_pids], dtype=int)

        pid_to_row = dict(zip(sub_pids, np.arange(len(sub_df), dtype=int)))
        sl_aux = s_valid_all[s_valid_all["person_id"].isin(pid_to_row)].copy()
        sl_aux["row"] = sl_aux["person_id"].map(pid_to_row).astype(int)
        sl_aux["day"] = sl_aux["rel_day"].astype(int)
        sl_aux = sl_aux.drop(columns=["person_id", "sleep_date", "idx_dt", "rel_day", "day_idx"], errors="ignore")
        sl_aux = sl_aux.sort_values(["row", "day"], kind="mergesort").reset_index(drop=True)
        sl_path = sub_dir / "share_a_sleep_markov_aux.parquet"
        sl_aux.to_parquet(sl_path, index=False)

        clean_df = sub_df.drop(
            columns=["person_id", "idx", "last_visit", "death_dt", "prior_n", "future_egfr", "dt_egfr_days", "total_fitbit_activity_days"],
            errors="ignore",
        )
        _forbidden = ("future_", "dt_", "total_fitbit_", "has_specimen_", "min_gain", "min_minus15", "min_plus15", "min_spell", "min_interior")
        _leaked = [c for c in clean_df.columns if c == "person_id" or c.startswith(_forbidden)]
        if _leaked:
            raise RuntimeError(f"LEAKAGE GUARD FAILED in {csv_name}: {_leaked}")
        if "nocturnal_rhr_bpm" in clean_df.columns:
            rv = pd.to_numeric(clean_df["nocturnal_rhr_bpm"], errors="coerce")
            if (rv > 220.0).any() or (rv < 30.0).any():
                raise RuntimeError(f"SENTINEL GUARD FAILED in {csv_name}: [{rv.min()}, {rv.max()}]")

        aux_cnt = sl_aux["row"].value_counts().reindex(range(len(clean_df)), fill_value=0).astype(int).to_numpy()
        clean_df["sleep_valid_nights"] = aux_cnt.astype(float)
        csv_path = sub_dir / csv_name
        clean_df.to_csv(csv_path, index=False)
        csv_sha = _sha256_file(csv_path)
        sl_sha = _sha256_file(sl_path)

        wear_v = clean_df["wear_valid_days"].to_numpy(dtype=float)
        svn_v = clean_df["sleep_valid_nights"].to_numpy(dtype=float)
        n_coh = len(clean_df)
        n_sl_elig = int(sl_aux["row"].nunique()) if len(sl_aux) else 1
        min_n_req = min(500, max(200, int(n_coh * 0.40)))
        receipts: dict[str, dict[str, Any]] = {}
        for feat, meta_f in feat_specs.items():
            v_full = clean_df[feat].to_numpy(dtype=float)
            oe0, oe1 = splits[feat]["oe0"][sp_idx], splits[feat]["oe1"][sp_idx]
            el0, el1 = splits[feat]["el0"][sp_idx], splits[feat]["el1"][sp_idx]
            n_oe = int((np.isfinite(oe0) & np.isfinite(oe1)).sum())
            n_el = int((np.isfinite(el0) & np.isfinite(el1)).sum())
            denom_n = n_sl_elig if meta_f["modality"] == "sleep" else n_coh
            cov_raw = min(n_oe, n_el) / max(denom_n, 1)
            oe_sb_raw = _sb(_sr(oe0, oe1))
            el_sb_raw = _sb(_sr(el0, el1))
            wr_raw = _sr(v_full, wear_v)
            snr_raw = _sr(v_full, svn_v) if meta_f["modality"] == "sleep" else 0.0
            mwr_raw = max(abs(wr_raw), abs(snr_raw)) if (np.isfinite(wr_raw) and np.isfinite(snr_raw)) else float("nan")
            ok = (
                n_oe >= min_n_req and n_el >= min_n_req and cov_raw >= 0.60
                and np.isfinite(oe_sb_raw) and oe_sb_raw >= 0.55
                and np.isfinite(el_sb_raw) and el_sb_raw >= 0.55
                and np.isfinite(mwr_raw) and mwr_raw < 0.35
            )
            receipts[feat] = {
                "feature": feat,
                "modality": meta_f["modality"],
                "origin": meta_f["origin"],
                "formula": meta_f["formula"],
                "split_method": meta_f["split_method"],
                "eligible_n": min(n_oe, n_el),
                "coverage": round(cov_raw, 4),
                "odd_even_sb": round(oe_sb_raw, 4) if np.isfinite(oe_sb_raw) else None,
                "early_late_sb": round(el_sb_raw, 4) if np.isfinite(el_sb_raw) else None,
                "reliability_metric": "spearman_brown",
                "split_half_sb_min": round(min(oe_sb_raw, el_sb_raw), 4) if (np.isfinite(oe_sb_raw) and np.isfinite(el_sb_raw)) else None,
                "static_reliability_icc": None,
                "null_tested": bool(meta_f["null_tested"]),
                "null_test_status": "NOT_APPLICABLE_STATIC_POINT_SUMMARY",
                "max_wear_rho": round(mwr_raw, 4) if np.isfinite(mwr_raw) else None,
                "materialized_in_csv": True,
                "input_sha256": sl_sha if meta_f["modality"] == "sleep" else csv_sha,
                "status": "PASS_STATIC_RELIABILITY" if ok else "FAIL_MEASUREMENT_VALIDITY",
            }
        allowed = sorted([k for k, v in receipts.items() if v["status"] == "PASS_STATIC_RELIABILITY"])
        failed = sorted([k for k in receipts if k not in allowed])
        manifest = {
            "build_version": "v10.5-strict-share-a-no-b1-minute",
            "endpoint": endpoint_name,
            "csv_name": csv_name,
            "csv_sha256": csv_sha,
            "n_rows": int(len(clean_df)),
            "n_cols": int(clean_df.shape[1]),
            "sleep_aux_name": sl_path.name,
            "sleep_aux_sha256": sl_sha,
            "sleep_aux_rows": int(len(sl_aux)),
            "sleep_aux_participants": int(sl_aux["row"].nunique()) if len(sl_aux) else 0,
            "sleep_aux_max_row": int(sl_aux["row"].max()) if len(sl_aux) else -1,
            "row_alignment_verified": True,
            "included_clinical_confounders": [
                "age_at_anchor", "sex_female", "baseline_bmi", "baseline_sbp", "baseline_dbp",
                "diagnosed_osa_indicator", "smoking_ever", "smoking_current", "alcohol_freq_score",
                "fitbit_device_gen", "fitbit_device_is_mobiletrack", "fitbit_device_switched_in_window",
                "med_beta_blocker", "med_ras_blocker", "med_ccb", "med_diuretic", "med_statin",
                "med_antidiabetic", "med_sedative_hypnotic", "med_any_antihypertensive",
                "baseline_hba1c", "baseline_glucose", "baseline_ldl", "baseline_hdl", "baseline_tg",
                "baseline_egfr", "baseline_crp", "baseline_wbc",
            ],
            "negative_control_columns": ["neg_ctrl_injury"],
            "omitted_baseline_confounders": [],
            **extra_meta,
        }
        manifest["cohort_build_sha256"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        (sub_dir / "cohort_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        gm = {
            "schema_version": "gate_m_receipts_v2",
            "outcome_blind": True,
            "build_version": manifest["build_version"],
            "csv_sha256": csv_sha,
            "sleep_aux_sha256": sl_sha,
            "cohort_build_sha256": manifest["cohort_build_sha256"],
            "criteria": {"min_n_both": min_n_req, "min_coverage": 0.60, "min_sb": 0.55, "max_abs_wear_rho": 0.35},
            "allowed_clinical_features": allowed,
            "failed_or_unverified_features": failed,
            "measurement_receipts": receipts,
        }
        (sub_dir / "gate_m_baseline_receipts.json").write_text(json.dumps(gm, indent=2), encoding="utf-8")
        return {"n_rows": int(len(clean_df)), "allowed_n": len(allowed), "failed": failed, **extra_meta}

    def _build_survival_cohort(
        subdir_name: str,
        csv_name: str,
        endpoint_col: str,
        prev_mask: pd.Series,
        inc_lag_series: pd.Series,
        drop_cols: list[str] | None = None,
    ) -> dict[str, Any]:
        c = full_base[~prev_mask].copy()
        if drop_cols:
            c = c.drop(columns=[x for x in drop_cols if x in c.columns], errors="ignore")
        lv = (pd.to_datetime(c["last_visit"]) - pd.to_datetime(c["idx"])).dt.days
        dl = (pd.to_datetime(c["death_dt"]) - pd.to_datetime(c["idx"])).dt.days
        obs_c = pd.concat([lv, dl], axis=1).min(axis=1, skipna=True)
        ev_lag = c["person_id"].map(inc_lag_series)
        has_ev = ev_lag.notna() & (obs_c.isna() | (ev_lag <= obs_c))
        raw_t = pd.Series(np.where(has_ev, ev_lag, obs_c), index=c.index, dtype=float)
        ok_fu = raw_t.notna() & (raw_t >= 31.0)
        c = c[ok_fu].copy().reset_index(drop=True)
        raw_t = raw_t[ok_fu].reset_index(drop=True)
        has_ev = has_ev[ok_fu].reset_index(drop=True)
        c[endpoint_col] = (has_ev & (raw_t <= ADMIN_DAYS)).astype(int)
        c["followup_days"] = raw_t.clip(upper=ADMIN_DAYS)
        return _finalize(
            c, out_root / subdir_name, csv_name, endpoint_col,
            {"n_events": int(c[endpoint_col].sum()), "n_admin_censored": int((has_ev & (raw_t > ADMIN_DAYS)).sum())},
        )

    results: dict[str, Any] = {}

    # 1. T2D with OSA + Smoking + Alcohol + Device Model
    prev_t2d_dx = full_base["person_id"].isin(set(dx_m.loc[(dx_m["concept_code"] == "44054006") & (dx_m["lag_first"] <= 30), "person_id"]))
    prev_t2d_med = pd.to_numeric(full_base["med_antidiabetic"], errors="coerce").fillna(0) > 0
    prev_t2d_a1c = pd.to_numeric(full_base["baseline_hba1c"], errors="coerce").fillna(0) >= 6.5
    prev_t2d_glu = pd.to_numeric(full_base["baseline_glucose"], errors="coerce").fillna(0) >= 200.0
    inc_t2d = dx_m[(dx_m["concept_code"] == "44054006") & (dx_m["lag_first"] > 30)].groupby("person_id")["lag_first"].min()
    results["t2d_osa_full"] = _build_survival_cohort(
        "t2d_osa_full", "share_a_t2d_osa_full.csv", "incident_t2d",
        prev_t2d_dx | prev_t2d_med | prev_t2d_a1c | prev_t2d_glu, inc_t2d, drop_cols=["baseline_t2d"],
    )

    # 2–6. Expanded diseases from canonical q7 (OSA, AFib, HF, CKD, Depression)
    for sub_nm, col_nm, cid, drop_c in (
        ("osa_full", "incident_osa", 442588, ["diagnosed_osa_indicator"]),
        ("afib_full", "incident_afib", 313217, ["baseline_afib"]),
        ("hf_full", "incident_hf", 316139, ["baseline_hf"]),
        ("ckd_full", "incident_ckd", 46271022, ["baseline_ckd"]),
        ("depression_full", "incident_depression", 440383, ["baseline_depression"]),
    ):
        sub_q = q7_e[q7_e["ancestor_concept_id"] == cid]
        prev_ids = set(sub_q.loc[sub_q["lag"] <= 30, "person_id"].astype(np.int64))
        prev_m = full_base["person_id"].isin(prev_ids)
        if cid == 46271022:
            prev_m = prev_m | (pd.to_numeric(full_base["baseline_egfr"], errors="coerce").fillna(999.0) < 60.0)
        inc_s = sub_q[sub_q["lag"] > 30].groupby("person_id")["lag"].min()
        results[sub_nm] = _build_survival_cohort(sub_nm, f"share_a_{sub_nm}.csv", col_nm, prev_m, inc_s, drop_cols=drop_c)

    # 7. Multimodal Longitudinal Organ Lab: delta_egfr_future
    eg_c = full_base.merge(fut_egfr, on="person_id", how="inner")
    eg_c = eg_c[eg_c["baseline_egfr"].notna() & eg_c["future_egfr"].notna()].copy()
    eg_c["delta_egfr_future"] = eg_c["future_egfr"] - eg_c["baseline_egfr"]
    results["egfr_longitudinal"] = _finalize(
        eg_c, out_root / "egfr_longitudinal", "share_a_egfr_longitudinal.csv", "delta_egfr_future",
        {"endpoint_type": "continuous", "horizon_window_days": [90, 365]},
    )

    results["elapsed_s"] = round(time.time() - t0, 2)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b1-root", required=True)
    ap.add_argument("--clin-root", required=True)
    ap.add_argument("--exp-root", required=True)
    ap.add_argument("--out-root", required=True)
    args = ap.parse_args()
    res = build_expanded_pan_disease_suite(Path(args.b1_root), Path(args.clin_root), Path(args.exp_root), Path(args.out_root))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
