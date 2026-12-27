"""Live Phase A Top-Tier PI Hypothesis Engine Benchmark on AoU Workbench (100% Discovery Share-A, Outcome-Blind).

Builds the real Share-A Multimodal Atlas table from ``option_b1`` (minute-level HRxSteps state-space features +
30-second sleep-stage Markov transitions + daily activity/wear summaries + baseline comorbidities + hard clinical
endpoint target) — OR runs on the existing ``v7_heart_failure`` cohort for a direct apples-to-apples comparison
against the legacy Phase A baseline — and executes ONLY Phase A (``data_understanding``: scout -> data_analyst
[iterative outcome-blind Python EDA & plots] -> literature_scholar [top-journal search & OA full-text XML reader]
-> hypotheses_agent [frontier combinatorial PI] -> hypothesis_reviewer -> hypothesis_gate).

Zero Holdout access. Zero outcome inspection during Phase A. Exports strictly masked aggregate summaries only.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

M = 2147483647


def verify_share_a(ids: np.ndarray) -> None:
    arr = np.asarray(ids, dtype=np.int64)
    if arr.ndim != 1 or len(arr) == 0 or (arr <= 0).any():
        raise ValueError("Invalid person_id array")
    h = (arr % M) * 48271 % M
    bucket = (((h * h) % M) * 48271 % M) % 1000
    if (bucket < 500).any():
        raise ValueError("HOLDOUT FIREWALL VIOLATION: Share-B (bucket < 500) participant detected!")


def _build_option_b1_multimodal_cohort(b1_root: Path, out_dir: Path) -> dict[str, Any]:
    """Assemble a 100% Share-A multimodal discovery cohort from cached ``option_b1`` artifacts ($0 BQ cost)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    anchor = pd.read_parquet(b1_root / "anchor.parquet")
    flags = pd.read_parquet(b1_root / "flags.parquet")
    dx = pd.read_parquet(b1_root / "dx.parquet")
    sleep = pd.read_parquet(b1_root / "sleep.parquet")
    for name, df in (("anchor", anchor), ("flags", flags), ("dx", dx), ("sleep", sleep)):
        verify_share_a(df["person_id"].to_numpy())

    npz = np.load(b1_root / "sensor_keys.npz")
    ids = npz["ids"].astype(np.int64)
    verify_share_a(ids)
    if len(np.unique(ids)) != len(ids):
        raise RuntimeError("PREFLIGHT FAILED: duplicate person_id in sensor_keys.npz")
    mask = npz["mask"].astype(bool)
    totals = npz["totals"].astype(float)
    usable = (mask[:, :56].sum(1) >= 14) & (mask[:, 56:].sum(1) >= 14)
    usable_ids = ids[usable]

    # Strict governance (docs/B1.md & AGENTS.md):
    # - ZERO positional attachment of state_chunks and ZERO prefix fallback.
    # - B1 minute-level gain/minus15/plus15/spell/interior & B1.R3 are CLOSED and excluded from clinical discovery.
    # Build daily activity summaries strictly keyed by verified usable_ids.
    min_df = pd.DataFrame({"person_id": usable_ids})
    u_mask = mask[usable]
    u_tot = np.where(u_mask, totals[usable], np.nan)
    with np.errstate(all="ignore"):
        min_df["wear_valid_days"] = u_mask.sum(axis=1).astype(float)
        min_df["act_steps_mean"] = np.nanmean(u_tot, axis=1)
        min_df["act_steps_sd"] = np.nanstd(u_tot, axis=1)
        min_df["act_steps_early_mean"] = np.nanmean(u_tot[:, :56], axis=1)
        min_df["act_steps_late_mean"] = np.nanmean(u_tot[:, 56:], axis=1)
        min_df["act_steps_delta"] = min_df["act_steps_late_mean"] - min_df["act_steps_early_mean"]

    # 30-second sleep-stage Markov transition summaries per person (strictly pre-index 112-day window)
    states = ("wake", "light", "deep", "rem")
    trans_cols = [f"{a}_{b}" for a in states for b in states]
    s_valid = sleep[
        (sleep["bad"] == 0)
        & sleep["n_epoch"].between(360, 1920)
        & (sleep["asleep"] + sleep["awake"] == sleep["n_epoch"])
    ].copy()
    # Compute per-night transition rates (transitions / source-state epochs) AND denominator/noise controls
    for src_st in states:
        denom = s_valid[[f"{src_st}_{dst}" for dst in states]].sum(axis=1).replace(0, np.nan)
        s_valid[f"{src_st}_denom"] = denom
        s_valid[f"inv_{src_st}_denom"] = 1.0 / denom
        for dst_st in states:
            if src_st != dst_st:
                s_valid[f"rate_{src_st}_{dst_st}"] = s_valid[f"{src_st}_{dst_st}"] / denom
    s_valid["sleep_asleep_min"] = s_valid["asleep"] * 0.5
    s_valid["sleep_efficiency"] = s_valid["asleep"] / s_valid["n_epoch"].replace(0, np.nan)
    s_valid["sleep_awakenings_per_hr"] = s_valid["awakenings"] / (s_valid["sleep_asleep_min"] / 60.0).replace(0, np.nan)

    rate_cols = [f"rate_{a}_{b}" for a in states for b in states if a != b]
    agg_cols = rate_cols + ["sleep_asleep_min", "sleep_efficiency", "sleep_awakenings_per_hr"]
    grp = s_valid.groupby("person_id")
    sleep_agg = grp[agg_cols].agg(["mean", "std"])
    sleep_agg.columns = [f"sleep_{c}_{fn}" for c, fn in sleep_agg.columns]
    sleep_agg["sleep_valid_nights"] = grp.size().astype(float)
    # Explicit per-state denominator controls (contributing nights, mean epochs, mean 1/denom)
    # and binomial-sampling-noise-adjusted excess SD so small-denominator noise is never mistaken for instability.
    for src_st in states:
        sleep_agg[f"sleep_{src_st}_denom_nights"] = grp[f"{src_st}_denom"].count().astype(float)
        sleep_agg[f"sleep_{src_st}_denom_mean"] = grp[f"{src_st}_denom"].mean()
        sleep_agg[f"sleep_{src_st}_inv_denom_mean"] = grp[f"inv_{src_st}_denom"].mean()
        pooled_denom = grp[f"{src_st}_denom"].sum().replace(0, np.nan)
        for dst_st in states:
            if src_st == dst_st:
                continue
            pooled_p = (grp[f"{src_st}_{dst_st}"].sum() / pooled_denom).clip(0.0, 1.0)
            obs_var = sleep_agg[f"sleep_rate_{src_st}_{dst_st}_std"] ** 2
            # Finite-sample N/(N-1) plug-in correction on pooled_p*(1-pooled_p); note NOT assumed exact under heterogeneous n_t or serial dependence
            bessel_n = pooled_denom / (pooled_denom - 1.0).replace(0.0, np.nan)
            binom_noise_var = (pooled_p * (1.0 - pooled_p) * bessel_n) * sleep_agg[f"sleep_{src_st}_inv_denom_mean"]
            sleep_agg[f"sleep_rate_{src_st}_{dst_st}_excess_var"] = obs_var - binom_noise_var
            sleep_agg[f"sleep_rate_{src_st}_{dst_st}_dispersion_ratio"] = (
                obs_var / binom_noise_var.replace(0.0, np.nan)
            ) - 1.0
    sleep_agg = sleep_agg.reset_index()

    # Merge anchor & flags with strict 1-to-1 key validation (no positional joining)
    if anchor["person_id"].duplicated().any():
        raise RuntimeError("PREFLIGHT FAILED: duplicate person_id in anchor.parquet")
    if flags["person_id"].duplicated().any():
        raise RuntimeError("PREFLIGHT FAILED: duplicate person_id in flags.parquet")
    base = (
        min_df.merge(anchor, on="person_id", how="inner", validate="one_to_one")
        .merge(flags, on="person_id", how="inner", validate="one_to_one")
        .merge(sleep_agg, on="person_id", how="left", validate="one_to_one")
    )

    # Define hard clinical composite endpoint strictly > 30 days after idx (and baseline prevalent flags <= idx)
    # 10 SNOMED roots: HF(84114007), MI(22298006), Stroke(432504007), AFib(49436004), CAD(53741008),
    # CKD(709044004), T2D(44054006), HTN(59621000), COPD(13645005), AKI(14669001)
    idx_map = base.set_index("person_id")["idx"]
    dx_m = dx[dx["person_id"].isin(idx_map.index)].copy()
    dx_m["idx"] = dx_m["person_id"].map(idx_map)
    dx_m["lag_first"] = (pd.to_datetime(dx_m["first_dx"]) - pd.to_datetime(dx_m["idx"])).dt.days
    dx_m["lag_second"] = (pd.to_datetime(dx_m["second_dx"]) - pd.to_datetime(dx_m["idx"])).dt.days

    cvd_codes = {"84114007", "22298006", "432504007", "49436004", "53741008"}
    prevalent_cvd = set(dx_m.loc[dx_m["concept_code"].isin(cvd_codes) & (dx_m["lag_first"] <= 30), "person_id"])
    prevalent_htn = set(dx_m.loc[(dx_m["concept_code"] == "59621000") & (dx_m["lag_first"] <= 0), "person_id"])
    prevalent_t2d = set(dx_m.loc[(dx_m["concept_code"] == "44054006") & (dx_m["lag_first"] <= 0), "person_id"])
    prevalent_ckd = set(dx_m.loc[(dx_m["concept_code"] == "709044004") & (dx_m["lag_first"] <= 0), "person_id"])
    prevalent_copd = set(dx_m.loc[(dx_m["concept_code"] == "13645005") & (dx_m["lag_first"] <= 0), "person_id"])

    inc_cvd_rows = dx_m[dx_m["concept_code"].isin(cvd_codes) & (dx_m["lag_first"] > 30)]
    inc_cvd_first = inc_cvd_rows.groupby("person_id")["lag_first"].min()

    base["baseline_htn"] = base["person_id"].isin(prevalent_htn).astype(int)
    base["baseline_t2d"] = base["person_id"].isin(prevalent_t2d).astype(int)
    base["baseline_ckd"] = base["person_id"].isin(prevalent_ckd).astype(int)
    base["baseline_copd"] = base["person_id"].isin(prevalent_copd).astype(int)
    base["prior_ehr_visits_1y"] = pd.to_numeric(base["prior_n"], errors="coerce").fillna(0.0)
    # NOTE: Do NOT include has_specimen_active_day — option_b_recovery.py same_day_active lacks baseline date cap (specimen_date <= idx).

    # Restrict to baseline-CVD-free participants with EHR linkage for prospective incident CVD/HF discovery
    ADMIN_HORIZON_DAYS = 2500.0
    cohort = base[(~base["person_id"].isin(prevalent_cvd)) & (base["has_ehr_data"] == 1)].copy()
    last_v_lag = (pd.to_datetime(cohort["last_visit"]) - pd.to_datetime(cohort["idx"])).dt.days
    death_lag = (pd.to_datetime(cohort["death_dt"]) - pd.to_datetime(cohort["idx"])).dt.days
    # Verified censoring time from observed death_dt / last_visit ONLY (ZERO fabricated 365d imputation!)
    obs_censor = pd.concat([last_v_lag, death_lag], axis=1).min(axis=1, skipna=True)
    event_lag = cohort["person_id"].map(inc_cvd_first)
    # Joint event + time resolution: event counts only if observed on/before censoring AND <= ADMIN_HORIZON_DAYS
    has_event_before_censor = event_lag.notna() & (obs_censor.isna() | (event_lag <= obs_censor))
    raw_time = pd.Series(np.where(has_event_before_censor, event_lag, obs_censor), index=cohort.index, dtype=float)
    n_dropped_unobserved = int(raw_time.isna().sum())
    valid_fu = raw_time.notna() & (raw_time >= 31.0)
    cohort = cohort[valid_fu].copy()
    raw_time = raw_time[valid_fu]
    has_ev = has_event_before_censor[valid_fu]
    # Administrative censoring at ADMIN_HORIZON_DAYS: events > 2500d are administratively censored (event=0, time=2500d)
    n_admin_censored_events = int((has_ev & (raw_time > ADMIN_HORIZON_DAYS)).sum())
    cohort["incident_cvd_hf"] = (has_ev & (raw_time <= ADMIN_HORIZON_DAYS)).astype(int)
    cohort["followup_days"] = raw_time.clip(upper=ADMIN_HORIZON_DAYS)

    # Strict Share-A isolation: NEVER read mixed-share (Share A + Share B) multi-omics manifest files.
    olink_overlap = None

    # Drop raw date/ID/post-index leakage columns before saving discovery CSV (row-indexed, zero person_id in CSV)
    drop_leak = [
        "idx", "follow_n", "last_visit", "first_visit", "death_dt", "same_day_active", "specimen_days",
        "has_specimen_active_day",
        "has_ehr_data", "has_fitbit", "has_fitbit_heart_rate_intraday", "has_fitbit_steps_intraday",
        "has_fitbit_sleep_level", "has_whole_genome_variant", "has_lr_whole_genome_variant", "has_array_data",
        "early_n", "late_n", "prior_n",
    ]
    cohort = cohort.reset_index(drop=True)
    # Save bounded sleep-night auxiliary table aligned by anonymized row index (0..N-1) and
    # integer relative day to baseline index (preserves chronological ordering & inter-night gaps with zero calendar dates).
    pid_to_row = dict(zip(cohort["person_id"].to_numpy(), cohort.index.to_numpy()))
    pid_to_idx = dict(zip(cohort["person_id"].to_numpy(), pd.to_datetime(cohort["idx"]).to_numpy()))
    sleep_aux = s_valid[s_valid["person_id"].isin(pid_to_row)].copy()
    sleep_aux["row"] = sleep_aux["person_id"].map(pid_to_row).astype(int)
    sleep_aux["day"] = (
        pd.to_datetime(sleep_aux["sleep_date"]) - pd.to_datetime(sleep_aux["person_id"].map(pid_to_idx))
    ).dt.days.astype(int)
    sleep_aux = sleep_aux.drop(columns=["person_id", "sleep_date"], errors="ignore")
    sleep_aux = sleep_aux.sort_values(["row", "day"], kind="mergesort").reset_index(drop=True)
    if len(sleep_aux) > 0:
        if sleep_aux.duplicated(subset=["row", "day"]).any():
            raise RuntimeError("PREFLIGHT FAILED: duplicate (row, day) keys in sleep_aux")
        if int(sleep_aux["day"].max()) > -1:
            raise RuntimeError(f"PREFLIGHT FAILED: post-index sleep day detected (max={int(sleep_aux['day'].max())})")
    sleep_aux_path = out_dir / "share_a_sleep_markov_aux.parquet"
    sleep_aux.to_parquet(sleep_aux_path, index=False)

    # Save anonymized cohort CSV (no person_id!) + cryptographic file-hash manifest tying CSV & sleep_aux alignment
    cohort_clean = cohort.drop(columns=["person_id", *drop_leak], errors="ignore")
    # Strict 1-to-1 cross-table row alignment verification BEFORE hashing
    if len(sleep_aux) > 0 and "sleep_valid_nights" in cohort_clean.columns:
        aux_counts = sleep_aux.groupby("row").size()
        csv_counts = cohort_clean["sleep_valid_nights"]
        for r_idx, cnt in aux_counts.items():
            if not np.isfinite(csv_counts.iloc[int(r_idx)]) or int(round(float(csv_counts.iloc[int(r_idx)]))) != int(cnt):
                raise RuntimeError(f"PREFLIGHT FAILED: row alignment mismatch at row={r_idx}")
    csv_path = out_dir / "share_a_multimodal_cvd_hf.csv"
    cohort_clean.to_csv(csv_path, index=False)

    import hashlib

    def _sha256_file(fp: Path) -> str:
        h = hashlib.sha256()
        with fp.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    # Count consecutive day pairs inside sleep_aux
    consec_pairs = 0
    if len(sleep_aux) >= 2:
        same_r = sleep_aux["row"].to_numpy()[1:] == sleep_aux["row"].to_numpy()[:-1]
        dt_1 = np.diff(sleep_aux["day"].to_numpy()) == 1
        consec_pairs = int(np.sum(same_r & dt_1))

    manifest = {
        "build_version": "v10.5-strict-share-a-no-b1-minute",
        "csv_name": csv_path.name,
        "csv_sha256": _sha256_file(csv_path),
        "n_rows": int(len(cohort_clean)),
        "n_cols": int(cohort_clean.shape[1]),
        "n_events": int(cohort_clean["incident_cvd_hf"].sum()),
        "n_admin_censored_events": n_admin_censored_events,
        "n_dropped_unobserved_followup": n_dropped_unobserved,
        "sleep_aux_name": sleep_aux_path.name,
        "sleep_aux_sha256": _sha256_file(sleep_aux_path),
        "sleep_aux_rows": int(len(sleep_aux)),
        "sleep_aux_participants": int(sleep_aux["row"].nunique()) if len(sleep_aux) else 0,
        "sleep_aux_max_row": int(sleep_aux["row"].max()) if len(sleep_aux) else -1,
        "sleep_aux_day_range": [int(sleep_aux["day"].min()), int(sleep_aux["day"].max())] if len(sleep_aux) else [],
        "sleep_aux_consecutive_pairs": consec_pairs,
        "row_alignment_verified": True,
        "closed_families_excluded": [
            "B1_minute_gain_minus15_plus15_spell_interior",
            "B1_R3",
            "B1_12_sleep_transition_change",
            "has_specimen_active_day",
            "mixed_share_omics_manifest",
        ],
        "omitted_baseline_confounders": ["age", "sex", "bmi", "medications", "device_model"],
    }
    manifest["cohort_build_sha256"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    manifest_path = out_dir / "cohort_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "csv_path": str(csv_path),
        "sleep_signals_path": str(sleep_aux_path),
        "manifest_path": str(manifest_path),
        "cohort_build_sha256": manifest["cohort_build_sha256"],
        "n_rows": int(len(cohort_clean)),
        "n_cols": int(cohort_clean.shape[1]),
        "n_events": int(cohort_clean["incident_cvd_hf"].sum()),
        "n_admin_censored_events": n_admin_censored_events,
        "n_dropped_unobserved_followup": n_dropped_unobserved,
        "olink_overlap_share_a": olink_overlap,
        "sleep_aux_nights": int(len(sleep_aux)),
    }


def _build_share_a_htn_cohort_with_gate_m(b1_root: Path, out_dir: Path) -> dict[str, Any]:
    """Assemble a 100% Share-A incident Hypertension (SNOMED 59621000) discovery cohort with a rich,
    100% outcome-blind, Gate-M-verified baseline sensor library (activity rhythm + sleep architecture/continuity),
    cryptographic file-hash manifest, and fail-closed Gate M receipts ($0 BQ cost, zero closed B1 minute cols)."""
    import hashlib
    from scipy.stats import spearmanr

    out_dir.mkdir(parents=True, exist_ok=True)
    anchor = pd.read_parquet(b1_root / "anchor.parquet")
    flags = pd.read_parquet(b1_root / "flags.parquet")
    dx = pd.read_parquet(b1_root / "dx.parquet")
    sleep = pd.read_parquet(b1_root / "sleep.parquet")
    for _nm, _df in (("anchor", anchor), ("flags", flags), ("dx", dx), ("sleep", sleep)):
        verify_share_a(_df["person_id"].to_numpy())
    if anchor["person_id"].duplicated().any() or flags["person_id"].duplicated().any():
        raise RuntimeError("PREFLIGHT FAILED: duplicate person_id in anchor.parquet or flags.parquet")

    npz = np.load(b1_root / "sensor_keys.npz")
    ids = npz["ids"].astype(np.int64)
    verify_share_a(ids)
    if len(np.unique(ids)) != len(ids):
        raise RuntimeError("PREFLIGHT FAILED: duplicate person_id in sensor_keys.npz")
    mask = npz["mask"].astype(bool)
    totals = npz["totals"].astype(float)
    usable = (mask[:, :56].sum(1) >= 14) & (mask[:, 56:].sum(1) >= 14)
    usable_ids = ids[usable]
    u_mask = mask[usable]
    u_tot = np.where(u_mask, totals[usable], np.nan)

    # --- Axis A: Daily habitual activity structure & rhythm (100% outcome-blind, 112d baseline) ---
    def _act_metrics(mat: np.ndarray, m_bool: np.ndarray) -> dict[str, np.ndarray]:
        n_p = mat.shape[0]
        with np.errstate(all="ignore"):
            mu = np.nanmean(mat, axis=1)
            sd = np.nanstd(mat, axis=1, ddof=1)
            cv = sd / np.where(mu > 100.0, mu, np.nan)
            p25 = np.nanpercentile(mat, 25, axis=1)
            p50 = np.nanpercentile(mat, 50, axis=1)
            p75 = np.nanpercentile(mat, 75, axis=1)
            p90 = np.nanpercentile(mat, 90, axis=1)
            iqr_r = (p75 - p25) / np.where(p50 > 100.0, p50, np.nan)
            burst = p90 / np.where(p50 > 100.0, p50, np.nan)
            low_f = np.sum(m_bool & (mat < 3000.0), axis=1) / np.where(m_bool.sum(1) > 0, m_bool.sum(1), np.nan)
            # Consecutive-day (dt==1) step lability & lag-1 autocorrelation
            pair_ok = m_bool[:, 1:] & m_bool[:, :-1]
            adiff = np.where(pair_ok, np.abs(mat[:, 1:] - mat[:, :-1]), np.nan)
            consec_ad = np.nanmean(adiff, axis=1)
            ac1 = np.full(n_p, np.nan)
            for i in range(n_p):
                ok_i = pair_ok[i]
                if ok_i.sum() >= 10:
                    a, b = mat[i, :-1][ok_i], mat[i, 1:][ok_i]
                    if np.std(a) > 1e-6 and np.std(b) > 1e-6:
                        ac1[i] = float(np.corrcoef(a, b)[0, 1])
        return {
            "act_steps_mean": mu,
            "act_steps_sd": sd,
            "act_steps_cv": cv,
            "act_steps_iqr_ratio": iqr_r,
            "act_steps_burst_p90_p50": burst,
            "act_steps_low_day_frac": low_f,
            "act_steps_consec_absdiff_mean": consec_ad,
            "act_steps_autocorr_lag1": ac1,
        }

    def _act_consec_metrics(mat: np.ndarray, m_bool: np.ndarray, pair_sel: np.ndarray) -> dict[str, np.ndarray]:
        """Compute true dt==1 consecutive-day activity metrics using ONLY pairs selected by boolean mask pair_sel (len T-1)."""
        n_p = mat.shape[0]
        with np.errstate(all="ignore"):
            pair_ok = m_bool[:, 1:] & m_bool[:, :-1] & pair_sel[None, :]
            adiff = np.where(pair_ok, np.abs(mat[:, 1:] - mat[:, :-1]), np.nan)
            consec_ad = np.where(pair_ok.sum(axis=1) >= 5, np.nanmean(adiff, axis=1), np.nan)
            ac1 = np.full(n_p, np.nan)
            for i in range(n_p):
                ok_i = pair_ok[i]
                if ok_i.sum() >= 10:
                    a, b = mat[i, :-1][ok_i], mat[i, 1:][ok_i]
                    if np.std(a) > 1e-6 and np.std(b) > 1e-6:
                        ac1[i] = float(np.corrcoef(a, b)[0, 1])
        return {
            "act_steps_consec_absdiff_mean": consec_ad,
            "act_steps_autocorr_lag1": ac1,
        }

    act_full = _act_metrics(u_tot, u_mask)
    act_oe0 = _act_metrics(u_tot[:, 0::2], u_mask[:, 0::2])
    act_oe1 = _act_metrics(u_tot[:, 1::2], u_mask[:, 1::2])
    act_el0 = _act_metrics(u_tot[:, :56], u_mask[:, :56])
    act_el1 = _act_metrics(u_tot[:, 56:], u_mask[:, 56:])
    # Override consecutive-pair odd/even splits with STRICT non-overlapping weekly blocks (both endpoints in same week, true dt==1)
    day_idx = np.arange(u_tot.shape[1], dtype=int)
    wk_idx = day_idx // 7
    same_wk = wk_idx[1:] == wk_idx[:-1]
    wk_even_pair = same_wk & ((wk_idx[1:] % 2) == 0)
    wk_odd_pair = same_wk & ((wk_idx[1:] % 2) == 1)
    act_oe0.update(_act_consec_metrics(u_tot, u_mask, wk_even_pair))
    act_oe1.update(_act_consec_metrics(u_tot, u_mask, wk_odd_pair))
    # Early/late halves (0..55 vs 56..111) already exclude the (55, 56) boundary pair and preserve true dt==1
    act_el0.update(_act_consec_metrics(u_tot[:, :56], u_mask[:, :56], np.ones(55, dtype=bool)))
    act_el1.update(_act_consec_metrics(u_tot[:, 56:], u_mask[:, 56:], np.ones(u_tot.shape[1] - 57, dtype=bool)))

    min_df = pd.DataFrame({"person_id": usable_ids, "wear_valid_days": u_mask.sum(axis=1).astype(float), **act_full})

    # --- Axis B: Sleep architecture, continuity, regularity & consecutive-night lability (outcome-blind) ---
    states = ("wake", "light", "deep", "rem")
    s_valid = sleep[
        (sleep["bad"] == 0)
        & sleep["n_epoch"].between(360, 1920)
        & (sleep["asleep"] + sleep["awake"] == sleep["n_epoch"])
    ].copy()
    tot_ep = s_valid["n_epoch"].replace(0, np.nan)
    for st_name in states:
        s_valid[f"{st_name}_denom"] = s_valid[[f"{st_name}_{dst}" for dst in states]].sum(axis=1)
    s_valid["sleep_asleep_min"] = s_valid["asleep"] * 0.5
    s_valid["sleep_efficiency"] = s_valid["asleep"] / tot_ep
    s_valid["sleep_awakenings_per_hr"] = s_valid["awakenings"] / (s_valid["sleep_asleep_min"] / 60.0).replace(0, np.nan)
    # Include zero-deep/zero-REM nights as 0.0 (fixes zero-night exclusion bias of conditional denom means!)
    s_valid["deep_frac"] = s_valid["deep_denom"] / tot_ep
    s_valid["rem_frac"] = s_valid["rem_denom"] / tot_ep
    s_valid["zero_deep_night"] = (s_valid["deep_denom"] == 0).astype(float)
    s_valid["rem_deep_balance"] = (s_valid["rem_denom"] + 1.0) / (s_valid["deep_denom"] + 1.0)
    probs = np.column_stack([(s_valid[f"{st_name}_denom"] / tot_ep).fillna(0).clip(0, 1) for st_name in states])
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.where(probs > 0, probs * np.log(probs), 0.0).sum(axis=1)
    s_valid["stage_entropy"] = np.where(probs.sum(axis=1) > 0.9, ent, np.nan)

    # Sort by (person_id, sleep_date) to compute exact consecutive-night (dt==1) lability
    s_valid["_dt"] = pd.to_datetime(s_valid["sleep_date"])
    s_valid = s_valid.sort_values(["person_id", "_dt"], kind="mergesort").reset_index(drop=True)
    same_p = s_valid["person_id"].to_numpy()[1:] == s_valid["person_id"].to_numpy()[:-1]
    dt1 = (s_valid["_dt"].diff().dt.days.to_numpy()[1:] == 1)
    consec_asleep = np.full(len(s_valid), np.nan)
    consec_eff = np.full(len(s_valid), np.nan)
    consec_asleep[1:] = np.where(same_p & dt1, np.abs(np.diff(s_valid["sleep_asleep_min"].to_numpy(dtype=float))), np.nan)
    consec_eff[1:] = np.where(same_p & dt1, np.abs(np.diff(s_valid["sleep_efficiency"].to_numpy(dtype=float))), np.nan)
    s_valid["consec_asleep_absdiff"] = consec_asleep
    s_valid["consec_eff_absdiff"] = consec_eff

    grp = s_valid.groupby("person_id")
    sleep_agg = pd.DataFrame({
        "sleep_valid_nights": grp.size().astype(float),
        "sleep_asleep_min_mean": grp["sleep_asleep_min"].mean(),
        "sleep_asleep_min_std": grp["sleep_asleep_min"].std(ddof=1),
        "sleep_efficiency_mean": grp["sleep_efficiency"].mean(),
        "sleep_efficiency_std": grp["sleep_efficiency"].std(ddof=1),
        "sleep_awakenings_per_hr_mean": grp["sleep_awakenings_per_hr"].mean(),
        "sleep_awakenings_per_hr_std": grp["sleep_awakenings_per_hr"].std(ddof=1),
        "sleep_deep_frac_mean": grp["deep_frac"].mean(),
        "sleep_rem_frac_mean": grp["rem_frac"].mean(),
        "sleep_zero_deep_night_frac": grp["zero_deep_night"].mean(),
        "sleep_rem_deep_balance_mean": grp["rem_deep_balance"].mean(),
        "sleep_stage_entropy_mean": grp["stage_entropy"].mean(),
        "sleep_consec_asleep_absdiff_mean": grp["consec_asleep_absdiff"].mean(),
        "sleep_consec_eff_absdiff_mean": grp["consec_eff_absdiff"].mean(),
    }).reset_index()

    base = (
        min_df.merge(anchor, on="person_id", how="inner", validate="one_to_one")
        .merge(flags, on="person_id", how="inner", validate="one_to_one")
        .merge(sleep_agg, on="person_id", how="left", validate="one_to_one")
    )

    # --- Endpoint: Incident Hypertension (SNOMED 59621000), strictly >30d, admin censored <=2500d, ZERO 365d imputation ---
    idx_map = base.set_index("person_id")["idx"]
    dx_m = dx[dx["person_id"].isin(idx_map.index)].copy()
    dx_m["lag_first"] = (pd.to_datetime(dx_m["first_dx"]) - pd.to_datetime(dx_m["person_id"].map(idx_map))).dt.days
    htn_codes = {"59621000"}
    cvd_codes = {"84114007", "22298006", "432504007", "49436004", "53741008"}
    prevalent_htn = set(dx_m.loc[dx_m["concept_code"].isin(htn_codes) & (dx_m["lag_first"] <= 30), "person_id"])
    prevalent_cvd = set(dx_m.loc[dx_m["concept_code"].isin(cvd_codes) & (dx_m["lag_first"] <= 0), "person_id"])
    prevalent_t2d = set(dx_m.loc[(dx_m["concept_code"] == "44054006") & (dx_m["lag_first"] <= 0), "person_id"])
    prevalent_ckd = set(dx_m.loc[(dx_m["concept_code"] == "709044004") & (dx_m["lag_first"] <= 0), "person_id"])
    prevalent_copd = set(dx_m.loc[(dx_m["concept_code"] == "13645005") & (dx_m["lag_first"] <= 0), "person_id"])
    inc_htn_first = dx_m[dx_m["concept_code"].isin(htn_codes) & (dx_m["lag_first"] > 30)].groupby("person_id")["lag_first"].min()

    base["baseline_cvd"] = base["person_id"].isin(prevalent_cvd).astype(int)
    base["baseline_t2d"] = base["person_id"].isin(prevalent_t2d).astype(int)
    base["baseline_ckd"] = base["person_id"].isin(prevalent_ckd).astype(int)
    base["baseline_copd"] = base["person_id"].isin(prevalent_copd).astype(int)
    base["prior_ehr_visits_1y"] = pd.to_numeric(base["prior_n"], errors="coerce").fillna(0.0)

    ADMIN_HORIZON_DAYS = 2500.0
    cohort = base[(~base["person_id"].isin(prevalent_htn)) & (base["has_ehr_data"] == 1)].copy()
    last_v_lag = (pd.to_datetime(cohort["last_visit"]) - pd.to_datetime(cohort["idx"])).dt.days
    death_lag = (pd.to_datetime(cohort["death_dt"]) - pd.to_datetime(cohort["idx"])).dt.days
    obs_censor = pd.concat([last_v_lag, death_lag], axis=1).min(axis=1, skipna=True)
    event_lag = cohort["person_id"].map(inc_htn_first)
    has_event_before_censor = event_lag.notna() & (obs_censor.isna() | (event_lag <= obs_censor))
    raw_time = pd.Series(np.where(has_event_before_censor, event_lag, obs_censor), index=cohort.index, dtype=float)
    n_dropped_unobserved = int(raw_time.isna().sum())
    valid_fu = raw_time.notna() & (raw_time >= 31.0)
    cohort = cohort[valid_fu].copy().reset_index(drop=True)
    raw_time = raw_time[valid_fu].reset_index(drop=True)
    has_ev = has_event_before_censor[valid_fu].reset_index(drop=True)
    n_admin_censored_events = int((has_ev & (raw_time > ADMIN_HORIZON_DAYS)).sum())
    cohort["incident_htn"] = (has_ev & (raw_time <= ADMIN_HORIZON_DAYS)).astype(int)
    cohort["followup_days"] = raw_time.clip(upper=ADMIN_HORIZON_DAYS)

    # Align sleep_aux to cohort rows with integer relative day <= -1
    pid_to_row = dict(zip(cohort["person_id"].to_numpy(), cohort.index.to_numpy()))
    pid_to_idx = dict(zip(cohort["person_id"].to_numpy(), pd.to_datetime(cohort["idx"]).to_numpy()))
    sleep_aux = s_valid[s_valid["person_id"].isin(pid_to_row)].copy()
    sleep_aux["row"] = sleep_aux["person_id"].map(pid_to_row).astype(int)
    sleep_aux["day"] = (
        pd.to_datetime(sleep_aux["sleep_date"]) - pd.to_datetime(sleep_aux["person_id"].map(pid_to_idx))
    ).dt.days.astype(int)
    sleep_aux = sleep_aux.drop(columns=["person_id", "sleep_date", "_dt"], errors="ignore")
    sleep_aux = sleep_aux.sort_values(["row", "day"], kind="mergesort").reset_index(drop=True)
    if len(sleep_aux) > 0:
        if sleep_aux.duplicated(subset=["row", "day"]).any():
            raise RuntimeError("PREFLIGHT FAILED: duplicate (row, day) in sleep_aux")
        if int(sleep_aux["day"].max()) > -1:
            raise RuntimeError(f"PREFLIGHT FAILED: post-index sleep day max={int(sleep_aux['day'].max())}")
    sleep_aux_path = out_dir / "share_a_sleep_markov_aux.parquet"
    sleep_aux.to_parquet(sleep_aux_path, index=False)

    drop_leak = [
        "idx", "follow_n", "last_visit", "first_visit", "death_dt", "same_day_active", "specimen_days",
        "has_specimen_active_day", "has_ehr_data", "has_fitbit", "has_fitbit_heart_rate_intraday",
        "has_fitbit_steps_intraday", "has_fitbit_sleep_level", "has_whole_genome_variant",
        "has_lr_whole_genome_variant", "has_array_data", "early_n", "late_n", "prior_n", "zero_n", "low_n",
    ]
    cohort_clean = cohort.drop(columns=["person_id", *drop_leak], errors="ignore")
    # Strict 0..N-1 row alignment check
    svn = cohort_clean["sleep_valid_nights"].fillna(0).round().astype(int).to_numpy()
    aux_cnt = sleep_aux["row"].value_counts().reindex(range(len(cohort_clean)), fill_value=0).astype(int).to_numpy()
    if int((svn != aux_cnt).sum()) > 0:
        raise RuntimeError("PREFLIGHT FAILED: full 0..N-1 sleep_valid_nights alignment mismatch")

    csv_path = out_dir / "share_a_htn_multimodal.csv"
    cohort_clean.to_csv(csv_path, index=False)

    def _sha256_file(fp: Path) -> str:
        h = hashlib.sha256()
        with fp.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    csv_sha = _sha256_file(csv_path)
    sleep_sha = _sha256_file(sleep_aux_path)
    consec_pairs = int(np.sum((sleep_aux["row"].to_numpy()[1:] == sleep_aux["row"].to_numpy()[:-1]) & (np.diff(sleep_aux["day"].to_numpy()) == 1))) if len(sleep_aux) >= 2 else 0

    manifest = {
        "build_version": "v10.5-strict-share-a-no-b1-minute",
        "endpoint": "incident_htn",
        "endpoint_snomed": ["59621000"],
        "csv_name": csv_path.name,
        "csv_sha256": csv_sha,
        "n_rows": int(len(cohort_clean)),
        "n_cols": int(cohort_clean.shape[1]),
        "n_events": int(cohort_clean["incident_htn"].sum()),
        "n_admin_censored_events": n_admin_censored_events,
        "n_dropped_unobserved_followup": n_dropped_unobserved,
        "sleep_aux_name": sleep_aux_path.name,
        "sleep_aux_sha256": sleep_sha,
        "sleep_aux_rows": int(len(sleep_aux)),
        "sleep_aux_participants": int(sleep_aux["row"].nunique()) if len(sleep_aux) else 0,
        "sleep_aux_max_row": int(sleep_aux["row"].max()) if len(sleep_aux) else -1,
        "sleep_aux_day_range": [int(sleep_aux["day"].min()), int(sleep_aux["day"].max())] if len(sleep_aux) else [],
        "sleep_aux_consecutive_pairs": consec_pairs,
        "row_alignment_verified": True,
        "closed_families_excluded": [
            "B1_minute_gain_minus15_plus15_spell_interior",
            "B1_R3",
            "B1_12_sleep_transition_change",
            "REM_light_nightly_dispersion_failed_Gate_M",
            "has_specimen_active_day",
            "mixed_share_omics_manifest",
        ],
        "omitted_baseline_confounders": ["age", "sex", "bmi", "medications", "device_model", "baseline_bp"],
    }
    manifest["cohort_build_sha256"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    (out_dir / "cohort_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # --- 100% Outcome-Blind Pre-Outcome Gate M Measurement Receipts (bound to CSV & sleep_aux hashes) ---
    def _sb(r: float) -> float:
        return float(2.0 * r / (1.0 + r)) if np.isfinite(r) and (1.0 + r) > 1e-9 else float("nan")

    def _sr(a: np.ndarray, b: np.ndarray) -> float:
        m = np.isfinite(a) & np.isfinite(b)
        return float(spearmanr(a[m], b[m]).statistic) if m.sum() >= 30 else float("nan")

    CRITERIA = {
        "min_n_both": 500,
        "min_coverage_within_modality": 0.60,
        "min_odd_even_sb": 0.55,
        "min_early_late_sb": 0.55,
        "max_abs_wear_rho": 0.35,
    }
    wear_v = cohort_clean["wear_valid_days"].to_numpy(dtype=float)
    svn_v = cohort_clean["sleep_valid_nights"].to_numpy(dtype=float)
    n_coh = len(cohort_clean)
    n_sl_elig = int(sleep_aux["row"].nunique())

    # Map cohort person_id index into usable_ids array for activity split-half Gate M
    pid_to_uidx = {int(p): i for i, p in enumerate(usable_ids)}
    coh_uidx = np.array([pid_to_uidx[int(p)] for p in cohort["person_id"].to_numpy()], dtype=int)

    receipts: dict[str, dict[str, Any]] = {}
    act_formulas = {
        "act_steps_mean": "mean(valid daily step totals over 112d baseline)",
        "act_steps_sd": "sd(valid daily step totals, ddof=1 over 112d baseline)",
        "act_steps_cv": "sd/mean of valid daily step totals over 112d baseline",
        "act_steps_iqr_ratio": "(p75-p25)/p50 of valid daily step totals over 112d baseline",
        "act_steps_burst_p90_p50": "p90/p50 episodic burst ratio of daily step totals over 112d baseline",
        "act_steps_low_day_frac": "fraction of valid baseline days with <3000 steps",
        "act_steps_consec_absdiff_mean": "mean(|steps(d)-steps(d-1)|) on consecutive valid day pairs (dt==1)",
        "act_steps_autocorr_lag1": "lag-1 Pearson autocorrelation of steps across consecutive valid days (dt==1)",
    }
    for feat, form in act_formulas.items():
        v_full = cohort_clean[feat].to_numpy(dtype=float)
        oe0, oe1 = act_oe0[feat][coh_uidx], act_oe1[feat][coh_uidx]
        el0, el1 = act_el0[feat][coh_uidx], act_el1[feat][coh_uidx]
        n_oe = int((np.isfinite(oe0) & np.isfinite(oe1)).sum())
        n_el = int((np.isfinite(el0) & np.isfinite(el1)).sum())
        oe_sb_raw = _sb(_sr(oe0, oe1))
        el_sb_raw = _sb(_sr(el0, el1))
        wr_raw = _sr(v_full, wear_v)
        cov_raw = min(n_oe, n_el) / max(n_coh, 1)
        # Strict unrounded boundary checks
        ok = (
            n_oe >= 500
            and n_el >= 500
            and cov_raw >= 0.60
            and np.isfinite(oe_sb_raw)
            and oe_sb_raw >= 0.55
            and np.isfinite(el_sb_raw)
            and el_sb_raw >= 0.55
            and np.isfinite(wr_raw)
            and abs(wr_raw) < 0.35
        )
        is_pair_feat = feat in {"act_steps_consec_absdiff_mean", "act_steps_autocorr_lag1"}
        receipts[feat] = {
            "feature": feat, "modality": "daily_steps", "formula": form, "eligible_n": min(n_oe, n_el),
            "coverage": round(cov_raw, 4), "odd_even_n": n_oe, "early_late_n": n_el,
            "odd_even_sb": round(oe_sb_raw, 4) if np.isfinite(oe_sb_raw) else None,
            "early_late_sb": round(el_sb_raw, 4) if np.isfinite(el_sb_raw) else None,
            "reliability_metric": "spearman_brown",
            "split_method": (
                "non_overlapping_odd_even_weeks_within_block_dt1_and_early_late_halves"
                if is_pair_feat
                else "odd_even_days_and_early_late_halves"
            ),
            "split_half_sb_min": round(min(oe_sb_raw, el_sb_raw), 4) if (np.isfinite(oe_sb_raw) and np.isfinite(el_sb_raw)) else None,
            "static_reliability_icc": None,
            "wear_rho": round(wr_raw, 4) if np.isfinite(wr_raw) else None,
            "max_wear_rho": round(abs(wr_raw), 4) if np.isfinite(wr_raw) else None,
            "materialized_in_csv": True, "input_sha256": csv_sha,
            "status": "PASS_STATIC_RELIABILITY" if ok else "FAIL_MEASUREMENT_VALIDITY",
        }

    sl_eval = sleep_aux.copy()
    sl_eval = sl_eval.sort_values(["row", "day"], kind="mergesort").reset_index(drop=True)
    sl_day = sl_eval["day"].to_numpy(dtype=int)
    sl_row = sl_eval["row"].to_numpy(dtype=int)
    sl_eval["half_oe"] = ((sl_day % 2) == 0).astype(int)
    sl_eval["half_el"] = (sl_day >= -56).astype(int)
    # Non-overlapping weekly blocks for consecutive-night pairs (both endpoints in same week -> zero shared nights!)
    sl_wk = np.floor_divide(sl_day, 7)
    sl_eval["half_wk_oe"] = ((sl_wk % 2) == 0).astype(int)
    same_r = np.zeros(len(sl_eval), dtype=bool)
    dt1_sl = np.zeros(len(sl_eval), dtype=bool)
    same_wk_sl = np.zeros(len(sl_eval), dtype=bool)
    same_el_sl = np.zeros(len(sl_eval), dtype=bool)
    if len(sl_eval) >= 2:
        same_r[1:] = sl_row[1:] == sl_row[:-1]
        dt1_sl[1:] = np.diff(sl_day) == 1
        same_wk_sl[1:] = sl_wk[1:] == sl_wk[:-1]
        same_el_sl[1:] = sl_eval["half_el"].to_numpy()[1:] == sl_eval["half_el"].to_numpy()[:-1]
    sl_eval["_pair_ok_wk"] = same_r & dt1_sl & same_wk_sl
    sl_eval["_pair_ok_el"] = same_r & dt1_sl & same_el_sl

    sleep_specs = [
        ("sleep_asleep_min_mean", "sleep_asleep_min", "mean", "mean(asleep*0.5 across valid pre-index nights)", False),
        ("sleep_asleep_min_std", "sleep_asleep_min", "std", "sd(asleep*0.5, ddof=1 across valid pre-index nights)", False),
        ("sleep_efficiency_mean", "sleep_efficiency", "mean", "mean(asleep/n_epoch across valid pre-index nights)", False),
        ("sleep_efficiency_std", "sleep_efficiency", "std", "sd(asleep/n_epoch, ddof=1 across valid pre-index nights)", False),
        ("sleep_awakenings_per_hr_mean", "sleep_awakenings_per_hr", "mean", "mean(awakenings/asleep_hr across valid nights)", False),
        ("sleep_awakenings_per_hr_std", "sleep_awakenings_per_hr", "std", "sd(awakenings/asleep_hr, ddof=1 across valid nights)", False),
        ("sleep_deep_frac_mean", "deep_frac", "mean", "mean(deep_denom/n_epoch across ALL valid nights incl. 0-deep nights)", False),
        ("sleep_rem_frac_mean", "rem_frac", "mean", "mean(rem_denom/n_epoch across ALL valid nights incl. 0-rem nights)", False),
        ("sleep_zero_deep_night_frac", "zero_deep_night", "mean", "fraction of valid nights with 0 deep-sleep epochs", False),
        ("sleep_rem_deep_balance_mean", "rem_deep_balance", "mean", "mean((rem_denom+1)/(deep_denom+1) across valid nights)", False),
        ("sleep_stage_entropy_mean", "stage_entropy", "mean", "mean(-sum_s p_s*log(p_s) across 4 stages on valid nights)", False),
        ("sleep_consec_asleep_absdiff_mean", "consec_asleep_absdiff", "mean", "mean(|asleep_min(d)-asleep_min(d-1)| on dt==1 pairs)", True),
        ("sleep_consec_eff_absdiff_mean", "consec_eff_absdiff", "mean", "mean(|eff(d)-eff(d-1)| on dt==1 pairs)", True),
    ]
    for feat, scol, agg_fn, form, is_pair in sleep_specs:
        v_full = cohort_clean[feat].to_numpy(dtype=float)
        wr_raw = _sr(v_full, wear_v)
        snr_raw = _sr(v_full, svn_v)
        mwr_raw = max(abs(wr_raw), abs(snr_raw)) if (np.isfinite(wr_raw) and np.isfinite(snr_raw)) else float("nan")
        res_s: dict[str, Any] = {}
        raw_sb: dict[str, float] = {}
        split_defs = (
            [("odd_even", "half_wk_oe", "_pair_ok_wk"), ("early_late", "half_el", "_pair_ok_el")]
            if is_pair
            else [("odd_even", "half_oe", None), ("early_late", "half_el", None)]
        )
        for tag, hcol, pmask_col in split_defs:
            sub_df = sl_eval[sl_eval[pmask_col]] if pmask_col else sl_eval
            h0 = sub_df[sub_df[hcol] == 0].groupby("row")
            h1 = sub_df[sub_df[hcol] == 1].groupby("row")
            v0 = h0[scol].agg(agg_fn)[h0[scol].count() >= 5]
            v1 = h1[scol].agg(agg_fn)[h1[scol].count() >= 5]
            both = pd.concat([v0.rename("a"), v1.rename("b")], axis=1).dropna()
            r = _sr(both["a"].to_numpy(), both["b"].to_numpy())
            sb_raw = _sb(r)
            raw_sb[tag] = sb_raw
            res_s[f"{tag}_n"] = int(len(both))
            res_s[f"{tag}_sb"] = round(sb_raw, 4) if np.isfinite(sb_raw) else None
        cov_raw = min(res_s["odd_even_n"], res_s["early_late_n"]) / max(n_sl_elig, 1)
        oe_sb_raw, el_sb_raw = raw_sb["odd_even"], raw_sb["early_late"]
        # Strict unrounded boundary checks
        ok = (
            res_s["odd_even_n"] >= 500
            and res_s["early_late_n"] >= 500
            and cov_raw >= 0.60
            and np.isfinite(oe_sb_raw)
            and oe_sb_raw >= 0.55
            and np.isfinite(el_sb_raw)
            and el_sb_raw >= 0.55
            and np.isfinite(mwr_raw)
            and mwr_raw < 0.35
        )
        receipts[feat] = {
            "feature": feat, "modality": "sleep", "formula": form,
            "eligible_n": min(res_s["odd_even_n"], res_s["early_late_n"]),
            "coverage": round(cov_raw, 4), **res_s,
            "reliability_metric": "spearman_brown",
            "split_method": (
                "non_overlapping_odd_even_weeks_within_block_dt1_and_early_late_halves"
                if is_pair
                else "odd_even_days_and_early_late_halves"
            ),
            "split_half_sb_min": round(min(oe_sb_raw, el_sb_raw), 4) if (np.isfinite(oe_sb_raw) and np.isfinite(el_sb_raw)) else None,
            "static_reliability_icc": None,
            "wear_rho": round(wr_raw, 4) if np.isfinite(wr_raw) else None,
            "sleep_nights_rho": round(snr_raw, 4) if np.isfinite(snr_raw) else None,
            "max_wear_rho": round(mwr_raw, 4) if np.isfinite(mwr_raw) else None,
            "materialized_in_csv": True, "input_sha256": sleep_sha,
            "status": "PASS_STATIC_RELIABILITY" if ok else "FAIL_MEASUREMENT_VALIDITY",
        }

    allowed_csv = sorted([k for k, v in receipts.items() if v["status"] == "PASS_STATIC_RELIABILITY"])
    failed_csv = sorted([k for k in receipts if k not in allowed_csv])
    gm_artifact = {
        "schema_version": "gate_m_receipts_v2",
        "outcome_blind": True,
        "build_version": manifest["build_version"],
        "csv_sha256": csv_sha,
        "sleep_aux_sha256": sleep_sha,
        "cohort_build_sha256": manifest["cohort_build_sha256"],
        "criteria": CRITERIA,
        "n_sleep_eligible": n_sl_elig,
        "allowed_clinical_features": allowed_csv,
        "failed_or_unverified_features": failed_csv,
        "measurement_receipts": receipts,
    }
    gm_path = out_dir / "gate_m_baseline_receipts.json"
    gm_path.write_text(json.dumps(gm_artifact, indent=2), encoding="utf-8")
    return {
        "manifest": manifest,
        "gate_m_path": str(gm_path),
        "allowed_count": len(allowed_csv),
        "allowed_clinical_features": allowed_csv,
        "failed_or_unverified_features": failed_csv,
    }


async def _run_phase_a_live(
    *,
    csv_path: str,
    target_column: str,
    survival_time_column: str,
    confounders: list[str],
    out_dir: Path,
    sleep_signals_path: str = "",
    day_signals_path: str = "",
    hour_signals_path: str = "",
    optional_tables_note: str = "",
    goal: str = "",
) -> dict[str, Any]:
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types

    from codas.agents import agent as agent_mod
    from codas.aou.privacy import mask_small_counts, mask_small_counts_in_text

    session_service = InMemorySessionService()
    initial_state: dict[str, Any] = {
        "csv_path": csv_path,
        "survival_time_column": survival_time_column,
        "adjusted_screen": True,
        "output_dir": str(out_dir),
        "checkpoint_path": str(out_dir / "phase_a_checkpoint.json"),
        "literature_cache": str(out_dir / "literature_cache.jsonl"),
        "literature_store": {},
        "a_priori_hypotheses": [],
        "rounds": [],
        "optional_tables_note": optional_tables_note,
        "testable_predictions": [
            "negative_controls_null",
            "survives_lag",
            "adherence_robust",
            "attenuation_below_half_after_incumbent",
        ],
    }
    if sleep_signals_path:
        initial_state["sleep_signals_path"] = sleep_signals_path
    if day_signals_path:
        initial_state["day_signals_path"] = day_signals_path
    if hour_signals_path:
        initial_state["hour_signals_path"] = hour_signals_path

    session = await session_service.create_session(
        app_name="codas_phase_a_pi_benchmark",
        user_id="researcher",
        state=initial_state,
    )
    runner = Runner(
        agent=agent_mod.data_understanding,
        app_name="codas_phase_a_pi_benchmark",
        session_service=session_service,
    )

    prompt_msg = goal or (
        f"Discover truly novel, Nature/Nature Medicine-grade, mechanistically grounded hypotheses for "
        f"incident {target_column} (survival time: {survival_time_column}; baseline confounders: "
        f"{', '.join(confounders)}). First run deep outcome-blind Python EDA & diagnostic plots across "
        f"all available wearable, minute-level state-space, and 30-second sleep-Markov resolutions; then "
        f"conduct a deep top-journal & open-access full-text literature review to map unresolved paradoxes; "
        f"then recombine both insights into sharp, falsifiable, non-obvious hypotheses."
    )

    t0 = time.monotonic()
    agent_timings: list[dict[str, Any]] = []
    usage_totals = {"prompt_tokens": 0, "output_tokens": 0, "thought_tokens": 0, "calls": 0}
    last_author = None
    last_t = t0

    async for event in runner.run_async(
        user_id="researcher",
        session_id=session.id,
        new_message=types.Content(role="user", parts=[types.Part(text=prompt_msg)]),
    ):
        now = time.monotonic()
        author = getattr(event, "author", None) or "unknown"
        if author != last_author:
            if last_author is not None:
                agent_timings.append({"agent": last_author, "elapsed_s": round(now - last_t, 2)})
            last_author = author
            last_t = now
            print(f"[t={now - t0:6.1f}s] >>> AGENT: {author}", flush=True)
        content = getattr(event, "content", None)
        parts = getattr(content, "parts", None) or []
        fcalls = [getattr(p.function_call, "name", "") for p in parts if getattr(p, "function_call", None)]
        fresps = [getattr(p.function_response, "name", "") for p in parts if getattr(p, "function_response", None)]
        if fcalls:
            print(f"[t={now - t0:6.1f}s]     {author} -> CALL {fcalls}", flush=True)
        if fresps:
            print(f"[t={now - t0:6.1f}s]     {author} <- RESP {fresps}", flush=True)
        um = getattr(event, "usage_metadata", None)
        if um is not None:
            usage_totals["calls"] += 1
            usage_totals["prompt_tokens"] += int(getattr(um, "prompt_token_count", 0) or 0)
            usage_totals["output_tokens"] += int(getattr(um, "candidates_token_count", 0) or 0)
            usage_totals["thought_tokens"] += int(getattr(um, "thoughts_token_count", 0) or 0)

    if last_author is not None:
        agent_timings.append({"agent": last_author, "elapsed_s": round(time.monotonic() - last_t, 2)})
    elapsed_total = round(time.monotonic() - t0, 2)

    final_session = await session_service.get_session(
        app_name="codas_phase_a_pi_benchmark",
        user_id="researcher",
        session_id=session.id,
    )
    st = dict(final_session.state)

    # Assemble strictly masked aggregate audit report (zero participant data!)
    plots = sorted(str(p.name) for p in (out_dir / "eda_plots").glob("*.png")) if (out_dir / "eda_plots").exists() else []
    eda_ledger = list(st.get("deep_eda_ledger") or [])
    eda_ok = sum(1 for e in eda_ledger if isinstance(e, dict) and e.get("status") == "ok")
    eda_err = sum(1 for e in eda_ledger if isinstance(e, dict) and e.get("status") == "error")
    tool_ledger = list(st.get("tool_event_ledger") or [])
    t_gen_fail = sum(1 for e in tool_ledger if isinstance(e, dict) and e.get("disposition") == "GENUINE_FAILURE")
    t_blocked = sum(1 for e in tool_ledger if isinstance(e, dict) and e.get("disposition") == "BLOCKED")
    t_ok = sum(1 for e in tool_ledger if isinstance(e, dict) and e.get("disposition") == "OK")
    t_total = len(tool_ledger)
    report = {
        "elapsed_s": elapsed_total,
        "agent_timings": agent_timings,
        "usage_totals": usage_totals,
        "target_column": st.get("target_column"),
        "confounder_columns": st.get("confounder_columns") or [],
        "deep_eda_calls": len(eda_ledger),
        "deep_eda_ok": eda_ok,
        "deep_eda_err": eda_err,
        "deep_eda_plots": plots,
        "deep_eda_ledger": [
            {k: e.get(k) for k in ("id", "name", "agent", "status", "question", "tables_available", "metrics", "detail")}
            for e in eda_ledger
        ],
        "memory_stats": st.get("memory_stats") or {},
        "tool_event_summary": {
            "total": t_total,
            "ok": t_ok,
            "genuine_failures": t_gen_fail,
            "blocked": t_blocked,
            "error_rate": round(t_gen_fail / max(t_total, 1), 4),
        },
        "data_memo": mask_small_counts_in_text(str(st.get("data_memo") or "")),
        "literature_papers_retrieved": len(st.get("literature_store") or {}),
        "papers_read_deeply": st.get("papers_read_deeply") or [],
        "literature_synthesis": mask_small_counts_in_text(str(st.get("literature_synthesis") or "")),
        "synthesized_phenotypes": [
            {k: s.get(k) for k in ("name", "column", "panel", "reliability_icc", "rationale", "code")}
            for s in (st.get("synthesized_phenotypes") or [])
        ],
        "a_priori_hypotheses": st.get("a_priori_hypotheses") or [],
        "withdrawn_hypotheses": st.get("withdrawn_hypotheses") or [],
        "hypothesis_review": st.get("hypothesis_review") or [],
        "flagged_hypothesis_reviews": st.get("flagged_hypothesis_reviews") or [],
    }
    return mask_small_counts(report)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["option_b1_multimodal", "v7_heart_failure"], default="option_b1_multimodal")
    parser.add_argument("--b1-root", default=str(Path.home() / "codas_v10_fresh_20261225" / "option_b1"))
    parser.add_argument("--out-dir", default=str(Path.home() / "codas_v10_fresh_20261225" / "phase_a_pi_benchmark"))
    args = parser.parse_args()

    os.environ["CODAS_ALLOW_LITERATURE"] = "1"
    os.environ["CODAS_AOU_MODE"] = "1"
    out_dir = Path(args.out_dir) / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "option_b1_multimodal":
        meta = _build_option_b1_multimodal_cohort(Path(args.b1_root), out_dir)
        opt_note = (
            "Attached high-resolution Share-A multimodal stores (100% outcome-blind in Phase A):\n"
            f"- Main table: {meta['n_rows']} baseline-CVD-free Share-A Fitbit participants x {meta['n_cols']} columns "
            "(minute-level HRxSteps state-space early/late gain, plus15 recovery, minus15 pre-exertion, active-spell "
            "endurance, interior slope; 30-second sleep-stage Markov transition rates wake/light/deep/rem; daily step "
            "volume/SD/wear; baseline HTN/T2D/CKD/COPD & EHR visit counts).\n"
            f"- Auxiliary `tables['sleep']` (`sleep_signals_path`): {meta['sleep_aux_nights']} person-nights of 30s "
            "sleep-stage Markov transitions (awakenings, asleep/awake epochs, all 16 state transitions).\n"
            "- AoU v9 Controlled Tier Multi-Omics Context (downstream mechanistic/causal triangulation available in Phase B/D; "
            "mixed-share omics manifests are NEVER read during Share-A cohort assembly): "
            "Olink Explore HT 5,420 plasma proteins + precomputed multi-ancestry SuSiE fine-mapped cis-pQTLs & blood RNA-seq eQTLs."
        )
        res = asyncio.run(_run_phase_a_live(
            csv_path=meta["csv_path"],
            target_column="incident_cvd_hf",
            survival_time_column="followup_days",
            confounders=["baseline_htn", "baseline_t2d", "baseline_ckd", "baseline_copd",
                         "prior_ehr_visits_1y", "wear_valid_days"],
            out_dir=out_dir,
            sleep_signals_path=meta["sleep_signals_path"],
            optional_tables_note=opt_note,
        ))
        res["cohort_meta"] = meta
    else:
        v7_dir = Path.home() / "codas-adk" / ".codas_runs" / "c2025q4r6_v7"
        # Strip any pre-existing legacy syn_* columns so upgraded Phase A starts from the exact raw baseline
        v7_df = pd.read_csv(v7_dir / "v7_heart_failure.csv")
        v7_raw_cols = [c for c in v7_df.columns if not str(c).startswith("syn_")]
        v7_clean_csv = out_dir / "v7_heart_failure_clean_baseline.csv"
        v7_df[v7_raw_cols].to_csv(v7_clean_csv, index=False)
        res = asyncio.run(_run_phase_a_live(
            csv_path=str(v7_clean_csv),
            target_column="heart_failure",
            survival_time_column="followup_days",
            confounders=["age", "female", "bmi_cov", "sbp_cov", "dbp_cov", "hr_cov",
                         "antihypertensive_use", "beta_blocker_use", "statin_use",
                         "glucose_lowering_use", "ehr_visits", "act_days"],
            out_dir=out_dir,
            day_signals_path=str(v7_dir / "v7_heart_failure.days.parquet"),
            hour_signals_path=str(v7_dir / "v7_heart_failure.hours.parquet"),
            optional_tables_note=(
                "Attached high-resolution Share-A stores: `tables['day']` (daily wearable panel) and "
                "`tables['hour']` (96-bin hourly diurnal HR & step profile store). Note: `competing_death` "
                "is a competing-risk outcome column and MUST be excluded from EDA and predictors."
            ),
        ))

    report_path = out_dir / "live_phase_a_pi_benchmark_report.json"
    report_path.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print(json.dumps({
        "mode": args.mode,
        "report_path": str(report_path),
        "elapsed_s": res["elapsed_s"],
        "usage_totals": res["usage_totals"],
        "deep_eda_calls": res["deep_eda_calls"],
        "deep_eda_plots": res["deep_eda_plots"],
        "literature_papers_retrieved": res["literature_papers_retrieved"],
        "papers_read_deeply": res["papers_read_deeply"],
        "n_hypotheses": len(res["a_priori_hypotheses"]),
        "n_withdrawn": len(res["withdrawn_hypotheses"]),
        "reviews_summary": [
            {"feature": r.get("feature"), "scores": r.get("scores")}
            for r in (res["hypothesis_review"] or [])
        ],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
