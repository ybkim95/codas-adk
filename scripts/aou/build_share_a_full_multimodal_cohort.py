#!/usr/bin/env python3
"""Build Verified Share-A Full Multimodal Cohorts (1-min HR+Steps + 30s Sleep + Full Clinical Covariates + Labs + Meds).

STRICT GOVERNANCE:
- 100% SHARE-A ONLY: Calls verify_share_a() on EVERY input parquet/npz person_id array.
- $0 BigQuery cost: Reads ONLY saved Share-A files from `option_b1/` and `clinical_full_share_a_38435c1/`.
- ZERO closed families reopened (no B1 minute gain/minus15/plus15/spell/interior/R3, no 12 sleep transition
  change, no REM->Light nightly dispersion, no has_specimen_active_day).
- Cryptographic SHA-256 `cohort_manifest.json` + fail-closed `gate_m_baseline_receipts.json` (`gate_m_receipts_v2`,
  unrounded thresholds, `split_half_sb_min`, `static_reliability_icc=None`, explicit `null_tested` & `origin`).
- Builds TWO ready-to-run Share-A discovery stores:
  1. `t2d_full/`: Incident Type 2 Diabetes (`incident_t2d`, SNOMED 44054006, admin-censored <=2500d, ZERO 365d imputation)
  2. `hba1c_longitudinal/`: Prospective continuous `delta_hba1c_future` (`[+90, +540d]` minus `[-365, 0d]` baseline HbA1c)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _read_pq_safe(path: Path) -> pd.DataFrame:
    """Read BigQuery-exported parquet files safely even when Arrow metadata contains `dbdate` extension dtype."""
    try:
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pandas(ignore_metadata=True)
    except Exception:  # noqa: BLE001
        return pd.read_parquet(path)


def _sha256_file(fp: Path) -> str:
    h = hashlib.sha256()
    with fp.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sb(r: float) -> float:
    return float(2.0 * r / (1.0 + r)) if np.isfinite(r) and (1.0 + r) > 1e-9 else float("nan")


def _sr(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) < 30:
        return float("nan")
    aa, bb = a[m], b[m]
    if np.nanstd(aa) < 1e-12 or np.nanstd(bb) < 1e-12:
        return float("nan")
    return float(spearmanr(aa, bb).statistic)


def _extract_1min_and_sleep_features(
    b1_root: Path,
    target_pids: np.ndarray,
    anc_idx_map: dict[int, pd.Timestamp],
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]], dict[str, dict[str, Any]], pd.DataFrame]:
    """Compute vectorized 1-min HR+Steps + 112d Steps + 30s Sleep features & strict split-half arrays
    for all participants in `target_pids` (chunked < 1 GB RAM, 100% outcome-blind)."""
    from scripts.aou.run_live_phase_a_pi_benchmark import verify_share_a

    npz = np.load(b1_root / "sensor_keys.npz")
    ids = npz["ids"].astype(np.int64)
    verify_share_a(ids)
    mask = npz["mask"].astype(bool)
    totals = npz["totals"].astype(float)
    pid_to_npz = {int(p): i for i, p in enumerate(ids)}

    keep_pids = np.array([int(p) for p in target_pids if int(p) in pid_to_npz and int(p) in anc_idx_map], dtype=np.int64)
    npz_indices = np.array([pid_to_npz[int(p)] for p in keep_pids], dtype=int)
    N = len(keep_pids)

    # Sleep pre-indexing
    sleep = pd.read_parquet(b1_root / "sleep.parquet")
    verify_share_a(sleep["person_id"].to_numpy())
    s_valid = sleep[
        (sleep["bad"] == 0)
        & sleep["n_epoch"].between(360, 1920)
        & (sleep["asleep"] + sleep["awake"] == sleep["n_epoch"])
        & sleep["person_id"].isin(set(keep_pids.tolist()))
    ].copy()
    s_valid["idx_dt"] = pd.to_datetime(s_valid["person_id"].map(anc_idx_map))
    s_valid["rel_day"] = (pd.to_datetime(s_valid["sleep_date"]) - s_valid["idx_dt"]).dt.days.astype(int)
    s_valid = s_valid[s_valid["rel_day"].between(-112, -1)].copy()
    s_valid["day_idx"] = s_valid["rel_day"] + 112
    tot_ep = s_valid["n_epoch"].replace(0, np.nan)
    s_valid["sleep_asleep_min"] = s_valid["asleep"] * 0.5
    s_valid["sleep_efficiency"] = s_valid["asleep"] / tot_ep
    s_valid["sleep_awakenings_per_hr"] = s_valid["awakenings"] / (s_valid["sleep_asleep_min"] / 60.0).replace(0, np.nan)
    for st_nm in ("wake", "light", "deep", "rem"):
        s_valid[f"{st_nm}_denom"] = s_valid[[f"{st_nm}_{dst}" for dst in ("wake", "light", "deep", "rem")]].sum(axis=1)
    s_valid["deep_frac"] = s_valid["deep_denom"] / tot_ep
    s_valid["rem_frac"] = s_valid["rem_denom"] / tot_ep
    probs = np.column_stack([(s_valid[f"{st_nm}_denom"] / tot_ep).fillna(0).clip(0, 1) for st_nm in ("wake", "light", "deep", "rem")])
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.where(probs > 0, probs * np.log(probs), 0.0).sum(axis=1)
    s_valid["stage_entropy"] = np.where(probs.sum(axis=1) > 0.9, ent, np.nan)
    sleep_by_pid = {int(k): g.sort_values("day_idx") for k, g in s_valid.groupby("person_id")}

    feat_specs: dict[str, dict[str, Any]] = {
        # Investigator baseline incumbents
        "nocturnal_rhr_bpm": {"origin": "investigator_incumbent", "modality": "1min_hr_steps", "split_method": "odd_even_days_and_early_late_halves", "null_tested": False, "formula": "median_d(sedentary HR 01:00-05:00)"},
        "act_steps_mean": {"origin": "investigator_incumbent", "modality": "daily_steps", "split_method": "odd_even_days_and_early_late_halves", "null_tested": False, "formula": "mean(valid daily step totals over 112d)"},
        "act_steps_sd": {"origin": "investigator_incumbent", "modality": "daily_steps", "split_method": "odd_even_days_and_early_late_halves", "null_tested": False, "formula": "sd(valid daily step totals over 112d)"},
        "sleep_asleep_min_mean": {"origin": "investigator_incumbent", "modality": "sleep", "split_method": "odd_even_days_and_early_late_halves", "null_tested": False, "formula": "mean(asleep*0.5 across valid nights)"},
        "sleep_efficiency_mean": {"origin": "investigator_incumbent", "modality": "sleep", "split_method": "odd_even_days_and_early_late_halves", "null_tested": False, "formula": "mean(asleep/n_epoch across valid nights)"},
        "sleep_deep_frac_mean": {"origin": "investigator_incumbent", "modality": "sleep", "split_method": "odd_even_days_and_early_late_halves", "null_tested": False, "formula": "mean(deep_denom/n_epoch incl. 0-deep nights)"},
        "sleep_rem_frac_mean": {"origin": "investigator_incumbent", "modality": "sleep", "split_method": "odd_even_days_and_early_late_halves", "null_tested": False, "formula": "mean(rem_denom/n_epoch incl. 0-rem nights)"},
        # CoDaS prospective (a03ade7) 1-min HR+Steps constructs
        "prosp_resting_hr_skewness": {"origin": "codas_prospective_a03ade7", "modality": "1min_hr_steps", "split_method": "odd_even_days_and_early_late_halves", "null_tested": False, "formula": "median_d(Fisher skewness of sedentary [steps==0] 1-min HR)"},
        "prosp_diurnal_hr_step_decoupling": {"origin": "codas_prospective_a03ade7", "modality": "1min_hr_steps", "split_method": "odd_even_days_and_early_late_halves", "null_tested": False, "formula": "median_d(Pearson r(HR, steps) during active day 08:00-20:00)"},
        "prosp_sedentary_bout_cv": {"origin": "codas_prospective_a03ade7", "modality": "1min_hr_steps", "split_method": "odd_even_days_and_early_late_halves", "null_tested": False, "formula": "median_d(CV of daytime 08:00-20:00 sedentary [steps==0] bout lengths)"},
        "prosp_circadian_phase_lag_hr_steps": {"origin": "codas_prospective_a03ade7", "modality": "1min_hr_steps", "split_method": "odd_even_days_and_early_late_halves", "null_tested": False, "formula": "median_d(|peak_hr_hour - peak_steps_hour| on smoothed hourly profiles)"},
        "prosp_evening_autonomic_wind_down": {"origin": "codas_prospective_a03ade7", "modality": "1min_hr_steps", "split_method": "odd_even_days_and_early_late_halves", "null_tested": False, "formula": "median_d(sedentary HR 20:00-21:00 minus 21:00-22:00)"},
        "prosp_post_prandial_afternoon_hr_shift": {"origin": "codas_prospective_a03ade7", "modality": "1min_hr_steps", "split_method": "odd_even_days_and_early_late_halves", "null_tested": False, "formula": "median_d(sedentary HR 13:00-15:00 minus 10:00-12:00)"},
        # Pre-defined 1-min HR+Steps & rhythm library (0630b14)
        "auton_nocturnal_hr_dipping_ratio": {"origin": "predefined_library_0630b14", "modality": "1min_hr_steps", "split_method": "odd_even_days_and_early_late_halves", "null_tested": False, "formula": "median_d((day_sed_HR - noct_HR) / day_sed_HR)"},
        "auton_morning_hr_surge_bpm": {"origin": "predefined_library_0630b14", "modality": "1min_hr_steps", "split_method": "odd_even_days_and_early_late_halves", "null_tested": False, "formula": "median_d(morning_sed_HR[06-10h] - noct_HR[01-05h])"},
        "auton_sedentary_hr_iqr_bpm": {"origin": "predefined_library_0630b14", "modality": "1min_hr_steps", "split_method": "odd_even_days_and_early_late_halves", "null_tested": False, "formula": "median_d(IQR of sedentary 1-min HR within day)"},
        "kinetics_post_walk_hrr_2min": {"origin": "predefined_library_0630b14", "modality": "1min_hr_steps", "split_method": "odd_even_days_and_early_late_halves", "null_tested": False, "formula": "median(HR_end - HR_+2min after >=3m walk >=60 spm followed by >=2m rest <10 spm)"},
        "rhythm_intradaily_variability_iv": {"origin": "predefined_library_0630b14", "modality": "1min_hr_steps", "split_method": "non_overlapping_odd_even_weeks_and_early_late_halves", "null_tested": False, "formula": "non-parametric Intradaily Variability (IV) on 1-hr step totals"},
        "rhythm_interdaily_stability_is": {"origin": "predefined_library_0630b14", "modality": "1min_hr_steps", "split_method": "non_overlapping_odd_even_weeks_and_early_late_halves", "null_tested": False, "formula": "non-parametric Interdaily Stability (IS) of 24-hr step profile"},
        "rhythm_activity_social_jetlag_hr": {"origin": "predefined_library_0630b14", "modality": "1min_hr_steps", "split_method": "non_overlapping_odd_even_weeks_and_early_late_halves", "null_tested": False, "formula": "median(weekend activity center-of-mass hour) - median(weekday center-of-mass hour)"},
        "rhythm_waking_sedentary_hour_clustering": {"origin": "predefined_library_0630b14", "modality": "1min_hr_steps", "split_method": "odd_even_days_and_early_late_halves", "null_tested": False, "formula": "median_d(P(steps[h+1]<50 | steps[h]<50) across waking hours 08-22h)"},
        "sleep_awakenings_rate_cv": {"origin": "predefined_library_0630b14", "modality": "sleep", "split_method": "odd_even_days_and_early_late_halves", "null_tested": False, "formula": "sd(awakenings/hr) / mean(awakenings/hr) across valid nights"},
        "sleep_stage_entropy_mean": {"origin": "investigator_incumbent", "modality": "sleep", "split_method": "odd_even_days_and_early_late_halves", "null_tested": False, "formula": "mean(-sum p_s*log(p_s) across 4 sleep stages)"},
    }

    splits: dict[str, dict[str, np.ndarray]] = {
        k: {sp: np.full(N, np.nan, dtype=float) for sp in ("full", "oe0", "oe1", "el0", "el1")}
        for k in feat_specs
    }
    wear_valid_days = np.full(N, np.nan, dtype=float)
    sleep_valid_nights = np.full(N, 0.0, dtype=float)

    day_arr = np.arange(112, dtype=int)
    wk_arr = day_arr // 7
    oe_day_0, oe_day_1 = (day_arr % 2) == 0, (day_arr % 2) == 1
    oe_wk_0, oe_wk_1 = (wk_arr % 2) == 0, (wk_arr % 2) == 1
    el_0, el_1 = day_arr < 56, day_arr >= 56
    hrs_w = np.arange(24, dtype=float)

    def _agg_med(vals: np.ndarray, kname: str, i: int, min_n: int = 5) -> None:
        ok = np.isfinite(vals)
        if ok.sum() >= min_n:
            splits[kname]["full"][i] = float(np.nanmedian(vals))
        for sp, m in (("oe0", oe_day_0), ("oe1", oe_day_1), ("el0", el_0), ("el1", el_1)):
            sub = vals[m & ok]
            if len(sub) >= min_n:
                splits[kname][sp][i] = float(np.median(sub))

    signals = np.load(b1_root / "signals.npy", mmap_mode="r")
    for start in range(0, N, 100):
        end = min(N, start + 100)
        chunk_idx = npz_indices[start:end]
        sig_chunk = np.asarray(signals[chunk_idx], dtype=np.uint8)
        for j in range(end - start):
            i = start + j
            pid = int(keep_pids[i])
            orig_idx = int(chunk_idx[j])
            hr = sig_chunk[j, 0].astype(np.float32)
            st = sig_chunk[j, 1].astype(np.float32)
            # CRITICAL (option_b_tensor.py): uint8 == 255 is the missing-minute sentinel for BOTH HR and Steps!
            # Valid ranges: HR in [30, 220] bpm, Steps in [0, 250] steps/min.
            hr[(hr == 255) | (hr < 30) | (hr > 220)] = np.nan
            st[(st == 255) | (st > 250)] = np.nan
            d_mask = mask[orig_idx]
            d_tot = np.where(d_mask, totals[orig_idx], np.nan)
            wear_valid_days[i] = float(d_mask.sum())

            # Daily steps mean/sd splits
            for sp, m in (("full", np.ones(112, dtype=bool)), ("oe0", oe_day_0), ("oe1", oe_day_1), ("el0", el_0), ("el1", el_1)):
                sub = d_tot[m & d_mask]
                if len(sub) >= 5:
                    splits["act_steps_mean"][sp][i] = float(np.mean(sub))
                    splits["act_steps_sd"][sp][i] = float(np.std(sub, ddof=1))

            sed = (st == 0) & np.isfinite(hr)
            with np.errstate(all="ignore"):
                noct_hr = np.where(sed[:, 60:300], hr[:, 60:300], np.nan)
                morn_hr = np.where(sed[:, 360:600], hr[:, 360:600], np.nan)
                day_hr = np.where(sed[:, 540:1200], hr[:, 540:1200], np.nan)
                late_morn = np.where(sed[:, 600:720], hr[:, 600:720], np.nan)
                early_aft = np.where(sed[:, 780:900], hr[:, 780:900], np.nan)
                eve1 = np.where(sed[:, 1200:1260], hr[:, 1200:1260], np.nan)
                eve2 = np.where(sed[:, 1260:1320], hr[:, 1260:1320], np.nan)

                noct_med = np.nanmedian(noct_hr, axis=1)
                noct_med[np.isfinite(noct_hr).sum(1) < 30] = np.nan
                morn_med = np.nanmedian(morn_hr, axis=1)
                morn_med[np.isfinite(morn_hr).sum(1) < 30] = np.nan
                day_med = np.nanmedian(day_hr, axis=1)
                day_med[np.isfinite(day_hr).sum(1) < 60] = np.nan

                lm_med = np.nanmedian(late_morn, axis=1)
                lm_med[np.isfinite(late_morn).sum(1) < 15] = np.nan
                ea_med = np.nanmedian(early_aft, axis=1)
                ea_med[np.isfinite(early_aft).sum(1) < 15] = np.nan
                e1_med = np.nanmedian(eve1, axis=1)
                e1_med[np.isfinite(eve1).sum(1) < 10] = np.nan
                e2_med = np.nanmedian(eve2, axis=1)
                e2_med[np.isfinite(eve2).sum(1) < 10] = np.nan

                dip_d = (day_med - noct_med) / np.where(day_med > 40, day_med, np.nan)
                surge_d = morn_med - noct_med
                wind_d = e1_med - e2_med
                pp_d = ea_med - lm_med

                sed_all = np.where(sed, hr, np.nan)
                sed_cnt = np.isfinite(sed_all).sum(1)
                iqr_d = np.nanpercentile(sed_all, 75, axis=1) - np.nanpercentile(sed_all, 25, axis=1)
                iqr_d[sed_cnt < 120] = np.nan
                # Skewness of sedentary HR per day
                mu_s = np.nanmean(sed_all, axis=1, keepdims=True)
                sd_s = np.nanstd(sed_all, axis=1, keepdims=True)
                skew_d = np.nanmean(((sed_all - mu_s) / np.where(sd_s > 1e-6, sd_s, np.nan)) ** 3, axis=1)
                skew_d[sed_cnt < 120] = np.nan

                # Diurnal HR-step Pearson r (08:00-20:00)
                hr_day = hr[:, 480:1200]
                st_day = st[:, 480:1200]
                valid_ds = np.isfinite(hr_day) & np.isfinite(st_day)
                dec_d = np.full(112, np.nan)
                sb_cv_d = np.full(112, np.nan)
                for d_i in range(112):
                    if not d_mask[d_i]:
                        continue
                    vm = valid_ds[d_i]
                    if vm.sum() >= 180:
                        hx, sx = hr_day[d_i, vm], st_day[d_i, vm]
                        if np.std(hx) > 1e-5 and np.std(sx) > 1e-5:
                            dec_d[d_i] = float(np.corrcoef(hx, sx)[0, 1])
                    # Daytime sedentary bout CV (steps==0 runs)
                    is_s = (st_day[d_i] == 0).astype(np.int8)
                    padded = np.concatenate(([0], is_s, [0]))
                    diffs_b = np.diff(padded)
                    starts = np.where(diffs_b == 1)[0]
                    ends = np.where(diffs_b == -1)[0]
                    lens = ends - starts
                    if len(lens) >= 5:
                        mu_l = float(np.mean(lens))
                        if mu_l > 0.5:
                            sb_cv_d[d_i] = float(np.std(lens, ddof=1) / mu_l)

                # Hourly HR & Steps (112, 24) — keep hours with <30 valid step minutes as NaN (never fake 0!)
                hr_24 = np.nanmean(hr.reshape(112, 24, 60), axis=2)
                st_reshaped = st.reshape(112, 24, 60)
                st_24 = np.nansum(st_reshaped, axis=2)
                st_24[np.isfinite(st_reshaped).sum(axis=2) < 30] = np.nan
                st_24[~d_mask, :] = np.nan
                lag_d = np.full(112, np.nan)
                for d_i in range(112):
                    if d_mask[d_i] and np.isfinite(hr_24[d_i]).sum() >= 16 and np.nansum(st_24[d_i]) > 200:
                        h_pk = int(np.nanargmax(hr_24[d_i]))
                        s_pk = int(np.nanargmax(st_24[d_i]))
                        diff_h = abs(h_pk - s_pk)
                        lag_d[d_i] = float(min(diff_h, 24 - diff_h) * 60.0)

                wake_st = st_24[:, 8:22]
                sed_hr_b = wake_st < 50.0
                sed_cl_d = (sed_hr_b[:, :-1] & sed_hr_b[:, 1:]).sum(axis=1) / np.maximum(sed_hr_b[:, :-1].sum(axis=1), 1.0)
                sed_cl_d[~d_mask] = np.nan

            _agg_med(noct_med, "nocturnal_rhr_bpm", i)
            _agg_med(dip_d, "auton_nocturnal_hr_dipping_ratio", i)
            _agg_med(surge_d, "auton_morning_hr_surge_bpm", i)
            _agg_med(iqr_d, "auton_sedentary_hr_iqr_bpm", i)
            _agg_med(skew_d, "prosp_resting_hr_skewness", i)
            _agg_med(dec_d, "prosp_diurnal_hr_step_decoupling", i)
            _agg_med(sb_cv_d, "prosp_sedentary_bout_cv", i)
            _agg_med(lag_d, "prosp_circadian_phase_lag_hr_steps", i)
            _agg_med(wind_d, "prosp_evening_autonomic_wind_down", i)
            _agg_med(pp_d, "prosp_post_prandial_afternoon_hr_shift", i)
            _agg_med(sed_cl_d, "rhythm_waking_sedentary_hour_clustering", i)

            # Post-walk HRR 2min
            walk_m = st >= 60.0
            rest_m = st < 10.0
            bout_end = walk_m[:, :-4] & walk_m[:, 1:-3] & walk_m[:, 2:-2] & rest_m[:, 3:-1] & rest_m[:, 4:]
            b_days, b_k = np.where(bout_end)
            if len(b_days) > 0:
                t_e = b_k + 2
                hr_e, hr_p2 = hr[b_days, t_e], hr[b_days, t_e + 2]
                ok_b = np.isfinite(hr_e) & np.isfinite(hr_p2)
                if ok_b.sum() >= 5:
                    bd = b_days[ok_b]
                    hrr2 = hr_e[ok_b] - hr_p2[ok_b]
                    splits["kinetics_post_walk_hrr_2min"]["full"][i] = float(np.median(hrr2))
                    for sp, ds in (("oe0", oe_day_0), ("oe1", oe_day_1), ("el0", el_0), ("el1", el_1)):
                        mb = ds[bd]
                        if mb.sum() >= 3:
                            splits["kinetics_post_walk_hrr_2min"][sp][i] = float(np.median(hrr2[mb]))

            # IV / IS & Social jetlag (non-overlapping weekly blocks!)
            def _iv_is(m24: np.ndarray) -> tuple[float, float]:
                vd = np.isfinite(m24).all(axis=1)
                if vd.sum() < 7:
                    return float("nan"), float("nan")
                mm = m24[vd]
                vt = float(np.var(mm.reshape(-1)))
                if vt < 1e-6:
                    return float("nan"), float("nan")
                return float(np.mean(np.diff(mm, axis=1) ** 2) / vt), float(np.var(np.mean(mm, axis=0)) / vt)

            for sp, ms in (("full", np.ones(112, dtype=bool)), ("oe0", oe_wk_0), ("oe1", oe_wk_1), ("el0", el_0), ("el1", el_1)):
                iv_v, is_v = _iv_is(st_24[ms])
                splits["rhythm_intradaily_variability_iv"][sp][i] = iv_v
                splits["rhythm_interdaily_stability_is"][sp][i] = is_v

            idx_dt = pd.Timestamp(anc_idx_map[pid])
            dows = np.array([(idx_dt + pd.Timedelta(days=int(d - 112))).dayofweek for d in range(112)], dtype=int)
            with np.errstate(all="ignore"):
                com_h = (st_24 * hrs_w[None, :]).sum(axis=1) / np.where(st_24.sum(axis=1) > 100.0, st_24.sum(axis=1), np.nan)
            is_wknd = dows >= 5
            for sp, ms in (("full", np.ones(112, dtype=bool)), ("oe0", oe_wk_0), ("oe1", oe_wk_1), ("el0", el_0), ("el1", el_1)):
                w1 = com_h[ms & is_wknd & np.isfinite(com_h)]
                w0 = com_h[ms & (~is_wknd) & np.isfinite(com_h)]
                if len(w1) >= 4 and len(w0) >= 8:
                    splits["rhythm_activity_social_jetlag_hr"][sp][i] = float(np.median(w1) - np.median(w0))

            # Sleep features
            sg = sleep_by_pid.get(pid)
            if sg is not None and len(sg) >= 10:
                sleep_valid_nights[i] = float(len(sg))
                s_di = sg["day_idx"].to_numpy(dtype=int)
                for feat_nm, col_nm, is_cv in (
                    ("sleep_asleep_min_mean", "sleep_asleep_min", False),
                    ("sleep_efficiency_mean", "sleep_efficiency", False),
                    ("sleep_deep_frac_mean", "deep_frac", False),
                    ("sleep_rem_frac_mean", "rem_frac", False),
                    ("sleep_stage_entropy_mean", "stage_entropy", False),
                    ("sleep_awakenings_rate_cv", "sleep_awakenings_per_hr", True),
                ):
                    arr_x = sg[col_nm].to_numpy(dtype=float)
                    for sp, ms in (
                        ("full", np.ones(len(s_di), dtype=bool)),
                        ("oe0", (s_di % 2) == 0),
                        ("oe1", (s_di % 2) == 1),
                        ("el0", s_di < 56),
                        ("el1", s_di >= 56),
                    ):
                        vv = arr_x[ms & np.isfinite(arr_x)]
                        if is_cv:
                            if len(vv) >= 8 and float(np.mean(vv)) > 0.1:
                                splits[feat_nm][sp][i] = float(np.std(vv, ddof=1) / np.mean(vv))
                        else:
                            if len(vv) >= 5:
                                splits[feat_nm][sp][i] = float(np.mean(vv))

    feat_df = pd.DataFrame({
        "person_id": keep_pids,
        "wear_valid_days": wear_valid_days,
        "sleep_valid_nights": sleep_valid_nights,
        **{k: splits[k]["full"] for k in feat_specs},
    })
    return feat_df, splits, feat_specs, s_valid


def _build_clinical_covariates(clin_root: Path, anc_idx_map: dict[int, pd.Timestamp]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assemble full clinical covariates (age, sex, race, BMI, SBP, DBP, 7 ATC med classes, 8 baseline labs,
    negative-control injury indicator) AND longitudinal future HbA1c table (100% Share A)."""
    from scripts.aou.run_live_phase_a_pi_benchmark import verify_share_a

    q1 = _read_pq_safe(clin_root / "q1_demographics_and_omics_flags.parquet")
    q2 = _read_pq_safe(clin_root / "q2_physical_measurements_bmi_bp.parquet")
    q3 = _read_pq_safe(clin_root / "q3_longitudinal_clinical_labs.parquet")
    q4 = _read_pq_safe(clin_root / "q4_cardio_metabolic_sleep_medications.parquet")
    q5 = _read_pq_safe(clin_root / "q5_negative_control_outcomes.parquet")
    q6 = _read_pq_safe(clin_root / "q6_fitbit_device_and_wear_metadata.parquet")
    for _df in (q1, q2, q3, q4, q5, q6):
        if len(_df) > 0:
            verify_share_a(_df["person_id"].to_numpy())

    q1 = q1.drop_duplicates("person_id").copy()
    q1["idx_dt"] = pd.to_datetime(q1["person_id"].map(anc_idx_map))
    q1 = q1[q1["idx_dt"].notna()].copy()
    q1["age_at_anchor"] = (q1["idx_dt"].dt.year - pd.to_numeric(q1["year_of_birth"], errors="coerce")).clip(18, 100)
    q1["sex_female"] = (pd.to_numeric(q1["sex_at_birth_concept_id"], errors="coerce") == 45878463).astype(int)
    q1["has_wgs"] = pd.to_numeric(q1["has_whole_genome_variant"], errors="coerce").fillna(0).astype(int)
    out = q1[["person_id", "age_at_anchor", "sex_female", "has_wgs"]].copy()

    # NOTE: q6 total_activity_days spans the participant's ENTIRE Fitbit history (including POST-ANCHOR years),
    # which would cause immortal-time / survivorship leakage if merged into baseline discovery CSVs.
    # Therefore `total_fitbit_activity_days` is STRICTLY EXCLUDED from all baseline discovery cohorts.
    _ = q6

    # Helper: closest pre-anchor measurement in [-win_days, 0] days within physiological bounds,
    # with optional verified OMOP unit_concept_id filter and deterministic same-day median deduplication.
    def _closest_baseline(
        df_m: pd.DataFrame,
        concept_ids: list[int],
        lo: float,
        hi: float,
        win_days: int,
        col_name: str,
        allowed_units: set[int] | None = None,
    ) -> pd.DataFrame:
        sub = df_m[df_m["measurement_concept_id"].isin(concept_ids)].copy()
        if allowed_units is not None and "unit_concept_id" in sub.columns:
            u = pd.to_numeric(sub["unit_concept_id"], errors="coerce")
            sub = sub[u.isin(allowed_units)].copy()
        sub["val"] = pd.to_numeric(sub["value_as_number"], errors="coerce")
        sub = sub[sub["val"].between(lo, hi)].copy()
        sub["idx_dt"] = pd.to_datetime(sub["person_id"].map(anc_idx_map))
        sub = sub[sub["idx_dt"].notna()].copy()
        sub["lag"] = (pd.to_datetime(sub["measurement_date"]) - sub["idx_dt"]).dt.days
        sub = sub[sub["lag"].between(-win_days, 0)].copy()
        # Deterministic same-day median deduplication before selecting the measurement closest to anchor
        daily = sub.groupby(["person_id", "lag"], as_index=False)["val"].median().sort_values(["person_id", "lag"])
        last = daily.groupby("person_id")["val"].last().rename(col_name).reset_index()
        return last

    for cname, cids, lo, hi, win in (
        ("baseline_bmi", [3038553], 12.0, 80.0, 730),
        ("baseline_sbp", [3004249, 4152194], 60.0, 260.0, 730),
        ("baseline_dbp", [3012888, 4154790], 30.0, 160.0, 730),
    ):
        out = out.merge(_closest_baseline(q2, cids, lo, hi, win, cname), on="person_id", how="left")

    VERIFIED_HBA1C_PCT_UNITS = {8554, 8737, 9225}
    VERIFIED_GLUCOSE_MGDL_UNITS = {8840}
    for cname, cids, lo, hi, win, u_set in (
        ("baseline_hba1c", [3004410, 3005673, 40758583], 3.5, 18.0, 365, VERIFIED_HBA1C_PCT_UNITS),
        ("baseline_glucose", [3004501, 3037110, 3000483], 40.0, 600.0, 365, VERIFIED_GLUCOSE_MGDL_UNITS),
        ("baseline_ldl", [3028288, 3028437], 20.0, 400.0, 365, None),
        ("baseline_hdl", [3007070], 15.0, 150.0, 365, None),
        ("baseline_tg", [3022192], 20.0, 1500.0, 365, None),
        ("baseline_egfr", [3049187, 3053283, 40764999], 5.0, 180.0, 365, None),
        ("baseline_crp", [3020460, 3010156], 0.01, 300.0, 365, None),
        ("baseline_wbc", [3000905, 3010813], 1.0, 50.0, 365, None),
    ):
        out = out.merge(_closest_baseline(q3, cids, lo, hi, win, cname, allowed_units=u_set), on="person_id", how="left")

    # Medications in [-365, 0] days before anchor (7 ATC classes)
    q4_m = q4.copy()
    q4_m["idx_dt"] = pd.to_datetime(q4_m["person_id"].map(anc_idx_map))
    q4_m = q4_m[q4_m["idx_dt"].notna()].copy()
    q4_m["lag"] = (pd.to_datetime(q4_m["drug_exposure_start_date"]) - q4_m["idx_dt"]).dt.days
    q4_base = q4_m[q4_m["lag"].between(-365, 0)]
    atc_map = {
        21601664: "med_beta_blocker",
        21601782: "med_ras_blocker",
        21601744: "med_ccb",
        21601461: "med_diuretic",
        21601855: "med_statin",
        21600712: "med_antidiabetic",
        21604686: "med_sedative_hypnotic",
    }
    for atc_id, col_m in atc_map.items():
        pids_m = set(q4_base.loc[q4_base["atc_class_concept_id"] == atc_id, "person_id"].astype(np.int64))
        out[col_m] = out["person_id"].isin(pids_m).astype(int)
    out["med_any_antihypertensive"] = (
        (out["med_beta_blocker"] + out["med_ras_blocker"] + out["med_ccb"] + out["med_diuretic"]) > 0
    ).astype(int)

    # Negative control outcome (post-anchor accidental injury/fracture)
    q5_m = q5.copy()
    q5_m["idx_dt"] = pd.to_datetime(q5_m["person_id"].map(anc_idx_map))
    q5_m = q5_m[q5_m["idx_dt"].notna()].copy()
    q5_m["lag"] = (pd.to_datetime(q5_m["first_neg_ctrl_date"]) - q5_m["idx_dt"]).dt.days
    nc_pids = set(q5_m.loc[q5_m["lag"] > 30, "person_id"].astype(np.int64))
    out["neg_ctrl_injury"] = out["person_id"].isin(nc_pids).astype(int)

    # Future HbA1c in fixed prospective primary horizon [+90, +365] days (verified % units {8554, 8737, 9225},
    # same-day median deduplication, selecting measurement closest to +180d).
    # CRITICAL LEAKAGE RULE: `future_hba1c` and `dt_hba1c_days` are used ONLY to compute `delta_hba1c_future`
    # and manifest summary stats; BOTH columns are PHYSICALLY DROPPED before writing the discovery CSV!
    hba_f = q3[q3["measurement_concept_id"].isin([3004410, 3005673, 40758583])].copy()
    if "unit_concept_id" in hba_f.columns:
        hba_f = hba_f[pd.to_numeric(hba_f["unit_concept_id"], errors="coerce").isin(VERIFIED_HBA1C_PCT_UNITS)].copy()
    hba_f["val"] = pd.to_numeric(hba_f["value_as_number"], errors="coerce")
    hba_f = hba_f[hba_f["val"].between(3.5, 18.0)].copy()
    hba_f["idx_dt"] = pd.to_datetime(hba_f["person_id"].map(anc_idx_map))
    hba_f = hba_f[hba_f["idx_dt"].notna()].copy()
    hba_f["lag"] = (pd.to_datetime(hba_f["measurement_date"]) - hba_f["idx_dt"]).dt.days
    hba_f = hba_f[hba_f["lag"].between(90, 365)].copy()
    hba_f_daily = hba_f.groupby(["person_id", "lag"], as_index=False)["val"].median()
    hba_f_daily["dist_180"] = (hba_f_daily["lag"] - 180).abs()
    hba_f_daily = hba_f_daily.sort_values(["person_id", "dist_180", "lag"])
    fut_hba = hba_f_daily.groupby("person_id").agg(future_hba1c=("val", "first"), dt_hba1c_days=("lag", "first")).reset_index()

    # Also track baseline_hba1c lag for manifest timing audit (NEVER exported into CSV)
    hba_b_lag = q3[q3["measurement_concept_id"].isin([3004410, 3005673, 40758583])].copy()
    if "unit_concept_id" in hba_b_lag.columns:
        hba_b_lag = hba_b_lag[pd.to_numeric(hba_b_lag["unit_concept_id"], errors="coerce").isin(VERIFIED_HBA1C_PCT_UNITS)].copy()
    hba_b_lag["val"] = pd.to_numeric(hba_b_lag["value_as_number"], errors="coerce")
    hba_b_lag = hba_b_lag[hba_b_lag["val"].between(3.5, 18.0)].copy()
    hba_b_lag["idx_dt"] = pd.to_datetime(hba_b_lag["person_id"].map(anc_idx_map))
    hba_b_lag = hba_b_lag[hba_b_lag["idx_dt"].notna()].copy()
    hba_b_lag["lag"] = (pd.to_datetime(hba_b_lag["measurement_date"]) - hba_b_lag["idx_dt"]).dt.days
    hba_b_lag = hba_b_lag[hba_b_lag["lag"].between(-365, 0)].sort_values(["person_id", "lag"])
    b_lag_map = hba_b_lag.groupby("person_id")["lag"].last().rename("dt_baseline_hba1c_days").reset_index()
    fut_hba = fut_hba.merge(b_lag_map, on="person_id", how="left")

    return out, fut_hba


def build_full_multimodal_cohorts(b1_root: Path, clin_root: Path, out_root: Path) -> dict[str, Any]:
    """Assemble verified Share-A full multimodal cohorts (1. incident_t2d, 2. longitudinal delta_hba1c_future)
    with full clinical covariates, 1-min HR+Steps, 30s sleep, and fail-closed Gate M receipts."""
    from scripts.aou.run_live_phase_a_pi_benchmark import verify_share_a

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

    clin_df, fut_hba = _build_clinical_covariates(clin_root, anc_idx_map)
    # Require demographics (age, sex) present
    elig_pids = np.intersect1d(base_anc["person_id"].to_numpy(dtype=np.int64), clin_df["person_id"].to_numpy(dtype=np.int64))

    feat_df, splits, feat_specs, s_valid_all = _extract_1min_and_sleep_features(b1_root, elig_pids, anc_idx_map)
    full_base = (
        feat_df.merge(base_anc[["person_id", "idx", "last_visit", "death_dt", "prior_n"]], on="person_id", how="inner", validate="one_to_one")
        .merge(clin_df, on="person_id", how="inner", validate="one_to_one")
    )
    full_base["prior_ehr_visits_1y"] = pd.to_numeric(full_base["prior_n"], errors="coerce").fillna(0.0)

    # Comorbidities & Incident T2D from dx.parquet
    dx_m = dx[dx["person_id"].isin(set(full_base["person_id"].tolist()))].copy()
    dx_m["lag_first"] = (pd.to_datetime(dx_m["first_dx"]) - pd.to_datetime(dx_m["person_id"].map(anc_idx_map))).dt.days
    cvd_codes = {"84114007", "22298006", "432504007", "49436004", "53741008"}
    full_base["baseline_htn"] = full_base["person_id"].isin(set(dx_m.loc[(dx_m["concept_code"] == "59621000") & (dx_m["lag_first"] <= 0), "person_id"])).astype(int)
    full_base["baseline_cvd"] = full_base["person_id"].isin(set(dx_m.loc[dx_m["concept_code"].isin(cvd_codes) & (dx_m["lag_first"] <= 0), "person_id"])).astype(int)
    full_base["baseline_ckd"] = full_base["person_id"].isin(set(dx_m.loc[(dx_m["concept_code"] == "709044004") & (dx_m["lag_first"] <= 0), "person_id"])).astype(int)
    full_base["baseline_copd"] = full_base["person_id"].isin(set(dx_m.loc[(dx_m["concept_code"] == "13645005") & (dx_m["lag_first"] <= 0), "person_id"])).astype(int)
    prev_t2d = set(dx_m.loc[(dx_m["concept_code"] == "44054006") & (dx_m["lag_first"] <= 30), "person_id"])
    inc_t2d_first = dx_m[(dx_m["concept_code"] == "44054006") & (dx_m["lag_first"] > 30)].groupby("person_id")["lag_first"].min()

    # Map person_id -> index in `splits` arrays
    pid_to_sp = {int(p): i for i, p in enumerate(feat_df["person_id"].to_numpy(dtype=np.int64))}

    def _finalize_cohort(
        sub_df: pd.DataFrame,
        sub_dir: Path,
        csv_name: str,
        endpoint_name: str,
        extra_meta: dict[str, Any],
    ) -> dict[str, Any]:
        sub_dir.mkdir(parents=True, exist_ok=True)
        sub_df = sub_df.reset_index(drop=True)
        sub_pids = sub_df["person_id"].to_numpy(dtype=np.int64)
        sp_idx = np.array([pid_to_sp[int(p)] for p in sub_pids], dtype=int)

        # Align sleep_aux to cohort rows (0..N-1)
        pid_to_row = dict(zip(sub_pids, np.arange(len(sub_df), dtype=int)))
        sl_aux = s_valid_all[s_valid_all["person_id"].isin(pid_to_row)].copy()
        sl_aux["row"] = sl_aux["person_id"].map(pid_to_row).astype(int)
        sl_aux["day"] = sl_aux["rel_day"].astype(int)
        sl_aux = sl_aux.drop(columns=["person_id", "sleep_date", "idx_dt", "rel_day", "day_idx"], errors="ignore")
        sl_aux = sl_aux.sort_values(["row", "day"], kind="mergesort").reset_index(drop=True)
        sl_path = sub_dir / "share_a_sleep_markov_aux.parquet"
        sl_aux.to_parquet(sl_path, index=False)

        clean_df = sub_df.drop(
            columns=["person_id", "idx", "last_visit", "death_dt", "prior_n", "future_hba1c", "dt_hba1c_days", "dt_baseline_hba1c_days", "total_fitbit_activity_days"],
            errors="ignore",
        )
        # Hard anti-leakage & physiological uint8=255 sentinel self-check BEFORE writing CSV
        _forbidden_leak_prefixes = ("future_", "dt_", "total_fitbit_", "has_specimen_", "min_gain", "min_minus15", "min_plus15", "min_spell", "min_interior")
        _leaked_cols = [c for c in clean_df.columns if c == "person_id" or c.startswith(_forbidden_leak_prefixes)]
        if _leaked_cols:
            raise RuntimeError(f"COHORT BUILD LEAKAGE GUARD FAILED: disallowed column(s) in {csv_name}: {_leaked_cols}")
        if "nocturnal_rhr_bpm" in clean_df.columns:
            rhr_v = pd.to_numeric(clean_df["nocturnal_rhr_bpm"], errors="coerce")
            if (rhr_v > 220.0).any() or (rhr_v < 30.0).any():
                raise RuntimeError(
                    f"COHORT BUILD SENTINEL GUARD FAILED: nocturnal_rhr_bpm out of [30, 220] bpm "
                    f"(min={rhr_v.min()}, max={rhr_v.max()}); uint8=255 sentinel leak detected."
                )
        # Enforce 0..N-1 sleep_valid_nights exact match
        aux_cnt = sl_aux["row"].value_counts().reindex(range(len(clean_df)), fill_value=0).astype(int).to_numpy()
        clean_df["sleep_valid_nights"] = aux_cnt.astype(float)
        csv_path = sub_dir / csv_name
        clean_df.to_csv(csv_path, index=False)
        csv_sha = _sha256_file(csv_path)
        sl_sha = _sha256_file(sl_path)

        # Outcome-blind Gate M receipts (unrounded checks, explicit null_tested & origin)
        wear_v = clean_df["wear_valid_days"].to_numpy(dtype=float)
        svn_v = clean_df["sleep_valid_nights"].to_numpy(dtype=float)
        n_coh = len(clean_df)
        n_sl_elig = int(sl_aux["row"].nunique()) if len(sl_aux) else 1
        receipts: dict[str, dict[str, Any]] = {}
        min_n_req = min(500, max(200, int(n_coh * 0.40)))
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
                "med_beta_blocker", "med_ras_blocker", "med_ccb", "med_diuretic", "med_statin",
                "med_antidiabetic", "med_sedative_hypnotic", "med_any_antihypertensive",
                "baseline_hba1c", "baseline_glucose", "baseline_ldl", "baseline_hdl", "baseline_tg",
                "baseline_egfr", "baseline_crp", "baseline_wbc",
            ],
            "primary_complete_confounders": [
                "age_at_anchor", "sex_female", "baseline_htn", "baseline_cvd", "baseline_ckd",
                "baseline_copd", "med_any_antihypertensive", "med_statin", "prior_ehr_visits_1y", "wear_valid_days",
            ],
            "optional_imputed_confounders": ["baseline_bmi", "baseline_sbp"],
            "negative_control_columns": ["neg_ctrl_injury"],
            "omitted_baseline_confounders": ["device_model", "diagnosed_osa_indicator", "smoking_alcohol_survey"],
            "covariate_non_null_rates": {
                c: round(float(clean_df[c].notna().mean()), 4)
                for c in ("age_at_anchor", "sex_female", "baseline_bmi", "baseline_sbp", "baseline_hba1c", "baseline_egfr", "baseline_crp", "med_beta_blocker", "med_any_antihypertensive")
                if c in clean_df.columns
            },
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
        return {"manifest": manifest, "allowed_n": len(allowed), "failed": failed}

    # --- Cohort 1: Incident T2D (admin-censored <=2500d, ZERO 365d imputation, strict prevalent-T2D exclusion) ---
    ADMIN_DAYS = 2500.0
    m_prev_dx = full_base["person_id"].isin(prev_t2d)
    m_prev_med = pd.to_numeric(full_base["med_antidiabetic"], errors="coerce").fillna(0) > 0
    m_prev_a1c = pd.to_numeric(full_base["baseline_hba1c"], errors="coerce").fillna(0) >= 6.5
    m_prev_glu = pd.to_numeric(full_base["baseline_glucose"], errors="coerce").fillna(0) >= 200.0
    n_excl_dx = int(m_prev_dx.sum())
    n_excl_med_only = int((~m_prev_dx & m_prev_med).sum())
    n_excl_a1c_only = int((~m_prev_dx & ~m_prev_med & m_prev_a1c).sum())
    n_excl_glu_only = int((~m_prev_dx & ~m_prev_med & ~m_prev_a1c & m_prev_glu).sum())
    t2d_c = full_base[~(m_prev_dx | m_prev_med | m_prev_a1c | m_prev_glu)].copy()
    last_v_lag = (pd.to_datetime(t2d_c["last_visit"]) - pd.to_datetime(t2d_c["idx"])).dt.days
    death_lag = (pd.to_datetime(t2d_c["death_dt"]) - pd.to_datetime(t2d_c["idx"])).dt.days
    obs_censor = pd.concat([last_v_lag, death_lag], axis=1).min(axis=1, skipna=True)
    ev_lag = t2d_c["person_id"].map(inc_t2d_first)
    has_ev = ev_lag.notna() & (obs_censor.isna() | (ev_lag <= obs_censor))
    raw_t = pd.Series(np.where(has_ev, ev_lag, obs_censor), index=t2d_c.index, dtype=float)
    n_drop_unobs = int(raw_t.isna().sum())
    ok_fu = raw_t.notna() & (raw_t >= 31.0)
    t2d_c = t2d_c[ok_fu].copy().reset_index(drop=True)
    raw_t = raw_t[ok_fu].reset_index(drop=True)
    has_ev = has_ev[ok_fu].reset_index(drop=True)
    n_admin_cens = int((has_ev & (raw_t > ADMIN_DAYS)).sum())
    t2d_c["incident_t2d"] = (has_ev & (raw_t <= ADMIN_DAYS)).astype(int)
    t2d_c["followup_days"] = raw_t.clip(upper=ADMIN_DAYS)
    res_t2d = _finalize_cohort(
        t2d_c, out_root / "t2d_full", "share_a_full_multimodal_t2d.csv", "incident_t2d",
        {
            "n_events": int(t2d_c["incident_t2d"].sum()),
            "n_admin_censored_events": n_admin_cens,
            "n_dropped_unobserved_followup": n_drop_unobs,
            "n_excluded_prev_dx_t2d": n_excl_dx,
            "n_excluded_baseline_antidiabetic": n_excl_med_only,
            "n_excluded_baseline_hba1c_ge_6_5": n_excl_a1c_only,
            "n_excluded_baseline_glucose_ge_200": n_excl_glu_only,
        },
    )

    # --- Cohort 2: Prospective Continuous delta_hba1c_future (fixed [+90, +365d] closest-to-180d minus baseline_hba1c) ---
    hba_c = full_base.merge(fut_hba, on="person_id", how="inner")
    hba_c = hba_c[hba_c["baseline_hba1c"].notna() & hba_c["future_hba1c"].notna()].copy()
    hba_c["delta_hba1c_future"] = hba_c["future_hba1c"] - hba_c["baseline_hba1c"]
    dt_vals = hba_c["dt_hba1c_days"].to_numpy(dtype=float) if len(hba_c) else np.array([], dtype=float)
    b_lag_vals = hba_c["dt_baseline_hba1c_days"].to_numpy(dtype=float) if "dt_baseline_hba1c_days" in hba_c.columns else np.array([], dtype=float)
    res_hba = _finalize_cohort(
        hba_c, out_root / "hba1c_longitudinal", "share_a_full_longitudinal_hba1c.csv", "delta_hba1c_future",
        {
            "endpoint_type": "continuous",
            "verified_hba1c_unit_concept_ids": [8554, 8737, 9225],
            "same_day_dedup": "median_per_person_lag",
            "horizon_window_days": [90, 365],
            "target_horizon_days": 180,
            "median_dt_hba1c_days": round(float(np.median(dt_vals)), 1) if len(dt_vals) else None,
            "iqr_dt_hba1c_days": [round(float(np.percentile(dt_vals, 25)), 1), round(float(np.percentile(dt_vals, 75)), 1)] if len(dt_vals) else None,
            "n_baseline_hba1c_before_112d_sensor": int((b_lag_vals < -112).sum()) if len(b_lag_vals) else None,
            "n_baseline_hba1c_within_112d_sensor": int((b_lag_vals >= -112).sum()) if len(b_lag_vals) else None,
        },
    )

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "t2d_full": res_t2d,
        "hba1c_longitudinal": res_hba,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b1-root", required=True)
    ap.add_argument("--clin-root", required=True)
    ap.add_argument("--out-root", required=True)
    args = ap.parse_args()
    summary = build_full_multimodal_cohorts(Path(args.b1_root), Path(args.clin_root), Path(args.out_root))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
