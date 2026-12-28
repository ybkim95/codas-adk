#!/usr/bin/env python3
"""Outcome-Blind Multi-Domain Autonomous Hypothesis Generation & Falsification Batch (Share A Only).

STRICT GOVERNANCE:
- 100% OUTCOME-BLIND: NEVER reads dx.parquet, clinical diagnoses, survival times, or any clinical outcome.
- $0 BigQuery cost: reads ONLY already-saved isolated Share-A sensor files in option_b1/
  (signals.npy, sensor_keys.npz, sleep.parquet, anchor.parquet[person_id, idx] ONLY).
- ZERO Share B / sealed / mixed / external data access; verifies verify_share_a() on every ID array.
- ZERO closed families reopened (no B1 minute-gain/minus15/plus15/spell/interior/R3, no 12 sleep transition
  change, no REM->Light nightly dispersion, no has_specimen_active_day).
- Separates investigator-provided baseline reference features from CoDaS-autonomous new constructs,
  collapses redundant transforms (|rho| >= 0.70), and executes a 6-gate outcome-blind falsification battery
  (coverage, non-overlapping weekly-block split-half SB on unrounded floats, wear/opportunity confounding,
  incumbent redundancy, permutation/shuffle null artifact check, and resolution-limit audit).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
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


# ---------------------------------------------------------------------------
# Share-A Verification (Fail-Closed, identical to option_b1 partition rule)
# ---------------------------------------------------------------------------
def verify_share_a(person_ids: np.ndarray) -> None:
    arr = np.asarray(person_ids, dtype=np.int64)
    if arr.size == 0:
        raise RuntimeError("PREFLIGHT FAILED: empty person_id array")
    # Partition rule: sha256(f"{pid}") mod 1000 >= 500 is Share A (bucket < 500 is sealed Share B)
    # Check using exact project helper if available, else fail closed.
    from scripts.aou.run_live_phase_a_pi_benchmark import verify_share_a as _proj_verify_share_a
    _proj_verify_share_a(arr)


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


# ---------------------------------------------------------------------------
# 1. Outcome-Blind Multi-Modal Feature & Split-Half Extractor (Chunked, <1 GB RAM)
# ---------------------------------------------------------------------------
def _extract_multimodal_primitives_and_candidates(
    b1_root: Path,
    max_participants: int = 4000,
) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Extract investigator-provided baseline incumbents AND CoDaS multi-domain autonomous candidates
    directly from saved Share-A signals.npy (1-min HR+Steps), sensor_keys.npz (112d steps), and sleep.parquet.

    Returns:
        candidates_meta: {name: {domain, mechanism_family, origin, formula, split_method,
                                 full, oe0, oe1, el0, el1, opportunity, null_shuffle_oe0, null_shuffle_oe1}}
        incumbent_vecs: {incumbent_name: full_array}
        confounder_vecs: {wear_valid_days, hr_valid_minutes, sleep_valid_nights}
        cohort_meta: disclosure-safe aggregate metadata (zero clinical outcomes!)
    """
    npz = np.load(b1_root / "sensor_keys.npz")
    ids = npz["ids"].astype(np.int64)
    verify_share_a(ids)
    mask = npz["mask"].astype(bool)       # (26377, 112)
    totals = npz["totals"].astype(float)  # (26377, 112)
    usable_mask = (mask[:, :56].sum(1) >= 14) & (mask[:, 56:].sum(1) >= 14)

    anchor = pd.read_parquet(b1_root / "anchor.parquet", columns=["person_id", "idx"])
    verify_share_a(anchor["person_id"].to_numpy())
    anc_idx_map = dict(zip(anchor["person_id"].to_numpy(dtype=np.int64), pd.to_datetime(anchor["idx"]).to_numpy()))

    sleep = pd.read_parquet(b1_root / "sleep.parquet")
    verify_share_a(sleep["person_id"].to_numpy())
    s_valid = sleep[
        (sleep["bad"] == 0)
        & sleep["n_epoch"].between(360, 1920)
        & (sleep["asleep"] + sleep["awake"] == sleep["n_epoch"])
    ].copy()
    sleep_counts = s_valid.groupby("person_id").size()
    has_sleep_ids = set(sleep_counts[sleep_counts >= 20].index.astype(np.int64))

    # Deterministic selection of Share-A participants with BOTH valid 1-min HR/steps AND >=20 valid sleep nights
    elig_indices = [
        i for i in range(len(ids))
        if usable_mask[i] and int(ids[i]) in has_sleep_ids and int(ids[i]) in anc_idx_map
    ]
    if len(elig_indices) > max_participants:
        # Deterministic evenly spaced slice (no outcome peeking, sorted by person_id order in npz)
        step = len(elig_indices) / float(max_participants)
        elig_indices = [elig_indices[int(k * step)] for k in range(max_participants)]
    elig_indices_arr = np.asarray(elig_indices, dtype=int)
    sel_ids = ids[elig_indices_arr]
    N = len(sel_ids)

    signals = np.load(b1_root / "signals.npy", mmap_mode="r")  # (26377, 2, 112, 1440) uint8
    # Note: channel 0 = HR (bpm; 0 = missing), channel 1 = Steps (steps/min; 0..255)

    # Pre-allocate per-participant arrays for 5 distinct physiological domains + incumbents
    def _empty_splits() -> dict[str, np.ndarray]:
        return {
            "full": np.full(N, np.nan, dtype=float),
            "oe0": np.full(N, np.nan, dtype=float),
            "oe1": np.full(N, np.nan, dtype=float),
            "el0": np.full(N, np.nan, dtype=float),
            "el1": np.full(N, np.nan, dtype=float),
            "opp": np.full(N, np.nan, dtype=float),
            "null0": np.full(N, np.nan, dtype=float),
            "null1": np.full(N, np.nan, dtype=float),
        }

    # --- Domain 1: Autonomic Nocturnal-to-Morning & Diurnal Cardiovascular Dynamics (1-min HR+Steps) ---
    d1_noct_dip = _empty_splits()          # (Daytime sedentary HR - Nocturnal HR nadir) / Daytime sedentary HR
    d1_morning_surge = _empty_splits()     # Morning (06:00-10:00) sedentary HR - Nocturnal (01:00-05:00) HR
    d1_sed_hr_iqr = _empty_splits()        # Within-day sedentary (steps==0) HR IQR (autonomic dynamic range)
    d1_circ_hr_amp = _empty_splits()       # 24h cosinor-like circadian HR amplitude (M10_HR - L5_HR)

    # --- Domain 2: Post-Exertion Autonomic Recovery & Chronotropic Kinetics (1-min HR+Steps) ---
    # Strictly distinct from closed B1 min_gain/min_spell: focuses on POST-walking HR recovery (HRR) & deceleration
    d2_hrr_1min = _empty_splits()          # HR(end of >=3m walk bout >=60 spm) - HR(+1 min sedentary rest)
    d2_hrr_2min = _empty_splits()          # HR(end of >=3m walk bout >=60 spm) - HR(+2 min sedentary rest)
    d2_hrr_ratio = _empty_splits()         # 1-min recovery fraction: (HR_end - HR_+1) / max(HR_end - HR_noct, 5)
    d2_onset_lag = _empty_splits()         # Chronotropic onset: HR(min 2 of walk) - HR(min 0 of walk)

    # --- Domain 3: Intraday & Multi-Day Behavioral / Circadian Rhythm Structure (1-min & 112d Steps) ---
    d3_intradaily_var = _empty_splits()    # Non-parametric Intradaily Variability (IV) on 1-hr step bins
    d3_interdaily_stab = _empty_splits()   # Non-parametric Interdaily Stability (IS) on 1-hr step bins
    d3_social_jetlag_hr = _empty_splits()  # Weekend (day%7 in 5,6) vs Weekday peak-activity hour shift (center-of-mass)
    d3_post_exert_rebound = _empty_splits()# Multi-day recovery debt: next-day steps after >p80 day minus median steps
    d3_sed_hour_cluster = _empty_splits()  # Fraction of waking hours (08-22h) with <50 steps followed by another <50-step hr

    # --- Domain 4: Cross-Modal Sleep <-> Next-Day Autonomic / Activity Coupling ---
    d4_sleep_to_next_rhr = _empty_splits() # Within-person Spearman rho(sleep_eff[d], next-day nocturnal/sed HR[d+1])
    d4_sleep_to_next_step = _empty_splits()# Within-person Spearman rho(sleep_asleep_min[d], next-day steps[d+1])
    d4_step_to_n3_rebound = _empty_splits()# Within-person Spearman rho(steps[d], deep_frac[d]) (same-night N3 rebound)

    # --- Domain 5: Non-Markov Sleep Macro-Architecture & Homeostatic Dynamics ---
    d5_n3_rebound_after_short = _empty_splits()  # N3 fraction on night d+1 after short sleep (<p25) minus after normal
    d5_wknd_sleep_catchup = _empty_splits()      # Weekend vs weekday sleep duration catch-up (min)
    d5_rem_latency_proxy = _empty_splits()       # REM / (Light + REM) ratio stability across nights
    d5_awake_burst_cv = _empty_splits()          # Night-to-night CV of awakenings/hr (distinct from raw mean)

    # Investigator-provided baseline incumbents (for strict separation & redundancy audit)
    inc_rhr = np.full(N, np.nan, dtype=float)
    inc_steps_mean = np.full(N, np.nan, dtype=float)
    inc_steps_sd = np.full(N, np.nan, dtype=float)
    inc_sleep_mean = np.full(N, np.nan, dtype=float)
    inc_sleep_eff = np.full(N, np.nan, dtype=float)
    inc_deep_frac = np.full(N, np.nan, dtype=float)
    inc_rem_frac = np.full(N, np.nan, dtype=float)

    # Observation/wear confounders
    wear_valid_days = np.full(N, np.nan, dtype=float)
    hr_valid_minutes = np.full(N, np.nan, dtype=float)
    sleep_valid_nights = np.full(N, np.nan, dtype=float)

    # Pre-index sleep table for selected participants
    s_sel = s_valid[s_valid["person_id"].isin(set(sel_ids.tolist()))].copy()
    s_sel["idx_dt"] = pd.to_datetime(s_sel["person_id"].map(anc_idx_map))
    s_sel["rel_day"] = (pd.to_datetime(s_sel["sleep_date"]) - s_sel["idx_dt"]).dt.days.astype(int)
    s_sel = s_sel[s_sel["rel_day"].between(-112, -1)].copy()
    s_sel["day_idx"] = s_sel["rel_day"] + 112  # 0..111 aligned with signals.npy axis 2!
    s_sel["dow"] = pd.to_datetime(s_sel["sleep_date"]).dt.dayofweek.astype(int)
    tot_ep = s_sel["n_epoch"].replace(0, np.nan)
    s_sel["asleep_min"] = s_sel["asleep"] * 0.5
    s_sel["eff"] = s_sel["asleep"] / tot_ep
    s_sel["deep_denom"] = s_sel[["deep_wake", "deep_light", "deep_deep", "deep_rem"]].sum(axis=1)
    s_sel["rem_denom"] = s_sel[["rem_wake", "rem_light", "rem_deep", "rem_rem"]].sum(axis=1)
    s_sel["light_denom"] = s_sel[["light_wake", "light_light", "light_deep", "light_rem"]].sum(axis=1)
    s_sel["deep_frac"] = s_sel["deep_denom"] / tot_ep
    s_sel["rem_frac"] = s_sel["rem_denom"] / tot_ep
    s_sel["rem_over_lr"] = s_sel["rem_denom"] / (s_sel["light_denom"] + s_sel["rem_denom"]).replace(0, np.nan)
    s_sel["awk_per_hr"] = s_sel["awakenings"] / (s_sel["asleep_min"] / 60.0).replace(0, np.nan)
    sleep_by_pid = {int(k): g.sort_values("day_idx") for k, g in s_sel.groupby("person_id")}

    # Day-level split masks (112 days = 16 weeks)
    day_arr = np.arange(112, dtype=int)
    wk_arr = day_arr // 7
    oe_day_0 = (day_arr % 2) == 0
    oe_day_1 = (day_arr % 2) == 1
    oe_wk_0 = (wk_arr % 2) == 0
    oe_wk_1 = (wk_arr % 2) == 1
    el_0 = day_arr < 56
    el_1 = day_arr >= 56

    rng_null = np.random.default_rng(20261227)

    def _agg_day_series(vals: np.ndarray, dst: dict[str, np.ndarray], i: int, min_n: int = 5) -> None:
        v = vals
        ok = np.isfinite(v)
        dst["opp"][i] = float(ok.sum())
        if ok.sum() >= min_n:
            dst["full"][i] = float(np.nanmedian(v))
        for k, m in (("oe0", oe_day_0), ("oe1", oe_day_1), ("el0", el_0), ("el1", el_1)):
            sub = v[m & ok]
            if len(sub) >= min_n:
                dst[k][i] = float(np.median(sub))

    # Process in memory-safe chunks of 100 participants
    t0 = time.time()
    for start in range(0, N, 100):
        end = min(N, start + 100)
        chunk_idx = elig_indices_arr[start:end]
        # Load chunk of signals (B, 2, 112, 1440)
        sig_chunk = np.asarray(signals[chunk_idx], dtype=np.uint8)
        for j in range(end - start):
            i = start + j
            pid = int(sel_ids[i])
            orig_idx = int(chunk_idx[j])
            hr = sig_chunk[j, 0].astype(np.float32)    # (112, 1440)
            st = sig_chunk[j, 1].astype(np.float32)    # (112, 1440)
            # CRITICAL (option_b_tensor.py): uint8 == 255 is missing sentinel for BOTH HR and Steps!
            hr[(hr == 255) | (hr < 30) | (hr > 220)] = np.nan
            st[(st == 255) | (st > 250)] = np.nan
            d_mask = mask[orig_idx]  # (112,)
            d_tot = np.where(d_mask, totals[orig_idx], np.nan)
            wear_valid_days[i] = float(d_mask.sum())
            hr_valid_minutes[i] = float(np.isfinite(hr).sum())

            # Incumbent activity
            inc_steps_mean[i] = float(np.nanmean(d_tot)) if d_mask.sum() >= 10 else np.nan
            inc_steps_sd[i] = float(np.nanstd(d_tot, ddof=1)) if d_mask.sum() >= 10 else np.nan

            # --- Domain 1: Nocturnal / Morning / Sedentary HR & Circadian Amplitude (per-day) ---
            sed = (st == 0) & np.isfinite(hr)
            noct_hr = np.where(sed[:, 60:300], hr[:, 60:300], np.nan)       # 01:00-05:00
            morn_hr = np.where(sed[:, 360:600], hr[:, 360:600], np.nan)     # 06:00-10:00
            day_sed_hr = np.where(sed[:, 540:1200], hr[:, 540:1200], np.nan)# 09:00-20:00
            with np.errstate(all="ignore"):
                noct_med = np.nanmedian(noct_hr, axis=1)
                morn_med = np.nanmedian(morn_hr, axis=1)
                day_med = np.nanmedian(day_sed_hr, axis=1)
                # Require >=30 valid sedentary min in each window
                noct_med[np.isfinite(noct_hr).sum(1) < 30] = np.nan
                morn_med[np.isfinite(morn_hr).sum(1) < 30] = np.nan
                day_med[np.isfinite(day_sed_hr).sum(1) < 60] = np.nan
                dip_d = (day_med - noct_med) / np.where(day_med > 40, day_med, np.nan)
                surge_d = morn_med - noct_med
                # Within-day sedentary HR IQR
                sed_all = np.where(sed, hr, np.nan)
                sed_cnt = np.isfinite(sed_all).sum(1)
                sed_iqr_d = np.nanpercentile(sed_all, 75, axis=1) - np.nanpercentile(sed_all, 25, axis=1)
                sed_iqr_d[sed_cnt < 120] = np.nan
                # Hourly HR (112, 24) for M10-L5 circadian HR amplitude
                hr_24 = np.nanmean(hr.reshape(112, 24, 60), axis=2)
                valid_hrs = np.isfinite(hr_24).sum(1)
                # Rolling 10h max minus rolling 5h min per day
                amp_d = np.full(112, np.nan)
                for d_i in range(112):
                    if valid_hrs[d_i] >= 18:
                        row_h = hr_24[d_i]
                        # simple top-10 mean minus bottom-5 mean of hourly HR
                        fin = row_h[np.isfinite(row_h)]
                        if len(fin) >= 18:
                            sf = np.sort(fin)
                            amp_d[d_i] = float(sf[-10:].mean() - sf[:5].mean())

            inc_rhr[i] = float(np.nanmedian(noct_med)) if np.isfinite(noct_med).sum() >= 10 else np.nan
            _agg_day_series(dip_d, d1_noct_dip, i)
            _agg_day_series(surge_d, d1_morning_surge, i)
            _agg_day_series(sed_iqr_d, d1_sed_hr_iqr, i)
            _agg_day_series(amp_d, d1_circ_hr_amp, i)

            # --- Domain 2: Post-Exertion Autonomic Recovery (HRR 1m / 2m) & Chronotropic Onset ---
            # Detect walking bouts: 3 consecutive minutes with steps >= 60 followed by 2 minutes with steps < 10
            walk_m = st >= 60.0
            rest_m = st < 10.0
            # Bout end at minute t in [2..1437]: walk[t-2] & walk[t-1] & walk[t] & rest[t+1] & rest[t+2]
            bout_end = (
                walk_m[:, :-4] & walk_m[:, 1:-3] & walk_m[:, 2:-2]
                & rest_m[:, 3:-1] & rest_m[:, 4:]
            )  # shape (112, 1436), col k corresponds to minute t = k + 2
            b_days, b_k = np.where(bout_end)
            if len(b_days) > 0:
                t_end = b_k + 2
                hr_e = hr[b_days, t_end]
                hr_0 = hr[b_days, t_end - 2]
                hr_p1 = hr[b_days, t_end + 1]
                hr_p2 = hr[b_days, t_end + 2]
                hr_n = noct_med[b_days]
                ok_b = np.isfinite(hr_e) & np.isfinite(hr_p1) & np.isfinite(hr_p2) & np.isfinite(hr_0)
                if ok_b.sum() >= 5:
                    bd = b_days[ok_b]
                    hrr1_v = hr_e[ok_b] - hr_p1[ok_b]
                    hrr2_v = hr_e[ok_b] - hr_p2[ok_b]
                    denom_r = np.maximum(hr_e[ok_b] - np.where(np.isfinite(hr_n[ok_b]), hr_n[ok_b], 60.0), 5.0)
                    hrr_rat_v = hrr1_v / denom_r
                    onset_v = hr_e[ok_b] - hr_0[ok_b]
                    for dst_d, vals_b in (
                        (d2_hrr_1min, hrr1_v),
                        (d2_hrr_2min, hrr2_v),
                        (d2_hrr_ratio, hrr_rat_v),
                        (d2_onset_lag, onset_v),
                    ):
                        dst_d["opp"][i] = float(len(vals_b))
                        dst_d["full"][i] = float(np.median(vals_b))
                        for k_sp, d_sel in (("oe0", oe_day_0), ("oe1", oe_day_1), ("el0", el_0), ("el1", el_1)):
                            m_b = d_sel[bd]
                            if m_b.sum() >= 3:
                                dst_d[k_sp][i] = float(np.median(vals_b[m_b]))

            # --- Domain 3: Intraday & Multi-Day Behavioral / Circadian Rhythm Structure ---
            st_24 = np.nansum(st.reshape(112, 24, 60), axis=2)  # (112, 24) hourly steps
            st_24[~d_mask, :] = np.nan

            def _iv_is(mat_24: np.ndarray) -> tuple[float, float]:
                valid_d = np.isfinite(mat_24).all(axis=1)
                if valid_d.sum() < 7:
                    return float("nan"), float("nan")
                m = mat_24[valid_d]  # (D, 24)
                flat = m.reshape(-1)
                v_tot = float(np.var(flat))
                if v_tot < 1e-6:
                    return float("nan"), float("nan")
                # IV: mean squared successive hourly difference / variance (within-day transitions only so no missing-day jump)
                diffs = np.diff(m, axis=1)
                iv = float(np.mean(diffs ** 2) / v_tot)
                # IS: variance of 24h mean profile / total variance
                prof = np.mean(m, axis=0)
                is_val = float(np.var(prof) / v_tot)
                return iv, is_val

            iv_f, is_f = _iv_is(st_24)
            d3_intradaily_var["full"][i], d3_interdaily_stab["full"][i] = iv_f, is_f
            d3_intradaily_var["opp"][i] = d3_interdaily_stab["opp"][i] = float(d_mask.sum())
            for k_sp, m_sel in (("oe0", oe_wk_0), ("oe1", oe_wk_1), ("el0", el_0), ("el1", el_1)):
                iv_s, is_s = _iv_is(st_24[m_sel])
                d3_intradaily_var[k_sp][i] = iv_s
                d3_interdaily_stab[k_sp][i] = is_s

            # Waking sedentary-hour clustering (08:00-22:00: fraction of <50-step hours followed by <50-step hour)
            wake_st = st_24[:, 8:22]  # (112, 14)
            sed_hr = wake_st < 50.0
            sed_pair = (sed_hr[:, :-1] & sed_hr[:, 1:]).sum(axis=1) / np.maximum(sed_hr[:, :-1].sum(axis=1), 1.0)
            sed_pair[~d_mask] = np.nan
            _agg_day_series(sed_pair, d3_sed_hour_cluster, i)

            # Social jetlag proxy (activity center-of-mass hour: weekend minus weekday, using real calendar DOW from anchor idx)
            idx_dt = pd.Timestamp(anc_idx_map[pid])
            dows = np.array([(idx_dt + pd.Timedelta(days=int(d - 112))).dayofweek for d in range(112)], dtype=int)
            hrs_w = np.arange(24, dtype=float)
            with np.errstate(all="ignore"):
                com_h = (st_24 * hrs_w[None, :]).sum(axis=1) / np.where(st_24.sum(axis=1) > 100.0, st_24.sum(axis=1), np.nan)
            is_wknd = (dows >= 5)
            def _sjl(m_sel: np.ndarray) -> float:
                wknd_v = com_h[m_sel & is_wknd & np.isfinite(com_h)]
                wkdy_v = com_h[m_sel & (~is_wknd) & np.isfinite(com_h)]
                if len(wknd_v) >= 4 and len(wkdy_v) >= 8:
                    return float(np.median(wknd_v) - np.median(wkdy_v))
                return float("nan")
            d3_social_jetlag_hr["full"][i] = _sjl(np.ones(112, dtype=bool))
            d3_social_jetlag_hr["opp"][i] = float(np.isfinite(com_h).sum())
            for k_sp, m_sel in (("oe0", oe_wk_0), ("oe1", oe_wk_1), ("el0", el_0), ("el1", el_1)):
                d3_social_jetlag_hr[k_sp][i] = _sjl(m_sel)

            # Post-high-exertion multi-day recovery drop: (next-day steps after >p80 day) / median_steps - 1
            # Strictly within-block dt==1 pairs so zero days shared between splits!
            def _post_exert(tot_v: np.ndarray, m_v: np.ndarray, pair_sel: np.ndarray) -> float:
                valid_p = m_v[:-1] & m_v[1:] & pair_sel
                if valid_p.sum() < 10:
                    return float("nan")
                prev_v = tot_v[:-1][valid_p]
                next_v = tot_v[1:][valid_p]
                p80 = float(np.percentile(prev_v, 80))
                med_all = float(np.median(next_v))
                if med_all < 500.0:
                    return float("nan")
                hi = prev_v >= p80
                if hi.sum() < 3:
                    return float("nan")
                return float((np.median(next_v[hi]) - med_all) / med_all)

            same_wk = wk_arr[1:] == wk_arr[:-1]
            d3_post_exert_rebound["full"][i] = _post_exert(d_tot, d_mask, np.ones(111, dtype=bool))
            d3_post_exert_rebound["opp"][i] = float((d_mask[:-1] & d_mask[1:]).sum())
            d3_post_exert_rebound["oe0"][i] = _post_exert(d_tot, d_mask, same_wk & ((wk_arr[1:] % 2) == 0))
            d3_post_exert_rebound["oe1"][i] = _post_exert(d_tot, d_mask, same_wk & ((wk_arr[1:] % 2) == 1))
            d3_post_exert_rebound["el0"][i] = _post_exert(d_tot[:56], d_mask[:56], np.ones(55, dtype=bool))
            d3_post_exert_rebound["el1"][i] = _post_exert(d_tot[56:], d_mask[56:], np.ones(55, dtype=bool))
            # Null shuffle for temporal rebound (permute days within person)
            perm = rng_null.permutation(112)
            d_tot_p, d_mask_p = d_tot[perm], d_mask[perm]
            d3_post_exert_rebound["null0"][i] = _post_exert(d_tot_p, d_mask_p, same_wk & ((wk_arr[1:] % 2) == 0))
            d3_post_exert_rebound["null1"][i] = _post_exert(d_tot_p, d_mask_p, same_wk & ((wk_arr[1:] % 2) == 1))

            # --- Domain 4 & Domain 5: Cross-Modal Sleep <-> Next-Day HR/Steps & Non-Markov Sleep Dynamics ---
            sg = sleep_by_pid.get(pid)
            if sg is not None and len(sg) >= 15:
                sleep_valid_nights[i] = float(len(sg))
                inc_sleep_mean[i] = float(sg["asleep_min"].mean())
                inc_sleep_eff[i] = float(sg["eff"].mean())
                inc_deep_frac[i] = float(sg["deep_frac"].mean())
                inc_rem_frac[i] = float(sg["rem_frac"].mean())

                s_di = sg["day_idx"].to_numpy(dtype=int)
                s_wk = s_di // 7
                s_asleep = sg["asleep_min"].to_numpy(dtype=float)
                s_eff = sg["eff"].to_numpy(dtype=float)
                s_deep = sg["deep_frac"].to_numpy(dtype=float)
                s_remlr = sg["rem_over_lr"].to_numpy(dtype=float)
                s_awk = sg["awk_per_hr"].to_numpy(dtype=float)
                s_dow = sg["dow"].to_numpy(dtype=int)

                # Domain 4a: sleep_eff[d] -> next-day daytime sedentary HR[d+1] (within-person Spearman rho)
                next_d = s_di + 1
                in_b = next_d < 112
                if in_b.sum() >= 15:
                    nd = next_d[in_b]
                    nd_wk = s_wk[in_b]
                    same_wk_nd = (nd // 7) == nd_wk
                    se_v = s_eff[in_b]
                    sa_v = s_asleep[in_b]
                    hr_next = day_med[nd]
                    st_next = d_tot[nd]

                    def _pair_rho(x: np.ndarray, y: np.ndarray, m_sel: np.ndarray) -> float:
                        mm = m_sel & np.isfinite(x) & np.isfinite(y)
                        if mm.sum() < 8:
                            return float("nan")
                        xx, yy = x[mm], y[mm]
                        if np.std(xx) < 1e-8 or np.std(yy) < 1e-8:
                            return float("nan")
                        return float(spearmanr(xx, yy).statistic)

                    # Sleep -> next-day HR
                    d4_sleep_to_next_rhr["full"][i] = _pair_rho(se_v, hr_next, np.ones(len(nd), dtype=bool))
                    d4_sleep_to_next_rhr["opp"][i] = float((np.isfinite(se_v) & np.isfinite(hr_next)).sum())
                    d4_sleep_to_next_rhr["oe0"][i] = _pair_rho(se_v, hr_next, same_wk_nd & ((nd_wk % 2) == 0))
                    d4_sleep_to_next_rhr["oe1"][i] = _pair_rho(se_v, hr_next, same_wk_nd & ((nd_wk % 2) == 1))
                    d4_sleep_to_next_rhr["el0"][i] = _pair_rho(se_v, hr_next, (s_di[in_b] < 56) & (nd < 56))
                    d4_sleep_to_next_rhr["el1"][i] = _pair_rho(se_v, hr_next, (s_di[in_b] >= 56) & (nd >= 56))
                    # Null shuffle
                    hr_shuf = rng_null.permutation(hr_next)
                    d4_sleep_to_next_rhr["null0"][i] = _pair_rho(se_v, hr_shuf, same_wk_nd & ((nd_wk % 2) == 0))
                    d4_sleep_to_next_rhr["null1"][i] = _pair_rho(se_v, hr_shuf, same_wk_nd & ((nd_wk % 2) == 1))

                    # Sleep -> next-day Steps
                    d4_sleep_to_next_step["full"][i] = _pair_rho(sa_v, st_next, np.ones(len(nd), dtype=bool))
                    d4_sleep_to_next_step["opp"][i] = float((np.isfinite(sa_v) & np.isfinite(st_next)).sum())
                    d4_sleep_to_next_step["oe0"][i] = _pair_rho(sa_v, st_next, same_wk_nd & ((nd_wk % 2) == 0))
                    d4_sleep_to_next_step["oe1"][i] = _pair_rho(sa_v, st_next, same_wk_nd & ((nd_wk % 2) == 1))
                    d4_sleep_to_next_step["el0"][i] = _pair_rho(sa_v, st_next, (s_di[in_b] < 56) & (nd < 56))
                    d4_sleep_to_next_step["el1"][i] = _pair_rho(sa_v, st_next, (s_di[in_b] >= 56) & (nd >= 56))
                    st_shuf = rng_null.permutation(st_next)
                    d4_sleep_to_next_step["null0"][i] = _pair_rho(sa_v, st_shuf, same_wk_nd & ((nd_wk % 2) == 0))
                    d4_sleep_to_next_step["null1"][i] = _pair_rho(sa_v, st_shuf, same_wk_nd & ((nd_wk % 2) == 1))

                # Domain 4c: Daytime steps[d] -> same-night N3 deep_frac[d] rebound
                st_same = d_tot[s_di]
                def _same_rho(m_sel: np.ndarray, y_arr: np.ndarray) -> float:
                    mm = m_sel & np.isfinite(st_same) & np.isfinite(y_arr)
                    if mm.sum() < 8:
                        return float("nan")
                    xx, yy = st_same[mm], y_arr[mm]
                    if np.std(xx) < 1e-8 or np.std(yy) < 1e-8:
                        return float("nan")
                    return float(spearmanr(xx, yy).statistic)
                d4_step_to_n3_rebound["full"][i] = _same_rho(np.ones(len(s_di), dtype=bool), s_deep)
                d4_step_to_n3_rebound["opp"][i] = float((np.isfinite(st_same) & np.isfinite(s_deep)).sum())
                d4_step_to_n3_rebound["oe0"][i] = _same_rho((s_di % 2) == 0, s_deep)
                d4_step_to_n3_rebound["oe1"][i] = _same_rho((s_di % 2) == 1, s_deep)
                d4_step_to_n3_rebound["el0"][i] = _same_rho(s_di < 56, s_deep)
                d4_step_to_n3_rebound["el1"][i] = _same_rho(s_di >= 56, s_deep)
                sd_shuf = rng_null.permutation(s_deep)
                d4_step_to_n3_rebound["null0"][i] = _same_rho((s_di % 2) == 0, sd_shuf)
                d4_step_to_n3_rebound["null1"][i] = _same_rho((s_di % 2) == 1, sd_shuf)

                # Domain 5a: N3 homeostatic rebound after short-sleep night (<p25) on consecutive nights (dt==1, non-overlapping weekly blocks!)
                dt1 = np.diff(s_di) == 1
                same_wk_s = s_wk[1:] == s_wk[:-1]
                same_el_s = (s_di[1:] >= 56) == (s_di[:-1] >= 56)
                def _n3_reb(pmask: np.ndarray, asl: np.ndarray, dp: np.ndarray) -> float:
                    if pmask.sum() < 10:
                        return float("nan")
                    p_as = asl[:-1][pmask]
                    n_dp = dp[1:][pmask]
                    ok_m = np.isfinite(p_as) & np.isfinite(n_dp)
                    if ok_m.sum() < 10:
                        return float("nan")
                    p_as, n_dp = p_as[ok_m], n_dp[ok_m]
                    q25 = float(np.percentile(p_as, 25))
                    lo = p_as <= q25
                    hi = p_as > q25
                    if lo.sum() < 3 or hi.sum() < 5:
                        return float("nan")
                    return float(np.median(n_dp[lo]) - np.median(n_dp[hi]))

                d5_n3_rebound_after_short["full"][i] = _n3_reb(dt1, s_asleep, s_deep)
                d5_n3_rebound_after_short["opp"][i] = float(dt1.sum())
                d5_n3_rebound_after_short["oe0"][i] = _n3_reb(dt1 & same_wk_s & ((s_wk[1:] % 2) == 0), s_asleep, s_deep)
                d5_n3_rebound_after_short["oe1"][i] = _n3_reb(dt1 & same_wk_s & ((s_wk[1:] % 2) == 1), s_asleep, s_deep)
                d5_n3_rebound_after_short["el0"][i] = _n3_reb(dt1 & same_el_s & (s_di[1:] < 56), s_asleep, s_deep)
                d5_n3_rebound_after_short["el1"][i] = _n3_reb(dt1 & same_el_s & (s_di[1:] >= 56), s_asleep, s_deep)
                s_dp_shuf = rng_null.permutation(s_deep)
                d5_n3_rebound_after_short["null0"][i] = _n3_reb(dt1 & same_wk_s & ((s_wk[1:] % 2) == 0), s_asleep, s_dp_shuf)
                d5_n3_rebound_after_short["null1"][i] = _n3_reb(dt1 & same_wk_s & ((s_wk[1:] % 2) == 1), s_asleep, s_dp_shuf)

                # Domain 5b: Weekend vs Weekday sleep duration catch-up (min)
                s_wknd = s_dow >= 5
                def _catchup(ms: np.ndarray) -> float:
                    w1 = s_asleep[ms & s_wknd & np.isfinite(s_asleep)]
                    w0 = s_asleep[ms & (~s_wknd) & np.isfinite(s_asleep)]
                    return float(np.median(w1) - np.median(w0)) if (len(w1) >= 4 and len(w0) >= 8) else float("nan")
                d5_wknd_sleep_catchup["full"][i] = _catchup(np.ones(len(s_di), dtype=bool))
                d5_wknd_sleep_catchup["opp"][i] = float(len(s_di))
                d5_wknd_sleep_catchup["oe0"][i] = _catchup((s_wk % 2) == 0)
                d5_wknd_sleep_catchup["oe1"][i] = _catchup((s_wk % 2) == 1)
                d5_wknd_sleep_catchup["el0"][i] = _catchup(s_di < 56)
                d5_wknd_sleep_catchup["el1"][i] = _catchup(s_di >= 56)

                # Domain 5c: REM / (Light + REM) ratio
                def _med_s(arr_x: np.ndarray, ms: np.ndarray) -> float:
                    v = arr_x[ms & np.isfinite(arr_x)]
                    return float(np.median(v)) if len(v) >= 5 else float("nan")
                d5_rem_latency_proxy["full"][i] = _med_s(s_remlr, np.ones(len(s_di), dtype=bool))
                d5_rem_latency_proxy["opp"][i] = float(np.isfinite(s_remlr).sum())
                d5_rem_latency_proxy["oe0"][i] = _med_s(s_remlr, (s_di % 2) == 0)
                d5_rem_latency_proxy["oe1"][i] = _med_s(s_remlr, (s_di % 2) == 1)
                d5_rem_latency_proxy["el0"][i] = _med_s(s_remlr, s_di < 56)
                d5_rem_latency_proxy["el1"][i] = _med_s(s_remlr, s_di >= 56)

                # Domain 5d: Night-to-night CV of awakenings/hr
                def _cv_s(arr_x: np.ndarray, ms: np.ndarray) -> float:
                    v = arr_x[ms & np.isfinite(arr_x)]
                    if len(v) < 8:
                        return float("nan")
                    mu = float(np.mean(v))
                    return float(np.std(v, ddof=1) / mu) if mu > 0.1 else float("nan")
                d5_awake_burst_cv["full"][i] = _cv_s(s_awk, np.ones(len(s_di), dtype=bool))
                d5_awake_burst_cv["opp"][i] = float(np.isfinite(s_awk).sum())
                d5_awake_burst_cv["oe0"][i] = _cv_s(s_awk, (s_di % 2) == 0)
                d5_awake_burst_cv["oe1"][i] = _cv_s(s_awk, (s_di % 2) == 1)
                d5_awake_burst_cv["el0"][i] = _cv_s(s_awk, s_di < 56)
                d5_awake_burst_cv["el1"][i] = _cv_s(s_awk, s_di >= 56)

    elapsed_extract = round(time.time() - t0, 2)

    candidates: dict[str, dict[str, Any]] = {
        # Domain 1: Autonomic Nocturnal-to-Morning & Diurnal Cardiovascular Dynamics
        "auton_nocturnal_hr_dipping_ratio": {
            "domain": "D1_autonomic_diurnal_hr", "mechanism_family": "nocturnal_autonomic_dipping",
            "origin": "codas_multimodal_batch", "split_method": "odd_even_days_and_early_late_halves",
            "formula": "median_d((daytime_sedentary_HR[09-20h] - nocturnal_HR[01-05h]) / daytime_sedentary_HR[09-20h])",
            **d1_noct_dip,
        },
        "auton_morning_hr_surge_bpm": {
            "domain": "D1_autonomic_diurnal_hr", "mechanism_family": "morning_sympathetic_surge",
            "origin": "codas_multimodal_batch", "split_method": "odd_even_days_and_early_late_halves",
            "formula": "median_d(morning_sedentary_HR[06-10h] - nocturnal_HR[01-05h])",
            **d1_morning_surge,
        },
        "auton_sedentary_hr_iqr_bpm": {
            "domain": "D1_autonomic_diurnal_hr", "mechanism_family": "sedentary_autonomic_dynamic_range",
            "origin": "codas_multimodal_batch", "split_method": "odd_even_days_and_early_late_halves",
            "formula": "median_d(IQR of sedentary [steps==0] 1-min HR within day, >=120 min)",
            **d1_sed_hr_iqr,
        },
        "auton_circadian_hr_m10_l5_amp": {
            "domain": "D1_autonomic_diurnal_hr", "mechanism_family": "circadian_hr_amplitude",
            "origin": "codas_multimodal_batch", "split_method": "odd_even_days_and_early_late_halves",
            "formula": "median_d(mean top-10 hourly HR - mean bottom-5 hourly HR, >=18 valid hrs)",
            **d1_circ_hr_amp,
        },
        # Domain 2: Post-Exertion Autonomic Recovery & Chronotropic Kinetics
        "kinetics_post_walk_hrr_1min": {
            "domain": "D2_post_exertion_recovery", "mechanism_family": "vagal_post_walk_hrr",
            "origin": "codas_multimodal_batch", "split_method": "odd_even_days_and_early_late_halves",
            "formula": "median(HR_end - HR_+1min after >=3m walk >=60 spm followed by >=2m rest <10 spm)",
            **d2_hrr_1min,
        },
        "kinetics_post_walk_hrr_2min": {
            "domain": "D2_post_exertion_recovery", "mechanism_family": "vagal_post_walk_hrr",
            "origin": "codas_multimodal_batch", "split_method": "odd_even_days_and_early_late_halves",
            "formula": "median(HR_end - HR_+2min after >=3m walk >=60 spm followed by >=2m rest <10 spm)",
            **d2_hrr_2min,
        },
        "kinetics_post_walk_hrr_reserve_frac": {
            "domain": "D2_post_exertion_recovery", "mechanism_family": "vagal_post_walk_hrr",
            "origin": "codas_multimodal_batch", "split_method": "odd_even_days_and_early_late_halves",
            "formula": "median((HR_end - HR_+1min) / max(HR_end - HR_noct, 5))",
            **d2_hrr_ratio,
        },
        "kinetics_walk_chronotropic_onset_2m": {
            "domain": "D2_post_exertion_recovery", "mechanism_family": "chronotropic_onset_kinetics",
            "origin": "codas_multimodal_batch", "split_method": "odd_even_days_and_early_late_halves",
            "formula": "median(HR_end - HR_start across 3-min walking bouts >=60 spm)",
            **d2_onset_lag,
        },
        # Domain 3: Intraday & Multi-Day Behavioral / Circadian Rhythm Structure
        "rhythm_intradaily_variability_iv": {
            "domain": "D3_circadian_activity_rhythm", "mechanism_family": "rest_activity_fragmentation_iv",
            "origin": "codas_multimodal_batch", "split_method": "non_overlapping_odd_even_weeks_and_early_late_halves",
            "formula": "non-parametric Intradaily Variability (IV) on 1-hr step totals (within-day diffs)",
            **d3_intradaily_var,
        },
        "rhythm_interdaily_stability_is": {
            "domain": "D3_circadian_activity_rhythm", "mechanism_family": "circadian_entrainment_is",
            "origin": "codas_multimodal_batch", "split_method": "non_overlapping_odd_even_weeks_and_early_late_halves",
            "formula": "non-parametric Interdaily Stability (IS) of 24-hr step profile across days",
            **d3_interdaily_stab,
        },
        "rhythm_activity_social_jetlag_hr": {
            "domain": "D3_circadian_activity_rhythm", "mechanism_family": "weekend_circadian_phase_shift",
            "origin": "codas_multimodal_batch", "split_method": "non_overlapping_odd_even_weeks_and_early_late_halves",
            "formula": "median(weekend activity center-of-mass hour) - median(weekday activity center-of-mass hour)",
            **d3_social_jetlag_hr,
        },
        "rhythm_post_exertion_nextday_drop": {
            "domain": "D3_circadian_activity_rhythm", "mechanism_family": "multiday_exertion_recovery_debt",
            "origin": "codas_multimodal_batch", "split_method": "non_overlapping_odd_even_weeks_within_block_dt1_and_early_late_halves",
            "formula": "(median(steps[d+1] | steps[d]>=p80) - median(steps)) / median(steps) on dt==1 pairs",
            **d3_post_exert_rebound,
        },
        "rhythm_waking_sedentary_hr_clustering": {
            "domain": "D3_circadian_activity_rhythm", "mechanism_family": "waking_sedentary_persistence",
            "origin": "codas_multimodal_batch", "split_method": "odd_even_days_and_early_late_halves",
            "formula": "median_d(P(steps[h+1]<50 | steps[h]<50) across waking hours 08-22h)",
            **d3_sed_hour_cluster,
        },
        # Domain 4: Cross-Modal Sleep <-> Next-Day Autonomic / Activity Coupling
        "coupling_sleep_eff_to_nextday_sed_hr": {
            "domain": "D4_cross_modal_sleep_autonomic", "mechanism_family": "sleep_to_nextday_autonomic_coupling",
            "origin": "codas_multimodal_batch", "split_method": "non_overlapping_odd_even_weeks_within_block_dt1_and_early_late_halves",
            "formula": "within-person Spearman rho(sleep_efficiency[d], daytime_sedentary_HR[d+1])",
            **d4_sleep_to_next_rhr,
        },
        "coupling_sleep_dur_to_nextday_steps": {
            "domain": "D4_cross_modal_sleep_autonomic", "mechanism_family": "sleep_to_nextday_activity_coupling",
            "origin": "codas_multimodal_batch", "split_method": "non_overlapping_odd_even_weeks_within_block_dt1_and_early_late_halves",
            "formula": "within-person Spearman rho(sleep_asleep_min[d], daily_steps[d+1])",
            **d4_sleep_to_next_step,
        },
        "coupling_day_steps_to_n3_rebound": {
            "domain": "D4_cross_modal_sleep_autonomic", "mechanism_family": "activity_to_sws_homeostatic_coupling",
            "origin": "codas_multimodal_batch", "split_method": "odd_even_days_and_early_late_halves",
            "formula": "within-person Spearman rho(daily_steps[d], deep_sleep_fraction[d])",
            **d4_step_to_n3_rebound,
        },
        # Domain 5: Non-Markov Sleep Macro-Architecture & Homeostatic Dynamics
        "sleep_n3_rebound_after_short_night": {
            "domain": "D5_sleep_homeostasis_macro", "mechanism_family": "sws_homeostatic_rebound",
            "origin": "codas_multimodal_batch", "split_method": "non_overlapping_odd_even_weeks_within_block_dt1_and_early_late_halves",
            "formula": "median(deep_frac[d+1] | asleep[d]<=p25) - median(deep_frac[d+1] | asleep[d]>p25) on dt==1 pairs",
            **d5_n3_rebound_after_short,
        },
        "sleep_weekend_catchup_min": {
            "domain": "D5_sleep_homeostasis_macro", "mechanism_family": "weekend_sleep_debt_catchup",
            "origin": "codas_multimodal_batch", "split_method": "non_overlapping_odd_even_weeks_and_early_late_halves",
            "formula": "median(weekend asleep_min) - median(weekday asleep_min)",
            **d5_wknd_sleep_catchup,
        },
        "sleep_rem_to_light_rem_ratio": {
            "domain": "D5_sleep_homeostasis_macro", "mechanism_family": "rem_dominance_architecture",
            "origin": "codas_multimodal_batch", "split_method": "odd_even_days_and_early_late_halves",
            "formula": "median_d(rem_denom / (light_denom + rem_denom))",
            **d5_rem_latency_proxy,
        },
        "sleep_awakenings_rate_cv": {
            "domain": "D5_sleep_homeostasis_macro", "mechanism_family": "arousal_variability_cv",
            "origin": "codas_multimodal_batch", "split_method": "odd_even_days_and_early_late_halves",
            "formula": "sd(awakenings/hr) / mean(awakenings/hr) across valid nights",
            **d5_awake_burst_cv,
        },
    }

    incumbents = {
        "inc_nocturnal_rhr_bpm": inc_rhr,
        "inc_act_steps_mean": inc_steps_mean,
        "inc_act_steps_sd": inc_steps_sd,
        "inc_sleep_asleep_min_mean": inc_sleep_mean,
        "inc_sleep_efficiency_mean": inc_sleep_eff,
        "inc_sleep_deep_frac_mean": inc_deep_frac,
        "inc_sleep_rem_frac_mean": inc_rem_frac,
    }
    confounders = {
        "wear_valid_days": wear_valid_days,
        "hr_valid_minutes": hr_valid_minutes,
        "sleep_valid_nights": sleep_valid_nights,
    }
    cohort_meta = {
        "share": "A",
        "outcome_blind": True,
        "dx_parquet_read": False,
        "n_participants_evaluated": int(N),
        "extract_elapsed_s": elapsed_extract,
        "data_resolution_limits": [
            "No age, sex, BMI, medications (e.g. beta-blockers/antihypertensives), device_model, or baseline_bp in saved option_b1.",
            "No raw PPG/ECG waveform (RR-interval HRV/RMSSD cannot be computed from 1-min HR averages).",
            "No exact sleep clock-time onset/offset in sleep.parquet (sleep midpoint social jetlag cannot be computed; only duration catch-up and activity center-of-mass are observable).",
            "No clinical outcomes accessed in this batch (100% outcome-blind measurement, competing-explanation & falsification audit).",
        ],
        "closed_families_excluded": [
            "B1_minute_gain_minus15_plus15_spell_interior",
            "B1_R3",
            "B1_12_sleep_transition_change",
            "REM_light_nightly_dispersion_failed_Gate_M",
            "has_specimen_active_day",
            "mixed_share_omics_manifest",
        ],
    }
    return candidates, incumbents, confounders, cohort_meta


# ---------------------------------------------------------------------------
# 2. 6-Gate Outcome-Blind Falsification Battery (Unrounded Thresholds!)
# ---------------------------------------------------------------------------
def run_falsification_battery(
    candidates: dict[str, dict[str, Any]],
    incumbents: dict[str, np.ndarray],
    confounders: dict[str, np.ndarray],
    n_total: int,
    *,
    min_n: int = 500,
    min_cov: float = 0.60,
    min_sb: float = 0.55,
    max_wear_rho: float = 0.35,
    max_inc_rho: float = 0.70,
    max_null_sb: float = 0.20,
) -> dict[str, Any]:
    """Execute strict 6-gate outcome-blind falsification on all candidates (unrounded boundary checks)."""
    results: dict[str, dict[str, Any]] = {}
    passing_names: list[str] = []

    for name, c in candidates.items():
        full = np.asarray(c["full"], dtype=float)
        oe0, oe1 = np.asarray(c["oe0"], dtype=float), np.asarray(c["oe1"], dtype=float)
        el0, el1 = np.asarray(c["el0"], dtype=float), np.asarray(c["el1"], dtype=float)
        opp = np.asarray(c["opp"], dtype=float)

        n_full = int(np.isfinite(full).sum())
        n_oe = int((np.isfinite(oe0) & np.isfinite(oe1)).sum())
        n_el = int((np.isfinite(el0) & np.isfinite(el1)).sum())
        cov_raw = min(n_oe, n_el) / max(n_total, 1)

        oe_sb_raw = _sb(_sr(oe0, oe1))
        el_sb_raw = _sb(_sr(el0, el1))
        sb_min_raw = min(oe_sb_raw, el_sb_raw) if (np.isfinite(oe_sb_raw) and np.isfinite(el_sb_raw)) else float("nan")

        # Wear & observation-opportunity confounding
        bias_rhos: dict[str, float] = {}
        for cname, cvec in confounders.items():
            r_c = _sr(full, cvec)
            if np.isfinite(r_c):
                bias_rhos[cname] = r_c
        r_opp = _sr(full, opp)
        if np.isfinite(r_opp):
            bias_rhos["opportunity_count"] = r_opp
        max_bias_raw = max((abs(v) for v in bias_rhos.values()), default=float("nan"))
        worst_bias_key = max(bias_rhos, key=lambda k: abs(bias_rhos[k])) if bias_rhos else None

        # Redundancy vs investigator-provided baseline incumbents
        inc_rhos: dict[str, float] = {}
        for iname, ivec in incumbents.items():
            r_i = _sr(full, ivec)
            if np.isfinite(r_i):
                inc_rhos[iname] = r_i
        max_inc_raw = max((abs(v) for v in inc_rhos.values()), default=0.0)
        nearest_inc = max(inc_rhos, key=lambda k: abs(inc_rhos[k])) if inc_rhos else None

        # Permutation / shuffle null check (when populated for temporal/coupling constructs)
        null0, null1 = np.asarray(c["null0"], dtype=float), np.asarray(c["null1"], dtype=float)
        null_tested = int((np.isfinite(null0) & np.isfinite(null1)).sum()) >= 50
        null_sb_raw = _sb(_sr(null0, null1)) if null_tested else float("nan")

        # Strict unrounded failure classification
        fail_reasons: list[str] = []
        if n_oe < min_n or n_el < min_n or cov_raw < min_cov:
            fail_reasons.append(f"FAIL_COVERAGE(n_oe={n_oe},n_el={n_el},cov={cov_raw:.4f})")
        if not np.isfinite(oe_sb_raw) or oe_sb_raw < min_sb or not np.isfinite(el_sb_raw) or el_sb_raw < min_sb:
            fail_reasons.append(f"FAIL_LOW_RELIABILITY(oe_sb={oe_sb_raw:.4f},el_sb={el_sb_raw:.4f})")
        if not np.isfinite(max_bias_raw) or max_bias_raw >= max_wear_rho:
            fail_reasons.append(f"FAIL_OBSERVATION_BIAS({worst_bias_key}={max_bias_raw:.4f})")
        if max_inc_raw >= max_inc_rho:
            fail_reasons.append(f"FAIL_REDUNDANT_WITH_INCUMBENT({nearest_inc}={max_inc_raw:.4f})")
        if null_tested and np.isfinite(null_sb_raw) and null_sb_raw >= max_null_sb:
            fail_reasons.append(f"FAIL_NULL_ARTIFACT(null_sb={null_sb_raw:.4f})")

        status = "PASS_NOVEL_MEASUREMENT" if not fail_reasons else fail_reasons[0].split("(")[0]
        if status == "PASS_NOVEL_MEASUREMENT":
            passing_names.append(name)

        results[name] = {
            "candidate": name,
            "domain": c["domain"],
            "mechanism_family": c["mechanism_family"],
            "origin": c["origin"],
            "formula": c["formula"],
            "split_method": c["split_method"],
            "eligible_n": min(n_oe, n_el),
            "n_full": n_full,
            "coverage": round(cov_raw, 4),
            "reliability_metric": "spearman_brown",
            "odd_even_sb": round(oe_sb_raw, 4) if np.isfinite(oe_sb_raw) else None,
            "early_late_sb": round(el_sb_raw, 4) if np.isfinite(el_sb_raw) else None,
            "split_half_sb_min": round(sb_min_raw, 4) if np.isfinite(sb_min_raw) else None,
            "static_reliability_icc": None,
            "max_observation_bias_rho": round(max_bias_raw, 4) if np.isfinite(max_bias_raw) else None,
            "worst_observation_bias_driver": worst_bias_key,
            "observation_bias_rhos": {k: round(v, 4) for k, v in bias_rhos.items()},
            "max_incumbent_rho": round(max_inc_raw, 4),
            "nearest_incumbent": nearest_inc,
            "null_shuffle_tested": null_tested,
            "null_shuffle_sb": round(null_sb_raw, 4) if np.isfinite(null_sb_raw) else None,
            "status": status,
            "all_fail_reasons": fail_reasons,
        }

    # Within-passing redundancy clustering (|rho| >= 0.70 -> collapse same-mechanism transforms!)
    clusters: list[list[str]] = []
    visited: set[str] = set()
    pairwise_high: list[dict[str, Any]] = []
    for i_a, na in enumerate(passing_names):
        va = np.asarray(candidates[na]["full"], dtype=float)
        for nb in passing_names[i_a + 1:]:
            vb = np.asarray(candidates[nb]["full"], dtype=float)
            r_ab = _sr(va, vb)
            if np.isfinite(r_ab) and abs(r_ab) >= 0.70:
                pairwise_high.append({"a": na, "b": nb, "rho": round(r_ab, 4)})

    adj: dict[str, set[str]] = {n: set() for n in passing_names}
    for edge in pairwise_high:
        adj[edge["a"]].add(edge["b"])
        adj[edge["b"]].add(edge["a"])
    for n in passing_names:
        if n in visited:
            continue
        comp: list[str] = []
        stack = [n]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp.append(cur)
            stack.extend(adj[cur] - visited)
        clusters.append(sorted(comp))

    # Pick 1 representative per independent cluster (highest split_half_sb_min)
    independent_representatives = [
        max(cl, key=lambda x: results[x]["split_half_sb_min"] or 0.0)
        for cl in clusters
    ]
    independent_families = sorted({results[n]["mechanism_family"] for n in independent_representatives})
    independent_domains = sorted({results[n]["domain"] for n in independent_representatives})

    return {
        "criteria": {
            "min_n": min_n, "min_cov": min_cov, "min_sb": min_sb,
            "max_wear_rho": max_wear_rho, "max_inc_rho": max_inc_rho, "max_null_sb": max_null_sb,
            "boundary_comparison": "unrounded_float",
        },
        "summary": {
            "total_candidates_tested": len(candidates),
            "total_domains_tested": len({c["domain"] for c in candidates.values()}),
            "total_mechanism_families_tested": len({c["mechanism_family"] for c in candidates.values()}),
            "passed_all_6_gates": len(passing_names),
            "failed_falsification": len(candidates) - len(passing_names),
            "independent_passing_clusters_rho_lt_070": len(clusters),
            "independent_passing_mechanism_families": len(independent_families),
            "independent_passing_domains": len(independent_domains),
            "independent_representatives": independent_representatives,
            "passing_clusters": clusters,
            "high_collinearity_pairs_among_passing": pairwise_high,
        },
        "candidate_results": results,
    }


# ---------------------------------------------------------------------------
# 3. CoDaS Literature-Grounded Hypothesis & Competing-Explanation Critique (Vertex AI + OpenAlex)
# ---------------------------------------------------------------------------
def run_codas_literature_and_competing_critique(
    battery_report: dict[str, Any],
    cohort_meta: dict[str, Any],
) -> dict[str, Any]:
    """Use CoDaS's literature search (OpenAlex/PubMed) + Gemini to ground each independent passing
    construct in real peer-reviewed literature AND generate adversarial competing explanations & clinical
    questions (strictly outcome-blind — zero clinical outcome data provided)."""
    from codas.core import literature as lit_mod

    queries = [
        "nocturnal heart rate dipping cardiovascular autonomic morning surge wearable",
        "heart rate recovery walking free living wearable vagal tone mortality hypertension",
        "intradaily variability interdaily stability actigraphy circadian fragmentation cardiometabolic",
        "social jetlag weekend catch up sleep wearable blood pressure metabolic",
        "sleep efficiency next day heart rate autonomic coupling wearable",
    ]
    lit_hits: dict[str, list[dict[str, Any]]] = {}
    for q in queries:
        try:
            res = lit_mod.search_papers(q, max_results=4)
            lit_hits[q] = [
                {
                    "title": p.get("title"),
                    "year": p.get("year"),
                    "venue": p.get("venue") or p.get("journal"),
                    "pmid": p.get("pmid"),
                    "doi": p.get("doi"),
                }
                for p in (res.get("papers") or res.get("results") or [])[:4]
            ]
        except Exception as exc:  # noqa: BLE001
            lit_hits[q] = [{"error": str(exc)[:120]}]

    llm_synthesis: dict[str, Any] = {"status": "skipped"}
    try:
        from google import genai
        client = genai.Client(vertexai=True, location=os.environ.get("GOOGLE_CLOUD_LOCATION", "global"))
        prompt = (
            "You are CoDaS, an autonomous physiological scientist conducting a 100% OUTCOME-BLIND discovery expansion audit "
            "on saved All of Us Share-A baseline wearable data (1-min HR+Steps, 112d daily steps, 30s sleep stages). "
            "ZERO clinical outcomes have been viewed.\n\n"
            f"Falsification summary:\n{json.dumps(battery_report['summary'], indent=2)}\n\n"
            f"Candidate measurement audit:\n{json.dumps({k: {kk: v[kk] for kk in ('domain','mechanism_family','status','split_half_sb_min','max_observation_bias_rho','max_incumbent_rho','nearest_incumbent','all_fail_reasons')} for k, v in battery_report['candidate_results'].items()}, indent=2)}\n\n"
            f"Verified literature search results:\n{json.dumps(lit_hits, indent=2)}\n\n"
            f"Data resolution limits:\n{json.dumps(cohort_meta['data_resolution_limits'], indent=2)}\n\n"
            "Return STRICT JSON with keys:\n"
            "1. 'independent_research_questions': list of dicts for each independent passing cluster, with keys: "
            "'representative_feature', 'domain', 'research_question', 'target_endpoints_recommended' (distinct clinical endpoints), "
            "'literature_grounding' (citing ONLY titles/PMIDs/DOIs from the search results above), "
            "'competing_non_physiological_explanations' (at least 2 strong alternative explanations including omitted confounders age/sex/BMI/meds/device), "
            "'required_falsification_before_clinical_claim' (what must be tested before claiming clinical signal).\n"
            "2. 'rejected_hypotheses_lessons': concise summary of why failed candidates were rightly killed by measurement/null/redundancy gates.\n"
            "3. 'untestable_resolution_gaps': list of high-value questions that remain BLOCKED_RESOLUTION on saved option_b1."
        )
        from codas.core import model_tiers

        mdl = model_tiers.assert_gemini_4_only(model_tiers.model("frontier"))
        resp = client.models.generate_content(
            model=mdl,
            contents=prompt,
            config={"response_mime_type": "application/json", "temperature": 0.2},
        )
        llm_synthesis = json.loads(resp.text)
    except Exception as exc:  # noqa: BLE001
        llm_synthesis = {"status": "llm_error", "error": f"{type(exc).__name__}: {str(exc)[:200]}"}

    return {"literature_queries": lit_hits, "codas_scientific_critique": llm_synthesis}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b1-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-participants", type=int, default=4000)
    ap.add_argument("--skip-llm", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    b1_root = Path(args.b1_root)

    candidates, incumbents, confounders, cohort_meta = _extract_multimodal_primitives_and_candidates(
        b1_root, max_participants=args.max_participants
    )
    battery = run_falsification_battery(
        candidates, incumbents, confounders, cohort_meta["n_participants_evaluated"]
    )
    lit_critique = (
        {"status": "skipped"}
        if args.skip_llm
        else run_codas_literature_and_competing_critique(battery, cohort_meta)
    )

    payload = {
        "schema_version": "codas_outcome_blind_discovery_batch_v1",
        "cohort_meta": cohort_meta,
        "falsification_battery": battery,
        "literature_and_competing_critique": lit_critique,
    }
    out_path = out_dir / "outcome_blind_discovery_report.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({
        "out_path": str(out_path),
        "n_participants": cohort_meta["n_participants_evaluated"],
        "extract_elapsed_s": cohort_meta["extract_elapsed_s"],
        "summary": battery["summary"],
    }, indent=2))


if __name__ == "__main__":
    main()
