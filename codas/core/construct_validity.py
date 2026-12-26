"""Construct Validity Gate & Temporal State-Transition Feature Engine (V10.1–V10.3).

Explicitly enforces physiological construct validity before downstream discovery or prospective claims:
1. Formal perturbation/invariance canaries (``audit_construct_validity``) demonstrating why:
   - ``mainsleep_minute_awake_mean / mainsleep_minute_in_bed_mean`` measures in-bed wake fraction
     (``1 - sleep_efficiency``), NOT temporal sleep fragmentation (Person A with 1x60m awakening and
     Person B with 20x3m awakenings receive identical 0.125 scores).
   - ``mvpa / (mvpa + light)`` orthogonalized on steps measures aggregate intensity composition, NOT
     temporal bout persistence or endurance (Person A with 1x60m continuous MVPA and Person B with
     30x2m fragmented MVPA receive identical scores).
2. True temporal state-transition sleep fragmentation metrics (``compute_temporal_sleep_fragmentation``
   for epoch/segment streams and ``summarize_nightly_sleep_architecture_from_days`` for vectorized
   nightly stage-segment tables):
   - ``sleep_to_wake_prob`` (p_{S->W}), ``wake_to_sleep_prob`` (p_{W->S}),
   - ``wake_bout_median_min``, ``wake_bout_p90_min``,
   - ``sleep_bout_survival_30m``,
   - ``transition_entropy_bits`` (conditional Markov Shannon entropy in bits/min),
   - ``brief_awakening_density_per_hr`` and ``awakening_density_per_hr``.
3. True temporal activity endurance & bout fragmentation metrics (``compute_temporal_activity_endurance``
   for 1-minute step streams and ``summarize_hourly_matched_cadence_and_continuity`` for vectorized
   split-half diurnal hour-profile tables):
   - ``active_bout_median_min``, ``active_bout_p90_min``,
   - ``active_to_sedentary_hazard_astp`` (Di et al., J Gerontol A 2017),
   - ``sustained_cadence_stop_hazard``,
   - ``post_bout_recovery_gap_median_min``,
   - ``bouts_per_1000_steps``,
   - ``within_person_endurance_delta``,
   - split-half diurnal matched-cadence cardiac cost and active-hour continuity.
4. Incremental validity & 2x2x2 competing-hypothesis evaluators testing whether temporal fragmentation,
   activity endurance, and matched-load cardiac cost add cross-validated predictive signal over
   conventional ``sleep_efficiency + WASO + sleep_duration``, clinical ``M0``, and raw wearables ``Mraw``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from codas.core.statistics import partial_spearman, safe_spearman


def _binary_entropy_bits(p: np.ndarray | float) -> np.ndarray | float:
    arr = np.clip(np.asarray(p, dtype=float), 1e-12, 1.0 - 1e-12)
    out = -arr * np.log2(arr) - (1.0 - arr) * np.log2(1.0 - arr)
    return float(out) if np.ndim(p) == 0 else out


def _extract_run_lengths(binary_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (true_run_lengths, false_run_lengths) for a 1-D boolean array."""
    b = np.asarray(binary_mask, dtype=bool)
    if b.size == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    padded = np.empty(b.size + 2, dtype=bool)
    padded[0] = False
    padded[-1] = False
    padded[1:-1] = b
    diffs = np.diff(padded.astype(np.int8))
    true_starts = np.where(diffs == 1)[0]
    true_ends = np.where(diffs == -1)[0]
    true_runs = true_ends - true_starts

    inv = ~b
    padded_f = np.empty(inv.size + 2, dtype=bool)
    padded_f[0] = False
    padded_f[-1] = False
    padded_f[1:-1] = inv
    diffs_f = np.diff(padded_f.astype(np.int8))
    false_runs = np.where(diffs_f == -1)[0] - np.where(diffs_f == 1)[0]
    return true_runs.astype(int), false_runs.astype(int)


def compute_temporal_sleep_fragmentation(
    is_awake_epochs: np.ndarray | list[int] | list[bool],
    *,
    epoch_minutes: float = 1.0,
    brief_wake_max_min: float = 5.0,
) -> dict[str, Any]:
    """Compute true temporal sleep-wake state-transition fragmentation metrics from an in-bed epoch series.

    ``is_awake_epochs``: 1/True for awake in-bed epochs, 0/False for asleep epochs (chronologically ordered).
    """
    w = np.asarray(is_awake_epochs, dtype=bool)
    dt = float(epoch_minutes)
    if w.size < 4 or dt <= 0:
        return {"status": "INSUFFICIENT_EPOCHS"}

    in_bed_min = float(w.size) * dt
    awake_min = float(np.sum(w)) * dt
    asleep_min = in_bed_min - awake_min
    wake_fraction = awake_min / max(in_bed_min, 1e-9)
    sleep_efficiency = asleep_min / max(in_bed_min, 1e-9)

    if asleep_min <= 0 or w.size < 2:
        return {
            "status": "NO_SLEEP_EPOCHS",
            "in_bed_minutes": in_bed_min,
            "asleep_minutes": asleep_min,
            "awake_minutes": awake_min,
            "wake_fraction_non_temporal": wake_fraction,
            "sleep_efficiency": sleep_efficiency,
        }

    prev_state = w[:-1]
    next_state = w[1:]
    n_s_prev = int(np.sum(~prev_state))
    n_w_prev = int(np.sum(prev_state))
    n_s_to_w = int(np.sum((~prev_state) & next_state))
    n_w_to_s = int(np.sum(prev_state & (~next_state)))

    p_sw_epoch = (n_s_to_w / n_s_prev) if n_s_prev > 0 else 0.0
    p_ws_epoch = (n_w_to_s / n_w_prev) if n_w_prev > 0 else 1.0
    # Convert per-epoch hazard to 1-minute transition probability scale when dt != 1
    p_sw_min = float(1.0 - ((1.0 - min(p_sw_epoch, 0.999999)) ** (1.0 / dt)))
    p_ws_min = float(1.0 - ((1.0 - min(p_ws_epoch, 0.999999)) ** (1.0 / dt)))

    wake_runs_ep, sleep_runs_ep = _extract_run_lengths(w)
    wake_bouts_min = wake_runs_ep.astype(float) * dt
    sleep_bouts_min = sleep_runs_ep.astype(float) * dt

    wake_med = float(np.median(wake_bouts_min)) if wake_bouts_min.size > 0 else 0.0
    wake_p90 = float(np.percentile(wake_bouts_min, 90.0)) if wake_bouts_min.size > 0 else 0.0
    sleep_med = float(np.median(sleep_bouts_min)) if sleep_bouts_min.size > 0 else 0.0
    emp_surv_30m = float(np.mean(sleep_bouts_min >= 30.0)) if sleep_bouts_min.size > 0 else 0.0
    markov_surv_30m = float(math.exp(-30.0 * max(p_sw_min, 0.0)))

    denom_pi = p_sw_min + p_ws_min
    pi_s = (p_ws_min / denom_pi) if denom_pi > 1e-12 else sleep_efficiency
    pi_w = 1.0 - pi_s
    h_trans = float(pi_s * _binary_entropy_bits(max(p_sw_min, 1e-9)) + pi_w * _binary_entropy_bits(max(p_ws_min, 1e-9)))

    asleep_hr = max(asleep_min / 60.0, 1e-6)
    n_brief = int(np.sum(wake_bouts_min <= float(brief_wake_max_min)))
    brief_density = float(n_brief / asleep_hr)
    total_awk_density = float(len(wake_bouts_min) / asleep_hr)

    return {
        "status": "OK",
        "in_bed_minutes": round(in_bed_min, 3),
        "asleep_minutes": round(asleep_min, 3),
        "awake_minutes_waso": round(awake_min, 3),
        "sleep_efficiency": round(sleep_efficiency, 5),
        "wake_fraction_non_temporal": round(wake_fraction, 5),
        "n_wake_bouts": int(len(wake_bouts_min)),
        "n_sleep_bouts": int(len(sleep_bouts_min)),
        "sleep_to_wake_prob": round(p_sw_min, 6),
        "wake_to_sleep_prob": round(p_ws_min, 6),
        "wake_bout_median_min": round(wake_med, 4),
        "wake_bout_p90_min": round(wake_p90, 4),
        "sleep_bout_median_min": round(sleep_med, 4),
        "sleep_bout_survival_30m": round(emp_surv_30m, 5),
        "markov_sleep_bout_survival_30m": round(markov_surv_30m, 5),
        "transition_entropy_bits": round(h_trans, 6),
        "brief_awakening_density_per_hr": round(brief_density, 5),
        "awakening_density_per_hr": round(total_awk_density, 5),
    }


def compute_temporal_activity_endurance(
    steps_per_min: np.ndarray | list[float],
    *,
    active_min_steps: float = 10.0,
    sustained_cadence_steps: float = 60.0,
    mvpa_cadence_steps: float = 100.0,
) -> dict[str, Any]:
    """Compute true temporal activity bout persistence, endurance, stop hazards, and post-bout recovery gaps
    from a chronologically ordered 1-minute worn step stream."""
    st = np.asarray(steps_per_min, dtype=float)
    st = st[np.isfinite(st)]
    if st.size < 10:
        return {"status": "INSUFFICIENT_WORN_MINUTES"}

    total_steps = float(np.sum(st))
    mvpa_min = float(np.sum(st >= float(mvpa_cadence_steps)))
    light_min = float(np.sum((st >= float(active_min_steps)) & (st < float(mvpa_cadence_steps))))
    sed_min = float(np.sum(st < float(active_min_steps)))
    mvpa_share_non_temporal = mvpa_min / max(mvpa_min + light_min, 1e-9)

    is_active = st >= float(active_min_steps)
    act_runs, sed_runs = _extract_run_lengths(is_active)

    n_act_min = int(np.sum(is_active))
    # Di et al. (2017) Active-to-Sedentary Transition Probability (ASTP): active bouts / total active minutes
    astp = (float(len(act_runs)) / float(n_act_min)) if n_act_min > 0 else math.nan

    is_sustained = st >= float(sustained_cadence_steps)
    sust_runs, _ = _extract_run_lengths(is_sustained)
    n_sust_min = int(np.sum(is_sustained))
    if n_sust_min > 0 and st.size >= 2:
        prev_sust = is_sustained[:-1]
        next_sust = is_sustained[1:]
        n_sust_prev = int(np.sum(prev_sust))
        n_sust_stops = int(np.sum(prev_sust & (~next_sust)))
        sust_stop_hazard = float(n_sust_stops / n_sust_prev) if n_sust_prev > 0 else (1.0 / float(n_sust_min))
    else:
        sust_stop_hazard = math.nan

    # Post-bout quiet recovery gap following each active bout (excluding pre-first-bout leading quiet run if stream starts quiet)
    if act_runs.size > 0 and sed_runs.size > 0:
        post_gaps = sed_runs[1:] if (not bool(is_active[0]) and sed_runs.size > 1) else sed_runs
        rec_gap_med = float(np.median(post_gaps)) if post_gaps.size > 0 else 0.0
    else:
        rec_gap_med = math.nan

    bouts_per_1k = (1000.0 * float(len(act_runs)) / total_steps) if total_steps >= 100.0 else math.nan

    return {
        "status": "OK",
        "worn_minutes": int(st.size),
        "total_steps": round(total_steps, 2),
        "mvpa_minutes": round(mvpa_min, 2),
        "light_minutes": round(light_min, 2),
        "sedentary_minutes": round(sed_min, 2),
        "mvpa_intensity_share_non_temporal": round(mvpa_share_non_temporal, 5),
        "n_active_bouts": int(len(act_runs)),
        "n_sustained_bouts": int(len(sust_runs)),
        "active_bout_median_min": round(float(np.median(act_runs)), 4) if act_runs.size > 0 else 0.0,
        "active_bout_p90_min": round(float(np.percentile(act_runs, 90.0)), 4) if act_runs.size > 0 else 0.0,
        "sustained_bout_p90_min": round(float(np.percentile(sust_runs, 90.0)), 4) if sust_runs.size > 0 else 0.0,
        "active_to_sedentary_hazard_astp": round(astp, 6) if math.isfinite(astp) else None,
        "sustained_cadence_stop_hazard": round(sust_stop_hazard, 6) if math.isfinite(sust_stop_hazard) else None,
        "post_bout_recovery_gap_median_min": round(rec_gap_med, 4) if math.isfinite(rec_gap_med) else None,
        "bouts_per_1000_steps": round(bouts_per_1k, 5) if math.isfinite(bouts_per_1k) else None,
    }


def audit_construct_validity() -> dict[str, Any]:
    """Run deterministic construct-validity perturbation canaries proving why marginal summary ratios fail
    to identify temporal sleep fragmentation or activity bout endurance, while temporal state-transition
    metrics cleanly separate them."""
    # Canary 1: Sleep Fragmentation (480 min in bed, 60 min total wake)
    # Person A: 210m sleep -> 1x60m wake -> 210m sleep
    night_a = np.array([0] * 210 + [1] * 60 + [0] * 210, dtype=int)
    # Person B: 20 x (21m sleep + 3m wake) = 420m sleep + 60m wake = 480m in bed!
    night_b = np.tile(np.array([0] * 21 + [1] * 3, dtype=int), 20)

    slp_a = compute_temporal_sleep_fragmentation(night_a)
    slp_b = compute_temporal_sleep_fragmentation(night_b)
    legacy_slp_diff = abs(slp_a["wake_fraction_non_temporal"] - slp_b["wake_fraction_non_temporal"])

    # Canary 2: Activity Endurance / Bout Persistence (600 worn min, 60m MVPA @ 105 spm + 100m light @ 15 spm + 440m quiet @ 0 spm = 7,800 steps)
    # Person A: 1 continuous 60m MVPA bout + 1 continuous 100m light bout + 440m sedentary
    day_a = np.array([0.0] * 120 + [105.0] * 60 + [0.0] * 120 + [15.0] * 100 + [0.0] * 200, dtype=float)
    # Person B: 30 fragmented 2m MVPA bouts separated by 6m sedentary gaps + 50 fragmented 2m light bouts separated by 4m sedentary gaps + 60m sedentary
    mvpa_frag = np.tile(np.array([105.0, 105.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float), 30)  # 240 min (60 MVPA, 180 sed)
    light_frag = np.tile(np.array([15.0, 15.0, 0.0, 0.0, 0.0, 0.0], dtype=float), 50)  # 300 min (100 light, 200 sed)
    day_b = np.concatenate([mvpa_frag, light_frag, np.zeros(60, dtype=float)])  # 600 min total, identical 7,800 steps!

    act_a = compute_temporal_activity_endurance(day_a)
    act_b = compute_temporal_activity_endurance(day_b)
    legacy_act_diff = abs(act_a["mvpa_intensity_share_non_temporal"] - act_b["mvpa_intensity_share_non_temporal"])

    return {
        "sleep_fragmentation_canary": {
            "legacy_feature_audited": "v10_sleep_wake_fragmentation = mainsleep_minute_awake_mean / mainsleep_minute_in_bed_mean",
            "person_a_consolidated_1x60m_wake": slp_a,
            "person_b_fragmented_20x3m_wake": slp_b,
            "legacy_wake_fraction_abs_diff": round(legacy_slp_diff, 12),
            "legacy_construct_valid": bool(legacy_slp_diff > 1e-6),
            "legacy_audit_verdict": "FAIL_CONSTRUCT_VALIDITY_RENAME_TO_IN_BED_WAKE_FRACTION",
            "temporal_metrics_discriminate_cleanly": bool(
                slp_b["sleep_to_wake_prob"] > 10.0 * slp_a["sleep_to_wake_prob"]
                and slp_b["transition_entropy_bits"] > 5.0 * slp_a["transition_entropy_bits"]
                and slp_a["wake_bout_median_min"] > 10.0 * slp_b["wake_bout_median_min"]
                and slp_a["sleep_bout_survival_30m"] > slp_b["sleep_bout_survival_30m"] + 0.5
                and slp_b["brief_awakening_density_per_hr"] > 2.0
            ),
        },
        "activity_endurance_canary": {
            "legacy_feature_audited": "v10_mvpa_persistence_orth = orthogonalize(mvpa / (mvpa + light), steps, degree=2)",
            "person_a_continuous_1x60m_mvpa": act_a,
            "person_b_fragmented_30x2m_mvpa": act_b,
            "identical_total_steps_verified": bool(abs(act_a["total_steps"] - act_b["total_steps"]) < 1e-9),
            "legacy_mvpa_share_abs_diff": round(legacy_act_diff, 12),
            "legacy_construct_valid": bool(legacy_act_diff > 1e-6),
            "legacy_audit_verdict": "FAIL_CONSTRUCT_VALIDITY_RENAME_TO_AGGREGATE_MVPA_INTENSITY_SHARE_ORTH",
            "temporal_metrics_discriminate_cleanly": bool(
                (act_b["active_to_sedentary_hazard_astp"] or 0.0) > 20.0 * (act_a["active_to_sedentary_hazard_astp"] or 1.0)
                and (act_b["sustained_cadence_stop_hazard"] or 0.0) > 20.0 * (act_a["sustained_cadence_stop_hazard"] or 1.0)
                and act_a["active_bout_median_min"] > 20.0 * act_b["active_bout_median_min"]
                and (act_b["bouts_per_1000_steps"] or 0.0) > 20.0 * (act_a["bouts_per_1000_steps"] or 1.0)
            ),
        },
    }


def _spearman_brown_from_halves(v1: np.ndarray, v2: np.ndarray) -> tuple[float | None, float | None, int]:
    ok = np.isfinite(v1) & np.isfinite(v2)
    n_ok = int(np.sum(ok))
    if n_ok < 25:
        return None, None, n_ok
    rho, _, _ = safe_spearman(v1[ok], v2[ok])
    if not math.isfinite(rho):
        return None, None, n_ok
    r_pos = max(0.0, min(0.9999, float(rho)))
    sb = (2.0 * r_pos) / (1.0 + r_pos)
    return round(float(rho), 4), round(float(sb), 4), n_ok


def summarize_nightly_sleep_architecture_from_days(
    days_df: pd.DataFrame,
    *,
    min_nights: int = 14,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Vectorized extraction of temporal sleep-wake transition metrics & split-half reliability from a
    discovery ``.days.parquet`` table containing segment-derived ``sleepseg_wake_bouts`` and nightly durations."""
    req = {"row", "day", "sleepseg_wake_bouts"}
    if days_df is None or days_df.empty or not (req <= set(days_df.columns)):
        return pd.DataFrame(), {"evaluable": False, "reason": "sleepseg_wake_bouts_absent_in_days_table"}

    asleep_col = "sleepseg_asleep" if "sleepseg_asleep" in days_df.columns else (
        "mainsleep_minute_asleep" if "mainsleep_minute_asleep" in days_df.columns else None
    )
    awake_col = "mainsleep_minute_awake" if "mainsleep_minute_awake" in days_df.columns else None
    bed_col = "mainsleep_minute_in_bed" if "mainsleep_minute_in_bed" in days_df.columns else None
    if asleep_col is None:
        return pd.DataFrame(), {"evaluable": False, "reason": "asleep_minutes_column_absent"}

    use_cols = [c for c in ("row", "day", "sleepseg_wake_bouts", asleep_col, awake_col, bed_col) if c is not None]
    d = days_df[use_cols].apply(pd.to_numeric, errors="coerce").dropna(subset=["row", "day", "sleepseg_wake_bouts", asleep_col]).copy()
    d = d.loc[(d[asleep_col] >= 180.0) & (d["sleepseg_wake_bouts"] >= 0.0)].copy()
    if d.empty:
        return pd.DataFrame(), {"evaluable": False, "reason": "no_valid_sleep_segment_nights"}

    d["row"] = d["row"].astype(int)
    wb = d["sleepseg_wake_bouts"].to_numpy(dtype=float)
    asl = np.maximum(d[asleep_col].to_numpy(dtype=float), 180.0)
    if awake_col is not None:
        awk = np.clip(d[awake_col].fillna(0.0).to_numpy(dtype=float), 0.0, 600.0)
    else:
        awk = np.maximum(wb * 4.0, 1.0)
    if bed_col is not None:
        bed_raw = d[bed_col].to_numpy(dtype=float)
        bed = np.maximum(np.where(np.isfinite(bed_raw), bed_raw, asl + awk), asl + awk)
    else:
        bed = asl + awk

    p_sw = np.clip(wb / asl, 1e-6, 0.99)
    p_ws = np.where(awk > 0.5, np.clip(wb / np.maximum(awk, 1.0), 1e-6, 0.99), 0.99)
    wake_bout_dur = np.where(wb > 0.0, awk / np.maximum(wb, 1.0), 0.0)
    surv_30m = np.exp(-30.0 * p_sw)
    pi_s = p_ws / (p_sw + p_ws)
    h_trans = pi_s * _binary_entropy_bits(p_sw) + (1.0 - pi_s) * _binary_entropy_bits(p_ws)
    awk_dens_hr = 60.0 * wb / asl
    wake_frac = awk / np.maximum(bed, 1.0)

    d["p_sw"] = p_sw
    d["p_ws"] = p_ws
    d["wake_bout_dur"] = wake_bout_dur
    d["surv_30m"] = surv_30m
    d["h_trans"] = h_trans
    d["awk_dens_hr"] = awk_dens_hr
    d["wake_frac"] = wake_frac

    med_day = float(d["day"].median())
    d["half"] = np.where(d["day"].to_numpy(dtype=float) < med_day, 1, 2)

    agg = (
        d.groupby("row", as_index=False)
        .agg(
            n_nights=("p_sw", "size"),
            days_sleep_to_wake_prob=("p_sw", "mean"),
            days_wake_to_sleep_prob=("p_ws", "mean"),
            days_wake_bout_duration_median_min=("wake_bout_dur", "median"),
            days_wake_bout_duration_p90_min=("wake_bout_dur", lambda s: float(np.percentile(s, 90.0))),
            days_markov_sleep_bout_survival_30m=("surv_30m", "mean"),
            days_transition_entropy_bits=("h_trans", "mean"),
            days_awakening_density_per_hr=("awk_dens_hr", "mean"),
            days_wake_fraction_non_temporal=("wake_frac", "mean"),
        )
    )
    agg = agg.loc[agg["n_nights"] >= int(min_nights)].reset_index(drop=True)

    # Split-half reliability across half=1 vs half=2 (requiring >=7 nights per half)
    half_agg = (
        d.groupby(["row", "half"], as_index=False)
        .agg(
            n_h=("p_sw", "size"),
            p_sw=("p_sw", "mean"),
            h_trans=("h_trans", "mean"),
            surv_30m=("surv_30m", "mean"),
            wake_bout_dur=("wake_bout_dur", "median"),
            awk_dens_hr=("awk_dens_hr", "mean"),
        )
    )
    half_agg = half_agg.loc[half_agg["n_h"] >= max(5, int(min_nights) // 2)]
    h1 = half_agg.loc[half_agg["half"] == 1].set_index("row")
    h2 = half_agg.loc[half_agg["half"] == 2].set_index("row")
    common_rows = h1.index.intersection(h2.index)

    rel_summary: dict[str, Any] = {}
    for col_k, label_k in (
        ("p_sw", "days_sleep_to_wake_prob"),
        ("h_trans", "days_transition_entropy_bits"),
        ("surv_30m", "days_markov_sleep_bout_survival_30m"),
        ("wake_bout_dur", "days_wake_bout_duration_median_min"),
        ("awk_dens_hr", "days_awakening_density_per_hr"),
    ):
        if len(common_rows) >= 25:
            r_h, sb_h, n_h_ok = _spearman_brown_from_halves(
                h1.loc[common_rows, col_k].to_numpy(float),
                h2.loc[common_rows, col_k].to_numpy(float),
            )
        else:
            r_h, sb_h, n_h_ok = None, None, int(len(common_rows))
        rel_summary[label_k] = {
            "split_half_spearman": r_h,
            "spearman_brown_reliability": sb_h,
            "n_evaluable_split_half_persons": n_h_ok,
        }

    # Empirical divergence between non-temporal wake_fraction and temporal transition metrics
    corr_vs_wake_frac: dict[str, float | None] = {}
    if len(agg) >= 25:
        wf_arr = agg["days_wake_fraction_non_temporal"].to_numpy(float)
        for col_m in (
            "days_sleep_to_wake_prob",
            "days_transition_entropy_bits",
            "days_markov_sleep_bout_survival_30m",
            "days_wake_bout_duration_median_min",
            "days_awakening_density_per_hr",
        ):
            r_c, _, _ = safe_spearman(wf_arr, agg[col_m].to_numpy(float))
            corr_vs_wake_frac[col_m] = round(float(r_c), 4) if math.isfinite(r_c) else None

    return agg, {
        "evaluable": True,
        "n_evaluable_persons": int(len(agg)),
        "split_half_reliability": rel_summary,
        "empirical_spearman_with_non_temporal_wake_fraction": corr_vs_wake_frac,
    }


def summarize_hourly_matched_cadence_and_continuity(
    hours_df: pd.DataFrame,
    *,
    min_bin_minutes: int = 30,
    active_cadence_min_spm: float = 6.0,
    matched_cadence_tol_spm: float = 3.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Vectorized extraction of diurnal matched-cadence cardiac cost, HR-cadence slope, active-hour
    continuity, and split-half (``half=1`` vs ``half=2``) reliability + pre-index drift from ``.hours.parquet``."""
    req = {
        "row", "half", "is_weekend", "hour",
        "stepsday_steps_mean", "stepsday_active_frac", "stepsday_minutes",
        "hr10h_hr_mean", "hr10h_hr_min", "hr10h_minutes",
    }
    if hours_df is None or hours_df.empty or not (req <= set(hours_df.columns)):
        return pd.DataFrame(), {"evaluable": False, "reason": "required_hourstore_columns_absent"}

    use_cols = [*sorted(req)] + (["stepsday_steps_sd"] if "stepsday_steps_sd" in hours_df.columns else [])
    h = hours_df[use_cols].apply(pd.to_numeric, errors="coerce").dropna(
        subset=["row", "half", "is_weekend", "hour", "stepsday_steps_mean", "stepsday_active_frac", "hr10h_hr_mean"]
    ).copy()
    h = h.loc[(h["hr10h_minutes"] >= int(min_bin_minutes)) & (h["stepsday_minutes"] >= int(min_bin_minutes))].copy()
    if h.empty:
        return pd.DataFrame(), {"evaluable": False, "reason": "no_eligible_hour_bins"}

    h["row"] = h["row"].astype(int)
    h["half"] = h["half"].astype(int)
    h["is_weekend"] = h["is_weekend"].astype(int)
    h["hour"] = h["hour"].astype(int)

    # Quiet daytime baseline HR per (row, half): daytime hours 8..21 with low steps, fallback to 20th pct of hr10h_hr_min
    quiet_bins = h.loc[(h["hour"].between(8, 21)) & (h["stepsday_steps_mean"] <= 2.5) & (h["stepsday_active_frac"] <= 0.15)]
    quiet_rh = quiet_bins.groupby(["row", "half"], as_index=False).agg(quiet_day_hr=("hr10h_hr_mean", "median"))
    fallback_rh = h.groupby(["row", "half"], as_index=False).agg(fallback_min_hr=("hr10h_hr_min", "median"))
    base_rh = fallback_rh.merge(quiet_rh, on=["row", "half"], how="left")
    base_rh["base_quiet_hr"] = base_rh["quiet_day_hr"].fillna(base_rh["fallback_min_hr"] + 4.0)

    h = h.merge(base_rh[["row", "half", "base_quiet_hr"]], on=["row", "half"], how="left")
    h["bin_hr_cost_above_quiet"] = h["hr10h_hr_mean"] - h["base_quiet_hr"]

    # Active diurnal bins (hours 7..21 with >= active_cadence_min_spm)
    act = h.loc[h["hour"].between(7, 21) & (h["stepsday_steps_mean"] >= float(active_cadence_min_spm))].copy()
    if act.empty:
        return pd.DataFrame(), {"evaluable": False, "reason": "no_active_diurnal_bins"}

    # Step-weighted active-hour continuity: people with sustained active hours have high active_frac during high-step hours
    act["step_wt_active_frac"] = act["stepsday_steps_mean"] * act["stepsday_active_frac"]
    if "stepsday_steps_sd" in act.columns:
        act["within_hour_step_cv"] = act["stepsday_steps_sd"] / np.maximum(act["stepsday_steps_mean"], 1.0)
    else:
        act["within_hour_step_cv"] = np.nan

    rh_act = (
        act.groupby(["row", "half"], as_index=False)
        .agg(
            n_active_bins=("bin_hr_cost_above_quiet", "size"),
            active_hr_cost_mean=("bin_hr_cost_above_quiet", "mean"),
            active_steps_mean=("stepsday_steps_mean", "mean"),
            step_wt_num=("step_wt_active_frac", "sum"),
            step_wt_den=("stepsday_steps_mean", "sum"),
            within_hour_step_cv=("within_hour_step_cv", "mean"),
        )
    )
    rh_act["hourly_active_continuity"] = rh_act["step_wt_num"] / np.maximum(rh_act["step_wt_den"], 1e-6)

    # Vectorized exact diurnal-bin matching across half=1 and half=2 on (row, is_weekend, hour) + cadence proximity!
    a1 = act.loc[act["half"] == 1, ["row", "is_weekend", "hour", "stepsday_steps_mean", "bin_hr_cost_above_quiet", "hr10h_hr_mean", "stepsday_active_frac"]].rename(
        columns={
            "stepsday_steps_mean": "cad_h1",
            "bin_hr_cost_above_quiet": "cost_h1",
            "hr10h_hr_mean": "hr_h1",
            "stepsday_active_frac": "afrac_h1",
        }
    )
    a2 = act.loc[act["half"] == 2, ["row", "is_weekend", "hour", "stepsday_steps_mean", "bin_hr_cost_above_quiet", "hr10h_hr_mean", "stepsday_active_frac"]].rename(
        columns={
            "stepsday_steps_mean": "cad_h2",
            "bin_hr_cost_above_quiet": "cost_h2",
            "hr10h_hr_mean": "hr_h2",
            "stepsday_active_frac": "afrac_h2",
        }
    )
    matched_bins = a1.merge(a2, on=["row", "is_weekend", "hour"], how="inner")
    matched_bins = matched_bins.loc[(matched_bins["cad_h2"] - matched_bins["cad_h1"]).abs() <= float(matched_cadence_tol_spm)].copy()

    if not matched_bins.empty:
        matched_bins["delta_cost_h2_minus_h1"] = matched_bins["cost_h2"] - matched_bins["cost_h1"]
        matched_bins["delta_afrac_h2_minus_h1"] = matched_bins["afrac_h2"] - matched_bins["afrac_h1"]
        matched_bins["mean_cost_both"] = 0.5 * (matched_bins["cost_h1"] + matched_bins["cost_h2"])
        m_person = (
            matched_bins.groupby("row", as_index=False)
            .agg(
                n_matched_diurnal_bins=("mean_cost_both", "size"),
                hours_matched_cadence_hr_cost_h1=("cost_h1", "median"),
                hours_matched_cadence_hr_cost_h2=("cost_h2", "median"),
                hours_matched_cadence_hr_cost=("mean_cost_both", "median"),
                hours_delta_matched_hr_cost_h2_minus_h1=("delta_cost_h2_minus_h1", "median"),
                hours_delta_active_continuity_h2_minus_h1=("delta_afrac_h2_minus_h1", "median"),
            )
        )
        m_person = m_person.loc[m_person["n_matched_diurnal_bins"] >= 3].reset_index(drop=True)
    else:
        m_person = pd.DataFrame(columns=[
            "row", "n_matched_diurnal_bins", "hours_matched_cadence_hr_cost_h1",
            "hours_matched_cadence_hr_cost_h2", "hours_matched_cadence_hr_cost",
            "hours_delta_matched_hr_cost_h2_minus_h1", "hours_delta_active_continuity_h2_minus_h1",
        ])

    person_overall = (
        rh_act.groupby("row", as_index=False)
        .agg(
            hours_active_continuity=("hourly_active_continuity", "mean"),
            hours_within_hour_step_burstiness_cv=("within_hour_step_cv", "mean"),
        )
    )
    out = person_overall.merge(m_person, on="row", how="left")

    # Split-half reliability on matched diurnal-bin HR cost & hourly active continuity
    r_cost, sb_cost, n_cost = (
        _spearman_brown_from_halves(
            m_person["hours_matched_cadence_hr_cost_h1"].to_numpy(float),
            m_person["hours_matched_cadence_hr_cost_h2"].to_numpy(float),
        )
        if len(m_person) >= 25 else (None, None, int(len(m_person)))
    )
    rh1 = rh_act.loc[(rh_act["half"] == 1) & (rh_act["n_active_bins"] >= 4)].set_index("row")
    rh2 = rh_act.loc[(rh_act["half"] == 2) & (rh_act["n_active_bins"] >= 4)].set_index("row")
    c_rh = rh1.index.intersection(rh2.index)
    r_cont, sb_cont, n_cont = (
        _spearman_brown_from_halves(
            rh1.loc[c_rh, "hourly_active_continuity"].to_numpy(float),
            rh2.loc[c_rh, "hourly_active_continuity"].to_numpy(float),
        )
        if len(c_rh) >= 25 else (None, None, int(len(c_rh)))
    )

    return out, {
        "evaluable": True,
        "n_evaluable_persons_overall": int(len(out)),
        "n_evaluable_matched_diurnal_persons": int(len(m_person)),
        "split_half_reliability": {
            "hours_matched_cadence_hr_cost": {
                "split_half_spearman": r_cost,
                "spearman_brown_reliability": sb_cost,
                "n_persons": n_cost,
            },
            "hours_active_continuity": {
                "split_half_spearman": r_cont,
                "spearman_brown_reliability": sb_cont,
                "n_persons": n_cont,
            },
        },
    }


def evaluate_paired_incremental_construct(
    df: pd.DataFrame,
    *,
    target: str,
    base_cols: list[str],
    candidate_cols: list[str],
    group_col: str | None = None,
    n_splits: int = 5,
    n_boot: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate paired out-of-fold incremental R2 and MAE of ``base_cols + candidate_cols`` over ``base_cols``
    on identical eligible rows, identical splits, and inner nested CV ({RidgeCV, HistGradientBoostingRegressor})."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold, KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    b_cols = [c for c in dict.fromkeys(base_cols) if c in df.columns and c != target]
    c_cols = [c for c in dict.fromkeys(candidate_cols) if c in df.columns and c != target and c not in b_cols]
    if not b_cols or not c_cols or target not in df.columns:
        return {"evaluable": False, "reason": "missing_base_or_candidate_columns"}

    work = df[[*([group_col] if group_col and group_col in df.columns else []), target, *b_cols, *c_cols]].apply(
        pd.to_numeric, errors="coerce"
    )
    # Require finite target AND at least one finite candidate column so comparisons share identical rows!
    cand_ok = work[c_cols].notna().all(axis=1)
    work = work.loc[work[target].notna() & cand_ok].reset_index(drop=True)
    n_rows = int(len(work))
    if group_col and group_col in work.columns:
        groups = work[group_col].astype(int).to_numpy()
        n_units = int(len(np.unique(groups)))
    else:
        groups = np.arange(n_rows, dtype=int)
        n_units = n_rows

    if n_rows < 80 or n_units < 40:
        return {"evaluable": False, "reason": f"insufficient_complete_rows_{n_rows}_units_{n_units}", "n_rows": n_rows, "n_units": n_units}

    y = work[target].to_numpy(dtype=float)
    n_outer = min(n_splits, n_units)
    outer_splits = (
        list(GroupKFold(n_splits=n_outer).split(work, y, groups))
        if (group_col and group_col in work.columns)
        else list(KFold(n_splits=n_outer, shuffle=True, random_state=seed).split(work, y))
    )

    def _fit_oof(cols_use: list[str]) -> np.ndarray:
        X = work[cols_use].to_numpy(dtype=float)
        oof = np.zeros(n_rows, dtype=float)
        for f_i, (tr, te) in enumerate(outer_splits):
            g_tr = groups[tr]
            n_in = min(3, len(np.unique(g_tr)))
            in_sp = (
                list(GroupKFold(n_splits=n_in).split(X[tr], y[tr], g_tr))
                if (group_col and group_col in work.columns)
                else list(KFold(n_splits=n_in, shuffle=True, random_state=seed + f_i).split(X[tr], y[tr]))
            )
            il = np.zeros(len(tr), dtype=float)
            ig = np.zeros(len(tr), dtype=float)
            use_es = len(tr) >= 180
            gb_it = 75 if len(tr) >= 150 else 45
            for itr, ival in in_sp:
                ml = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=(0.5, 5.0, 50.0, 250.0, 1000.0)))
                mg = make_pipeline(
                    SimpleImputer(strategy="median"),
                    HistGradientBoostingRegressor(
                        max_iter=gb_it, max_leaf_nodes=15, min_samples_leaf=20,
                        l2_regularization=2.0, early_stopping=use_es, n_iter_no_change=10, random_state=seed + f_i,
                    ),
                )
                ml.fit(X[tr][itr], y[tr][itr])
                mg.fit(X[tr][itr], y[tr][itr])
                il[ival] = ml.predict(X[tr][ival])
                ig[ival] = mg.predict(X[tr][ival])
            use_gb = float(np.mean((y[tr] - ig) ** 2)) < float(np.mean((y[tr] - il) ** 2))
            if use_gb:
                fm = make_pipeline(
                    SimpleImputer(strategy="median"),
                    HistGradientBoostingRegressor(
                        max_iter=gb_it, max_leaf_nodes=15, min_samples_leaf=20,
                        l2_regularization=2.0, early_stopping=use_es, n_iter_no_change=10, random_state=seed + f_i,
                    ),
                )
            else:
                fm = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=(0.5, 5.0, 50.0, 250.0, 1000.0)))
            fm.fit(X[tr], y[tr])
            oof[te] = fm.predict(X[te])
        return oof

    p_base = _fit_oof(b_cols)
    p_plus = _fit_oof([*b_cols, *c_cols])

    def _r2(yt: np.ndarray, yp: np.ndarray) -> float:
        sst = float(np.sum((yt - np.mean(yt)) ** 2))
        return 1.0 - float(np.sum((yt - yp) ** 2)) / sst if sst > 1e-12 else 0.0

    r2_base = _r2(y, p_base)
    r2_plus = _r2(y, p_plus)
    dr2 = r2_plus - r2_base
    dmae = float(np.mean(np.abs(y - p_base)) - np.mean(np.abs(y - p_plus)))

    uniq_g, inv_g = np.unique(groups, return_inverse=True)
    g_to_idx = [np.where(inv_g == k)[0] for k in range(len(uniq_g))]
    rng = np.random.default_rng(seed + 19)
    boots_dr2 = []
    for _ in range(n_boot):
        draw = rng.integers(0, len(uniq_g), len(uniq_g))
        idx = np.concatenate([g_to_idx[k] for k in draw])
        boots_dr2.append(_r2(y[idx], p_plus[idx]) - _r2(y[idx], p_base[idx]))
    ci_lo, ci_hi = float(np.percentile(boots_dr2, 2.5)), float(np.percentile(boots_dr2, 97.5))

    Z_imp = SimpleImputer(strategy="median").fit_transform(work[b_cols].to_numpy(dtype=float))
    lead_prho, lead_p, _ = partial_spearman(work[c_cols[0]].to_numpy(dtype=float), y, Z_imp)

    return {
        "evaluable": True,
        "target": target,
        "n_rows": n_rows,
        "n_units": n_units,
        "identical_sample_and_splits": True,
        "base_cols": b_cols,
        "candidate_cols": c_cols,
        "r2_base_nested": round(r2_base, 5),
        "r2_plus_candidate_nested": round(r2_plus, 5),
        "delta_r2": round(dr2, 5),
        "delta_r2_ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "delta_mae_improvement": round(dmae, 5),
        "lead_candidate_partial_rho": round(float(lead_prho), 4) if math.isfinite(lead_prho) else None,
        "lead_candidate_partial_p": float(lead_p) if math.isfinite(lead_p) else None,
        "incremental_value_confirmed": bool(dr2 > 0.0 and ci_lo > 0.0 and dmae > 0.0),
    }


def evaluate_2x2x2_volume_endurance_cardiac_cost(
    df: pd.DataFrame,
    *,
    target: str,
    volume_col: str,
    fragmentation_or_endurance_loss_col: str,
    cardiac_cost_col: str,
    covariate_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Test the 2x2x2 competing hypothesis table (Activity Volume: Preserved vs Reduced) x
    (Activity Endurance: Preserved vs Fragmented/Reduced) x (Matched Cardiac Cost: Stable/Low vs Elevated/Rising).

    Key scientific hypothesis under test:
    Does the subclinical strain regime ``(Volume Preserved, Endurance Reduced, Cardiac Cost Elevated)`` exhibit
    worse clinical outcomes than ``(Volume Preserved, Endurance Preserved, Cardiac Cost Low)`` after covariate
    adjustment?"""
    covs = [c for c in (covariate_cols or []) if c in df.columns and c not in (target, volume_col, fragmentation_or_endurance_loss_col, cardiac_cost_col)]
    req = [target, volume_col, fragmentation_or_endurance_loss_col, cardiac_cost_col]
    if any(c not in df.columns for c in req):
        return {"evaluable": False, "reason": "missing_volume_endurance_or_cost_column"}

    work = df[[*req, *covs]].apply(pd.to_numeric, errors="coerce").dropna(subset=req).reset_index(drop=True)
    if len(work) < 120:
        return {"evaluable": False, "reason": f"insufficient_complete_rows_{len(work)}", "n_rows": int(len(work))}

    y = work[target].to_numpy(dtype=float)
    if covs:
        from sklearn.impute import SimpleImputer

        Z = SimpleImputer(strategy="median").fit_transform(work[covs].to_numpy(dtype=float))
        Xd = np.column_stack([np.ones(len(y), dtype=float), Z])
        beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
        y_adj = y - (Xd @ beta) + float(np.mean(y))
    else:
        y_adj = y.copy()

    vol_hi = work[volume_col].to_numpy(dtype=float) >= float(work[volume_col].median())
    end_loss_hi = work[fragmentation_or_endurance_loss_col].to_numpy(dtype=float) >= float(work[fragmentation_or_endurance_loss_col].median())
    cost_hi = work[cardiac_cost_col].to_numpy(dtype=float) >= float(work[cardiac_cost_col].median())

    regime_defs = [
        ("preserved_vol__preserved_endurance__low_cost", vol_hi & (~end_loss_hi) & (~cost_hi), "Stable reference"),
        ("preserved_vol__reduced_endurance__elevated_cost", vol_hi & end_loss_hi & cost_hi, "Latent subclinical strain despite preserved volume"),
        ("preserved_vol__preserved_endurance__elevated_cost", vol_hi & (~end_loss_hi) & cost_hi, "Isolated cardiac cost elevation"),
        ("preserved_vol__reduced_endurance__low_cost", vol_hi & end_loss_hi & (~cost_hi), "Behavioral bout fragmentation without cardiac strain"),
        ("reduced_vol__preserved_endurance__low_cost", (~vol_hi) & (~end_loss_hi) & (~cost_hi), "Behavioral/environmental low volume"),
        ("reduced_vol__reduced_endurance__elevated_cost", (~vol_hi) & end_loss_hi & cost_hi, "Advanced functional decline"),
    ]

    ref_mask = regime_defs[0][1]
    ref_vals = y_adj[ref_mask]
    ref_mean = float(np.mean(ref_vals)) if ref_vals.size > 0 else math.nan

    from scipy import stats

    regimes_out: list[dict[str, Any]] = []
    for r_name, mask, interp in regime_defs:
        vals = y_adj[mask]
        n_cell = int(vals.size)
        if n_cell >= 25 and ref_vals.size >= 25 and r_name != regime_defs[0][0]:
            t_res = stats.ttest_ind(vals, ref_vals, equal_var=False)
            diff_vs_ref = float(np.mean(vals) - ref_mean)
            p_vs_ref = float(t_res.pvalue)
        else:
            diff_vs_ref = 0.0 if r_name == regime_defs[0][0] else None
            p_vs_ref = None
        regimes_out.append({
            "regime": r_name,
            "hypothesis_interpretation": interp,
            "n_participants": n_cell,
            "adjusted_outcome_mean": round(float(np.mean(vals)), 5) if n_cell >= 25 else None,
            "adjusted_diff_vs_stable_reference": round(diff_vs_ref, 5) if isinstance(diff_vs_ref, float) and math.isfinite(diff_vs_ref) else None,
            "welch_p_vs_stable_reference": p_vs_ref,
        })

    return {
        "evaluable": True,
        "target": target,
        "n_complete_participants": int(len(work)),
        "volume_col": volume_col,
        "endurance_loss_col": fragmentation_or_endurance_loss_col,
        "cardiac_cost_col": cardiac_cost_col,
        "adjusted_covariates": covs,
        "regimes": regimes_out,
    }
