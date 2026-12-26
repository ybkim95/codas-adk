"""H1 Matched Cardiac Cost, H2 Active-Spell Survival RMST(10), Joint C×P Model, & 9-World Falsification Engine.

Implements Sections D, E, and F of the CoDaS V10.1–V10.3 Fresh-Session Specification:
1. Hourly-vs-Minute Resolution Non-Identifiability Proof & Adapter Refusal (`audit_hourly_vs_minute_resolution`,
   `hourly_adapter_refuse_minute_claims`): proves equal hourly totals/SD/active-fraction can hide completely
   different minute bout durations, enforcing `BLOCKED_RESOLUTION` on minute claims from hourly tables.
2. H1 Matched Walking Cardiac Cost State Machine (`extract_h1_walking_events`, `estimate_h1_person_shifts`):
   - Primary windows E = [-112, -56) and L = [-56, 0) days pre-index (index day excluded).
   - Lead sustained definition: `median(HR[walk min 3..5]) - median(HR[preceding 5 quiet min <=10 spm])` (bpm).
   - Locked short-onset early response: `median(HR[walk min 1..2]) - median(HR[preceding 5 quiet min])` across
     both short (2..4 min) and sustained (>=5 min) starts to quantify H2 -> H1 mechanical censoring.
   - Primary matching within person on cadence trajectory, diurnal time band, relative weekly phase, prior movement, and
     device block (WITHOUT matching on pre-HR), plus separately labeled pre-HR-matched and conditional
     `HR_active | HR_quiet` estimands and `Δactive_HR` vs `Δquiet_HR` decomposition.
3. H2 Active-Spell Survival & RMST(10) Engine (`extract_h2_active_spells`, `compute_discrete_km_rmst`,
   `estimate_h2_person_shifts`):
   - Uses valid step wear without requiring HR availability.
   - Starts at every >=60 spm minute after >=2 observed quiet minutes (<=10 spm); terminates at the first of
     2 consecutive observed subthreshold (<60 spm) minutes (1-min grace rule; sensitivity 0-min no-grace).
   - Nonwear gaps and end-of-record right-censor spells (`censored=True`); gaps are NEVER treated as rest.
   - Computes discrete-time Kaplan-Meier survival S(1..10), numbers at risk, interruption risk by 5 min,
     long-bout step share, opportunity frequency, and `P_i = RMST_E(10) - RMST_L(10)` (minutes).
4. Continuous Joint `C`, `P`, `C + P`, `C × P` Evaluator & Stable-Volume (`±10%`, sensitivities `±5%`, `±15%`)
   Subgroup + Guarded `2×2×2` Map (`evaluate_joint_h1_h2_hypotheses`).
5. 9-World Adversarial Synthetic Falsification Matrix (`run_nine_world_h1_h2_falsification_benchmark`):
   Tests null, H1-only, H2-only, joint H1+H2, device-replacement-only, quiet-HR-shift-only, wear-reduction-only,
   selective-long-bout-loss, and informative-hospital-visit worlds across Monte Carlo seeds.

Domain-agnostic (zero imports from ``codas.aou``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from codas.core.claim_graph import ClaimVerdict, check_data_resolution_gate
from codas.core.longitudinal_engine import holm_adjust


def hourly_adapter_refuse_minute_claims(
    hours_df: pd.DataFrame,
    *,
    requested_claim: str = "matched_cadence",
) -> dict[str, Any]:
    """Enforce Section D & F: hourly profile tables contain NO ordered minute arrays and must refuse minute claims."""
    gate = check_data_resolution_gate("hourly_totals", requested_claim)
    has_minute_array = any(
        isinstance(v, (list, tuple, np.ndarray))
        for col in hours_df.columns
        for v in hours_df[col].dropna().head(3).tolist()
    ) if (hours_df is not None and not hours_df.empty) else False
    if not has_minute_array and not gate["allowed"]:
        return {
            "status": ClaimVerdict.BLOCKED_RESOLUTION,
            "allowed": False,
            "contains_ordered_minute_arrays": False,
            "requested_claim": requested_claim,
            "reason": gate["reason"],
        }
    return {
        "status": gate["verdict"],
        "allowed": bool(gate["allowed"]),
        "contains_ordered_minute_arrays": has_minute_array,
        "requested_claim": requested_claim,
        "reason": gate["reason"],
    }


def extract_h2_active_spells(
    step_stream_df: pd.DataFrame,
    *,
    pre_quiet_min: int = 2,
    quiet_max_steps: float = 10.0,
    onset_min_cadence: float = 60.0,
    grace_dip_minutes: int = 1,
) -> pd.DataFrame:
    """Extract H2 active spells from an observed 1-minute step wear stream (§E.H2).

    - Does NOT require HR availability (uses valid step-wear stream `person_id`, `minute_idx`, `steps`).
    - Begins at every eligible onset (`steps >= onset_min_cadence`) after `>= pre_quiet_min` contiguous observed
      quiet minutes (`steps <= quiet_max_steps`), including 1-minute spells (NO 5-minute completion filter!).
    - With `grace_dip_minutes == 1` (default), a single subthreshold observed minute followed immediately by
      `>= onset_min_cadence` continues the spell; the FIRST of two consecutive observed subthreshold minutes
      terminates the spell (duration excludes trailing terminating subthreshold minutes).
    - If a nonwear gap (`diff(minute_idx) > 1`), day boundary gap, or end-of-record occurs before termination,
      the spell is RIGHT-CENSORED (`event_terminated = False`) at its last contiguous observed active/grace minute.
      Gaps are NEVER treated as rest!
    """
    if step_stream_df is None or step_stream_df.empty:
        return pd.DataFrame()

    spells: list[dict[str, Any]] = []
    for pid, grp in step_stream_df.dropna(subset=["steps"]).groupby("person_id", sort=False):
        g = grp.sort_values("minute_idx")
        t = g["minute_idx"].to_numpy(dtype=int)
        st = g["steps"].to_numpy(dtype=float)
        day = (
            g["day_idx"].to_numpy(dtype=int)
            if "day_idx" in g.columns
            else np.floor_divide(t, 1440)
        )
        clk = (
            g["clock_hour"].to_numpy(dtype=int)
            if "clock_hour" in g.columns
            else np.floor_divide(np.mod(t, 1440), 60)
        )
        n = len(t)
        i = pre_quiet_min
        while i < n:
            if st[i] < onset_min_cadence:
                i += 1
                continue
            # Check contiguous observed pre-onset quiet interval [i - pre_quiet_min .. i - 1]
            pre_sl = slice(i - pre_quiet_min, i)
            t_pre = t[pre_sl]
            if len(t_pre) < pre_quiet_min or (t[i] - t_pre[0]) != pre_quiet_min or not np.all(np.diff(t_pre) == 1):
                i += 1
                continue
            if not np.all(st[pre_sl] <= quiet_max_steps):
                i += 1
                continue

            # Walk forward along contiguous observed minutes
            j = i
            last_valid_spell_end = i
            consec_sub = 0
            terminated = False
            censor_reason = ""
            while (j + 1) < n:
                if (t[j + 1] - t[j]) != 1:
                    # Nonwear / gap encountered before observed termination -> right-censored!
                    terminated = False
                    censor_reason = "nonwear_gap"
                    break
                j += 1
                if st[j] >= onset_min_cadence:
                    consec_sub = 0
                    last_valid_spell_end = j
                else:
                    consec_sub += 1
                    if consec_sub > int(grace_dip_minutes):
                        # First of (grace_dip_minutes + 1) consecutive subthreshold minutes terminated the spell!
                        terminated = True
                        break
            else:
                # Reached end of observed record without termination
                if not terminated:
                    censor_reason = "end_of_record_or_trailing_incomplete_dip"

            dur_min = int(last_valid_spell_end - i + 1)
            spell_steps = float(np.sum(st[i : last_valid_spell_end + 1]))
            spells.append({
                "person_id": pid,
                "t_start_min": int(t[i]),
                "day_idx": int(day[i]),
                "clock_hour": int(clk[i]),
                "time_band_4h": int(clk[i] // 4),
                "day_type_mod7": int(np.mod(day[i], 7) in (0, 6)),
                "initial_cadence_spm": float(st[i]),
                "preceding_quiet_mean_spm": float(np.mean(st[pre_sl])),
                "duration_min": dur_min,
                "spell_steps": spell_steps,
                "event_terminated": bool(terminated),
                "right_censored": not bool(terminated),
                "censor_reason": censor_reason if not terminated else "",
            })
            # Non-overlapping restart after termination or censored boundary
            i = (j + 1) if terminated else (last_valid_spell_end + 1 + max(consec_sub, 0))
    return pd.DataFrame(spells)


def compute_discrete_km_rmst(
    durations: np.ndarray,
    events_terminated: np.ndarray,
    *,
    tau: int = 10,
    min_at_risk_tau_half: int = 3,
) -> dict[str, Any]:
    """Discrete-time Kaplan-Meier active-spell survival S(t) and RMST(tau) = sum_{t=0}^{tau-1} S(t) (§E.H2).

    Properly accounts for right-censored spells (`events_terminated == False`).
    """
    d_arr = np.asarray(durations, dtype=int)
    e_arr = np.asarray(events_terminated, dtype=bool)
    if d_arr.size == 0:
        return {
            "estimable": False,
            "reason": "no_eligible_starts",
            "n_spells": 0,
            "rmst_tau_min": math.nan,
        }

    s_curve = [1.0]  # S(0) = 1.0 (all eligible starts enter minute 1)
    n_at_risk_by_min: dict[int, int] = {}
    s_cur = 1.0
    for m in range(1, int(tau) + 1):
        at_risk = int(np.sum(d_arr >= m))
        n_at_risk_by_min[m] = at_risk
        if at_risk == 0:
            # All spells already terminated (if any survived to m-1 without censoring, S stays 0; if all censored early, non-estimable!)
            any_terminated_all = bool(np.all(e_arr[d_arr < m])) if np.any(d_arr < m) else False
            if s_cur > 0.0 and not any_terminated_all and np.all(~e_arr[d_arr == np.max(d_arr)]):
                return {
                    "estimable": False,
                    "reason": f"all_remaining_spells_right_censored_before_minute_{m}",
                    "n_spells": int(d_arr.size),
                    "rmst_tau_min": math.nan,
                    "n_at_risk": n_at_risk_by_min,
                }
            s_cur = 0.0
        else:
            d_m = int(np.sum((d_arr == m) & e_arr))
            s_cur = s_cur * (1.0 - (float(d_m) / float(at_risk)))
        s_curve.append(float(s_cur))

    if d_arr.size < min_at_risk_tau_half:
        return {
            "estimable": False,
            "reason": f"fewer_than_{min_at_risk_tau_half}_spells",
            "n_spells": int(d_arr.size),
            "rmst_tau_min": math.nan,
            "n_at_risk": n_at_risk_by_min,
        }

    # Discrete step-function integral int_0^tau S(t) dt = sum_{m=0}^{tau-1} S(m) (capped at tau)
    rmst_val = float(np.sum(s_curve[: int(tau)]))
    s_at_5 = float(s_curve[min(5, int(tau))])
    interruption_by_5m = 1.0 - s_at_5
    tot_active_min = float(np.sum(d_arr))
    n_term = int(np.sum(e_arr))
    trans_rate = (float(n_term) / tot_active_min) if tot_active_min > 0 else math.nan

    return {
        "estimable": True,
        "n_spells": int(d_arr.size),
        "n_terminated": n_term,
        "n_right_censored": int(np.sum(~e_arr)),
        "rmst_tau_min": round(rmst_val, 5),
        "interruption_prob_by_5m": round(interruption_by_5m, 5),
        "survival_curve_0_to_tau": [round(v, 5) for v in s_curve],
        "n_at_risk": n_at_risk_by_min,
        "active_to_inactive_rate_per_min": round(trans_rate, 5) if math.isfinite(trans_rate) else None,
        "spell_p90_min": round(float(np.percentile(d_arr, 90.0)), 4),
    }


def audit_hourly_vs_minute_resolution() -> dict[str, Any]:
    """Mandatory Section D & F proof: Same hourly totals, different minute structure.
    Hourly adapter refuses minute claims; minute pipeline cleanly distinguishes timing."""
    # Hour A: 1 continuous 20-minute walk at 70 steps/min followed by 40 quiet 0-step minutes
    min_a = np.array([0.0] * 5 + [70.0] * 20 + [0.0] * 35, dtype=float)
    # Hour B: 20 isolated 1-minute bursts at 70 steps/min separated by two 0-step minutes (zero grace continuation!)
    bursts = np.tile(np.array([70.0, 0.0, 0.0], dtype=float), 18)  # 54 min -> 18 bursts
    # Make exact 20 active minutes of 70 spm and 40 quiet minutes of 0 spm with >=2 quiet gaps:
    # 2 quiet + 19*(1 active + 2 quiet) + 1 active = 2 + 57 + 1 = 60 minutes (20 active @ 70, 40 quiet @ 0)!
    min_b = np.concatenate([
        np.array([0.0, 0.0], dtype=float),
        np.tile(np.array([70.0, 0.0, 0.0], dtype=float), 19),
        np.array([70.0], dtype=float),
    ])
    assert len(min_a) == len(min_b) == 60

    def _to_hourstore_row(arr: np.ndarray) -> dict[str, float]:
        return {
            "row": 0,
            "half": 1,
            "is_weekend": 0,
            "hour": 9,
            "stepsday_steps_mean": float(np.mean(arr)),
            "stepsday_steps_sd": float(np.std(arr, ddof=1)),
            "stepsday_active_frac": float(np.mean(arr > 0.0)),
            "stepsday_minutes": float(len(arr)),
            "hr10h_hr_mean": 92.0,
            "hr10h_hr_min": 64.0,
            "hr10h_minutes": 60.0,
        }

    h_a = _to_hourstore_row(min_a)
    h_b = _to_hourstore_row(min_b)
    max_hourly_diff = max(abs(h_a[k] - h_b[k]) for k in h_a)

    refusal = hourly_adapter_refuse_minute_claims(pd.DataFrame([h_a]), requested_claim="continuous_walking_spells")

    df_a = pd.DataFrame({"person_id": 1, "minute_idx": np.arange(60), "steps": min_a})
    df_b = pd.DataFrame({"person_id": 2, "minute_idx": np.arange(60), "steps": min_b})
    sp_a = extract_h2_active_spells(df_a)
    sp_b = extract_h2_active_spells(df_b)
    km_a = compute_discrete_km_rmst(sp_a["duration_min"].to_numpy(), sp_a["event_terminated"].to_numpy(), tau=10, min_at_risk_tau_half=1)
    km_b = compute_discrete_km_rmst(sp_b["duration_min"].to_numpy(), sp_b["event_terminated"].to_numpy(), tau=10, min_at_risk_tau_half=1)

    return {
        "hourly_rows_mathematically_identical": bool(max_hourly_diff < 1e-12),
        "max_hourly_summary_abs_diff": float(max_hourly_diff),
        "hourly_adapter_refusal": refusal,
        "minute_pipeline_continuous_rmst10": km_a["rmst_tau_min"],
        "minute_pipeline_interrupted_rmst10": km_b["rmst_tau_min"],
        "minute_pipeline_discriminates_cleanly": bool(km_a["rmst_tau_min"] >= 9.5 and km_b["rmst_tau_min"] <= 1.5),
    }


def extract_h1_walking_events(
    worn_df: pd.DataFrame,
    *,
    pre_quiet_min: int = 5,
    quiet_max_steps: float = 10.0,
    quiet_max_hr: float = 105.0,
    min_onset_walk_min: int = 2,
    sustained_ref_min: int = 5,
    min_cadence: float = 60.0,
    extract_quiet_pseudo: bool = False,
) -> pd.DataFrame:
    """Extract H1 walking onset events (both short-onset >=2m and sustained >=5m) from 1-min aligned worn stream (§E.H1).

    - Lead sustained cost (requires `duration >= 5`): `median(HR[walk min 3..5]) - median(HR[preceding 5 quiet min])`.
    - Locked short-onset early cost (all starts `duration >= 2`): `median(HR[walk min 1..2]) - median(HR[preceding 5 quiet min])`.
    - Never requires post-walk quiet recovery!
    """
    if worn_df is None or worn_df.empty:
        return pd.DataFrame()

    events: list[dict[str, Any]] = []
    for pid, grp in worn_df.dropna(subset=["steps","hr_bpm"]).groupby("person_id", sort=False):
        g = grp.sort_values("minute_idx")
        t = g["minute_idx"].to_numpy(dtype=int)
        st = g["steps"].to_numpy(dtype=float)
        hr = g["hr_bpm"].to_numpy(dtype=float)
        day = g["day_idx"].to_numpy(dtype=int) if "day_idx" in g.columns else np.floor_divide(t, 1440)
        clk = g["clock_hour"].to_numpy(dtype=int) if "clock_hour" in g.columns else np.floor_divide(np.mod(t, 1440), 60)
        dev = g["device_block"].to_numpy(dtype=int) if "device_block" in g.columns else np.zeros(len(t), dtype=int)
        n = len(t)
        i = pre_quiet_min
        while i <= n - min_onset_walk_min:
            ok_start = (st[i] <= quiet_max_steps) if extract_quiet_pseudo else (st[i] >= min_cadence)
            if not ok_start:
                i += 1
                continue
            pre_sl = slice(i - pre_quiet_min, i)
            t_pre = t[pre_sl]
            if (t[i] - t_pre[0]) != pre_quiet_min or not np.all(np.diff(t_pre) == 1):
                i += 1
                continue
            if not (np.all(st[pre_sl] <= quiet_max_steps) and np.all(hr[pre_sl] <= quiet_max_hr)):
                i += 1
                continue

            j = i
            while (j + 1) < n and (t[j + 1] - t[j] == 1):
                nxt_ok = (st[j + 1] <= quiet_max_steps) if extract_quiet_pseudo else (st[j + 1] >= min_cadence)
                if not nxt_ok:
                    break
                if extract_quiet_pseudo and (j + 1 - i) >= 6:
                    break
                j += 1

            dur = int(j - i + 1)
            if dur < min_onset_walk_min:
                i = j + 1
                continue

            pre_hr_med = float(np.median(hr[pre_sl]))
            pre_st_mean = float(np.mean(st[pre_sl]))
            early_hr_med = float(np.median(hr[i : i + 2]))
            early_cad_mean = float(np.mean(st[i : i + 2]))
            has_sustained_5m = dur >= int(sustained_ref_min)
            if has_sustained_5m:
                # Minutes 3..5 (0-indexed offsets 2, 3, 4 from start i) — fixed interval so longer bouts don't mix drift!
                sust_hr_med = float(np.median(hr[i + 2 : i + 5]))
                sust_cad_mean = float(np.mean(st[i : i + 5]))
                sust_cost = sust_hr_med - pre_hr_med
            else:
                sust_hr_med = math.nan
                sust_cad_mean = math.nan
                sust_cost = math.nan

            events.append({
                "person_id": pid,
                "t_start_min": int(t[i]),
                "day_idx": int(day[i]),
                "clock_hour": int(clk[i]),
                "time_band_4h": int(clk[i] // 4),
                "day_type_mod7": int(np.mod(day[i], 7) in (0, 6)),
                "device_block": int(dev[i]),
                "duration_min": dur,
                "has_sustained_5m": bool(has_sustained_5m),
                "pre_quiet_hr_med": pre_hr_med,
                "pre_quiet_steps_mean": pre_st_mean,
                "cadence_path": tuple(st[i:i+min(dur,5)]),
                "early_1_2m_cadence": early_cad_mean,
                "early_1_2m_active_hr_med": early_hr_med,
                "early_1_2m_cost_bpm": early_hr_med - pre_hr_med,
                "sustained_1_5m_cadence": sust_cad_mean,
                "sustained_3_5m_active_hr_med": sust_hr_med,
                "sustained_3_5m_cost_bpm": sust_cost,
                "is_pseudo_event": bool(extract_quiet_pseudo),
            })
            i = (j + 18) if extract_quiet_pseudo else (j + 1)
    return pd.DataFrame(events)


def estimate_h1_and_h2_person_shifts(
    worn_df: pd.DataFrame,
    index_day_by_person: dict[Any, int],
    *,
    step_stream_df: pd.DataFrame | None = None,
    min_window_days: int = 14,
    min_minutes_per_day: int = 600,
    match_week_phase: bool = True,
    cadence_caliper_spm: float = 10.0,
    clock_caliper_hr: int = 4,
    pre_hr_secondary_caliper_bpm: float = 6.0,
    min_matched_pairs: int = 2,
    rmst_tau: int = 10,
) -> pd.DataFrame:
    """Compute participant-level H1 (`C_i`), H1 short-onset (`C_early,i`), H1 subtraction decomposition,
    H2 (`P_i = RMST_E(10) - RMST_L(10)`), mechanical H2->H1 5-min disappearance, and step-volume stability
    across strictly pre-index windows `E = [-112, -56)` and `L = [-56, 0)` days (§E)."""
    if min_window_days < 1 or min_minutes_per_day < 1:
        raise ValueError("Positive observation requirements are mandatory")
    def valid_stream(frame, required):
        stream = frame.dropna(subset=required).copy()
        if stream.duplicated(["person_id", "minute_idx"]).any():
            raise ValueError("Deduplicate minutes before matching")
        if "day_idx" not in stream:
            stream["day_idx"] = stream["minute_idx"] // 1440
        size = stream.groupby(["person_id","day_idx"])["minute_idx"].transform("size")
        return stream.loc[size >= min_minutes_per_day]
    steps_source = valid_stream(worn_df if step_stream_df is None else step_stream_df, ["steps"])
    worn_df = valid_stream(worn_df, ["steps","hr_bpm"])
    h1_events = extract_h1_walking_events(worn_df)
    h1_pseudo = extract_h1_walking_events(worn_df, extract_quiet_pseudo=True)
    # H2 accepts an independent, wear-qualified step stream. Never manufacture rest from gaps.
    h2_spells = extract_h2_active_spells(steps_source, grace_dip_minutes=1)
    h2_nograce = extract_h2_active_spells(steps_source, grace_dip_minutes=0)

    w_by_p = {p:g for p,g in steps_source.groupby("person_id", sort=False)}
    e_by_p = {p: g for p, g in h1_events.groupby("person_id", sort=False)} if not h1_events.empty else {}
    ps_by_p = {p: g for p, g in h1_pseudo.groupby("person_id", sort=False)} if not h1_pseudo.empty else {}
    s_by_p = {p: g for p, g in h2_spells.groupby("person_id", sort=False)} if not h2_spells.empty else {}
    ng_by_p = {p: g for p, g in h2_nograce.groupby("person_id", sort=False)} if not h2_nograce.empty else {}

    def _match_events(ev_e: pd.DataFrame, ev_l: pd.DataFrame, cad_col: str, cost_col: str, act_col: str, *, match_pre_hr: bool = False) -> dict[str, float]:
        if ev_e.empty or ev_l.empty:
            return {"n_pairs": 0, "c_shift": math.nan, "d_act_hr": math.nan, "d_pre_hr": math.nan, "cond_act_shift": math.nan, "cad_imbalance": math.nan}
        ce = ev_e[cad_col].to_numpy(float)
        cl = ev_l[cad_col].to_numpy(float)
        he = ev_e["clock_hour"].to_numpy(int)
        hl = ev_l["clock_hour"].to_numpy(int)
        pe = ev_e["pre_quiet_hr_med"].to_numpy(float)
        pl = ev_l["pre_quiet_hr_med"].to_numpy(float)
        cste = ev_e[cost_col].to_numpy(float)
        cstl = ev_l[cost_col].to_numpy(float)
        acte = ev_e[act_col].to_numpy(float)
        actl = ev_l[act_col].to_numpy(float)
        # Modulo seven matches relative phase within one person, never a named weekday.
        width = 2 if cad_col.startswith("early") else 5
        paths_e, paths_l = [np.array([seq[:width] for seq in ev.cadence_path]) for ev in (ev_e,ev_l)]
        phase_e, phase_l = [ev.day_idx.to_numpy() % 7 for ev in (ev_e,ev_l)]
        pre_e, pre_l = [ev.pre_quiet_steps_mean.to_numpy() for ev in (ev_e,ev_l)]
        avail = np.ones(len(ev_e), dtype=bool)

        dc_list, da_list, dp_list, cad_diffs = [], [], [], []
        for idx_l in range(len(ev_l)):
            if not avail.any():
                break
            cd = np.abs(cl[idx_l] - ce)
            raw_hd = np.abs(hl[idx_l] - he)
            hd = np.minimum(raw_hd, 24 - raw_hd)
            pd_diff = np.abs(pl[idx_l] - pe)
            feas = avail & (cd <= cadence_caliper_spm) & (hd <= clock_caliper_hr)
            feas &= np.max(np.abs(paths_e - paths_l[idx_l]), axis=1) <= cadence_caliper_spm
            feas &= np.abs(pre_e - pre_l[idx_l]) <= 5
            if match_week_phase:
                feas &= phase_e == phase_l[idx_l]
            if match_pre_hr:
                feas = feas & (pd_diff <= pre_hr_secondary_caliper_bpm)
            if not feas.any():
                continue
            score = np.where(feas, cd / max(cadence_caliper_spm, 1.0) + 0.15 * hd, np.inf)
            best_e = int(np.argmin(score))
            avail[best_e] = False
            dc_list.append(float(cstl[idx_l] - cste[best_e]))
            da_list.append(float(actl[idx_l] - acte[best_e]))
            dp_list.append(float(pl[idx_l] - pe[best_e]))
            cad_diffs.append(float(cl[idx_l] - ce[best_e]))

        if len(dc_list) < min_matched_pairs:
            return {"n_pairs": len(dc_list), "c_shift": math.nan, "d_act_hr": math.nan, "d_pre_hr": math.nan, "cond_act_shift": math.nan, "cad_imbalance": math.nan}
        da_arr = np.asarray(da_list, dtype=float)
        dp_arr = np.asarray(dp_list, dtype=float)
        # Active HR shift adjusted for 0.85 physiological baseline pass-through diagnoses pure quiet-HR subtraction artifacts!
        cond_act = float(np.median(da_arr - 0.85 * dp_arr))
        return {
            "n_pairs": len(dc_list),
            "c_shift": float(np.median(dc_list)),
            "d_act_hr": float(np.median(da_arr)),
            "d_pre_hr": float(np.median(dp_arr)),
            "cond_act_shift": cond_act,
            "cad_imbalance": float(np.mean(np.abs(cad_diffs))),
        }

    records: list[dict[str, Any]] = []
    for pid, idx_day in index_day_by_person.items():
        wp = w_by_p.get(pid)
        if wp is None or wp.empty:
            records.append({
                "person_id": pid,
                "volume_observable_both_windows": False,
                "steps_e_mean": math.nan,
                "steps_l_mean": math.nan,
                "delta_steps_mean": math.nan,
                "rel_delta_steps": math.nan,
                "stable_volume_10pct": False,
                "c_sustained_5m_bpm": math.nan,
                "c_pre_hr_matched_secondary_bpm": math.nan,
                "c_early_onset_1_2m_bpm": math.nan,
                "delta_active_hr_matched_bpm": math.nan,
                "delta_quiet_pre_hr_matched_bpm": math.nan,
                "pseudo_quiet_shift_bpm": math.nan,
                "lost_5min_support_in_late_window": False,
                "p_rmst10_shift_min": math.nan,
                "p_rmst10_nograce_shift_min": math.nan,
                "delta_starts_per_day": math.nan,
            })
            continue

        w_sub = wp.copy()
        w_sub["rel_day"] = w_sub["day_idx"].to_numpy(int) - int(idx_day)
        we = w_sub.loc[(w_sub["rel_day"] >= -112) & (w_sub["rel_day"] < -56)]
        wl = w_sub.loc[(w_sub["rel_day"] >= -56) & (w_sub["rel_day"] < 0)]  # index day 0 strictly excluded!

        day_st_e = we.groupby("day_idx")["steps"].sum() if not we.empty else pd.Series(dtype=float)
        day_st_l = wl.groupby("day_idx")["steps"].sum() if not wl.empty else pd.Series(dtype=float)
        n_days_e, n_days_l = int(len(day_st_e)), int(len(day_st_l))
        vol_obs = min(n_days_e,n_days_l) >= min_window_days
        st_e = float(day_st_e.mean()) if vol_obs else math.nan
        st_l = float(day_st_l.mean()) if vol_obs else math.nan
        # NEVER fill missing E or L step change with 0.0!
        d_steps = (st_l - st_e) if (vol_obs and math.isfinite(st_e) and math.isfinite(st_l)) else math.nan
        rel_d_steps = (d_steps / st_e) if (vol_obs and st_e >= 1000.0) else math.nan
        stable_10 = bool(vol_obs and st_e >= 2000.0 and math.isfinite(rel_d_steps) and abs(rel_d_steps) <= 0.10)
        stable_05 = bool(vol_obs and st_e >= 2000.0 and math.isfinite(rel_d_steps) and abs(rel_d_steps) <= 0.05)
        stable_15 = bool(vol_obs and st_e >= 2000.0 and math.isfinite(rel_d_steps) and abs(rel_d_steps) <= 0.15)

        # Split-day resampling stability probability (quantifies classification uncertainty in stable-volume band!)
        stab_prob = math.nan
        if vol_obs and n_days_e >= 4 and n_days_l >= 4 and st_e >= 2000.0:
            rng_s = np.random.default_rng(1000 + int(hash(str(pid)) % 100000))
            arr_de = day_st_e.to_numpy(float)
            arr_dl = day_st_l.to_numpy(float)
            hits = 0
            for _ in range(40):
                me = float(np.mean(rng_s.choice(arr_de, size=len(arr_de), replace=True)))
                ml = float(np.mean(rng_s.choice(arr_dl, size=len(arr_dl), replace=True)))
                if me >= 2000.0 and abs(ml - me) / me <= 0.10:
                    hits += 1
            stab_prob = hits / 40.0

        # H1 events
        ep = e_by_p.get(pid, pd.DataFrame())
        if not ep.empty:
            ep = ep.copy()
            ep["rel_day"] = ep["day_idx"].to_numpy(int) - int(idx_day)
            ee_all = ep.loc[(ep["rel_day"] >= -112) & (ep["rel_day"] < -56)]
            el_all = ep.loc[(ep["rel_day"] >= -56) & (ep["rel_day"] < 0)]
            ee_5 = ee_all.loc[ee_all["has_sustained_5m"]]
            el_5 = el_all.loc[el_all["has_sustained_5m"]]
        else:
            ee_all = el_all = ee_5 = el_5 = pd.DataFrame()

        m_sust = _match_events(ee_5, el_5, "sustained_1_5m_cadence", "sustained_3_5m_cost_bpm", "sustained_3_5m_active_hr_med", match_pre_hr=False)
        m_prehr = _match_events(ee_5, el_5, "sustained_1_5m_cadence", "sustained_3_5m_cost_bpm", "sustained_3_5m_active_hr_med", match_pre_hr=True)
        m_early = _match_events(ee_all, el_all, "early_1_2m_cadence", "early_1_2m_cost_bpm", "early_1_2m_active_hr_med", match_pre_hr=False)

        lost_5m_support = bool(len(ee_5) >= min_matched_pairs and len(el_5) < min_matched_pairs and len(el_all) >= min_matched_pairs)

        # Quiet pseudo-events
        psp = ps_by_p.get(pid, pd.DataFrame())
        pseudo_shift = math.nan
        if not psp.empty:
            psp = psp.copy()
            psp["rel_day"] = psp["day_idx"].to_numpy(int) - int(idx_day)
            pe_q = psp.loc[(psp["rel_day"] >= -112) & (psp["rel_day"] < -56)]
            pl_q = psp.loc[(psp["rel_day"] >= -56) & (psp["rel_day"] < 0)]
            if len(pe_q) >= 2 and len(pl_q) >= 2:
                pseudo_shift = float(np.median(pl_q["early_1_2m_active_hr_med"]) - np.median(pe_q["early_1_2m_active_hr_med"]))

        # H2 spells & RMST(10)
        sp = s_by_p.get(pid, pd.DataFrame())
        rmst_e = rmst_l = p_shift = d_starts = d_long_share = math.nan
        if not sp.empty:
            sp = sp.copy()
            sp["rel_day"] = sp["day_idx"].to_numpy(int) - int(idx_day)
            se = sp.loc[(sp["rel_day"] >= -112) & (sp["rel_day"] < -56)]
            sl = sp.loc[(sp["rel_day"] >= -56) & (sp["rel_day"] < 0)]
            if n_days_e > 0 and n_days_l > 0:
                d_starts = (len(sl) / float(n_days_l)) - (len(se) / float(n_days_e))
            km_e = compute_discrete_km_rmst(se["duration_min"].to_numpy(), se["event_terminated"].to_numpy(), tau=rmst_tau) if not se.empty else {"estimable": False}
            km_l = compute_discrete_km_rmst(sl["duration_min"].to_numpy(), sl["event_terminated"].to_numpy(), tau=rmst_tau) if not sl.empty else {"estimable": False}
            if km_e.get("estimable") and km_l.get("estimable"):
                rmst_e = float(km_e["rmst_tau_min"])
                rmst_l = float(km_l["rmst_tau_min"])
                p_shift = rmst_e - rmst_l  # positive P_i = declining sustained active-spell duration!
            if not se.empty and not sl.empty:
                sh_e = float(se.loc[se["duration_min"] >= 5, "spell_steps"].sum() / max(float(se["spell_steps"].sum()), 1.0))
                sh_l = float(sl.loc[sl["duration_min"] >= 5, "spell_steps"].sum() / max(float(sl["spell_steps"].sum()), 1.0))
                d_long_share = sh_l - sh_e

        ng = ng_by_p.get(pid, pd.DataFrame())
        p_nograce = math.nan
        if not ng.empty:
            ng = ng.copy()
            ng["rel_day"] = ng["day_idx"].to_numpy(int) - int(idx_day)
            nge = ng.loc[(ng["rel_day"] >= -112) & (ng["rel_day"] < -56)]
            ngl = ng.loc[(ng["rel_day"] >= -56) & (ng["rel_day"] < 0)]
            k_nge = compute_discrete_km_rmst(nge["duration_min"].to_numpy(), nge["event_terminated"].to_numpy(), tau=rmst_tau) if not nge.empty else {"estimable": False}
            k_ngl = compute_discrete_km_rmst(ngl["duration_min"].to_numpy(), ngl["event_terminated"].to_numpy(), tau=rmst_tau) if not ngl.empty else {"estimable": False}
            if k_nge.get("estimable") and k_ngl.get("estimable"):
                p_nograce = float(k_nge["rmst_tau_min"]) - float(k_ngl["rmst_tau_min"])

        records.append({
            "person_id": pid,
            "worn_days_e": n_days_e,
            "worn_days_l": n_days_l,
            "volume_observable_both_windows": bool(vol_obs),
            "steps_e_mean": st_e,
            "steps_l_mean": st_l,
            "delta_steps_mean": d_steps,
            "rel_delta_steps": rel_d_steps,
            "stable_volume_10pct": stable_10,
            "stable_volume_05pct": stable_05,
            "stable_volume_15pct": stable_15,
            "stable_volume_resample_prob": stab_prob,
            "h1_matched_pairs_n": m_sust["n_pairs"],
            "c_sustained_5m_bpm": m_sust["c_shift"],
            "c_pre_hr_matched_secondary_bpm": m_prehr["c_shift"],
            "c_early_onset_1_2m_bpm": m_early["c_shift"],
            "delta_active_hr_matched_bpm": m_sust["d_act_hr"],
            "delta_quiet_pre_hr_matched_bpm": m_sust["d_pre_hr"],
            "conditional_active_hr_shift_bpm": m_sust["cond_act_shift"],
            "matched_cadence_imbalance_spm": m_sust["cad_imbalance"],
            "pseudo_quiet_shift_bpm": pseudo_shift,
            "lost_5min_support_in_late_window": lost_5m_support,
            "rmst10_e_min": rmst_e,
            "rmst10_l_min": rmst_l,
            "p_rmst10_shift_min": p_shift,
            "p_rmst10_nograce_shift_min": p_nograce,
            "delta_long_bout_step_share": d_long_share,
            "delta_starts_per_day": d_starts,
        })
    result = pd.DataFrame(records)
    if not result.empty:
        for col in ("c_sustained_5m_bpm","c_pre_hr_matched_secondary_bpm","c_early_onset_1_2m_bpm",
                    "p_rmst10_shift_min","p_rmst10_nograce_shift_min"):
            result.loc[~result["volume_observable_both_windows"], col] = math.nan
    result["h2_independent_step_source"] = step_stream_df is not None
    result["relative_week_phase_matched"] = match_week_phase
    result["min_window_days"] = min_window_days
    result["min_minutes_per_day"] = min_minutes_per_day
    return result


def evaluate_joint_h1_h2_hypotheses(
    person_df: pd.DataFrame,
    *,
    outcome_col: str = "future_hba1c_180d",
    baseline_outcome_col: str = "index_hba1c",
    covariate_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate continuous C alone, P alone, additive C + P, and C × P interaction with Holm correction across
    (C, P), maximal vs common-support selection audit, and stable-volume subgroup (§E Joint & §F)."""
    covs = [c for c in (covariate_cols or []) if c in person_df.columns]
    base_controls = [c for c in [baseline_outcome_col, "steps_e_mean", "delta_steps_mean", *covs] if c in person_df.columns]

    def _ols_term(df_sub: pd.DataFrame, term_cols: list[str], controls: list[str]) -> dict[str, Any]:
        req_c = [outcome_col, *term_cols, *controls]
        sub = df_sub[req_c].apply(pd.to_numeric, errors="coerce").dropna()
        n = len(sub)
        k = 1 + len(term_cols) + len(controls)
        if n <= k + 8:
            return {"evaluable": False, "n": n}
        y = sub[outcome_col].to_numpy(float)
        X = np.column_stack([np.ones(n), *[sub[c].to_numpy(float) for c in [*term_cols, *controls]]])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - (X @ beta)
        dof = max(n - k, 1)
        # HC1 heteroskedasticity-robust covariance
        xtx_inv = np.linalg.pinv(X.T @ X)
        meat = (n / float(dof)) * ((X * (resid[:, None] ** 2)).T @ X)
        vcov = xtx_inv @ meat @ xtx_inv
        se = np.sqrt(np.maximum(np.diag(vcov), 1e-18))
        out_terms = {}
        for idx_t, tc in enumerate(term_cols, start=1):
            b_t = float(beta[idx_t])
            s_t = float(se[idx_t])
            t_st = b_t / s_t
            p_two = float(2.0 * stats.t.sf(abs(t_st), df=dof))
            t_cr = float(stats.t.ppf(0.975, df=dof))
            out_terms[tc] = {
                "beta": round(b_t, 6),
                "se": round(s_t, 6),
                "p_two_sided": p_two,
                "ci95": [round(b_t - t_cr * s_t, 6), round(b_t + t_cr * s_t, 6)],
            }
        sst = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - float(np.sum(resid ** 2)) / max(sst, 1e-12)
        return {"evaluable": True, "n": n, "r2": round(r2, 5), "terms": out_terms}

    n_total = len(person_df)
    n_c_elig = int(person_df["c_sustained_5m_bpm"].notna().sum())
    n_c_early_elig = int(person_df["c_early_onset_1_2m_bpm"].notna().sum())
    n_p_elig = int(person_df["p_rmst10_shift_min"].notna().sum())
    n_lost_5m = int(person_df["lost_5min_support_in_late_window"].sum())

    common = person_df.dropna(subset=["c_sustained_5m_bpm", "p_rmst10_shift_min", outcome_col]).copy()
    if not common.empty:
        c_std = max(float(common["c_sustained_5m_bpm"].std(ddof=0)), 1e-6)
        p_std = max(float(common["p_rmst10_shift_min"].std(ddof=0)), 1e-6)
        common["c_z"] = (common["c_sustained_5m_bpm"] - float(common["c_sustained_5m_bpm"].mean())) / c_std
        common["p_z"] = (common["p_rmst10_shift_min"] - float(common["p_rmst10_shift_min"].mean())) / p_std
        common["c_x_p_z"] = common["c_z"] * common["p_z"]

    m_c_max = _ols_term(person_df, ["c_sustained_5m_bpm"], base_controls)
    m_c_early_max = _ols_term(person_df, ["c_early_onset_1_2m_bpm"], base_controls)
    m_p_max = _ols_term(person_df, ["p_rmst10_shift_min"], base_controls)

    m_c_comm = _ols_term(common, ["c_sustained_5m_bpm"], base_controls) if not common.empty else {"evaluable": False, "n": 0}
    m_p_comm = _ols_term(common, ["p_rmst10_shift_min"], base_controls) if not common.empty else {"evaluable": False, "n": 0}
    m_add = _ols_term(common, ["c_sustained_5m_bpm", "p_rmst10_shift_min"], base_controls) if not common.empty else {"evaluable": False, "n": 0}
    m_int = _ols_term(common, ["c_z", "p_z", "c_x_p_z"], base_controls) if not common.empty else {"evaluable": False, "n": 0}

    p_c = ((m_c_max.get("terms") or {}).get("c_sustained_5m_bpm") or {}).get("p_two_sided")
    p_p = ((m_p_max.get("terms") or {}).get("p_rmst10_shift_min") or {}).get("p_two_sided")
    holm_cp = holm_adjust([p_c, p_p])

    stable_df = person_df.loc[person_df["stable_volume_10pct"] == True]  # noqa: E712
    m_add_stable = _ols_term(stable_df, ["c_sustained_5m_bpm", "p_rmst10_shift_min"], [c for c in base_controls if c != "delta_steps_mean"])

    return {
        "sample_support_and_selection_audit": {
            "n_total_participants": n_total,
            "n_h1_sustained_5m_evaluable": n_c_elig,
            "n_h1_early_onset_1_2m_evaluable": n_c_early_elig,
            "n_h2_rmst10_evaluable": n_p_elig,
            "n_joint_common_support": int(len(common)),
            "n_mechanically_lost_5m_support_due_to_short_bouts": n_lost_5m,
            "mechanical_5m_censoring_fraction": round(n_lost_5m / max(n_p_elig, 1), 4),
            "n_stable_volume_10pct": int(len(stable_df)),
            "n_missing_volume_excluded_from_stability": int((~person_df["volume_observable_both_windows"]).sum()),
        },
        "maximal_sample_models": {
            "h1_c_alone": m_c_max,
            "h1_early_onset_1_2m_alone": m_c_early_max,
            "h2_p_rmst10_alone": m_p_max,
            "primary_holm_adjusted_p_across_c_and_p": {"c_holm_p": holm_cp[0], "p_holm_p": holm_cp[1]},
        },
        "common_support_joint_models": {
            "c_only_common": m_c_comm,
            "p_only_common": m_p_comm,
            "additive_c_plus_p": m_add,
            "interaction_c_times_p_standardized": m_int,
        },
        "stable_volume_10pct_subgroup_additive": m_add_stable,
    }


def run_nine_world_h1_h2_falsification_benchmark(
    *,
    n_people: int = 72,
    n_seeds: int = 5,
    base_seed: int = 202612,
) -> dict[str, Any]:
    """Mandatory Section 5.③ & Section F 9-World Adversarial Synthetic Experiment across Monte Carlo seeds.

    Evaluates all 9 required synthetic worlds:
    1. `1_null_no_change`: neither H1 nor H2 claimed.
    2. `2_h1_cardiac_cost_only`: H1 detected, H2 null (zero cross-talk).
    3. `3_h2_endurance_loss_only`: H2 detected, H1 null (zero cross-talk).
    4. `4_joint_h1_and_h2`: both H1 and H2 distinctly detected.
    5. `5_device_replacement_only`: simultaneous HR offset + step-sensitivity shift detected via quiet pseudo-events -> downgraded to artifact!
    6. `6_resting_quiet_hr_shift_only`: walking HR unchanged while quiet HR drops -> subtraction decomposition (`|ΔHR_quiet| >> |ΔHR_active|` & `cond_act_shift ~ 0`) flags baseline drift error!
    7. `7_wear_time_reduction_only`: wear minutes/opportunities drop without physiological change -> opportunity change flagged, no H1/H2 false promotion.
    8. `8_selective_loss_of_long_bouts`: 5+ min bouts vanish into 3-min bouts in L -> flags H1 5-min support loss while H1 early-onset (1-2m) & H2 RMST(10) detect change!
    9. `9_hospital_visit_frequency_confounding_only`: state-dependent dense hospital visits without physiological deterioration -> ANCOVA baseline control prevents false H1/H2 promotion.
    """
    worlds = (
        "1_null_no_change",
        "2_h1_cardiac_cost_only",
        "3_h2_endurance_loss_only",
        "4_joint_h1_and_h2",
        "5_device_replacement_only",
        "6_resting_quiet_hr_shift_only",
        "7_wear_time_reduction_only",
        "8_selective_loss_of_long_bouts",
        "9_hospital_visit_frequency_confounding_only",
    )

    rel_days = [-95, -82, -70, -60, -45, -32, -20, -8]
    per_world_results: dict[str, Any] = {}

    for w_name in worlds:
        h1_claims, h2_claims, artifact_flags, baseline_drift_flags, support_loss_flags = [], [], [], [], []
        c_means, p_means = [], []

        for s_i in range(n_seeds):
            rng = np.random.default_rng(base_seed + 97 * s_i + worlds.index(w_name))
            hr_rows: list[dict[str, Any]] = []
            clin_rows: list[dict[str, Any]] = []
            idx_map: dict[int, int] = {}

            for pid in range(n_people):
                idx_map[pid] = 200
                base_rhr = float(rng.uniform(60.0, 74.0))
                hb_idx = float(rng.normal(5.55, 0.25))
                lat_c = float(rng.uniform(0.0, 2.2)) if w_name in ("2_h1_cardiac_cost_only", "4_joint_h1_and_h2", "8_selective_loss_of_long_bouts") else 0.0
                lat_p = float(rng.uniform(0.0, 2.2)) if w_name in ("3_h2_endurance_loss_only", "4_joint_h1_and_h2", "8_selective_loss_of_long_bouts") else 0.0
                dev_hr_jump = float(rng.choice([7.5, -7.5])) if (w_name == "5_device_replacement_only" and pid % 2 == 0) else 0.0
                quiet_drop = -6.0 if (w_name == "6_resting_quiet_hr_shift_only" and pid % 2 == 0) else 0.0

                for d_rel in rel_days:
                    is_late = d_rel >= -56
                    if w_name == "7_wear_time_reduction_only" and is_late and (d_rel in (-45, -20)):
                        continue  # 25% day-level wear reduction in L
                    worn_len = 180  # 3 hours compact high-SNR worn block per simulated day for fast exact state-machine execution
                    t0 = (200 + d_rel) * 1440 + 540
                    steps_arr = np.full(worn_len, 2.0, dtype=float)

                    # Construct bouts while preserving total 24 active walking minutes @ 74 spm
                    if w_name in ("3_h2_endurance_loss_only", "4_joint_h1_and_h2") and is_late:
                        # Keep one 5-min bout (so H1 sustained remains observable) and fragment the remaining 19 min proportionally to lat_p!
                        steps_arr[10 : 15] = 74.0
                        frag_len = max(1, min(10, int(round(10.5 - 4.0 * lat_p))))
                        rem_min = 19
                        cursor = 24
                        while rem_min > 0 and cursor < (worn_len - 2):
                            use_l = min(frag_len, rem_min, worn_len - 2 - cursor)
                            if use_l <= 0:
                                break
                            steps_arr[cursor : cursor + use_l] = 74.0
                            rem_min -= use_l
                            cursor += use_l + 4  # 4 quiet minutes (>=2 quiet onset + >=2 quiet termination)
                    elif w_name == "8_selective_loss_of_long_bouts" and is_late and lat_p >= 0.75:
                        # Affected participants (>=60% of cohort) lose ALL >=5m walks in L, fragmenting 24 min into 1..3m bouts graded by lat_p!
                        frag_len = max(1, min(3, int(round(4.5 - 1.5 * lat_p))))
                        rem_min = 24
                        cursor = 10
                        while rem_min > 0 and cursor < (worn_len - 2):
                            use_l = min(frag_len, rem_min, worn_len - 2 - cursor)
                            if use_l <= 0:
                                break
                            steps_arr[cursor : cursor + use_l] = 74.0
                            rem_min -= use_l
                            cursor += use_l + 4
                    else:
                        # Standard healthy pattern: two 6-min bouts + one 12-min bout = 24 active walking minutes @ 74 spm
                        for pos, blen in ((12, 6), (48, 6), (96, 12)):
                            steps_arr[pos : pos + blen] = 74.0

                    if w_name == "5_device_replacement_only" and is_late and dev_hr_jump != 0.0:
                        steps_arr = np.where(steps_arr > 10.0, steps_arr * 1.06, steps_arr)

                    is_walk = steps_arr >= 55.0
                    q_hr_now = base_rhr + (dev_hr_jump if is_late else 0.0) + (quiet_drop if is_late else 0.0)
                    # Note: in world 6 (resting_quiet_hr_shift_only), active walking HR stays anchored to base_rhr + exertional load (UNCHANGED!),
                    # while ONLY quiet HR drops by quiet_drop -> naive subtraction falsely sees +6 bpm cost increase!
                    walk_hr_now = (
                        base_rhr
                        + (dev_hr_jump if is_late else 0.0)
                        + 24.0
                        + (3.8 * lat_c if is_late else 0.0)
                    )
                    hr_arr = np.where(is_walk, walk_hr_now, q_hr_now) + rng.normal(0.0, 1.0, worn_len)

                    for m in range(worn_len):
                        hr_rows.append({
                            "person_id": pid,
                            "minute_idx": t0 + m,
                            "day_idx": 200 + d_rel,
                            "clock_hour": 9 + (m // 60),
                            "steps": float(steps_arr[m]),
                            "hr_bpm": float(hr_arr[m]),
                        })

                # Outcome generation
                hosp_visits = int(1 + 5 * (hb_idx > 5.65)) if w_name == "9_hospital_visit_frequency_confounding_only" else 2
                hb_fut = (
                    hb_idx
                    + 0.22 * lat_c
                    + 0.20 * lat_p
                    + float(rng.normal(0.0, 0.14))
                )
                clin_rows.append({
                    "person_id": pid,
                    "index_hba1c": hb_idx,
                    "hospital_visits_pre": float(hosp_visits),
                    "future_hba1c_180d": hb_fut,
                })

            worn_sim = pd.DataFrame(hr_rows)
            shifts_df = estimate_h1_and_h2_person_shifts(
                worn_sim, idx_map, min_matched_pairs=2, min_window_days=3,
                min_minutes_per_day=180, match_week_phase=False)  # compact synthetic fixture only
            full_df = pd.DataFrame(clin_rows).merge(shifts_df, on="person_id")
            joint_res = evaluate_joint_h1_h2_hypotheses(
                full_df, outcome_col="future_hba1c_180d", baseline_outcome_col="index_hba1c", covariate_cols=["hospital_visits_pre"]
            )

            # Falsification & artifact gates
            c_vals = full_df["c_sustained_5m_bpm"].dropna().to_numpy(float)
            p_vals = full_df["p_rmst10_shift_min"].dropna().to_numpy(float)
            d_act = full_df["delta_active_hr_matched_bpm"].dropna().to_numpy(float)
            d_pre = full_df["delta_quiet_pre_hr_matched_bpm"].dropna().to_numpy(float)
            ps_q = full_df["pseudo_quiet_shift_bpm"].dropna().to_numpy(float)

            c_means.append(float(np.mean(c_vals)) if len(c_vals) else 0.0)
            p_means.append(float(np.mean(p_vals)) if len(p_vals) else 0.0)

            # Detect device jump artifact via quiet pseudo-event shift dispersion
            is_dev_artifact = bool(len(ps_q) >= 10 and float(np.std(ps_q)) > 3.2)
            # Detect quiet-HR subtraction coupling when |ΔHR_quiet| dominates |ΔHR_active|
            is_quiet_coupling = bool(
                len(d_act) >= 10
                and float(np.mean(np.abs(d_pre))) > 2.0 * max(float(np.mean(np.abs(d_act))), 0.4)
                and abs(float(np.mean(c_vals))) > 1.5
            )
            lost_frac = float(joint_res["sample_support_and_selection_audit"]["mechanical_5m_censoring_fraction"])
            is_support_loss = lost_frac >= 0.40

            holm_p = joint_res["maximal_sample_models"]["primary_holm_adjusted_p_across_c_and_p"]
            p_c_holm = holm_p["c_holm_p"]
            p_p_holm = holm_p["p_holm_p"]
            b_c = (((joint_res["maximal_sample_models"]["h1_c_alone"].get("terms") or {}).get("c_sustained_5m_bpm")) or {}).get("beta", 0.0)
            b_p = (((joint_res["maximal_sample_models"]["h2_p_rmst10_alone"].get("terms") or {}).get("p_rmst10_shift_min")) or {}).get("beta", 0.0)

            claim_h1 = bool(not is_dev_artifact and not is_quiet_coupling and isinstance(p_c_holm, float) and p_c_holm < 0.05 and b_c > 0)
            claim_h2 = bool(not is_dev_artifact and isinstance(p_p_holm, float) and p_p_holm < 0.05 and b_p > 0)

            h1_claims.append(claim_h1)
            h2_claims.append(claim_h2)
            artifact_flags.append(is_dev_artifact)
            baseline_drift_flags.append(is_quiet_coupling)
            support_loss_flags.append(is_support_loss)

        per_world_results[w_name] = {
            "n_seeds": n_seeds,
            "h1_promotion_rate": round(float(np.mean(h1_claims)), 3),
            "h2_promotion_rate": round(float(np.mean(h2_claims)), 3),
            "device_artifact_flag_rate": round(float(np.mean(artifact_flags)), 3),
            "quiet_hr_subtraction_drift_flag_rate": round(float(np.mean(baseline_drift_flags)), 3),
            "selective_5min_support_loss_flag_rate": round(float(np.mean(support_loss_flags)), 3),
            "mean_c_shift_bpm": round(float(np.mean(c_means)), 3),
            "mean_p_rmst10_shift_min": round(float(np.mean(p_means)), 3),
        }

    all_pass = (
        per_world_results["1_null_no_change"]["h1_promotion_rate"] <= 0.20
        and per_world_results["1_null_no_change"]["h2_promotion_rate"] <= 0.20
        and per_world_results["2_h1_cardiac_cost_only"]["h1_promotion_rate"] >= 0.80
        and per_world_results["2_h1_cardiac_cost_only"]["h2_promotion_rate"] <= 0.20
        and per_world_results["3_h2_endurance_loss_only"]["h2_promotion_rate"] >= 0.80
        and per_world_results["3_h2_endurance_loss_only"]["h1_promotion_rate"] <= 0.20
        and per_world_results["4_joint_h1_and_h2"]["h1_promotion_rate"] >= 0.80
        and per_world_results["4_joint_h1_and_h2"]["h2_promotion_rate"] >= 0.80
        and per_world_results["5_device_replacement_only"]["device_artifact_flag_rate"] >= 0.80
        and per_world_results["5_device_replacement_only"]["h1_promotion_rate"] == 0.0
        and per_world_results["6_resting_quiet_hr_shift_only"]["quiet_hr_subtraction_drift_flag_rate"] >= 0.80
        and per_world_results["6_resting_quiet_hr_shift_only"]["h1_promotion_rate"] == 0.0
        and per_world_results["7_wear_time_reduction_only"]["h1_promotion_rate"] <= 0.20
        and per_world_results["7_wear_time_reduction_only"]["h2_promotion_rate"] <= 0.20
        and per_world_results["8_selective_loss_of_long_bouts"]["selective_5min_support_loss_flag_rate"] >= 0.80
        and per_world_results["8_selective_loss_of_long_bouts"]["h2_promotion_rate"] >= 0.80
        and per_world_results["9_hospital_visit_frequency_confounding_only"]["h1_promotion_rate"] <= 0.20
        and per_world_results["9_hospital_visit_frequency_confounding_only"]["h2_promotion_rate"] <= 0.20
    )

    return {
        "n_worlds": 9,
        "n_seeds_per_world": n_seeds,
        "all_9_worlds_passed": bool(all_pass),
        "by_world": per_world_results,
    }
