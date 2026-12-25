"""V10-B Everyday Physiological Reserve & Post-Activity Cardiac Recovery Engine.

Treats repeated everyday physical micro-bouts (walking onsets, sustained ambulatory bouts, and stops)
and structured exercise tests as natural cardiorespiratory stress-recovery probes.

Computes 6 physiological reserve & recovery constructs (with zero ``codas.aou`` imports):
1. ``activity_conditioned_hr_cost``: HR required at a standardized physical load net of resting HR,
2. ``hr_response_gain``: Slope of HR rise per unit physical workload (chronotropic gain),
3. ``post_activity_recovery`` (``d2_recovery`` = HR_end - HR_rec_2m) AND ``end_hr_conditioned_recovery``
   (residualized against HR_end and resting HR to eliminate mathematical peak-load coupling),
4. ``response_recovery_asymmetry``: Asymmetry between exertional HR rise rate and post-bout recovery rate,
5. ``sustainable_activity_duration``: Mean / upper-quantile duration of sustained active bouts,
6. ``response_stability``: Consistency of cardiac response at matched physical workload.

Includes:
- ``downsample_to_minute_bins``: Collapses high-frequency (e.g. breath-by-breath CPET) streams to
  1-minute Fitbit resolution (with optional optical PPG low-pass lag simulation) to test whether
  physiological reserve signals survive 1-minute wearable time resolution.
- ``run_sensor_falsification_battery``: All 9 mandatory sensor-artifact & mathematical-coupling
  falsification experiments (pseudo-bout-end placebo, HR-load misalignment null, +-1-min boundary
  jitter, PPG smoothing lag, intensity-only invariance, hardware offset invariance, basal-HR shift
  invariance, wear-off vs true rest non-interpolation, and opportunity-censoring stability).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from codas.core.statistics import partial_spearman, safe_spearman


def downsample_to_minute_bins(
    stream: pd.DataFrame,
    *,
    id_col: str = "ID_test",
    time_sec_col: str = "time",
    load_col: str = "Speed",
    hr_col: str = "HR",
    extra_mean_cols: tuple[str, ...] = (),
    ppg_ema_alpha: float | None = None,
) -> pd.DataFrame:
    """Downsample a high-resolution (e.g. 1-5s breath-by-breath CPET) stream into non-overlapping
    1-minute wearable-resolution bins. Strictly avoids interpolating across missing minutes."""
    need = [id_col, time_sec_col, load_col, hr_col, *[c for c in extra_mean_cols if c in stream.columns]]
    df = stream[need].copy()
    for c in need[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=[id_col, time_sec_col, load_col, hr_col]).sort_values([id_col, time_sec_col])
    df["minute_bin"] = np.floor(df[time_sec_col].to_numpy(dtype=float) / 60.0).astype(int)

    agg_spec: dict[str, str] = {load_col: "mean", hr_col: "mean"}
    for c in extra_mean_cols:
        if c in df.columns:
            agg_spec[c] = "mean"

    out = df.groupby([id_col, "minute_bin"], as_index=False, sort=True).agg(agg_spec)
    out = out.rename(columns={"minute_bin": "time_min"})
    if ppg_ema_alpha is not None and 0.0 < float(ppg_ema_alpha) < 1.0:
        alpha = float(ppg_ema_alpha)
        out[hr_col] = out.groupby(id_col, sort=False)[hr_col].transform(
            lambda s: s.ewm(alpha=alpha, adjust=False).mean()
        )
    return out


def extract_free_living_bouts(
    minute_df: pd.DataFrame,
    *,
    time_col: str = "time_min",
    load_col: str = "steps",
    hr_col: str = "hr",
    quiet_thresh: float = 8.0,
    active_thresh: float = 40.0,
    pre_min: int = 5,
    min_bout_min: int = 5,
    post_min: int = 3,
) -> list[dict[str, Any]]:
    """Extract natural everyday physical micro-bouts satisfying the V10-B non-interpolated engineering protocol:
    - ``pre_min`` contiguous observed quiet minutes (``load <= quiet_thresh``),
    - ``>= min_bout_min`` contiguous observed active walking minutes (``load >= active_thresh``),
    - ``>= post_min`` contiguous observed post-activity recovery minutes (``load <= quiet_thresh``),
    with ZERO missing-minute interpolation across the bout-end boundary!
    """
    df = minute_df[[time_col, load_col, hr_col]].apply(pd.to_numeric, errors="coerce").dropna().sort_values(time_col)
    if len(df) < (pre_min + min_bout_min + post_min):
        return []

    t = df[time_col].to_numpy(dtype=int)
    load = df[load_col].to_numpy(dtype=float)
    hr = df[hr_col].to_numpy(dtype=float)
    n = len(df)

    bouts: list[dict[str, Any]] = []
    i = pre_min
    while i <= n - min_bout_min - post_min:
        # Check contiguous active run starting at index i
        if load[i] < active_thresh:
            i += 1
            continue
        # Verify pre-bout contiguous quiet window [i - pre_min, i - 1] with exact 1-minute spacing
        pre_slice = slice(i - pre_min, i)
        if (t[i] - t[i - pre_min] != pre_min) or np.any(np.diff(t[i - pre_min : i + 1]) != 1):
            i += 1
            continue
        if np.any(load[pre_slice] > quiet_thresh):
            i += 1
            continue

        # Advance j to end of contiguous active bout (strictly consecutive 1-minute steps)
        j = i
        while j + 1 < n and (t[j + 1] - t[j] == 1) and load[j + 1] >= active_thresh:
            j += 1
        bout_len = j - i + 1
        if bout_len < min_bout_min:
            i = j + 1
            continue

        # Verify post-bout contiguous recovery window [j + 1, j + post_min] with ZERO missing minutes (no wear-off!)
        if j + post_min >= n:
            break
        if np.any(np.diff(t[j : j + post_min + 1]) != 1):
            # Missing minute right at/after bout end (e.g. device taken off): strictly reject rather than interpolate!
            i = j + 1
            continue
        post_slice = slice(j + 1, j + post_min + 1)
        if np.any(load[post_slice] > quiet_thresh):
            i = j + 1
            continue

        hr_pre = float(np.mean(hr[pre_slice]))
        hr_end = float(hr[j])
        hr_rec_1m = float(hr[j + 1])
        hr_rec_2m = float(hr[j + 2]) if post_min >= 2 else math.nan
        hr_rec_3m = float(hr[j + 3]) if post_min >= 3 else math.nan
        mean_load = float(np.mean(load[i : j + 1]))
        peak_load = float(np.max(load[i : j + 1]))
        rise_rate = (hr_end - hr_pre) / float(bout_len)
        rec_rate_2m = (hr_end - hr_rec_2m) / 2.0 if math.isfinite(hr_rec_2m) else (hr_end - hr_rec_1m)

        bouts.append({
            "t_start": int(t[i]),
            "t_end": int(t[j]),
            "duration_min": int(bout_len),
            "mean_load": mean_load,
            "peak_load": peak_load,
            "hr_pre": hr_pre,
            "hr_mean_active": float(np.mean(hr[i : j + 1])),
            "hr_end": hr_end,
            "hr_rec_1m": hr_rec_1m,
            "hr_rec_2m": hr_rec_2m,
            "hr_rec_3m": hr_rec_3m,
            "d1_recovery": hr_end - hr_rec_1m,
            "d2_recovery": (hr_end - hr_rec_2m) if math.isfinite(hr_rec_2m) else math.nan,
            "d3_recovery": (hr_end - hr_rec_3m) if math.isfinite(hr_rec_3m) else math.nan,
            "rise_rate_bpm_per_min": rise_rate,
            "rec_rate_bpm_per_min": rec_rate_2m,
            "response_recovery_asymmetry": rise_rate - rec_rate_2m,
        })
        i = j + post_min + 1
    return bouts


def summarize_person_bouts(
    minute_df: pd.DataFrame,
    *,
    person_col: str = "person_id",
    time_col: str = "time_min",
    load_col: str = "steps",
    hr_col: str = "hr",
    ref_load: float = 70.0,
    quiet_thresh: float = 8.0,
    active_thresh: float = 40.0,
    pre_min: int = 5,
    min_bout_min: int = 5,
    post_min: int = 3,
    min_bouts: int = 2,
) -> pd.DataFrame:
    """Compute all 6 V10-B physiological reserve & recovery metrics per participant from minute-level streams,
    including cohort-wide ``end_hr_conditioned_recovery`` (residualized for ``hr_end`` and ``hr_pre``)."""
    rows: list[dict[str, Any]] = []
    for pid, g in minute_df.groupby(person_col, sort=True):
        bouts = extract_free_living_bouts(
            g, time_col=time_col, load_col=load_col, hr_col=hr_col,
            quiet_thresh=quiet_thresh, active_thresh=active_thresh,
            pre_min=pre_min, min_bout_min=min_bout_min, post_min=post_min,
        )
        if len(bouts) < int(min_bouts):
            continue
        bdf = pd.DataFrame(bouts)

        # Within-person active+quiet linear HR ~ load response curve for activity_conditioned_hr_cost & stability
        g_clean = g[[load_col, hr_col]].apply(pd.to_numeric, errors="coerce").dropna()
        lv = g_clean[load_col].to_numpy(dtype=float)
        hv = g_clean[hr_col].to_numpy(dtype=float)
        sxx = float(np.sum((lv - np.mean(lv)) ** 2))
        if sxx > 1e-6:
            gain = float(np.sum((lv - np.mean(lv)) * (hv - np.mean(hv))) / sxx)
            intercept = float(np.mean(hv) - gain * np.mean(lv))
            hr_at_ref = intercept + gain * float(ref_load)
            resid = hv - (intercept + gain * lv)
            mad_resid = float(1.4826 * np.median(np.abs(resid - np.median(resid))))
            stability = 1.0 / (1.0 + mad_resid)
        else:
            gain, hr_at_ref, stability = math.nan, math.nan, math.nan

        hr_pre_mean = float(bdf["hr_pre"].mean())
        rows.append({
            person_col: pid,
            "n_bouts": int(len(bdf)),
            "hr_pre_mean": hr_pre_mean,
            "hr_end_mean": float(bdf["hr_end"].mean()),
            "mean_bout_load": float(bdf["mean_load"].mean()),
            "activity_conditioned_hr_cost": (hr_at_ref - hr_pre_mean) if math.isfinite(hr_at_ref) else math.nan,
            "hr_response_gain": gain,
            "post_activity_recovery": float(bdf["d2_recovery"].mean()),
            "d1_recovery": float(bdf["d1_recovery"].mean()),
            "d3_recovery": float(bdf["d3_recovery"].mean()) if bdf["d3_recovery"].notna().any() else math.nan,
            "response_recovery_asymmetry": float(bdf["response_recovery_asymmetry"].mean()),
            "sustainable_activity_duration": float(bdf["duration_min"].quantile(0.90)),
            "response_stability": stability,
        })

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return attach_conditioned_recovery(out, d2_col="post_activity_recovery", hr_end_col="hr_end_mean", hr_pre_col="hr_pre_mean")


def attach_conditioned_recovery(
    df: pd.DataFrame,
    *,
    d2_col: str = "post_activity_recovery",
    hr_end_col: str = "hr_end_mean",
    hr_pre_col: str | None = "hr_pre_mean",
) -> pd.DataFrame:
    """Attach ``end_hr_conditioned_recovery``: OLS residual of ``d2_col`` conditioned on ``hr_end_col``
    (and ``hr_pre_col`` when available), breaking mathematical coupling between peak exertion level and recovery drop."""
    out = df.copy()
    cols = [d2_col, hr_end_col] + ([hr_pre_col] if (hr_pre_col and hr_pre_col in out.columns) else [])
    num = out[cols].apply(pd.to_numeric, errors="coerce")
    ok = num.notna().all(axis=1)
    out["end_hr_conditioned_recovery"] = np.nan
    if int(ok.sum()) < 12:
        return out
    y = num.loc[ok, d2_col].to_numpy(dtype=float)
    X_cols = [np.ones(int(ok.sum()), dtype=float), num.loc[ok, hr_end_col].to_numpy(dtype=float)]
    if hr_pre_col and hr_pre_col in num.columns:
        X_cols.append(num.loc[ok, hr_pre_col].to_numpy(dtype=float))
    X = np.column_stack(X_cols)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    out.loc[ok, "end_hr_conditioned_recovery"] = y - (X @ beta)
    return out


def score_exercise_test_stream(
    df: pd.DataFrame,
    *,
    id_col: str = "ID_test",
    time_col: str = "time",
    load_col: str = "Speed",
    hr_col: str = "HR",
    time_unit_sec: float = 1.0,
    ref_load: float = 8.0,
    end_jitter_sec: float = 0.0,
) -> pd.DataFrame:
    """Extract all 6 V10-B physiological reserve & post-exercise recovery constructs from continuous or
    1-minute downsampled treadmill exercise tests (e.g. Málaga CPET)."""
    rows: list[dict[str, Any]] = []
    for tid, g in df.groupby(id_col, sort=True):
        sub = g[[time_col, load_col, hr_col]].apply(pd.to_numeric, errors="coerce").dropna().sort_values(time_col)
        if len(sub) < 6:
            continue
        t_sec = sub[time_col].to_numpy(dtype=float) * float(time_unit_sec)
        sp = sub[load_col].to_numpy(dtype=float)
        hr = sub[hr_col].to_numpy(dtype=float)

        max_sp = float(np.max(sp))
        if max_sp <= float(np.min(sp)) + 0.5:
            continue
        # Peak exercise ends at the last timestamp within 0.25 units of max speed
        active_peak_idx = np.where(sp >= max_sp - 0.25)[0]
        end_idx = int(active_peak_idx[-1])
        t_end = float(t_sec[end_idx]) + float(end_jitter_sec)

        # Ramp phase: up to t_end
        ramp_mask = t_sec <= t_end
        if ramp_mask.sum() < 4:
            continue
        t_ramp, sp_ramp, hr_ramp = t_sec[ramp_mask], sp[ramp_mask], hr[ramp_mask]
        hr_init = float(np.mean(hr_ramp[: max(1, min(3, len(hr_ramp) // 4))]))
        hr_end = float(np.interp(t_end, t_sec, hr))

        sxx = float(np.sum((sp_ramp - np.mean(sp_ramp)) ** 2))
        if sxx <= 1e-6:
            continue
        gain = float(np.sum((sp_ramp - np.mean(sp_ramp)) * (hr_ramp - np.mean(hr_ramp))) / sxx)
        intercept = float(np.mean(hr_ramp) - gain * np.mean(sp_ramp))
        hr_at_ref = intercept + gain * float(ref_load)
        resid = hr_ramp - (intercept + gain * sp_ramp)
        mad_resid = float(1.4826 * np.median(np.abs(resid - np.median(resid))))

        # Recovery at +60s and +120s after t_end (strictly observed without extrapolating beyond t_sec.max())
        t_max = float(t_sec[-1])
        hr_rec_1m = float(np.interp(t_end + 60.0, t_sec, hr)) if t_max >= t_end + 55.0 else math.nan
        hr_rec_2m = float(np.interp(t_end + 120.0, t_sec, hr)) if t_max >= t_end + 110.0 else math.nan
        hr_rec_3m = float(np.interp(t_end + 180.0, t_sec, hr)) if t_max >= t_end + 165.0 else math.nan

        dur_min = max((t_end - float(t_ramp[0])) / 60.0, 0.5)
        rise_rate = (hr_end - hr_init) / dur_min
        d2 = (hr_end - hr_rec_2m) if math.isfinite(hr_rec_2m) else math.nan
        rec_rate = (d2 / 2.0) if math.isfinite(d2) else ((hr_end - hr_rec_1m) if math.isfinite(hr_rec_1m) else math.nan)

        rows.append({
            id_col: tid,
            "hr_pre_mean": hr_init,
            "hr_end_mean": hr_end,
            "peak_load": max_sp,
            "mean_active_load": float(np.mean(sp_ramp)),
            "activity_conditioned_hr_cost": hr_at_ref - hr_init,
            "hr_at_ref_load": hr_at_ref,
            "hr_response_gain": gain,
            "d1_recovery": (hr_end - hr_rec_1m) if math.isfinite(hr_rec_1m) else math.nan,
            "post_activity_recovery": d2,
            "d3_recovery": (hr_end - hr_rec_3m) if math.isfinite(hr_rec_3m) else math.nan,
            "response_recovery_asymmetry": (rise_rate - rec_rate) if math.isfinite(rec_rate) else math.nan,
            "sustainable_activity_duration": dur_min,
            "response_stability": 1.0 / (1.0 + mad_resid),
        })

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return attach_conditioned_recovery(out, d2_col="post_activity_recovery", hr_end_col="hr_end_mean", hr_pre_col="hr_pre_mean")


def run_sensor_falsification_battery(seed: int = 2026) -> dict[str, Any]:
    """Execute all 9 V10-B sensor-artifact & mathematical-coupling falsification experiments on a
    mechanistic ground-truth physiological ODE generator (first-order autonomic cardiac dynamics)."""
    rng = np.random.default_rng(seed)
    n_people = 120
    n_mins = 180

    # Planted individual latent physiology: true recovery tau_rec in [0.9, 3.8] min, gain in [0.35, 0.85] bpm/(step/min)
    true_tau = rng.uniform(0.9, 3.8, n_people)
    true_gain = rng.uniform(0.35, 0.85, n_people)
    basal_hr = rng.uniform(55.0, 78.0, n_people)

    def _simulate_cohort(
        *,
        taus: np.ndarray,
        gains: np.ndarray,
        basals: np.ndarray,
        bout_loads: np.ndarray | None = None,
        device_jump_bpm: float = 0.0,
        wear_off_after_bout: bool = False,
        censor_frac: float = 0.0,
    ) -> pd.DataFrame:
        recs = []
        bout_starts = [15, 50, 85, 120, 155]
        for p in range(len(taus)):
            steps = np.full(n_mins, 2.0, dtype=float)
            drop_mask = np.zeros(n_mins, dtype=bool)
            for b_idx, s0 in enumerate(bout_starts):
                if censor_frac > 0 and rng.random() < censor_frac and b_idx >= 1:
                    continue
                load_val = float(bout_loads[p]) if bout_loads is not None else float(rng.uniform(55.0, 95.0))
                steps[s0 : s0 + 7] = load_val + rng.normal(0.0, 3.0, 7)
                if wear_off_after_bout:
                    drop_mask[s0 + 7 : s0 + 10] = True
            # First-order cardiac ODE integrated at 5-second sub-steps, averaged into 1-minute wearable bins
            hr_min = np.zeros(n_mins, dtype=float)
            h_cur = float(basals[p])
            dt_min = 1.0 / 12.0
            for m in range(n_mins):
                acc = 0.0
                target_h = float(basals[p]) + float(gains[p]) * steps[m]
                tau_cur = 0.75 if target_h > h_cur else float(taus[p])
                alpha_sub = 1.0 - math.exp(-dt_min / max(tau_cur, 0.15))
                for _ in range(12):
                    h_cur = h_cur + alpha_sub * (target_h - h_cur)
                    acc += h_cur
                offset = float(device_jump_bpm) if m >= (n_mins // 2) else 0.0
                hr_min[m] = (acc / 12.0) + offset + float(rng.normal(0.0, 0.45))
            for m in range(n_mins):
                if drop_mask[m]:
                    continue
                recs.append({"person_id": p, "time_min": m, "steps": steps[m], "hr": hr_min[m]})
        return pd.DataFrame(recs)

    base_stream = _simulate_cohort(taus=true_tau, gains=true_gain, basals=basal_hr)
    base_scores = summarize_person_bouts(base_stream, min_bouts=2)
    merged = base_scores.merge(
        pd.DataFrame({"person_id": np.arange(n_people), "true_tau": true_tau, "true_gain": true_gain, "basal_hr": basal_hr}),
        on="person_id",
    )
    rho_tau, _, _ = safe_spearman(merged["end_hr_conditioned_recovery"], -merged["true_tau"])
    rho_gain, _, _ = safe_spearman(merged["hr_response_gain"], merged["true_gain"])

    # 1. Pseudo-bout-end placebo (steady ongoing active bout after 3-min onset warmup: t vs t+2 while walking continues -> drop ~ 0!)
    pseudo_drops = []
    for _, g in base_stream.groupby("person_id"):
        sp = g["steps"].to_numpy(float)
        hv = g["hr"].to_numpy(float)
        steady_idx = [
            m for m in range(3, len(sp) - 2)
            if np.all(sp[m - 3 : m + 3] >= 45.0)
        ]
        if steady_idx:
            arr_idx = np.asarray(steady_idx, dtype=int)
            pseudo_drops.append(float(np.mean(hv[arr_idx] - hv[arr_idx + 2])))
    pseudo_mean = float(np.mean(pseudo_drops)) if pseudo_drops else 0.0

    # 2. HR-step time-alignment shift (+15 min circular shift destroys recovery & gain)
    shifted_stream = base_stream.copy()
    shifted_stream["hr"] = shifted_stream.groupby("person_id")["hr"].transform(lambda s: np.roll(s.to_numpy(), 15))
    shifted_scores = summarize_person_bouts(shifted_stream, min_bouts=2)
    misaligned_d2 = float(shifted_scores["post_activity_recovery"].mean()) if not shifted_scores.empty else 0.0
    true_d2 = float(base_scores["post_activity_recovery"].mean())

    # 3. +-1 minute boundary jitter rank stability
    jitter_rows = []
    for pid, g in base_stream.groupby("person_id"):
        bouts = extract_free_living_bouts(g)
        hv = g.set_index("time_min")["hr"]
        vals = [float(hv.get(b["t_end"] - 1, np.nan) - hv.get(b["t_end"] + 1, np.nan)) for b in bouts]
        vals = [v for v in vals if math.isfinite(v)]
        if vals:
            jitter_rows.append({"person_id": pid, "jitter_d2": float(np.mean(vals))})
    jdf = base_scores.merge(pd.DataFrame(jitter_rows), on="person_id")
    rho_jitter, _, _ = safe_spearman(jdf["post_activity_recovery"], jdf["jitter_d2"])

    # 4. Optical PPG low-pass smoothing lag (EMA alpha=0.55)
    smooth_stream = base_stream.copy()
    smooth_stream["hr"] = smooth_stream.groupby("person_id")["hr"].transform(lambda s: s.ewm(alpha=0.55, adjust=False).mean())
    smooth_scores = summarize_person_bouts(smooth_stream, min_bouts=2).merge(
        pd.DataFrame({"person_id": np.arange(n_people), "true_tau": true_tau}), on="person_id"
    )
    rho_smooth_tau, _, _ = safe_spearman(smooth_scores["end_hr_conditioned_recovery"], -smooth_scores["true_tau"])

    # 5. Intensity-only variation with constant true tau_rec = 2.0 (proves HR_end-conditioning removes load confounding!)
    const_tau = np.full(n_people, 2.0)
    const_gain = np.full(n_people, 0.55)
    varying_loads = rng.uniform(45.0, 115.0, n_people)
    int_stream = _simulate_cohort(taus=const_tau, gains=const_gain, basals=basal_hr, bout_loads=varying_loads)
    int_scores = summarize_person_bouts(int_stream, min_bouts=2).merge(
        pd.DataFrame({"person_id": np.arange(n_people), "planted_load": varying_loads}), on="person_id"
    )
    rho_load_raw_d2, _, _ = safe_spearman(int_scores["post_activity_recovery"], int_scores["planted_load"])
    rho_load_cond_d2, _, _ = safe_spearman(int_scores["end_hr_conditioned_recovery"], int_scores["planted_load"])

    # 6. Hardware / device replacement step-offset (+8 bpm mid-stream)
    dev_stream = _simulate_cohort(taus=true_tau, gains=true_gain, basals=basal_hr, device_jump_bpm=8.0)
    dev_scores = summarize_person_bouts(dev_stream, min_bouts=2).merge(
        base_scores[["person_id", "post_activity_recovery"]], on="person_id", suffixes=("_dev", "_base")
    )
    rho_dev_invariance, _, _ = safe_spearman(dev_scores["post_activity_recovery_dev"], dev_scores["post_activity_recovery_base"])

    # 7. Basal resting HR shift invariance (varying basal HR across 50..90 bpm with constant tau=2.0, constant load=75)
    wide_basal = rng.uniform(50.0, 90.0, n_people)
    basal_stream = _simulate_cohort(
        taus=const_tau, gains=const_gain, basals=wide_basal, bout_loads=np.full(n_people, 75.0)
    )
    basal_scores = summarize_person_bouts(basal_stream, min_bouts=2)
    rho_basal_leak, _, _ = safe_spearman(basal_scores["end_hr_conditioned_recovery"], basal_scores["hr_pre_mean"])

    # 8. Wear-off vs true rest non-interpolation guard (device removed immediately after walking -> 0 false bouts!)
    wearoff_stream = _simulate_cohort(taus=true_tau[:25], gains=true_gain[:25], basals=basal_hr[:25], wear_off_after_bout=True)
    wearoff_scores = summarize_person_bouts(wearoff_stream, min_bouts=1)

    # 9. Activity opportunity censoring (50% fewer walking bouts -> still recovers latent tau via min_bouts>=2)
    cens_stream = _simulate_cohort(taus=true_tau, gains=true_gain, basals=basal_hr, censor_frac=0.50)
    cens_scores = summarize_person_bouts(cens_stream, min_bouts=2).merge(
        pd.DataFrame({"person_id": np.arange(n_people), "true_tau": true_tau}), on="person_id"
    )
    rho_cens_tau, _, _ = safe_spearman(cens_scores["end_hr_conditioned_recovery"], -cens_scores["true_tau"])

    checks = {
        "latent_physiology_recovery": {"rho_tau": round(rho_tau, 4), "rho_gain": round(rho_gain, 4),
                                       "status": "PASS" if (rho_tau > 0.75 and rho_gain > 0.85) else "FAIL"},
        "1_pseudo_bout_end_placebo": {"pseudo_d2_bpm": round(pseudo_mean, 3), "true_d2_bpm": round(true_d2, 3),
                                      "status": "PASS" if abs(pseudo_mean) < 2.5 else "FAIL"},
        "2_hr_step_misalignment_null": {"shifted_d2_bpm": round(misaligned_d2, 3), "true_d2_bpm": round(true_d2, 3),
                                        "status": "PASS" if abs(misaligned_d2) < 0.25 * abs(true_d2) else "FAIL"},
        "3_boundary_jitter_pm1m": {"rank_rho": round(rho_jitter, 4),
                                   "status": "PASS" if rho_jitter >= 0.70 else "FAIL"},
        "4_ppg_lowpass_smoothing_lag": {"smoothed_tau_rho": round(rho_smooth_tau, 4),
                                        "status": "PASS" if rho_smooth_tau >= 0.70 else "FAIL"},
        "5_intensity_only_invariance": {
            "naive_d2_load_rho": round(rho_load_raw_d2, 4),
            "conditioned_d2_load_rho": round(rho_load_cond_d2, 4),
            "status": "PASS" if abs(rho_load_cond_d2) < 0.20 else "FAIL",
        },
        "6_device_offset_invariance": {"rank_rho": round(rho_dev_invariance, 4),
                                       "status": "PASS" if rho_dev_invariance > 0.90 else "FAIL"},
        "7_basal_hr_shift_invariance": {"basal_hr_leak_rho": round(rho_basal_leak, 4),
                                        "status": "PASS" if abs(rho_basal_leak) < 0.15 else "FAIL"},
        "8_wear_off_non_interpolation": {"false_bouts_extracted": int(len(wearoff_scores)),
                                         "status": "PASS" if len(wearoff_scores) == 0 else "FAIL"},
        "9_opportunity_censoring_stability": {"censored_tau_rho": round(rho_cens_tau, 4),
                                              "status": "PASS" if rho_cens_tau >= 0.65 else "FAIL"},
    }
    all_passed = all(v["status"] == "PASS" for v in checks.values())
    return {"all_passed": all_passed, "checks": checks}


def evaluate_external_incremental_validity(
    df: pd.DataFrame,
    *,
    target_col: str,
    m1_cols: list[str],
    reserve_cols: list[str],
    group_col: str | None = None,
    n_splits: int = 5,
    n_boot: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """Participant-grouped out-of-fold benchmark comparing BOTH linear Ridge AND nonlinear GBDT M1 baselines
    against M2 (M1 + physiological reserve features) with cluster-bootstrap 95% CI on ΔR²."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold, KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    all_cols = list(dict.fromkeys([target_col, *m1_cols, *reserve_cols]))
    keep = [*all_cols, *([group_col] if group_col and group_col in df.columns and group_col not in all_cols else [])]
    clean = df[keep].copy()
    for c in all_cols:
        clean[c] = pd.to_numeric(clean[c], errors="coerce")
    clean = clean.dropna(subset=all_cols).reset_index(drop=True)
    if len(clean) < 60:
        return {"status": "INCONCLUSIVE", "reason": f"too few complete observations ({len(clean)})"}

    y = clean[target_col].to_numpy(dtype=float)
    X_m1 = clean[m1_cols].to_numpy(dtype=float)
    X_m2 = clean[list(dict.fromkeys([*m1_cols, *reserve_cols]))].to_numpy(dtype=float)
    groups = clean[group_col].to_numpy() if (group_col and group_col in clean.columns) else np.arange(len(clean))

    splitter = GroupKFold(n_splits=min(n_splits, len(np.unique(groups)))) if group_col else KFold(
        n_splits=n_splits, shuffle=True, random_state=seed
    )
    splits = list(splitter.split(X_m1, y, groups)) if group_col else list(splitter.split(X_m1, y))

    pred_m1_lin = np.zeros(len(y))
    pred_m1_gb = np.zeros(len(y))
    pred_m2_lin = np.zeros(len(y))
    pred_m2_gb = np.zeros(len(y))

    for tr, te in splits:
        m1_l = make_pipeline(StandardScaler(), RidgeCV(alphas=(0.1, 1.0, 10.0, 100.0))).fit(X_m1[tr], y[tr])
        m2_l = make_pipeline(StandardScaler(), RidgeCV(alphas=(0.1, 1.0, 10.0, 100.0))).fit(X_m2[tr], y[tr])
        m1_g = HistGradientBoostingRegressor(max_iter=150, max_leaf_nodes=15, min_samples_leaf=20, random_state=seed).fit(X_m1[tr], y[tr])
        m2_g = HistGradientBoostingRegressor(max_iter=150, max_leaf_nodes=15, min_samples_leaf=20, random_state=seed).fit(X_m2[tr], y[tr])
        pred_m1_lin[te] = m1_l.predict(X_m1[te])
        pred_m2_lin[te] = m2_l.predict(X_m2[te])
        pred_m1_gb[te] = m1_g.predict(X_m1[te])
        pred_m2_gb[te] = m2_g.predict(X_m2[te])

    def _r2(yt: np.ndarray, yp: np.ndarray) -> float:
        sst = float(np.sum((yt - np.mean(yt)) ** 2))
        return 1.0 - float(np.sum((yt - yp) ** 2)) / sst if sst > 1e-12 else 0.0

    r2_m1_lin = _r2(y, pred_m1_lin)
    r2_m1_gb = _r2(y, pred_m1_gb)
    r2_m2_lin = _r2(y, pred_m2_lin)
    r2_m2_gb = _r2(y, pred_m2_gb)

    best_m1_pred = pred_m1_gb if r2_m1_gb > r2_m1_lin else pred_m1_lin
    best_m2_pred = pred_m2_gb if r2_m2_gb > r2_m2_lin else pred_m2_lin
    r2_m1_best = max(r2_m1_lin, r2_m1_gb)
    r2_m2_best = max(r2_m2_lin, r2_m2_gb)
    delta_best = r2_m2_best - r2_m1_best
    delta_lin = r2_m2_lin - r2_m1_lin

    rng = np.random.default_rng(seed)
    uniq_g, inv_g = np.unique(groups, return_inverse=True)
    g_to_idx = [np.where(inv_g == k)[0] for k in range(len(uniq_g))]
    boot_deltas = []
    for _ in range(n_boot):
        sampled = rng.integers(0, len(uniq_g), len(uniq_g))
        b_idx = np.concatenate([g_to_idx[k] for k in sampled])
        boot_deltas.append(_r2(y[b_idx], best_m2_pred[b_idx]) - _r2(y[b_idx], best_m1_pred[b_idx]))
    ci_lo, ci_hi = float(np.percentile(boot_deltas, 2.5)), float(np.percentile(boot_deltas, 97.5))

    # Partial Spearman correlations for each reserve construct adjusted for M1 covariates
    per_feature: dict[str, dict[str, Any]] = {}
    for rc in reserve_cols:
        r_p, p_p, n_p = partial_spearman(clean[rc].to_numpy(float), y, X_m1)
        per_feature[rc] = {"partial_rho_given_m1": round(float(r_p), 4), "p": float(p_p), "n": int(n_p)}

    status = "PASS" if (delta_best > 0.0 and ci_lo > 0.0) else ("FAIL" if delta_best <= 0.0 else "INCONCLUSIVE")
    return {
        "status": status,
        "n_rows": int(len(clean)),
        "n_participants": int(len(uniq_g)),
        "r2_m1_linear": round(r2_m1_lin, 5),
        "r2_m1_gbdt": round(r2_m1_gb, 5),
        "r2_m2_linear": round(r2_m2_lin, 5),
        "r2_m2_gbdt": round(r2_m2_gb, 5),
        "delta_r2_linear": round(delta_lin, 5),
        "delta_r2_over_best_m1": round(delta_best, 5),
        "delta_r2_ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "per_feature_partial_associations": per_feature,
    }
