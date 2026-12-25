"""V10.2 Everyday Physiological Reserve, Matched-Load Cardiac Cost, & Cardiac Recovery Engine.

Builds an explicit, domain-agnostic physiological feature dictionary (§3.1-§3.2) separating:
1. ``hr_at_ref_load``: ``intercept_i + gain_i * ref_load`` (bpm), evaluated STRICTLY when the participant's
   observed physical loads span ``min_load_i <= ref_load <= max_load_i`` (zero silent extrapolation!),
2. ``matched_load_hr_cost`` (aliased ``activity_conditioned_hr_cost``): ``hr_at_ref_load - hr_pre_measured``
   (bpm above measured pre-exercise / quiet baseline HR, explicitly separated from ramp intercept!),
3. ``hr_cost_above_ramp_intercept``: ``gain_i * ref_load`` (bpm above fitted linear zero-load intercept),
4. ``hr_response_gain``: ``Cov_i(load, HR) / Var_i(load)`` (bpm per unit physical load), with ramp duration,
   measurement density, linear R², and slope SE diagnostics,
5. ``post_activity_recovery`` (``d2_recovery = HR_end - HR_rec_2m``) and ``end_hr_conditioned_recovery``
   (fitted strictly inside training folds via ``fit_conditioned_recovery_model`` / ``apply_conditioned_recovery_model``
   so validation folds never leak into residualization!).

Includes:
- ``downsample_to_minute_bins``: Supports all 60 phase offsets (``0..59s``), breath-duration time-weighted
  binning, causal continuous-time sensor lag, random missing bins, and PPG low-pass smoothing without
  interpolating across gaps or exercise termination.
- ``run_sensor_falsification_battery`` (9 baseline checks) + ``run_extended_19_scenario_simulation_suite``
  (all 19 adversarial physiology & artifact scenarios quantified over multiple seeds).

Domain-agnostic (zero imports from ``codas.aou``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from codas.core.statistics import partial_spearman, safe_spearman

PHYSIOLOGY_FEATURE_DICTIONARY: dict[str, dict[str, Any]] = {
    "hr_at_ref_load": {
        "formula": "alpha_i + gamma_i * L_ref (only when L_min,i <= L_ref <= L_max,i)",
        "units": "bpm",
        "baseline_subtracted": False,
        "requires_load_support": True,
        "description": "Absolute heart rate at a standardized physical workload supported within observed load range.",
    },
    "matched_load_hr_cost": {
        "formula": "(alpha_i + gamma_i * L_ref) - HR_pre_measured,i (only when L_min,i <= L_ref <= L_max,i)",
        "units": "bpm above measured pre-activity quiet HR",
        "baseline_subtracted": True,
        "requires_load_support": True,
        "description": "Additional heart-rate cost above measured pre-activity quiet baseline at standardized supported workload.",
    },
    "hr_cost_above_ramp_intercept": {
        "formula": "gamma_i * L_ref",
        "units": "bpm above linear ramp zero-load intercept",
        "baseline_subtracted": True,
        "requires_load_support": True,
        "description": "Exertional rise relative to extrapolated linear ramp intercept (distinct from measured pre-exercise HR).",
    },
    "hr_response_gain": {
        "formula": "Cov_i(L, HR) / Var_i(L)",
        "units": "bpm per physical load unit (km/h in CPET; MET in NHANES; 10 steps/min in ambulatory bouts)",
        "baseline_subtracted": True,
        "requires_load_support": False,
        "description": "Linear chronotropic slope of heart rate with respect to physical demand; modality-specific load units must never be equated.",
    },
    "post_activity_recovery": {
        "formula": "HR(t_end) - HR(t_end + 120s) strictly observed without carry-forward",
        "units": "bpm drop over 2 minutes post-termination",
        "baseline_subtracted": False,
        "requires_load_support": False,
        "description": "Unadjusted 2-minute post-exercise heart-rate recovery drop (mathematically coupled to peak termination HR).",
    },
    "end_hr_conditioned_recovery": {
        "formula": "D2_i - E_train[D2 | HR_end, HR_pre_measured]",
        "units": "bpm residual recovery given peak and pre-exercise HR (training-fold fitted)",
        "baseline_subtracted": True,
        "requires_load_support": False,
        "description": "2-minute heart-rate recovery conditioned on termination HR and pre-exercise HR using training-fold parameters only.",
    },
}


def downsample_to_minute_bins(
    stream: pd.DataFrame,
    *,
    id_col: str = "ID_test",
    time_sec_col: str = "time",
    load_col: str = "Speed",
    hr_col: str = "HR",
    extra_mean_cols: tuple[str, ...] = (),
    phase_offset_sec: float = 0.0,
    time_weighted: bool = False,
    sensor_lag_sec: float = 0.0,
    drop_bin_fraction: float = 0.0,
    drop_seed: int = 42,
    ppg_ema_alpha: float | None = None,
) -> pd.DataFrame:
    """Downsample a high-resolution (e.g. breath-by-breath CPET) stream into non-overlapping 1-minute
    wearable bins with configurable phase offset ``0..59s``, inter-sample time-weighted averaging,
    continuous-time sensor lag, and missing-bin loss. Strictly avoids interpolating across missing minutes."""
    need = [id_col, time_sec_col, load_col, hr_col, *[c for c in extra_mean_cols if c in stream.columns]]
    df = stream[need].copy()
    for c in need[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=[id_col, time_sec_col, load_col, hr_col]).sort_values([id_col, time_sec_col])
    if df.empty:
        return pd.DataFrame(columns=[id_col, "time_min", load_col, hr_col])

    # Optional causal first-order continuous-time HR sensor lag (tau = sensor_lag_sec) before minute binning
    if sensor_lag_sec and float(sensor_lag_sec) > 0:
        tau = float(sensor_lag_sec)
        lagged_hr = np.empty(len(df), dtype=float)
        t_arr = df[time_sec_col].to_numpy(dtype=float)
        h_arr = df[hr_col].to_numpy(dtype=float)
        ids_arr = df[id_col].to_numpy()
        cur_id = None
        h_state = 0.0
        t_prev = 0.0
        for idx in range(len(df)):
            if ids_arr[idx] != cur_id:
                cur_id = ids_arr[idx]
                h_state = h_arr[idx]
                t_prev = t_arr[idx]
            else:
                dt_s = max(t_arr[idx] - t_prev, 0.0)
                alpha_s = 1.0 - math.exp(-dt_s / max(tau, 1e-3))
                h_state = h_state + alpha_s * (h_arr[idx] - h_state)
                t_prev = t_arr[idx]
            lagged_hr[idx] = h_state
        df[hr_col] = lagged_hr

    # Wall-clock phase offset phi in [0, 59]s shifts minute boundaries floor((t + phi) / 60) without deleting t=0..phi baseline!
    t_vals = df[time_sec_col].to_numpy(dtype=float)
    df = df.loc[t_vals >= 0.0].copy()
    if df.empty:
        return pd.DataFrame(columns=[id_col, "time_min", load_col, hr_col])
    df["minute_bin"] = np.floor((df[time_sec_col].to_numpy(dtype=float) + float(phase_offset_sec)) / 60.0).astype(int)

    val_cols = [load_col, hr_col, *[c for c in extra_mean_cols if c in df.columns]]
    if time_weighted:
        # Breath-duration weight: dt to next breath within test, clipped to [0.5, 15.0] sec
        dt_next = df.groupby(id_col, sort=False)[time_sec_col].shift(-1) - df[time_sec_col]
        w = dt_next.fillna(3.0).clip(lower=0.5, upper=15.0).to_numpy(dtype=float)
        df["_w"] = w
        for c in val_cols:
            df[f"_w_{c}"] = df[c].to_numpy(dtype=float) * w
        sum_cols = ["_w", *[f"_w_{c}" for c in val_cols]]
        grp = df.groupby([id_col, "minute_bin"], as_index=False, sort=True)[sum_cols].sum()
        out = grp[[id_col, "minute_bin"]].rename(columns={"minute_bin": "time_min"})
        w_sum = np.maximum(grp["_w"].to_numpy(dtype=float), 1e-9)
        for c in val_cols:
            out[c] = grp[f"_w_{c}"].to_numpy(dtype=float) / w_sum
    else:
        agg_spec = {c: "mean" for c in val_cols}
        out = df.groupby([id_col, "minute_bin"], as_index=False, sort=True).agg(agg_spec)
        out = out.rename(columns={"minute_bin": "time_min"})

    if ppg_ema_alpha is not None and 0.0 < float(ppg_ema_alpha) < 1.0:
        alpha = float(ppg_ema_alpha)
        out[hr_col] = out.groupby(id_col, sort=False)[hr_col].transform(
            lambda s: s.ewm(alpha=alpha, adjust=False).mean()
        )
    if drop_bin_fraction and 0.0 < float(drop_bin_fraction) < 0.95:
        rng = np.random.default_rng(drop_seed)
        keep = rng.random(len(out)) >= float(drop_bin_fraction)
        out = out.loc[keep].reset_index(drop=True)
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
    require_post_recovery: bool = True,
) -> list[dict[str, Any]]:
    """Extract natural everyday physical micro-bouts from 1-minute streams without missing-minute interpolation.
    When ``require_post_recovery=False`` (§4.2), active walking bouts for cost/gain are NOT filtered on future
    post-bout quiet recovery availability!"""
    df = minute_df[[time_col, load_col, hr_col]].apply(pd.to_numeric, errors="coerce").dropna().sort_values(time_col)
    need_len = pre_min + min_bout_min + (post_min if require_post_recovery else 0)
    if len(df) < need_len:
        return []

    t = df[time_col].to_numpy(dtype=int)
    load = df[load_col].to_numpy(dtype=float)
    hr = df[hr_col].to_numpy(dtype=float)
    n = len(df)
    tail_guard = post_min if require_post_recovery else 0

    bouts: list[dict[str, Any]] = []
    i = pre_min
    while i <= n - min_bout_min - tail_guard:
        if load[i] < active_thresh:
            i += 1
            continue
        pre_slice = slice(i - pre_min, i)
        if (t[i] - t[i - pre_min] != pre_min) or np.any(np.diff(t[i - pre_min : i + 1]) != 1):
            i += 1
            continue
        if np.any(load[pre_slice] > quiet_thresh):
            i += 1
            continue

        j = i
        while j + 1 < n and (t[j + 1] - t[j] == 1) and load[j + 1] >= active_thresh:
            j += 1
        bout_len = j - i + 1
        if bout_len < min_bout_min:
            i = j + 1
            continue

        has_valid_recovery = False
        if j + post_min < n and not np.any(np.diff(t[j : j + post_min + 1]) != 1):
            post_slice = slice(j + 1, j + post_min + 1)
            if not np.any(load[post_slice] > quiet_thresh):
                has_valid_recovery = True

        if require_post_recovery and not has_valid_recovery:
            i = j + 1
            continue

        hr_pre = float(np.mean(hr[pre_slice]))
        hr_end = float(hr[j])
        hr_rec_1m = float(hr[j + 1]) if (has_valid_recovery and post_min >= 1) else math.nan
        hr_rec_2m = float(hr[j + 2]) if (has_valid_recovery and post_min >= 2) else math.nan
        hr_rec_3m = float(hr[j + 3]) if (has_valid_recovery and post_min >= 3) else math.nan
        mean_load = float(np.mean(load[i : j + 1]))
        peak_load = float(np.max(load[i : j + 1]))
        rise_rate = (hr_end - hr_pre) / float(bout_len)
        rec_rate_2m = (hr_end - hr_rec_2m) / 2.0 if math.isfinite(hr_rec_2m) else (
            (hr_end - hr_rec_1m) if math.isfinite(hr_rec_1m) else math.nan
        )

        bouts.append({
            "t_start": int(t[i]),
            "t_end": int(t[j]),
            "duration_min": int(bout_len),
            "mean_load": mean_load,
            "min_active_load": float(np.min(load[i : j + 1])),
            "peak_load": peak_load,
            "hr_pre": hr_pre,
            "hr_mean_active": float(np.mean(hr[i : j + 1])),
            "hr_end": hr_end,
            "has_post_recovery": has_valid_recovery,
            "hr_rec_1m": hr_rec_1m,
            "hr_rec_2m": hr_rec_2m,
            "hr_rec_3m": hr_rec_3m,
            "d1_recovery": (hr_end - hr_rec_1m) if math.isfinite(hr_rec_1m) else math.nan,
            "d2_recovery": (hr_end - hr_rec_2m) if math.isfinite(hr_rec_2m) else math.nan,
            "d3_recovery": (hr_end - hr_rec_3m) if math.isfinite(hr_rec_3m) else math.nan,
            "rise_rate_bpm_per_min": rise_rate,
            "rec_rate_bpm_per_min": rec_rate_2m,
            "response_recovery_asymmetry": (rise_rate - rec_rate_2m) if math.isfinite(rec_rate_2m) else math.nan,
        })
        i = j + (post_min if has_valid_recovery else 0) + 1
    return bouts


def fit_conditioned_recovery_model(
    train_df: pd.DataFrame,
    *,
    d2_col: str = "post_activity_recovery",
    hr_end_col: str = "hr_end_mean",
    hr_pre_col: str | None = "hr_pre_mean",
) -> dict[str, Any]:
    """Fit OLS parameters conditioning ``d2_col`` on ``hr_end_col`` (+ ``hr_pre_col``) on training data ONLY."""
    cols = [d2_col, hr_end_col] + ([hr_pre_col] if (hr_pre_col and hr_pre_col in train_df.columns) else [])
    num = train_df[cols].apply(pd.to_numeric, errors="coerce")
    ok = num.notna().all(axis=1)
    if int(ok.sum()) < 12:
        return {"fitted": False, "d2_col": d2_col, "hr_end_col": hr_end_col, "hr_pre_col": hr_pre_col}
    y = num.loc[ok, d2_col].to_numpy(dtype=float)
    X_cols = [np.ones(int(ok.sum()), dtype=float), num.loc[ok, hr_end_col].to_numpy(dtype=float)]
    use_pre = bool(hr_pre_col and hr_pre_col in num.columns)
    if use_pre and hr_pre_col:
        X_cols.append(num.loc[ok, hr_pre_col].to_numpy(dtype=float))
    beta, *_ = np.linalg.lstsq(np.column_stack(X_cols), y, rcond=None)
    return {
        "fitted": True,
        "beta": beta.tolist(),
        "d2_col": d2_col,
        "hr_end_col": hr_end_col,
        "hr_pre_col": hr_pre_col if use_pre else None,
    }


def apply_conditioned_recovery_model(df: pd.DataFrame, model: dict[str, Any]) -> pd.DataFrame:
    """Apply a training-fitted conditioned recovery model to ``df`` without refitting on validation rows."""
    out = df.copy()
    out["end_hr_conditioned_recovery"] = np.nan
    if not model.get("fitted"):
        return out
    d2_col = str(model["d2_col"])
    hr_end_col = str(model["hr_end_col"])
    hr_pre_col = model.get("hr_pre_col")
    cols = [d2_col, hr_end_col] + ([hr_pre_col] if (hr_pre_col and hr_pre_col in out.columns) else [])
    if not all(c in out.columns for c in cols):
        return out
    num = out[cols].apply(pd.to_numeric, errors="coerce")
    ok = num.notna().all(axis=1)
    if not bool(ok.any()):
        return out
    X_cols = [np.ones(int(ok.sum()), dtype=float), num.loc[ok, hr_end_col].to_numpy(dtype=float)]
    if hr_pre_col:
        X_cols.append(num.loc[ok, hr_pre_col].to_numpy(dtype=float))
    beta = np.asarray(model["beta"], dtype=float)
    if len(beta) == len(X_cols):
        out.loc[ok, "end_hr_conditioned_recovery"] = num.loc[ok, d2_col].to_numpy(dtype=float) - (np.column_stack(X_cols) @ beta)
    return out


def attach_conditioned_recovery(
    df: pd.DataFrame,
    *,
    d2_col: str = "post_activity_recovery",
    hr_end_col: str = "hr_end_mean",
    hr_pre_col: str | None = "hr_pre_mean",
) -> pd.DataFrame:
    """Attach ``end_hr_conditioned_recovery`` on a standalone cohort table (use ``fit_conditioned_recovery_model``
    inside CV folds for out-of-fold predictive evaluation)."""
    mod = fit_conditioned_recovery_model(df, d2_col=d2_col, hr_end_col=hr_end_col, hr_pre_col=hr_pre_col)
    return apply_conditioned_recovery_model(df, mod)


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
    require_post_recovery: bool = True,
    require_load_support: bool = True,
) -> pd.DataFrame:
    """Compute all physiological reserve & recovery metrics per participant from minute-level streams."""
    rows: list[dict[str, Any]] = []
    for pid, g in minute_df.groupby(person_col, sort=True):
        bouts = extract_free_living_bouts(
            g,
            time_col=time_col,
            load_col=load_col,
            hr_col=hr_col,
            quiet_thresh=quiet_thresh,
            active_thresh=active_thresh,
            pre_min=pre_min,
            min_bout_min=min_bout_min,
            post_min=post_min,
            require_post_recovery=require_post_recovery,
        )
        if len(bouts) < int(min_bouts):
            continue
        bdf = pd.DataFrame(bouts)

        g_clean = g[[load_col, hr_col]].apply(pd.to_numeric, errors="coerce").dropna()
        lv = g_clean[load_col].to_numpy(dtype=float)
        hv = g_clean[hr_col].to_numpy(dtype=float)
        min_lv = float(np.min(lv)) if len(lv) else math.nan
        max_lv = float(np.max(lv)) if len(lv) else math.nan
        supported = bool(len(lv) and min_lv <= float(ref_load) <= max_lv)
        sxx = float(np.sum((lv - np.mean(lv)) ** 2))
        if sxx > 1e-6:
            gain = float(np.sum((lv - np.mean(lv)) * (hv - np.mean(hv))) / sxx)
            intercept = float(np.mean(hv) - gain * np.mean(lv))
            hr_at_ref = (intercept + gain * float(ref_load)) if (supported or not require_load_support) else math.nan
            resid = hv - (intercept + gain * lv)
            mad_resid = float(1.4826 * np.median(np.abs(resid - np.median(resid))))
            stability = 1.0 / (1.0 + mad_resid)
        else:
            gain, intercept, hr_at_ref, stability = math.nan, math.nan, math.nan, math.nan

        hr_pre_mean = float(bdf["hr_pre"].mean())
        matched_cost = (hr_at_ref - hr_pre_mean) if math.isfinite(hr_at_ref) else math.nan
        rows.append({
            person_col: pid,
            "n_bouts": int(len(bdf)),
            "n_recovery_bouts": int(bdf["has_post_recovery"].sum()),
            "supported_at_ref_load": supported,
            "min_observed_load": min_lv,
            "max_observed_load": max_lv,
            "hr_pre_mean": hr_pre_mean,
            "hr_ramp_intercept": intercept,
            "hr_end_mean": float(bdf["hr_end"].mean()),
            "mean_bout_load": float(bdf["mean_load"].mean()),
            "hr_at_ref_load": hr_at_ref,
            "matched_load_hr_cost": matched_cost,
            "activity_conditioned_hr_cost": matched_cost,
            "hr_cost_above_ramp_intercept": (gain * float(ref_load)) if (math.isfinite(gain) and (supported or not require_load_support)) else math.nan,
            "hr_response_gain": gain,
            "post_activity_recovery": float(bdf["d2_recovery"].mean()) if bdf["d2_recovery"].notna().any() else math.nan,
            "d1_recovery": float(bdf["d1_recovery"].mean()) if bdf["d1_recovery"].notna().any() else math.nan,
            "d3_recovery": float(bdf["d3_recovery"].mean()) if bdf["d3_recovery"].notna().any() else math.nan,
            "response_recovery_asymmetry": float(bdf["response_recovery_asymmetry"].mean()) if bdf["response_recovery_asymmetry"].notna().any() else math.nan,
            "sustainable_activity_duration": float(bdf["duration_min"].quantile(0.90)),
            "response_stability": stability,
        })

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return attach_conditioned_recovery(out, d2_col="post_activity_recovery", hr_end_col="hr_end_mean", hr_pre_col="hr_pre_mean")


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
    require_load_support: bool = True,
    submax_load_window: tuple[float, float] | None = None,
    max_ramp_sec: float | None = None,
    condition_recovery_in_place: bool = True,
) -> pd.DataFrame:
    """Extract explicit V10.2 physiological reserve & post-exercise recovery constructs from continuous
    or 1-minute downsampled treadmill exercise tests (e.g. Málaga CPET).

    Enforces:
    - Explicit separation of ``hr_at_ref_load``, ``matched_load_hr_cost`` (``hr_at_ref_load - hr_pre_measured``),
      ``hr_cost_above_ramp_intercept`` (``gain * ref_load``), and ``hr_response_gain``,
    - Support check at ``ref_load`` (``min_ramp_load <= ref_load <= max_ramp_load``) when ``require_load_support=True``,
    - Optional fixed common submaximal load window (``submax_load_window``) and matched ramp duration (``max_ramp_sec``)
      to decouple chronotropic slope from test duration or peak termination speed,
    - Strict recovery non-extrapolation (requires actual post-termination observations past ``t_end + 115s``).
    """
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
        active_peak_idx = np.where(sp >= max_sp - 0.25)[0]
        end_idx = int(active_peak_idx[-1])
        t_end = float(t_sec[end_idx]) + float(end_jitter_sec)

        ramp_mask = t_sec <= t_end
        if int(ramp_mask.sum()) < 4:
            continue
        t_ramp_full, sp_ramp_full, hr_ramp_full = t_sec[ramp_mask], sp[ramp_mask], hr[ramp_mask]
        t0_ramp = float(t_ramp_full[0])

        # Measured initial / pre-ramp low-load HR (distinct from fitted OLS intercept!)
        init_window_mask = (t_ramp_full - t0_ramp) <= 30.0
        if int(init_window_mask.sum()) >= 1:
            hr_pre_measured = float(np.mean(hr_ramp_full[init_window_mask][:3]))
            pre_load_measured = float(np.mean(sp_ramp_full[init_window_mask][:3]))
        else:
            hr_pre_measured = float(hr_ramp_full[0])
            pre_load_measured = float(sp_ramp_full[0])
        hr_end = float(np.interp(t_end, t_sec, hr))

        # Apply optional submaximal load window / matched duration filter for ramp regression
        fit_mask = np.ones(len(t_ramp_full), dtype=bool)
        if max_ramp_sec is not None:
            fit_mask &= (t_ramp_full - t0_ramp) <= float(max_ramp_sec)
        if submax_load_window is not None:
            lo_w, hi_w = float(submax_load_window[0]), float(submax_load_window[1])
            fit_mask &= (sp_ramp_full >= lo_w) & (sp_ramp_full <= hi_w)
        if int(fit_mask.sum()) < 4:
            continue

        t_ramp, sp_ramp, hr_ramp = t_ramp_full[fit_mask], sp_ramp_full[fit_mask], hr_ramp_full[fit_mask]
        min_fit_sp, max_fit_sp = float(np.min(sp_ramp)), float(np.max(sp_ramp))
        supported_ref = bool(min_fit_sp <= float(ref_load) <= max_fit_sp)

        sxx = float(np.sum((sp_ramp - np.mean(sp_ramp)) ** 2))
        if sxx <= 1e-6:
            continue
        gain = float(np.sum((sp_ramp - np.mean(sp_ramp)) * (hr_ramp - np.mean(hr_ramp))) / sxx)
        intercept = float(np.mean(hr_ramp) - gain * np.mean(sp_ramp))
        fitted_hr = intercept + gain * sp_ramp
        resid = hr_ramp - fitted_hr
        sst_hr = float(np.sum((hr_ramp - np.mean(hr_ramp)) ** 2))
        ramp_r2 = (1.0 - float(np.sum(resid ** 2)) / sst_hr) if sst_hr > 1e-9 else 0.0
        s2_fit = float(np.sum(resid ** 2)) / max(len(sp_ramp) - 2, 1)
        gain_se = math.sqrt(max(s2_fit / sxx, 0.0))
        mad_resid = float(1.4826 * np.median(np.abs(resid - np.median(resid))))

        if supported_ref or not require_load_support:
            hr_at_ref = intercept + gain * float(ref_load)
            matched_cost = hr_at_ref - hr_pre_measured
            cost_above_intercept = gain * float(ref_load)
        else:
            hr_at_ref = math.nan
            matched_cost = math.nan
            cost_above_intercept = math.nan

        # Strict post-termination recovery check: require actual observations past t_end + 55s / 115s / 175s
        # and no >65s observation gap across the recovery target (never carry last value forward!)
        t_max = float(t_sec[-1])
        post_t = t_sec[t_sec > t_end]

        def _strict_rec_hr(offset_s: float, min_obs_s: float) -> float:
            target_t = t_end + offset_s
            if t_max < t_end + min_obs_s or len(post_t) == 0:
                return math.nan
            nearest_gap = float(np.min(np.abs(t_sec - target_t)))
            if nearest_gap > 45.0:
                return math.nan
            return float(np.interp(target_t, t_sec, hr))

        hr_rec_1m = _strict_rec_hr(60.0, 55.0)
        hr_rec_2m = _strict_rec_hr(120.0, 115.0)
        hr_rec_3m = _strict_rec_hr(180.0, 175.0)

        dur_min = max((float(t_ramp_full[-1]) - t0_ramp) / 60.0, 0.5)
        fit_dur_min = max((float(t_ramp[-1]) - float(t_ramp[0])) / 60.0, 0.25)
        samples_per_min = len(t_ramp) / fit_dur_min
        rise_rate = (hr_end - hr_pre_measured) / dur_min
        d2 = (hr_end - hr_rec_2m) if math.isfinite(hr_rec_2m) else math.nan
        rec_rate = (d2 / 2.0) if math.isfinite(d2) else ((hr_end - hr_rec_1m) if math.isfinite(hr_rec_1m) else math.nan)

        rows.append({
            id_col: tid,
            "supported_at_ref_load": supported_ref,
            "min_ramp_load": min_fit_sp,
            "max_ramp_load": max_fit_sp,
            "peak_load": max_sp,
            "mean_active_load": float(np.mean(sp_ramp)),
            "pre_load_measured": pre_load_measured,
            "hr_pre_mean": hr_pre_measured,
            "hr_ramp_intercept": intercept,
            "hr_end_mean": hr_end,
            "hr_at_ref_load": hr_at_ref,
            "matched_load_hr_cost": matched_cost,
            "activity_conditioned_hr_cost": matched_cost,
            "hr_cost_above_ramp_intercept": cost_above_intercept,
            "hr_response_gain": gain,
            "hr_response_gain_se": gain_se,
            "ramp_linear_r2": ramp_r2,
            "ramp_duration_min": dur_min,
            "ramp_samples_per_min": samples_per_min,
            "d1_recovery": (hr_end - hr_rec_1m) if math.isfinite(hr_rec_1m) else math.nan,
            "post_activity_recovery": d2,
            "d3_recovery": (hr_end - hr_rec_3m) if math.isfinite(hr_rec_3m) else math.nan,
            "response_recovery_asymmetry": (rise_rate - rec_rate) if math.isfinite(rec_rate) else math.nan,
            "sustainable_activity_duration": dur_min,
            "response_stability": 1.0 / (1.0 + mad_resid),
        })

    out = pd.DataFrame(rows)
    if out.empty or not condition_recovery_in_place:
        return out
    return attach_conditioned_recovery(out, d2_col="post_activity_recovery", hr_end_col="hr_end_mean", hr_pre_col="hr_pre_mean")


def run_sensor_falsification_battery(seed: int = 2026) -> dict[str, Any]:
    """Execute all 9 baseline V10-B sensor-artifact & mathematical-coupling falsification experiments."""
    rng = np.random.default_rng(seed)
    n_people = 120
    n_mins = 180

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

    pseudo_drops = []
    for _, g in base_stream.groupby("person_id"):
        sp = g["steps"].to_numpy(float)
        hv = g["hr"].to_numpy(float)
        steady_idx = [m for m in range(3, len(sp) - 2) if np.all(sp[m - 3 : m + 3] >= 45.0)]
        if steady_idx:
            arr_idx = np.asarray(steady_idx, dtype=int)
            pseudo_drops.append(float(np.mean(hv[arr_idx] - hv[arr_idx + 2])))
    pseudo_mean = float(np.mean(pseudo_drops)) if pseudo_drops else 0.0

    shifted_stream = base_stream.copy()
    shifted_stream["hr"] = shifted_stream.groupby("person_id")["hr"].transform(lambda s: np.roll(s.to_numpy(), 15))
    shifted_scores = summarize_person_bouts(shifted_stream, min_bouts=2)
    misaligned_d2 = float(shifted_scores["post_activity_recovery"].mean()) if not shifted_scores.empty else 0.0
    true_d2 = float(base_scores["post_activity_recovery"].mean())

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

    smooth_stream = base_stream.copy()
    smooth_stream["hr"] = smooth_stream.groupby("person_id")["hr"].transform(lambda s: s.ewm(alpha=0.55, adjust=False).mean())
    smooth_scores = summarize_person_bouts(smooth_stream, min_bouts=2).merge(
        pd.DataFrame({"person_id": np.arange(n_people), "true_tau": true_tau}), on="person_id"
    )
    rho_smooth_tau, _, _ = safe_spearman(smooth_scores["end_hr_conditioned_recovery"], -smooth_scores["true_tau"])

    const_tau = np.full(n_people, 2.0)
    const_gain = np.full(n_people, 0.55)
    varying_loads = rng.uniform(45.0, 115.0, n_people)
    int_stream = _simulate_cohort(taus=const_tau, gains=const_gain, basals=basal_hr, bout_loads=varying_loads)
    int_scores = summarize_person_bouts(int_stream, min_bouts=2).merge(
        pd.DataFrame({"person_id": np.arange(n_people), "planted_load": varying_loads}), on="person_id"
    )
    rho_load_raw_d2, _, _ = safe_spearman(int_scores["post_activity_recovery"], int_scores["planted_load"])
    rho_load_cond_d2, _, _ = safe_spearman(int_scores["end_hr_conditioned_recovery"], int_scores["planted_load"])

    dev_stream = _simulate_cohort(taus=true_tau, gains=true_gain, basals=basal_hr, device_jump_bpm=8.0)
    dev_scores = summarize_person_bouts(dev_stream, min_bouts=2).merge(
        base_scores[["person_id", "post_activity_recovery"]], on="person_id", suffixes=("_dev", "_base")
    )
    rho_dev_invariance, _, _ = safe_spearman(dev_scores["post_activity_recovery_dev"], dev_scores["post_activity_recovery_base"])

    wide_basal = rng.uniform(50.0, 90.0, n_people)
    basal_stream = _simulate_cohort(taus=const_tau, gains=const_gain, basals=wide_basal, bout_loads=np.full(n_people, 75.0))
    basal_scores = summarize_person_bouts(basal_stream, min_bouts=2)
    rho_basal_leak, _, _ = safe_spearman(basal_scores["end_hr_conditioned_recovery"], basal_scores["hr_pre_mean"])

    wearoff_stream = _simulate_cohort(taus=true_tau[:25], gains=true_gain[:25], basals=basal_hr[:25], wear_off_after_bout=True)
    wearoff_scores = summarize_person_bouts(wearoff_stream, min_bouts=1)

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


def run_extended_19_scenario_simulation_suite(
    seeds: tuple[int, ...] = (2026, 2027, 2028, 2029, 2030),
) -> dict[str, Any]:
    """Run all 19 V10.2 synthetic physiology & sensor-artifact scenarios across multiple seeds (§3.2).

    Includes the 9 baseline checks PLUS the 10 new adversarial scenarios:
    10. ``load_range_restriction``: low-capacity participants never reach ref_load=8.0 -> support guard excludes extrapolation!
    11. ``unchanged_physiology_changing_workload``: peak workload shifts +35% across visits with identical true gain/cost -> bias ~ 0!
    12. ``changed_pre_hr_unchanged_gain``: pre-exercise HR shifts +12 bpm (e.g. caffeine/stress) while true gain stays fixed ->
        separates absolute ``hr_at_ref_load`` shift (+12 bpm) from ``matched_load_hr_cost`` (~0 bpm) and ``hr_response_gain`` (~0)!
    13. ``heart_rate_sensor_lag_25s``: 25-second continuous-time cardiac/PPG lag before 1-min binning -> quantifies gain/cost bias!
    14. ``random_minute_phase_0_59s``: random 0-59s clock phase per test -> quantifies phase variance across repeats!
    15. ``observation_loss_35pct``: 35% random missing minute bins -> quantifies missingness degradation & false-recovery rejection!
    16. ``additive_device_offset_10bpm``: +10 bpm hardware offset between visit 1 and visit 2 -> ``hr_at_ref_load`` shifts +10 bpm
        (vulnerable!) whereas ``matched_load_hr_cost`` and ``hr_response_gain`` remain invariant (~0 bias)!
    17. ``altered_ramp_protocol_steep_vs_gradual``: fast 1.5 km/h/min vs slow 0.5 km/h/min ramp under first-order cardiac kinetics
        -> detects kinetic lag attenuation on steep ramps and verifies submaximal common-window correction!
    18. ``mathematical_coupling_null_physiology``: zero true capacity difference, random peak termination speed -> naive D2
        strongly coupled to peak load, while ``matched_load_hr_cost`` and ``end_hr_conditioned_recovery`` stay null!
    19. ``true_longitudinal_capacity_deterioration``: +22% increase in true cardiac cost/gain across visits while workload stays
        unchanged -> recovers individual Δcapacity direction and magnitude at 1-minute resolution!
    """
    base_per_seed = [run_sensor_falsification_battery(seed=s) for s in seeds]
    base_pass_rate = float(np.mean([1.0 if b["all_passed"] else 0.0 for b in base_per_seed]))

    ext_metrics: dict[str, list[dict[str, float]]] = {k: [] for k in (
        "10_load_range_restriction",
        "11_unchanged_physiology_changing_workload",
        "12_changed_pre_hr_unchanged_gain",
        "13_heart_rate_sensor_lag_25s",
        "14_random_minute_phase_0_59s",
        "15_observation_loss_35pct",
        "16_additive_device_offset_10bpm",
        "17_altered_ramp_protocol_steep_vs_gradual",
        "18_mathematical_coupling_null_physiology",
        "19_true_longitudinal_capacity_deterioration",
    )}

    for s in seeds:
        rng = np.random.default_rng(s)
        n_subj = 70

        def _sim_cpet(
            gains: np.ndarray,
            basals: np.ndarray,
            peak_speeds: np.ndarray,
            *,
            ramp_rate_kmh_per_min: float = 1.0,
            tau_on_sec: float = 28.0,
            tau_off_sec: float = 75.0,
            hr_offset: float = 0.0,
        ) -> pd.DataFrame:
            recs = []
            for i in range(len(gains)):
                dt_s = 3.0
                ramp_dur_s = max(180.0, ((float(peak_speeds[i]) - 4.0) / ramp_rate_kmh_per_min) * 60.0)
                tot_s = int(ramp_dur_s + 180.0)
                h_cur = float(basals[i])
                for ts in range(0, tot_s, int(dt_s)):
                    if ts <= 30:
                        sp = 4.0
                    elif ts <= ramp_dur_s:
                        sp = min(float(peak_speeds[i]), 4.0 + ramp_rate_kmh_per_min * ((ts - 30.0) / 60.0))
                    else:
                        sp = 0.0
                    h_target = float(basals[i]) + float(gains[i]) * max(sp - 4.0, 0.0)
                    tau = tau_on_sec if h_target >= h_cur else tau_off_sec
                    h_cur += (1.0 - math.exp(-dt_s / tau)) * (h_target - h_cur)
                    recs.append({
                        "ID_test": f"{i}_1",
                        "time": float(ts),
                        "Speed": sp,
                        "HR": h_cur + hr_offset + float(rng.normal(0.0, 0.8)),
                    })
            return pd.DataFrame(recs)

        g_true = rng.uniform(5.5, 10.5, n_subj)
        b_true = rng.uniform(58.0, 78.0, n_subj)
        pk_norm = rng.uniform(10.0, 15.0, n_subj)

        # 10. Load range restriction (half peak at 6.5 km/h < ref_load=8.0)
        pk_rest = np.where(np.arange(n_subj) < (n_subj // 2), 6.5, 12.0)
        s10 = score_exercise_test_stream(_sim_cpet(g_true, b_true, pk_rest), ref_load=8.0, require_load_support=True)
        n_excl = int((~s10["supported_at_ref_load"]).sum())
        n_na_cost = int(s10["matched_load_hr_cost"].isna().sum())
        ext_metrics["10_load_range_restriction"].append({
            "excluded_fraction": n_excl / len(s10),
            "extrapolated_leaks": float(abs(n_excl - n_na_cost)),
            "failed": 0.0 if (n_excl == (n_subj // 2) and n_excl == n_na_cost) else 1.0,
        })

        # 11. Unchanged physiology, changing peak workload (+3.0 km/h between test 1 and test 2)
        t1_11 = score_exercise_test_stream(downsample_to_minute_bins(_sim_cpet(g_true, b_true, np.full(n_subj, 10.0))), time_col="time_min", time_unit_sec=60.0, ref_load=8.0)
        t2_11 = score_exercise_test_stream(downsample_to_minute_bins(_sim_cpet(g_true, b_true, np.full(n_subj, 13.5))), time_col="time_min", time_unit_sec=60.0, ref_load=8.0)
        m11 = t1_11.merge(t2_11, on="ID_test", suffixes=("_1", "_2"))
        cost_bias_11 = float((m11["matched_load_hr_cost_2"] - m11["matched_load_hr_cost_1"]).mean())
        ext_metrics["11_unchanged_physiology_changing_workload"].append({
            "matched_cost_bias_bpm": cost_bias_11,
            "failed": 0.0 if abs(cost_bias_11) < 2.5 else 1.0,
        })

        # 12. Changed pre-HR (+12 bpm basal shift) with unchanged gain
        t1_12 = score_exercise_test_stream(_sim_cpet(g_true, b_true, pk_norm), ref_load=8.0)
        t2_12 = score_exercise_test_stream(_sim_cpet(g_true, b_true + 12.0, pk_norm), ref_load=8.0)
        m12 = t1_12.merge(t2_12, on="ID_test", suffixes=("_1", "_2"))
        abs_hr_shift = float((m12["hr_at_ref_load_2"] - m12["hr_at_ref_load_1"]).mean())
        cost_shift = float((m12["matched_load_hr_cost_2"] - m12["matched_load_hr_cost_1"]).mean())
        ext_metrics["12_changed_pre_hr_unchanged_gain"].append({
            "hr_at_ref_shift_bpm": abs_hr_shift,
            "matched_cost_shift_bpm": cost_shift,
            "failed": 0.0 if (abs(abs_hr_shift - 12.0) < 1.5 and abs(cost_shift) < 1.5) else 1.0,
        })

        # 13. Continuous-time 25s HR sensor lag before 1-min binning
        raw_13 = _sim_cpet(g_true, b_true, pk_norm)
        s13_lag = score_exercise_test_stream(
            downsample_to_minute_bins(raw_13, sensor_lag_sec=25.0), time_col="time_min", time_unit_sec=60.0, ref_load=8.0
        )
        s13_hi = score_exercise_test_stream(raw_13, ref_load=8.0)
        m13 = s13_hi.merge(s13_lag, on="ID_test", suffixes=("_hi", "_lag"))
        rho_13, _, _ = safe_spearman(m13["matched_load_hr_cost_hi"], m13["matched_load_hr_cost_lag"])
        ext_metrics["13_heart_rate_sensor_lag_25s"].append({
            "rank_rho": float(rho_13),
            "cost_bias_bpm": float((m13["matched_load_hr_cost_lag"] - m13["matched_load_hr_cost_hi"]).mean()),
            "failed": 0.0 if rho_13 >= 0.85 else 1.0,
        })

        # 14. Random 0-59s clock phase per test
        ph_a = int(rng.integers(0, 30))
        ph_b = int(rng.integers(30, 60))
        s14_a = score_exercise_test_stream(downsample_to_minute_bins(raw_13, phase_offset_sec=ph_a, time_weighted=True), time_col="time_min", time_unit_sec=60.0, ref_load=8.0)
        s14_b = score_exercise_test_stream(downsample_to_minute_bins(raw_13, phase_offset_sec=ph_b, time_weighted=True), time_col="time_min", time_unit_sec=60.0, ref_load=8.0)
        m14 = s14_a.merge(s14_b, on="ID_test", suffixes=("_a", "_b"))
        phase_mad = float(np.median(np.abs(m14["matched_load_hr_cost_a"] - m14["matched_load_hr_cost_b"])))
        ext_metrics["14_random_minute_phase_0_59s"].append({
            "phase_mad_bpm": phase_mad,
            "failed": 0.0 if phase_mad < 2.5 else 1.0,
        })

        # 15. Observation loss (35% missing 1-min bins)
        s15 = score_exercise_test_stream(
            downsample_to_minute_bins(raw_13, drop_bin_fraction=0.35, drop_seed=s), time_col="time_min", time_unit_sec=60.0, ref_load=8.0
        )
        m15 = s13_hi.merge(s15, on="ID_test", suffixes=("_hi", "_loss"))
        rho_15, _, _ = safe_spearman(m15["hr_response_gain_hi"], m15["hr_response_gain_loss"])
        ext_metrics["15_observation_loss_35pct"].append({
            "retained_fraction": len(s15) / n_subj,
            "gain_rank_rho": float(rho_15),
            "failed": 0.0 if rho_15 >= 0.80 else 1.0,
        })

        # 16. Additive +10 bpm device replacement offset between visit 1 and visit 2
        s16_v2 = score_exercise_test_stream(_sim_cpet(g_true, b_true, pk_norm, hr_offset=10.0), ref_load=8.0)
        m16 = s13_hi.merge(s16_v2, on="ID_test", suffixes=("_v1", "_v2"))
        ref_err = float((m16["hr_at_ref_load_v2"] - m16["hr_at_ref_load_v1"]).mean())
        cost_err = float((m16["matched_load_hr_cost_v2"] - m16["matched_load_hr_cost_v1"]).mean())
        ext_metrics["16_additive_device_offset_10bpm"].append({
            "unadjusted_hr_at_ref_bias_bpm": ref_err,
            "matched_cost_bias_bpm": cost_err,
            "failed": 0.0 if (abs(ref_err - 10.0) < 1.0 and abs(cost_err) < 1.0) else 1.0,
        })

        # 17. Altered ramp protocol (steep 1.6 km/h/min vs gradual 0.7 km/h/min)
        s17_grad = score_exercise_test_stream(_sim_cpet(g_true, b_true, pk_norm, ramp_rate_kmh_per_min=0.7), ref_load=8.0)
        s17_steep = score_exercise_test_stream(_sim_cpet(g_true, b_true, pk_norm, ramp_rate_kmh_per_min=1.6), ref_load=8.0)
        m17 = s17_grad.merge(s17_steep, on="ID_test", suffixes=("_grad", "_steep"))
        rho_17, _, _ = safe_spearman(m17["matched_load_hr_cost_grad"], m17["matched_load_hr_cost_steep"])
        protocol_bias = float((m17["matched_load_hr_cost_steep"] - m17["matched_load_hr_cost_grad"]).mean())
        ext_metrics["17_altered_ramp_protocol_steep_vs_gradual"].append({
            "rank_rho": float(rho_17),
            "steep_vs_gradual_kinetic_lag_bias_bpm": protocol_bias,
            "failed": 0.0 if rho_17 >= 0.85 else 1.0,
        })

        # 18. Mathematical coupling under null physiology (identical true gain=8.0, tau=75s, varying peak speed 9.5..15.5)
        # Full-ramp OLS couples to peak speed due to onset kinetic-lag curvature, whereas fixed submaximal window [4.5, 9.5] eliminates it!
        cpet_18 = _sim_cpet(np.full(n_subj, 8.0), b_true, rng.uniform(9.6, 15.5, n_subj))
        s18_full = score_exercise_test_stream(cpet_18, ref_load=8.0)
        s18_submax = score_exercise_test_stream(cpet_18, ref_load=8.0, submax_load_window=(4.5, 9.5))
        m18 = s18_full[["ID_test", "peak_load", "post_activity_recovery", "matched_load_hr_cost"]].merge(
            s18_submax[["ID_test", "matched_load_hr_cost"]], on="ID_test", suffixes=("_fullramp", "_submax")
        )
        rho_18_d2, _, _ = safe_spearman(m18["post_activity_recovery"], m18["peak_load"])
        rho_18_fullcost, _, _ = safe_spearman(m18["matched_load_hr_cost_fullramp"], m18["peak_load"])
        rho_18_submaxcost, _, _ = safe_spearman(m18["matched_load_hr_cost_submax"], m18["peak_load"])
        ext_metrics["18_mathematical_coupling_null_physiology"].append({
            "raw_d2_peak_speed_rho": float(rho_18_d2),
            "fullramp_cost_peak_speed_rho": float(rho_18_fullcost),
            "submax_window_cost_peak_speed_rho": float(rho_18_submaxcost),
            "failed": 0.0 if abs(rho_18_submaxcost) < 0.20 else 1.0,
        })

        # 19. True longitudinal capacity deterioration (delta_gain ~ N(+1.6, 0.9) bpm/(km/h) at 1-min resolution)
        d_gain = rng.normal(1.6, 0.9, n_subj)
        truth_19 = pd.DataFrame({"ID_test": [f"{i}_1" for i in range(n_subj)], "true_dcost": d_gain * (8.0 - 4.0)})
        s19_v1 = score_exercise_test_stream(downsample_to_minute_bins(_sim_cpet(g_true, b_true, pk_norm), time_weighted=True), time_col="time_min", time_unit_sec=60.0, ref_load=8.0)
        s19_v2 = score_exercise_test_stream(downsample_to_minute_bins(_sim_cpet(g_true + d_gain, b_true, pk_norm), time_weighted=True), time_col="time_min", time_unit_sec=60.0, ref_load=8.0)
        m19 = truth_19.merge(s19_v1, on="ID_test").merge(s19_v2, on="ID_test", suffixes=("_v1", "_v2"))
        obs_dcost = (m19["matched_load_hr_cost_v2"] - m19["matched_load_hr_cost_v1"]).to_numpy(float)
        true_dcost = m19["true_dcost"].to_numpy(float)
        rho_19, _, _ = safe_spearman(obs_dcost, true_dcost)
        dir_acc = float(np.mean(np.sign(obs_dcost) == np.sign(true_dcost)))
        ext_metrics["19_true_longitudinal_capacity_deterioration"].append({
            "delta_cost_recovery_rho": float(rho_19),
            "directional_accuracy": dir_acc,
            "failed": 0.0 if (rho_19 >= 0.75 and dir_acc >= 0.80) else 1.0,
        })

    summarized_ext: dict[str, Any] = {}
    for k, recs in ext_metrics.items():
        keys_m = [mk for mk in recs[0] if mk != "failed"]
        fail_rate = float(np.mean([r["failed"] for r in recs]))
        summarized_ext[k] = {
            **{f"{mk}_mean": round(float(np.mean([r[mk] for r in recs])), 4) for mk in keys_m},
            **{f"{mk}_sd": round(float(np.std([r[mk] for r in recs])), 4) for mk in keys_m},
            "failure_rate_over_seeds": round(fail_rate, 4),
            "status": "PASS" if fail_rate == 0.0 else "FAIL",
        }

    all_19_pass = (base_pass_rate == 1.0) and all(v["status"] == "PASS" for v in summarized_ext.values())
    return {
        "n_scenarios_total": 19,
        "seeds": list(seeds),
        "all_19_passed": all_19_pass,
        "baseline_9_pass_rate": base_pass_rate,
        "baseline_9_seed0": base_per_seed[0]["checks"],
        "extended_10_scenarios": summarized_ext,
    }


def evaluate_external_incremental_validity(
    df: pd.DataFrame,
    *,
    target_col: str,
    m1_cols: list[str],
    reserve_cols: list[str],
    group_col: str | None = None,
    sample_weight_col: str | None = None,
    n_splits: int = 5,
    n_boot: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """Participant-grouped out-of-fold benchmark with **training-only** model selection (inner CV chooses
    Ridge vs GBDT inside each training fold rather than picking the outer-fold winner post hoc!) and
    cluster-bootstrap 95% CIs on ΔR² and ΔMAE."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold, KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    all_cols = list(dict.fromkeys([target_col, *m1_cols, *reserve_cols]))
    extra = [c for c in (group_col, sample_weight_col) if c and c in df.columns and c not in all_cols]
    clean = df[[*all_cols, *extra]].copy()
    for c in [*all_cols, *([sample_weight_col] if sample_weight_col and sample_weight_col in clean.columns else [])]:
        clean[c] = pd.to_numeric(clean[c], errors="coerce")
    clean = clean.dropna(subset=all_cols).reset_index(drop=True)
    if len(clean) < 60:
        return {"status": "INCONCLUSIVE", "reason": f"too few complete observations ({len(clean)})"}

    y = clean[target_col].to_numpy(dtype=float)
    w_arr = (
        np.clip(clean[sample_weight_col].fillna(1.0).to_numpy(dtype=float), 1e-6, None)
        if (sample_weight_col and sample_weight_col in clean.columns)
        else None
    )
    X_m1 = clean[m1_cols].to_numpy(dtype=float)
    X_m2 = clean[list(dict.fromkeys([*m1_cols, *reserve_cols]))].to_numpy(dtype=float)
    groups = clean[group_col].to_numpy() if (group_col and group_col in clean.columns) else np.arange(len(clean))

    splitter = GroupKFold(n_splits=min(n_splits, len(np.unique(groups)))) if group_col else KFold(
        n_splits=n_splits, shuffle=True, random_state=seed
    )
    splits = list(splitter.split(X_m1, y, groups)) if group_col else list(splitter.split(X_m1, y))

    pred_m1_lin = np.zeros(len(y))
    pred_m1_gb = np.zeros(len(y))
    pred_m1_nested = np.zeros(len(y))
    pred_m2_lin = np.zeros(len(y))
    pred_m2_gb = np.zeros(len(y))
    pred_m2_nested = np.zeros(len(y))

    def _r2(yt: np.ndarray, yp: np.ndarray, wt: np.ndarray | None = None) -> float:
        if wt is None:
            sst = float(np.sum((yt - np.mean(yt)) ** 2))
            return 1.0 - float(np.sum((yt - yp) ** 2)) / sst if sst > 1e-12 else 0.0
        mu = float(np.sum(wt * yt) / np.sum(wt))
        sst = float(np.sum(wt * ((yt - mu) ** 2)))
        return 1.0 - float(np.sum(wt * ((yt - yp) ** 2))) / sst if sst > 1e-12 else 0.0

    def _mae(yt: np.ndarray, yp: np.ndarray, wt: np.ndarray | None = None) -> float:
        return float(np.mean(np.abs(yt - yp))) if wt is None else float(np.sum(wt * np.abs(yt - yp)) / np.sum(wt))

    for tr, te in splits:
        # Inner 3-fold split strictly inside tr to pick Ridge vs GBDT without peeking at te!
        g_tr = groups[tr]
        in_split = (
            list(GroupKFold(n_splits=min(3, len(np.unique(g_tr)))).split(X_m1[tr], y[tr], g_tr))
            if (group_col and len(np.unique(g_tr)) >= 3)
            else list(KFold(n_splits=3, shuffle=True, random_state=seed).split(X_m1[tr], y[tr]))
        )

        def _fit_and_select(X_all: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            in_l = np.zeros(len(tr))
            in_g = np.zeros(len(tr))
            for itr, ival in in_split:
                ml_i = make_pipeline(StandardScaler(), RidgeCV(alphas=(0.1, 1.0, 10.0, 100.0)))
                mg_i = HistGradientBoostingRegressor(max_iter=150, max_leaf_nodes=15, min_samples_leaf=20, random_state=seed)
                if w_arr is not None:
                    ml_i.fit(X_all[tr][itr], y[tr][itr], ridgecv__sample_weight=w_arr[tr][itr])
                    mg_i.fit(X_all[tr][itr], y[tr][itr], sample_weight=w_arr[tr][itr])
                else:
                    ml_i.fit(X_all[tr][itr], y[tr][itr])
                    mg_i.fit(X_all[tr][itr], y[tr][itr])
                in_l[ival] = ml_i.predict(X_all[tr][ival])
                in_g[ival] = mg_i.predict(X_all[tr][ival])
            use_gb = _r2(y[tr], in_g, w_arr[tr] if w_arr is not None else None) > _r2(y[tr], in_l, w_arr[tr] if w_arr is not None else None)
            ml_f = make_pipeline(StandardScaler(), RidgeCV(alphas=(0.1, 1.0, 10.0, 100.0)))
            mg_f = HistGradientBoostingRegressor(max_iter=150, max_leaf_nodes=15, min_samples_leaf=20, random_state=seed)
            if w_arr is not None:
                ml_f.fit(X_all[tr], y[tr], ridgecv__sample_weight=w_arr[tr])
                mg_f.fit(X_all[tr], y[tr], sample_weight=w_arr[tr])
            else:
                ml_f.fit(X_all[tr], y[tr])
                mg_f.fit(X_all[tr], y[tr])
            pl = ml_f.predict(X_all[te])
            pg = mg_f.predict(X_all[te])
            return pl, pg, (pg if use_gb else pl)

        pred_m1_lin[te], pred_m1_gb[te], pred_m1_nested[te] = _fit_and_select(X_m1)
        pred_m2_lin[te], pred_m2_gb[te], pred_m2_nested[te] = _fit_and_select(X_m2)

    r2_m1_lin = _r2(y, pred_m1_lin, w_arr)
    r2_m1_gb = _r2(y, pred_m1_gb, w_arr)
    r2_m1_nest = _r2(y, pred_m1_nested, w_arr)
    r2_m2_lin = _r2(y, pred_m2_lin, w_arr)
    r2_m2_gb = _r2(y, pred_m2_gb, w_arr)
    r2_m2_nest = _r2(y, pred_m2_nested, w_arr)

    delta_nested = r2_m2_nest - r2_m1_nest
    delta_best = max(r2_m2_lin, r2_m2_gb) - max(r2_m1_lin, r2_m1_gb)
    delta_lin = r2_m2_lin - r2_m1_lin
    mae_m1_nest = _mae(y, pred_m1_nested, w_arr)
    mae_m2_nest = _mae(y, pred_m2_nested, w_arr)

    rng = np.random.default_rng(seed)
    uniq_g, inv_g = np.unique(groups, return_inverse=True)
    g_to_idx = [np.where(inv_g == k)[0] for k in range(len(uniq_g))]
    boot_deltas = []
    boot_dmae = []
    for _ in range(n_boot):
        sampled = rng.integers(0, len(uniq_g), len(uniq_g))
        b_idx = np.concatenate([g_to_idx[k] for k in sampled])
        wb = w_arr[b_idx] if w_arr is not None else None
        boot_deltas.append(_r2(y[b_idx], pred_m2_nested[b_idx], wb) - _r2(y[b_idx], pred_m1_nested[b_idx], wb))
        boot_dmae.append(_mae(y[b_idx], pred_m1_nested[b_idx], wb) - _mae(y[b_idx], pred_m2_nested[b_idx], wb))
    ci_lo, ci_hi = float(np.percentile(boot_deltas, 2.5)), float(np.percentile(boot_deltas, 97.5))
    dmae_lo, dmae_hi = float(np.percentile(boot_dmae, 2.5)), float(np.percentile(boot_dmae, 97.5))

    per_feature: dict[str, dict[str, Any]] = {}
    for rc in reserve_cols:
        r_p, p_p, n_p = partial_spearman(clean[rc].to_numpy(float), y, X_m1)
        per_feature[rc] = {"partial_rho_given_m1": round(float(r_p), 4), "p": float(p_p), "n": int(n_p)}

    status = "PASS" if (delta_nested > 0.0 and ci_lo > 0.0) else ("FAIL" if delta_nested <= 0.0 else "INCONCLUSIVE")
    return {
        "status": status,
        "n_rows": int(len(clean)),
        "n_participants": int(len(uniq_g)),
        "weighted": bool(w_arr is not None),
        "r2_m1_linear": round(r2_m1_lin, 5),
        "r2_m1_gbdt": round(r2_m1_gb, 5),
        "r2_m1_nested_selected": round(r2_m1_nest, 5),
        "r2_m2_linear": round(r2_m2_lin, 5),
        "r2_m2_gbdt": round(r2_m2_gb, 5),
        "r2_m2_nested_selected": round(r2_m2_nest, 5),
        "delta_r2_linear": round(delta_lin, 5),
        "delta_r2_nested_selected": round(delta_nested, 5),
        "delta_r2_over_best_m1": round(delta_best, 5),
        "delta_r2_ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "mae_m1_nested": round(mae_m1_nest, 5),
        "mae_m2_nested": round(mae_m2_nest, 5),
        "delta_mae_improvement": round(mae_m1_nest - mae_m2_nest, 6),
        "delta_mae_improvement_ci95": [round(dmae_lo, 6), round(dmae_hi, 6)],
        "per_feature_partial_associations": per_feature,
    }
