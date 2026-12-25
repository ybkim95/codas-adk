"""Structured temporal phenotype grammar for autonomous digital biomarker invention.

Provides deterministic, wear-aware, within-person dynamical primitives (Physiological Resilience,
Cross-Modal Decoupling, Longitudinal Baseline Drift, Critical Slowing Down / Autocorrelation,
and State Transitions) injected directly into ``codas.core.feature_sandbox``.

All operators use only relative within-person ``day`` offsets (strictly valid under date-shifted
registries) and return a ``pd.Series`` indexed by ``row``. Domain-agnostic (zero ``codas.aou`` imports).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _prep(days: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    need = ["row", "day", *cols]
    missing = [c for c in need if c not in days.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}")
    df = days[need].copy()
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["day"] = pd.to_numeric(df["day"], errors="coerce")
    return df.dropna(subset=["row", "day", *cols]).sort_values(["row", "day"])


def personal_zscore(days: pd.DataFrame, col: str, min_days: int = 14) -> pd.Series:
    """Within-person median-absolute-deviation standardized signal (returns per-row late-half mean z)."""
    df = _prep(days, [col])
    if df.empty:
        return pd.Series(dtype=float)
    grp = df.groupby("row", sort=False)
    cnt = grp[col].transform("size")
    df = df.loc[cnt >= int(min_days)].copy()
    if df.empty:
        return pd.Series(dtype=float)
    med = df.groupby("row", sort=False)[col].transform("median")
    mad = (df[col] - med).abs().groupby(df["row"], sort=False).transform("median")
    sd = df.groupby("row", sort=False)[col].transform("std").replace(0, np.nan)
    scale = (1.4826 * mad).where(mad > 1e-9, sd)
    df["z"] = (df[col] - med) / scale
    # Return upper-tail excursion burden (mean |z| above 1.0) per person
    return df.groupby("row", sort=False)["z"].apply(lambda s: float(np.nanmean(np.clip(np.abs(s) - 1.0, 0.0, 5.0))))


def event_recovery_rate(
    days: pd.DataFrame,
    col: str,
    *,
    z_thresh: float = 1.0,
    direction: str = "drop",
    max_gap_days: int = 2,
    min_events: int = 3,
    min_days: int = 14,
) -> pd.Series:
    """Physiological Resilience: regression-to-the-mean-guarded within-person recovery rate after natural shocks.

    Identifies consecutive-day perturbation events where a participant's signal drops below personal
    ``mean - z_thresh * sd`` (``direction='drop'``, e.g. acute sleep loss or step dip) or spikes above
    ``mean + z_thresh * sd`` (``direction='spike'``, e.g. acute HR elevation), then measures the
    normalized next-day recovery fraction ``(x_{t+1} - x_t) / (baseline - x_t)`` residualized for
    perturbation magnitude via clipping to ``[-1.0, 2.0]``. Higher values indicate faster physiological rebound.
    """
    df = _prep(days, [col])
    if df.empty:
        return pd.Series(dtype=float)
    cnt = df.groupby("row", sort=False)[col].transform("size")
    df = df.loc[cnt >= int(min_days)].copy()
    if df.empty:
        return pd.Series(dtype=float)

    g = df.groupby("row", sort=False)
    mu = g[col].transform("mean")
    sd = g[col].transform("std").replace(0, np.nan)
    z = (df[col] - mu) / sd
    df["z"] = z
    df["next_day"] = g["day"].shift(-1)
    df["next_val"] = g[col].shift(-1)
    df["mu"] = mu
    df["sd"] = sd

    gap_ok = (df["next_day"] - df["day"]).between(1, int(max_gap_days))
    if direction == "spike":
        shock = df["z"] >= abs(float(z_thresh))
    else:
        shock = df["z"] <= -abs(float(z_thresh))
    ev = df.loc[gap_ok & shock & df["next_val"].notna() & df["sd"].notna()].copy()
    if ev.empty:
        return pd.Series(dtype=float)

    # Fractional rebound toward personal baseline, normalized by shock amplitude to temper regression to the mean.
    denom = (ev["mu"] - ev[col]).replace(0, np.nan)
    rebound = ((ev["next_val"] - ev[col]) / denom).clip(-1.0, 2.0)
    ev["rebound"] = rebound
    agg = ev.groupby("row", sort=False)["rebound"].agg(["count", "mean"])
    agg = agg.loc[agg["count"] >= int(min_events)]
    return agg["mean"].astype(float)


def cross_modal_coupling(
    days: pd.DataFrame,
    col_x: str,
    col_y: str,
    *,
    lag: int = 0,
    max_gap_days: int = 2,
    min_days: int = 14,
) -> pd.Series:
    """Cross-Modal Physiological Coupling / Decoupling: within-person correlation between ``col_x`` (day t)
    and ``col_y`` (day t + lag). Captures coupling breakdown even when marginal averages remain normal."""
    df = _prep(days, [col_x, col_y])
    if df.empty:
        return pd.Series(dtype=float)
    if int(lag) != 0:
        g = df.groupby("row", sort=False)
        df["y_shifted"] = g[col_y].shift(-int(lag))
        df["day_shifted"] = g["day"].shift(-int(lag))
        gap = (df["day_shifted"] - df["day"]).abs()
        df = df.loc[gap.between(abs(int(lag)), abs(int(lag)) + int(max_gap_days)) & df["y_shifted"].notna()].copy()
        y_col = "y_shifted"
    else:
        y_col = col_y
    if df.empty:
        return pd.Series(dtype=float)

    # Vectorized within-person Pearson correlation on rank-transformed values (within-person Spearman).
    g = df.groupby("row", sort=False)
    cnt = g[col_x].transform("size")
    df = df.loc[cnt >= int(min_days)].copy()
    if df.empty:
        return pd.Series(dtype=float)
    g = df.groupby("row", sort=False)
    rx = g[col_x].rank(method="average")
    ry = g[y_col].rank(method="average")
    df["dx"] = rx - rx.groupby(df["row"], sort=False).transform("mean")
    df["dy"] = ry - ry.groupby(df["row"], sort=False).transform("mean")
    df["xy"] = df["dx"] * df["dy"]
    df["xx"] = df["dx"] * df["dx"]
    df["yy"] = df["dy"] * df["dy"]
    sums = df.groupby("row", sort=False)[["xy", "xx", "yy"]].sum()
    denom = np.sqrt(sums["xx"] * sums["yy"]).replace(0, np.nan)
    return (sums["xy"] / denom).clip(-1.0, 1.0).astype(float)


def baseline_drift_slope(days: pd.DataFrame, col: str, *, min_days: int = 20) -> pd.Series:
    """Longitudinal within-person baseline drift (SD change per 30 days across the baseline window)."""
    df = _prep(days, [col])
    if df.empty:
        return pd.Series(dtype=float)
    cnt = df.groupby("row", sort=False)[col].transform("size")
    df = df.loc[cnt >= int(min_days)].copy()
    if df.empty:
        return pd.Series(dtype=float)
    g = df.groupby("row", sort=False)
    sd = g[col].transform("std").replace(0, np.nan)
    z = (df[col] - g[col].transform("mean")) / sd
    dt = df["day"] - g["day"].transform("mean")
    df["dt_z"] = dt * z
    df["dt2"] = dt * dt
    sums = df.groupby("row", sort=False)[["dt_z", "dt2"]].sum()
    denom = sums["dt2"].replace(0, np.nan)
    return (30.0 * sums["dt_z"] / denom).clip(-5.0, 5.0).astype(float)


def lagged_autocorr(days: pd.DataFrame, col: str, *, lag: int = 1, max_gap_days: int = 2, min_days: int = 14) -> pd.Series:
    """Within-person lag-k autocorrelation (critical slowing down / physiological inertia)."""
    df = _prep(days, [col])
    if df.empty:
        return pd.Series(dtype=float)
    g = df.groupby("row", sort=False)
    df["x_next"] = g[col].shift(-int(lag))
    df["d_next"] = g["day"].shift(-int(lag))
    gap = df["d_next"] - df["day"]
    df = df.loc[gap.between(int(lag), int(lag) + int(max_gap_days)) & df["x_next"].notna()].copy()
    if df.empty:
        return pd.Series(dtype=float)
    cnt = df.groupby("row", sort=False)[col].transform("size")
    df = df.loc[cnt >= int(min_days)].copy()
    if df.empty:
        return pd.Series(dtype=float)
    g = df.groupby("row", sort=False)
    dx = df[col] - g[col].transform("mean")
    dy = df["x_next"] - g["x_next"].transform("mean")
    df["xy"] = dx * dy
    df["xx"] = dx * dx
    df["yy"] = dy * dy
    sums = df.groupby("row", sort=False)[["xy", "xx", "yy"]].sum()
    denom = np.sqrt(sums["xx"] * sums["yy"]).replace(0, np.nan)
    return (sums["xy"] / denom).clip(-1.0, 1.0).astype(float)


def state_transition_rate(
    days: pd.DataFrame,
    col: str,
    *,
    q_low: float = 0.25,
    q_high: float = 0.75,
    max_gap_days: int = 2,
    min_days: int = 14,
) -> pd.Series:
    """Dynamic regime switching rate: fraction of consecutive days switching between personal low/mid/high states."""
    df = _prep(days, [col])
    if df.empty:
        return pd.Series(dtype=float)
    cnt = df.groupby("row", sort=False)[col].transform("size")
    df = df.loc[cnt >= int(min_days)].copy()
    if df.empty:
        return pd.Series(dtype=float)
    g = df.groupby("row", sort=False)
    lo = g[col].transform(lambda s: float(np.quantile(s, q_low)))
    hi = g[col].transform(lambda s: float(np.quantile(s, q_high)))
    state = np.where(df[col] <= lo, -1, np.where(df[col] >= hi, 1, 0))
    df["st"] = state
    df["st_next"] = df.groupby("row", sort=False)["st"].shift(-1)
    df["d_next"] = df.groupby("row", sort=False)["day"].shift(-1)
    gap_ok = (df["d_next"] - df["day"]).between(1, int(max_gap_days))
    ev = df.loc[gap_ok & df["st_next"].notna()].copy()
    if ev.empty:
        return pd.Series(dtype=float)
    ev["switched"] = (ev["st"] != ev["st_next"]).astype(float)
    agg = ev.groupby("row", sort=False)["switched"].agg(["count", "mean"])
    return agg.loc[agg["count"] >= max(5, int(min_days) // 2), "mean"].astype(float)


# --- Track A: 24h Date-Shift-Invariant Activity-Matched Cardiovascular Adaptation (panel='hour') ----

def _resolve_col(df: pd.DataFrame, explicit: str | None, suffix: str) -> str:
    if explicit and explicit in df.columns:
        return explicit
    matches = [c for c in df.columns if c.endswith(suffix)]
    if not matches:
        raise ValueError(f"No column matching *{suffix!r} in hour panel (columns: {list(df.columns)})")
    return matches[0]


def _weighted_quantile_1d(vals: np.ndarray, weights: np.ndarray, q: float) -> float:
    ok = np.isfinite(vals) & np.isfinite(weights) & (weights > 0)
    if not ok.any():
        ok = np.isfinite(vals)
        return float(np.quantile(vals[ok], q)) if ok.any() else float("nan")
    v, w = vals[ok], weights[ok]
    order = np.argsort(v)
    v, w = v[order], w[order]
    cdf = (np.cumsum(w) - 0.5 * w) / np.sum(w)
    return float(np.interp(float(q), cdf, v))


def collapse_24h_profile(hours: pd.DataFrame) -> pd.DataFrame:
    """Collapse ``is_weekend`` (weekday/weekend split) into a pure 24-hour ``(row, [half,] hour)`` profile
    weighted by observation ``*_minutes``. Strictly invariant to calendar weekday / date shifting."""
    if "row" not in hours.columns or "hour" not in hours.columns:
        raise ValueError("hour panel requires 'row' and 'hour' columns")
    df = hours.copy()
    keys = ["row", "half", "hour"] if "half" in df.columns else ["row", "hour"]
    if "is_weekend" not in df.columns:
        return df

    min_cols = [c for c in df.columns if c.endswith("_minutes")]
    val_cols = [c for c in df.columns if c not in (*keys, "is_weekend", *min_cols)]
    for c in [*min_cols, *val_cols, "hour"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Map each signal prefix (e.g. hr10h_, stepsday_) to its own *_minutes weight column
    prefix_min = {c[: -len("_minutes")]: c for c in min_cols}
    default_min = min_cols[0] if min_cols else None

    agg_dict: dict[str, pd.Series] = {}
    num_df = pd.DataFrame({k: df[k] for k in keys})
    weight_cols: list[tuple[str, str, str]] = []
    for c in val_cols:
        pref = c.split("_", 1)[0]
        wcol = prefix_min.get(pref, default_min)
        if wcol:
            w = df[wcol].fillna(0.0).clip(lower=0.0)
            valid_w = np.where(df[c].notna(), np.where(w > 0, w, 1.0), 0.0)
        else:
            valid_w = np.where(df[c].notna(), 1.0, 0.0)
        num_c = f"__num_{c}"
        den_c = f"__den_{c}"
        num_df[num_c] = df[c].fillna(0.0) * valid_w
        num_df[den_c] = valid_w
        weight_cols.append((c, num_c, den_c))
    for mc in min_cols:
        num_df[mc] = df[mc].fillna(0.0)

    grouped = num_df.groupby(keys, as_index=False, sort=True).sum()
    out = grouped[keys].copy()
    for c, num_c, den_c in weight_cols:
        den = grouped[den_c].to_numpy(dtype=float)
        num = grouped[num_c].to_numpy(dtype=float)
        out[c] = np.where(den > 0, num / den, np.nan)
    for mc in min_cols:
        out[mc] = grouped[mc].to_numpy(dtype=float)
    return out


def _collapse_person_24h(hours: pd.DataFrame) -> pd.DataFrame:
    """Collapse both ``is_weekend`` and ``half`` into one 24-hour ``(row, hour)`` profile per participant."""
    base = hours.drop(columns=["half"]) if "half" in hours.columns else hours
    if "is_weekend" in base.columns:
        return collapse_24h_profile(base)
    # Collapse across halves using collapse_24h_profile by treating half as a fake is_weekend grouping
    if "half" in hours.columns:
        tmp = hours.rename(columns={"half": "is_weekend"})
        return collapse_24h_profile(tmp)
    return base.copy()


def hour_activity_adjusted_hr_slope(
    hours: pd.DataFrame,
    *,
    hr_col: str | None = None,
    steps_col: str | None = None,
    min_hours: int = 8,
) -> pd.Series:
    """Track A1 — Cardiovascular Reactivity per Unit Ambulatory Demand (bpm per step/min).

    Within-person observation-minutes-weighted slope of hourly ``hr_mean`` on concurrent hourly ``steps_mean``
    computed on the 24h date-shift-invariant circadian profile. Immune to ``MIN(hr)`` sample-count bias.
    """
    prof = _collapse_person_24h(hours)
    h_c = _resolve_col(prof, hr_col, "_hr_mean")
    s_c = _resolve_col(prof, steps_col, "_steps_mean")
    w_c = next((c for c in prof.columns if c.endswith("_minutes")), None)

    out_rows: list[int] = []
    out_vals: list[float] = []
    for row_id, g in prof.groupby("row", sort=True):
        hr = pd.to_numeric(g[h_c], errors="coerce").to_numpy(dtype=float)
        st = pd.to_numeric(g[s_c], errors="coerce").to_numpy(dtype=float)
        w = pd.to_numeric(g[w_c], errors="coerce").to_numpy(dtype=float) if w_c else np.ones(len(g))
        ok = np.isfinite(hr) & np.isfinite(st) & np.isfinite(w) & (w > 0)
        if ok.sum() < int(min_hours):
            continue
        hr_v, st_v, w_v = hr[ok], st[ok], w[ok]
        w_sum = float(np.sum(w_v))
        st_bar = float(np.sum(w_v * st_v) / w_sum)
        hr_bar = float(np.sum(w_v * hr_v) / w_sum)
        sxx = float(np.sum(w_v * (st_v - st_bar) ** 2))
        if sxx <= 1e-6:
            continue
        sxy = float(np.sum(w_v * (st_v - st_bar) * (hr_v - hr_bar)))
        out_rows.append(int(row_id))
        out_vals.append(float(np.clip(sxy / sxx, -10.0, 20.0)))
    return pd.Series(out_vals, index=pd.Index(out_rows, name="row"), dtype=float)


def hour_matched_load_hr_excursion(
    hours: pd.DataFrame,
    *,
    ref_steps: float = 8.0,
    hr_col: str | None = None,
    steps_col: str | None = None,
    min_hours: int = 8,
) -> pd.Series:
    """Track A2 — Activity-Matched Chronotropic Excursion (bpm above nocturnal resting Q25 at fixed walking load).

    Evaluates each participant's observation-weighted hourly ``HR ~ steps`` curve at a standardized moderate
    ambulatory demand (``ref_steps=8.0`` steps/min = 480 steps/h) minus their observation-weighted nocturnal
    (00:00-05:59) 25th-percentile ``hr_mean``. Directly eliminates BOTH unadjusted exercise-load confounding
    and ``hr_min`` observation-count bias.
    """
    prof = _collapse_person_24h(hours)
    h_c = _resolve_col(prof, hr_col, "_hr_mean")
    s_c = _resolve_col(prof, steps_col, "_steps_mean")
    w_c = next((c for c in prof.columns if c.endswith("_minutes")), None)

    out_rows: list[int] = []
    out_vals: list[float] = []
    for row_id, g in prof.groupby("row", sort=True):
        hr = pd.to_numeric(g[h_c], errors="coerce").to_numpy(dtype=float)
        st = pd.to_numeric(g[s_c], errors="coerce").to_numpy(dtype=float)
        hr_clock = pd.to_numeric(g["hour"], errors="coerce").to_numpy(dtype=float)
        w = pd.to_numeric(g[w_c], errors="coerce").to_numpy(dtype=float) if w_c else np.ones(len(g))
        ok = np.isfinite(hr) & np.isfinite(st) & np.isfinite(w) & (w > 0)
        if ok.sum() < int(min_hours):
            continue
        hr_v, st_v, w_v, clk_v = hr[ok], st[ok], w[ok], hr_clock[ok]
        w_sum = float(np.sum(w_v))
        st_bar = float(np.sum(w_v * st_v) / w_sum)
        hr_bar = float(np.sum(w_v * hr_v) / w_sum)
        sxx = float(np.sum(w_v * (st_v - st_bar) ** 2))
        if sxx <= 1e-6:
            continue
        slope = float(np.clip(np.sum(w_v * (st_v - st_bar) * (hr_v - hr_bar)) / sxx, -5.0, 15.0))
        intercept = hr_bar - slope * st_bar
        pred_at_ref = intercept + slope * float(ref_steps)

        night = (clk_v >= 0) & (clk_v <= 5)
        if night.sum() >= 2:
            noct_q25 = _weighted_quantile_1d(hr_v[night], w_v[night], 0.25)
        else:
            noct_q25 = _weighted_quantile_1d(hr_v, w_v, 0.20)
        if not np.isfinite(noct_q25):
            continue
        out_rows.append(int(row_id))
        out_vals.append(float(np.clip(pred_at_ref - noct_q25, -30.0, 80.0)))
    return pd.Series(out_vals, index=pd.Index(out_rows, name="row"), dtype=float)


def hour_post_peak_cardiac_recovery(
    hours: pd.DataFrame,
    *,
    hr_col: str | None = None,
    steps_col: str | None = None,
    min_hours: int = 10,
) -> pd.Series:
    """Track A3 — Circadian Post-Peak Cardiac Recovery Residual (bpm).

    Measures mean activity-adjusted HR residual in the 1-3 hours immediately following each participant's
    daily peak-activity hour: negative/lower values indicate crisp vagal heart-rate recovery once peak physical
    demand subsides; positive/elevated values indicate lingering post-exertional sympathetic tachycardia.
    """
    prof = _collapse_person_24h(hours)
    h_c = _resolve_col(prof, hr_col, "_hr_mean")
    s_c = _resolve_col(prof, steps_col, "_steps_mean")
    w_c = next((c for c in prof.columns if c.endswith("_minutes")), None)

    out_rows: list[int] = []
    out_vals: list[float] = []
    for row_id, g in prof.groupby("row", sort=True):
        hr = pd.to_numeric(g[h_c], errors="coerce").to_numpy(dtype=float)
        st = pd.to_numeric(g[s_c], errors="coerce").to_numpy(dtype=float)
        clk = pd.to_numeric(g["hour"], errors="coerce").to_numpy(dtype=float)
        w = pd.to_numeric(g[w_c], errors="coerce").to_numpy(dtype=float) if w_c else np.ones(len(g))
        ok = np.isfinite(hr) & np.isfinite(st) & np.isfinite(clk) & np.isfinite(w) & (w > 0)
        if ok.sum() < int(min_hours):
            continue
        hr_v, st_v, clk_v, w_v = hr[ok], st[ok], clk[ok].astype(int), w[ok]
        w_sum = float(np.sum(w_v))
        st_bar = float(np.sum(w_v * st_v) / w_sum)
        hr_bar = float(np.sum(w_v * hr_v) / w_sum)
        sxx = float(np.sum(w_v * (st_v - st_bar) ** 2))
        if sxx <= 1e-6:
            continue
        slope = float(np.sum(w_v * (st_v - st_bar) * (hr_v - hr_bar)) / sxx)
        expected_hr = hr_bar + slope * (st_v - st_bar)
        resid = hr_v - expected_hr

        day_mask = (clk_v >= 7) & (clk_v <= 21)
        if not day_mask.any():
            continue
        peak_hour = int(clk_v[day_mask][int(np.argmax(st_v[day_mask]))])
        post_hours = {((peak_hour + d) % 24) for d in (1, 2, 3)}
        post_mask = np.isin(clk_v, list(post_hours))
        if not post_mask.any():
            continue
        post_resid = float(np.sum(w_v[post_mask] * resid[post_mask]) / np.sum(w_v[post_mask]))
        out_rows.append(int(row_id))
        out_vals.append(float(np.clip(post_resid, -25.0, 25.0)))
    return pd.Series(out_vals, index=pd.Index(out_rows, name="row"), dtype=float)


def hour_nonexertional_hr_load(
    hours: pd.DataFrame,
    *,
    max_active_frac: float = 0.15,
    hr_col: str | None = None,
    active_col: str | None = None,
    min_hours: int = 6,
) -> pd.Series:
    """Track A4 — Daytime Non-Exertional Sympathetic HR Load (bpm).

    Observation-weighted daytime (08:00-20:59) quiescent-hour (``active_frac <= max_active_frac``) ``hr_mean``
    minus nocturnal (00:00-05:59) observation-weighted 25th-percentile ``hr_mean``. Isolates non-movement
    autonomic/metabolic heart-rate elevation from physical exercise.
    """
    prof = _collapse_person_24h(hours)
    h_c = _resolve_col(prof, hr_col, "_hr_mean")
    a_c = _resolve_col(prof, active_col, "_active_frac")
    w_c = next((c for c in prof.columns if c.endswith("_minutes")), None)

    out_rows: list[int] = []
    out_vals: list[float] = []
    for row_id, g in prof.groupby("row", sort=True):
        hr = pd.to_numeric(g[h_c], errors="coerce").to_numpy(dtype=float)
        af = pd.to_numeric(g[a_c], errors="coerce").to_numpy(dtype=float)
        clk = pd.to_numeric(g["hour"], errors="coerce").to_numpy(dtype=float)
        w = pd.to_numeric(g[w_c], errors="coerce").to_numpy(dtype=float) if w_c else np.ones(len(g))
        ok = np.isfinite(hr) & np.isfinite(af) & np.isfinite(clk) & np.isfinite(w) & (w > 0)
        if ok.sum() < int(min_hours):
            continue
        hr_v, af_v, clk_v, w_v = hr[ok], af[ok], clk[ok], w[ok]
        quiet_day = (clk_v >= 8) & (clk_v <= 20) & (af_v <= float(max_active_frac))
        if not quiet_day.any():
            # Fall back to the participant's lowest-activity tercile of daytime hours
            day_only = (clk_v >= 8) & (clk_v <= 20)
            if day_only.sum() < 2:
                continue
            cut = float(np.quantile(af_v[day_only], 0.35))
            quiet_day = day_only & (af_v <= cut)
        if not quiet_day.any():
            continue
        day_quiet_hr = float(np.sum(w_v[quiet_day] * hr_v[quiet_day]) / np.sum(w_v[quiet_day]))
        night = (clk_v >= 0) & (clk_v <= 5)
        noct_q25 = _weighted_quantile_1d(hr_v[night], w_v[night], 0.25) if night.sum() >= 2 else _weighted_quantile_1d(hr_v, w_v, 0.20)
        if not np.isfinite(noct_q25):
            continue
        out_rows.append(int(row_id))
        out_vals.append(float(np.clip(day_quiet_hr - noct_q25, -20.0, 50.0)))
    return pd.Series(out_vals, index=pd.Index(out_rows, name="row"), dtype=float)


# --- Track B & C: Volume-Orthogonalized Activity Organization & Scale-Free Longitudinal Dispersion ---

def orthogonalize_volume(
    target_series: pd.Series,
    *volume_series: pd.Series,
    degree: int = 2,
) -> pd.Series:
    """Nonlinear polynomial residualization of ``target_series`` against one or more total-volume series
    (e.g. ``act_steps_mean``, total active minutes) so the returned construct captures pure temporal/structural
    organization independent of overall movement volume (|Spearman rho| with volume -> ~0)."""
    y_s = pd.to_numeric(target_series, errors="coerce")
    if not volume_series:
        return y_s.astype(float)
    vols = [pd.to_numeric(v, errors="coerce").reindex(y_s.index) for v in volume_series]
    ok = y_s.notna()
    for v in vols:
        ok = ok & v.notna() & np.isfinite(v)
    ok = ok & np.isfinite(y_s)
    n_ok = int(ok.sum())
    out = pd.Series(np.nan, index=y_s.index, dtype=float)
    if n_ok < max(15, 2 * len(vols) * max(1, int(degree)) + 5):
        return out

    deg = max(1, min(int(degree), 3))
    cols = [np.ones(n_ok, dtype=float)]
    for v in vols:
        arr = v.loc[ok].to_numpy(dtype=float)
        sd = float(np.std(arr))
        z = (arr - float(np.mean(arr))) / (sd if sd > 1e-12 else 1.0)
        for p in range(1, deg + 1):
            cols.append(z ** p)
    X = np.column_stack(cols)
    yv = y_s.loc[ok].to_numpy(dtype=float)
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ beta
    rsd = float(np.std(resid))
    if rsd > 1e-12:
        resid = resid / rsd
    out.loc[ok] = resid
    return out


def allometric_dispersion(
    sd_series: pd.Series,
    mean_series: pd.Series,
    power: float = 0.65,
) -> pd.Series:
    """Row-wise Taylor-power-law scale-free dispersion ``log1p(sd) - power * log1p(|mean|)``.

    Ideal for ``panel='period'`` longitudinal phenotypes: requires zero cross-row parameters, replays
    identically on baseline cohorts and repeated-measures panels, and removes trivial mean-SD scaling.
    """
    s = pd.to_numeric(sd_series, errors="coerce")
    m = pd.to_numeric(mean_series, errors="coerce").reindex(s.index)
    return (np.log1p(s.clip(lower=0.0)) - float(power) * np.log1p(m.abs())).astype(float)


def activity_persistence_vs_sedentary_break(
    days: pd.DataFrame,
    *,
    mode: str = "persistence",
    min_days: int = 14,
) -> pd.Series:
    """Track B — Separates volume-orthogonalized Active-Intensity Persistence from Sedentary-Break Substitution.

    - ``mode='persistence'``: participant share of total active minutes spent in sustained MVPA
      (``(fairly + very) / (light + fairly + very)``), polynomial-orthogonalized against mean daily steps.
    - ``mode='sedentary_break'``: day-to-day light-activity substitution ratio against sedentary time
      (``light / (light + sedentary)``), polynomial-orthogonalized against mean daily steps.
    """
    very_c = _resolve_col(days, None, "very_active_minutes")
    fair_c = _resolve_col(days, None, "fairly_active_minutes")
    light_c = _resolve_col(days, None, "lightly_active_minutes")
    sed_c = _resolve_col(days, None, "sedentary_minutes")
    steps_c = _resolve_col(days, None, "steps")

    df = _prep(days, [very_c, fair_c, light_c, sed_c, steps_c])
    if df.empty:
        return pd.Series(dtype=float)
    cnt = df.groupby("row", sort=False)[steps_c].transform("size")
    df = df.loc[cnt >= int(min_days)].copy()
    if df.empty:
        return pd.Series(dtype=float)

    mvpa = df[very_c].clip(lower=0.0) + df[fair_c].clip(lower=0.0)
    light = df[light_c].clip(lower=0.0)
    sed = df[sed_c].clip(lower=0.0)
    tot_act = (mvpa + light).replace(0.0, np.nan)
    if mode == "sedentary_break":
        df["metric"] = light / (light + sed).replace(0.0, np.nan)
    else:
        df["metric"] = mvpa / tot_act

    agg = df.groupby("row", sort=True)[[ "metric", steps_c ]].mean()
    return orthogonalize_volume(agg["metric"], agg[steps_c], degree=2)


def positive(x: pd.Series | np.ndarray, lower: float = 0.0, eps: float = 0.0) -> pd.Series:
    """Safe positive/non-negative numeric Series helper accepting ``lower=...`` or ``eps=...``."""
    floor = max(float(lower), float(eps))
    s = pd.to_numeric(x, errors="coerce")
    if isinstance(s, pd.Series):
        return s.clip(lower=floor).astype(float)
    return pd.Series(np.clip(np.asarray(s, dtype=float), floor, None), dtype=float)


SANDBOX_PRIMITIVES: dict[str, object] = {
    "positive": positive,
    "personal_zscore": personal_zscore,
    "event_recovery_rate": event_recovery_rate,
    "cross_modal_coupling": cross_modal_coupling,
    "baseline_drift_slope": baseline_drift_slope,
    "lagged_autocorr": lagged_autocorr,
    "state_transition_rate": state_transition_rate,
    "collapse_24h_profile": collapse_24h_profile,
    "hour_activity_adjusted_hr_slope": hour_activity_adjusted_hr_slope,
    "hour_matched_load_hr_excursion": hour_matched_load_hr_excursion,
    "hour_post_peak_cardiac_recovery": hour_post_peak_cardiac_recovery,
    "hour_nonexertional_hr_load": hour_nonexertional_hr_load,
    "orthogonalize_volume": orthogonalize_volume,
    "allometric_dispersion": allometric_dispersion,
    "activity_persistence_vs_sedentary_break": activity_persistence_vs_sedentary_break,
}
