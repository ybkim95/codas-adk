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


SANDBOX_PRIMITIVES: dict[str, object] = {
    "personal_zscore": personal_zscore,
    "event_recovery_rate": event_recovery_rate,
    "cross_modal_coupling": cross_modal_coupling,
    "baseline_drift_slope": baseline_drift_slope,
    "lagged_autocorr": lagged_autocorr,
    "state_transition_rate": state_transition_rate,
}
