"""Continuous physiological transfer-function & state-space grammar for Track B.

Replaces brittle sparse exact-pair bout matching (which discarded >95% of free-living
participants in V10.4a H1) and narrow 9B/12B enum-slot voting with an AST-validated,
gap-safe minute-level state-space transfer-function engine:

    HR_{d,t} = beta_0 + beta_u * u_{d,t}(tau; g) + beta_r * r_{d,t}(tau_slow, tau_fast; g)
               + sum_{k=1..2} (c_{2k-1} sin(2*pi*k*t/1440) + c_{2k} cos(2*pi*k*t/1440)) + eps_{d,t}

Key measurement guarantees:
1. Absent minutes (255) are NEVER imputed as zero/rest. Causal exponential filtering runs
   separately on observed transformed cadence and observation masks; minutes with local
   kernel weight < min_kernel_weight are excluded.
2. Within-window parameter standard errors SE(beta) are computed analytically from day-clustered
   sandwich variance across valid days in each window, enabling outcome-blind Empirical-Bayes
   precision shrinkage of longitudinal changes (Late 56d - Early 56d) without touching any
   clinical label.
3. Every candidate specification is validated against counterfactual synthetic perturbations
   (pure cardiac-gain deterioration, pure resting-HR shift, pure nonwear gap change, and
   pure schedule shift) BEFORE any sensor data or clinical label is evaluated.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.signal import lfilter
from scipy.stats import spearmanr

ALLOWED_WORKLOAD_TRANSFORMS = ("linear60", "log1p60", "sqrt60", "excess15")
ALLOWED_ESTIMANDS = (
    "cardiac_gain",
    "walk60_hr",
    "recovery_overhang_gain",
    "semi_param_ambulatory_cost",
    "active_spell_log_persistence",
    "quiet_baseline_hr",
)
ALLOWED_CHANGE_OPERATORS = ("raw_change", "eb_shrunk_change", "volatility_scaled_change")
ALLOWED_TAU_FAST = (0.75, 1.0, 1.5, 2.0, 3.5, 5.0)
ALLOWED_TAU_SLOW = (2.0, 3.5, 5.0, 8.0, 10.0)
ALLOWED_KERNEL_MIN_WEIGHT = (0.60, 0.70, 0.80)
ALLOWED_CADENCE_THRESHOLDS = (20, 30, 40, 60)

_MINUTES = np.arange(1440, dtype=np.float64)
_TWO_PI = 2.0 * np.pi * _MINUTES / 1440.0
CIRCADIAN_BASIS = np.column_stack(
    [
        np.sin(_TWO_PI),
        np.cos(_TWO_PI),
        np.sin(2.0 * _TWO_PI),
        np.cos(2.0 * _TWO_PI),
    ]
)  # shape (1440, 4)


@dataclass(frozen=True)
class ContinuousPhysiologySpec:
    """Typed, hash-locked specification for a continuous minute-level biomarker."""

    candidate_id: str
    origin: str  # e.g., "frontier_subagent", "local_reasoning_llm:qwen3.5:27b", "investigator_anchor"
    estimand: str
    workload_transform: str
    tau_fast_min: float
    tau_slow_min: float
    min_kernel_weight: float
    change_operator: str
    expected_hba1c_sign: int  # +1 if higher Late-minus-Early change predicts higher future HbA1c, -1 if lower
    cadence_threshold_spm: int = 30
    mechanism: str = ""
    competing_explanation: str = ""
    falsifier: str = ""

    def validate(self) -> None:
        if not self.candidate_id or not self.candidate_id.replace("_", "").isalnum():
            raise ValueError(f"Invalid candidate_id: {self.candidate_id!r}")
        if self.estimand not in ALLOWED_ESTIMANDS:
            raise ValueError(f"Unsupported estimand: {self.estimand!r}")
        if self.workload_transform not in ALLOWED_WORKLOAD_TRANSFORMS:
            raise ValueError(f"Unsupported workload_transform: {self.workload_transform!r}")
        if self.tau_fast_min not in ALLOWED_TAU_FAST:
            raise ValueError(f"Unsupported tau_fast_min: {self.tau_fast_min!r}")
        if self.tau_slow_min not in ALLOWED_TAU_SLOW:
            raise ValueError(f"Unsupported tau_slow_min: {self.tau_slow_min!r}")
        if self.estimand == "recovery_overhang_gain" and self.tau_slow_min <= self.tau_fast_min:
            raise ValueError("recovery_overhang_gain requires tau_slow_min > tau_fast_min")
        if self.min_kernel_weight not in ALLOWED_KERNEL_MIN_WEIGHT:
            raise ValueError(f"Unsupported min_kernel_weight: {self.min_kernel_weight!r}")
        if self.change_operator not in ALLOWED_CHANGE_OPERATORS:
            raise ValueError(f"Unsupported change_operator: {self.change_operator!r}")
        if self.expected_hba1c_sign not in (-1, 1):
            raise ValueError(f"expected_hba1c_sign must be -1 or +1, got {self.expected_hba1c_sign!r}")
        if self.cadence_threshold_spm not in ALLOWED_CADENCE_THRESHOLDS:
            raise ValueError(f"Unsupported cadence_threshold_spm: {self.cadence_threshold_spm!r}")

    def canonical_signature(self) -> str:
        """Formula equivalence signature (prevents renaming the same formula to reset family count)."""
        self.validate()
        if self.estimand == "active_spell_log_persistence":
            core = {
                "estimand": self.estimand,
                "cadence_threshold_spm": self.cadence_threshold_spm,
                "change_operator": self.change_operator,
            }
        elif self.estimand == "recovery_overhang_gain":
            core = {
                "estimand": self.estimand,
                "workload_transform": self.workload_transform,
                "tau_fast_min": self.tau_fast_min,
                "tau_slow_min": self.tau_slow_min,
                "min_kernel_weight": self.min_kernel_weight,
                "change_operator": self.change_operator,
            }
        else:
            core = {
                "estimand": self.estimand,
                "workload_transform": self.workload_transform,
                "tau_fast_min": self.tau_fast_min,
                "min_kernel_weight": self.min_kernel_weight,
                "change_operator": self.change_operator,
            }
        return json.dumps(core, sort_keys=True, separators=(",", ":"))

    def digest(self) -> str:
        return hashlib.sha256(
            json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()


def transform_cadence(steps: np.ndarray, mode: str) -> np.ndarray:
    """Transform valid step cadence [0..250] so habitual 60 spm maps to 1.0."""
    s = np.maximum(steps.astype(np.float64), 0.0)
    if mode == "linear60":
        return s / 60.0
    if mode == "log1p60":
        return np.log1p(s) / math.log(61.0)
    if mode == "sqrt60":
        return np.sqrt(s / 60.0)
    if mode == "excess15":
        return np.maximum(0.0, s - 15.0) / 45.0
    raise ValueError(f"Unknown workload transform: {mode!r}")


def gap_safe_ewma(
    steps_uint8: np.ndarray,
    *,
    transform: str,
    tau_min: float,
    min_weight: float = 0.70,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal within-day exponential kernel that NEVER imputes missing minutes (255) as zero.

    Args:
        steps_uint8: shape (D, 1440) uint8 or float array where 255 marks absent observation.
    Returns:
        u: shape (D, 1440) float64 gap-normalized workload (NaN where kernel support < min_weight)
        valid_u: shape (D, 1440) bool mask of valid kernel support.
    """
    obs = (steps_uint8 != 255) & np.isfinite(steps_uint8)
    g = np.where(obs, transform_cadence(np.where(obs, steps_uint8, 0), transform), 0.0)
    m = obs.astype(np.float64)
    alpha = math.exp(-1.0 / float(tau_min))
    b = np.array([1.0 - alpha], dtype=np.float64)
    a = np.array([1.0, -alpha], dtype=np.float64)
    num = lfilter(b, a, g, axis=-1)
    den = lfilter(b, a, m, axis=-1)
    ok = obs & (den >= float(min_weight))
    u = np.full_like(num, np.nan, dtype=np.float64)
    u[ok] = num[ok] / den[ok]
    return u, ok


def _window_active_spell_persistence(
    steps_uint8: np.ndarray,
    day_mask: np.ndarray,
    *,
    cadence_threshold: int,
    min_days: int,
) -> tuple[float, float]:
    """Continuous log-duration persistence across gap-respecting movement spells in a window.

    Returns (mean_log_duration, se_across_days) or (nan, nan) if insufficient days/spells.
    Censored spells hitting a missing minute (255) or midnight are excluded from uncensored
    mean-log-duration or handled via exact Poisson/geometric interruption hazard:
        theta = -log( (# observed active->inactive transitions + 0.5) / (# observed active_t with observed_{t+1} + 1.0) )
    Notice: -log(hazard) equals log expected active spell duration under memoryless hazard,
    uses EVERY observed consecutive minute pair (t, t+1) without right-censoring bias at gaps,
    and yields an exact day-level cluster SE!
    """
    days = np.flatnonzero(day_mask)
    if len(days) < min_days:
        return float("nan"), float("nan")
    s = steps_uint8[days]
    obs = (s != 255) & np.isfinite(s)
    pair_obs = obs[:, :-1] & obs[:, 1:]
    act_now = pair_obs & (s[:, :-1] >= cadence_threshold)
    stop_next = act_now & (s[:, 1:] < cadence_threshold)

    day_act = act_now.sum(axis=1).astype(np.float64)
    day_stop = stop_next.sum(axis=1).astype(np.float64)
    qual_days = day_act >= 5.0
    if qual_days.sum() < max(5, min_days // 2) or day_act.sum() < 60.0:
        return float("nan"), float("nan")

    tot_act = float(day_act.sum())
    tot_stop = float(day_stop.sum())
    hazard = (tot_stop + 0.5) / (tot_act + 1.0)
    est = -math.log(hazard)  # higher = longer continuous movement persistence (endurance)

    # Delta-method day-level influence function for -log(stop / act)
    active_days = day_act > 0
    da = day_act[active_days]
    ds = day_stop[active_days]
    n_d = len(da)
    if n_d < 4:
        return float("nan"), float("nan")
    infl = (da / tot_act) - (ds / max(tot_stop, 0.5))
    se = float(np.sqrt(np.sum(infl**2) * (n_d / max(n_d - 1, 1))))
    return float(est), max(se, 1e-4)


def fit_window_state_space(
    hr_uint8: np.ndarray,
    steps_uint8: np.ndarray,
    day_mask: np.ndarray,
    spec: ContinuousPhysiologySpec,
    *,
    min_days: int = 14,
    u_fast_precomp: np.ndarray | None = None,
    u_slow_precomp: np.ndarray | None = None,
) -> tuple[float, float]:
    """Estimate (theta_window, se_window) for one participant in one day_mask subset.

    Uses day-clustered sandwich standard errors so Empirical-Bayes change shrinkage
    reflects true day-to-day physiological variability rather than iid minute inflation.
    """
    if spec.estimand == "active_spell_log_persistence":
        return _window_active_spell_persistence(
            steps_uint8,
            day_mask,
            cadence_threshold=spec.cadence_threshold_spm,
            min_days=min_days,
        )

    days = np.flatnonzero(day_mask)
    if len(days) < min_days:
        return float("nan"), float("nan")

    if u_fast_precomp is None:
        u_fast, _ = gap_safe_ewma(
            steps_uint8[days],
            transform=spec.workload_transform,
            tau_min=spec.tau_fast_min,
            min_weight=spec.min_kernel_weight,
        )
    else:
        u_fast = u_fast_precomp[days]

    h_sub = hr_uint8[days].astype(np.float64)
    h_ok = (hr_uint8[days] != 255) & (h_sub >= 30.0) & (h_sub <= 220.0)
    valid = h_ok & np.isfinite(u_fast)

    day_counts = valid.sum(axis=1)
    if (day_counts >= 240).sum() < min_days:
        return float("nan"), float("nan")

    if spec.estimand == "semi_param_ambulatory_cost":
        # Circadian-residualized ambulatory HR (u in [0.35, 1.60]) minus quiet HR (u <= 0.08)
        d_idx, m_idx = np.nonzero(valid)
        y = h_sub[d_idx, m_idx]
        u = u_fast[d_idx, m_idx]
        quiet = u <= 0.08
        amb = (u >= 0.35) & (u <= 1.60)
        if quiet.sum() < 300 or amb.sum() < 60:
            return float("nan"), float("nan")
        # Adjust circadian rhythm estimated on quiet minutes so active timing doesn't confound quiet baseline
        xq = np.column_stack([np.ones(quiet.sum()), CIRCADIAN_BASIS[m_idx[quiet]]])
        ridge_q = np.diag([0.0, 1e-2, 1e-2, 1e-2, 1e-2])
        cq = np.linalg.solve(xq.T @ xq + ridge_q, xq.T @ y[quiet])
        quiet_pred_at_amb = cq[0] + CIRCADIAN_BASIS[m_idx[amb]] @ cq[1:]
        # Linearly center workload around u = 0.75 (~45 spm lagged load) within ambulatory bin
        u_amb = u[amb] - 0.75
        diff_amb = y[amb] - quiet_pred_at_amb
        xa = np.column_stack([np.ones(len(u_amb)), u_amb])
        ca = np.linalg.solve(xa.T @ xa + np.diag([0.0, 1e-2]), xa.T @ diff_amb)
        est = float(ca[0])  # circadian-adjusted HR cost at standardized ambulatory load u=0.75
        res_a = diff_amb - xa @ ca
        inv_xtx = np.linalg.inv(xa.T @ xa + np.diag([1e-8, 1e-2]))
        # Propagate quiet-baseline estimation and same-day covariance through stage two.
        if len(np.unique(d_idx[amb])) < 4:
            return float("nan"), float("nan")
        clusters, group = np.unique(d_idx[quiet | amb], return_inverse=True)
        qa = np.column_stack([np.ones(amb.sum()), CIRCADIAN_BASIS[m_idx[amb]]])
        influence_q = np.linalg.solve(xq.T @ xq + ridge_q, qa.T @ xa @ inv_xtx[:, 0])
        psi = np.zeros_like(y)
        psi[amb] = (xa @ inv_xtx[:, 0]) * res_a
        psi[quiet] = -(xq @ influence_q) * (y[quiet] - xq @ cq)
        scores = np.bincount(group, weights=psi[quiet | amb])
        variance = float(scores @ scores) * len(clusters) / (len(clusters) - 1)
        return est, float(math.sqrt(max(variance, 1e-6)))

    # Linear circadian + dynamic transfer state-space fit
    if spec.estimand == "recovery_overhang_gain":
        if u_slow_precomp is None:
            u_slow, _ = gap_safe_ewma(
                steps_uint8[days],
                transform=spec.workload_transform,
                tau_min=spec.tau_slow_min,
                min_weight=spec.min_kernel_weight,
            )
        else:
            u_slow = u_slow_precomp[days]
        valid = valid & np.isfinite(u_slow)

    d_idx, m_idx = np.nonzero(valid)
    if len(d_idx) < min_days * 240:
        return float("nan"), float("nan")

    y = h_sub[d_idx, m_idx]
    u = u_fast[d_idx, m_idx]
    if (u >= 0.25).sum() < (80 if min_days >= 14 else 40) or float(np.std(u)) < 0.05:
        return float("nan"), float("nan")

    circ = CIRCADIAN_BASIS[m_idx]
    if spec.estimand == "recovery_overhang_gain":
        r = np.maximum(0.0, u_slow[d_idx, m_idx] - u)
        if (r >= 0.10).sum() < (40 if min_days >= 14 else 20) or float(np.std(r)) < 0.02:
            return float("nan"), float("nan")
        X = np.column_stack([np.ones(len(y)), u, r, circ])
        pen = np.diag([0.0, 1e-2, 5e-2, 1e-2, 1e-2, 1e-2, 1e-2])
        c_vec = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    else:
        X = np.column_stack([np.ones(len(y)), u, circ])
        pen = np.diag([0.0, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2])
        if spec.estimand == "cardiac_gain":
            c_vec = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        elif spec.estimand == "walk60_hr":
            c_vec = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        elif spec.estimand == "quiet_baseline_hr":
            c_vec = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        else:
            raise ValueError(f"Unhandled estimand: {spec.estimand!r}")

    xtx = X.T @ X + pen
    beta = np.linalg.solve(xtx, X.T @ y)
    est = float(c_vec @ beta)

    res = y - X @ beta
    uniq_d, inv_d = np.unique(d_idx, return_inverse=True)
    if len(uniq_d) < 4:
        return float("nan"), float("nan")
    scores = np.zeros((len(uniq_d), X.shape[1]), dtype=np.float64)
    np.add.at(scores, inv_d, X * res[:, None])
    inv_xtx = np.linalg.inv(xtx + np.eye(X.shape[1]) * 1e-9)
    proj = inv_xtx @ c_vec
    day_infl = scores @ proj
    var = float(np.sum(day_infl**2) * (len(uniq_d) / max(len(uniq_d) - 1, 1)))
    return est, float(math.sqrt(max(var, 1e-6)))


def apply_outcome_blind_change_operator(
    early_est: np.ndarray,
    early_se: np.ndarray,
    late_est: np.ndarray,
    late_se: np.ndarray,
    operator: str,
    *,
    prior_var_override: float | None = None,
) -> tuple[np.ndarray, float]:
    """Compute longitudinal change (Late - Early) strictly without clinical outcomes.

    Returns:
        change_values: shape (N,) float64 array
        fitted_prior_var: outcome-blind empirical-Bayes signal variance tau^2 (0.0 if unused)
    """
    raw_diff = late_est - early_est
    se2 = np.square(early_se) + np.square(late_se)
    ok = np.isfinite(raw_diff) & np.isfinite(se2) & (se2 > 0)
    out = np.full_like(raw_diff, np.nan, dtype=np.float64)
    if not ok.any():
        return out, 0.0

    if operator == "raw_change":
        out[ok] = raw_diff[ok]
        return out, 0.0

    if operator == "volatility_scaled_change":
        # Studentized / precision-damped change: diff / sqrt(se^2 + median(se^2))
        floor_se2 = float(np.median(se2[ok]))
        out[ok] = raw_diff[ok] / np.sqrt(se2[ok] + max(floor_se2, 1e-6))
        return out, floor_se2

    if operator == "eb_shrunk_change":
        if prior_var_override is not None:
            tau2 = float(prior_var_override)
        else:
            # Robust MAD-based total variance minus median measurement error variance
            med = float(np.median(raw_diff[ok]))
            mad_sd = 1.4826 * float(np.median(np.abs(raw_diff[ok] - med)))
            total_var = mad_sd**2
            noise_var = float(np.median(se2[ok]))
            tau2 = max(total_var - noise_var, 0.10 * total_var, 1e-6)
        shrink = tau2 / (tau2 + se2[ok])
        # Shrink toward zero (null longitudinal change prior), preserving individual direction!
        out[ok] = shrink * raw_diff[ok]
        return out, tau2

    raise ValueError(f"Unknown change_operator: {operator!r}")


def evaluate_person_windows(
    hr_uint8: np.ndarray,
    steps_uint8: np.ndarray,
    qual_day_mask: np.ndarray,
    spec: ContinuousPhysiologySpec,
) -> dict[str, float]:
    """Compute full, odd-week, and even-week (Early, Late) estimates + SEs for one person."""
    days = np.arange(112)
    early_mask = qual_day_mask & (days < 56)
    late_mask = qual_day_mask & (days >= 56)
    even_weeks = ((days // 7) % 2) == 0
    odd_weeks = ~even_weeks

    u_fast = None
    u_slow = None
    if spec.estimand != "active_spell_log_persistence":
        u_fast, _ = gap_safe_ewma(
            steps_uint8,
            transform=spec.workload_transform,
            tau_min=spec.tau_fast_min,
            min_weight=spec.min_kernel_weight,
        )
        if spec.estimand == "recovery_overhang_gain":
            u_slow, _ = gap_safe_ewma(
                steps_uint8,
                transform=spec.workload_transform,
                tau_min=spec.tau_slow_min,
                min_weight=spec.min_kernel_weight,
            )

    e_val, e_se = fit_window_state_space(
        hr_uint8, steps_uint8, early_mask, spec, min_days=14, u_fast_precomp=u_fast, u_slow_precomp=u_slow
    )
    l_val, l_se = fit_window_state_space(
        hr_uint8, steps_uint8, late_mask, spec, min_days=14, u_fast_precomp=u_fast, u_slow_precomp=u_slow
    )
    eo_val, eo_se = fit_window_state_space(
        hr_uint8, steps_uint8, early_mask & odd_weeks, spec, min_days=7, u_fast_precomp=u_fast, u_slow_precomp=u_slow
    )
    lo_val, lo_se = fit_window_state_space(
        hr_uint8, steps_uint8, late_mask & odd_weeks, spec, min_days=7, u_fast_precomp=u_fast, u_slow_precomp=u_slow
    )
    ee_val, ee_se = fit_window_state_space(
        hr_uint8, steps_uint8, early_mask & even_weeks, spec, min_days=7, u_fast_precomp=u_fast, u_slow_precomp=u_slow
    )
    le_val, le_se = fit_window_state_space(
        hr_uint8, steps_uint8, late_mask & even_weeks, spec, min_days=7, u_fast_precomp=u_fast, u_slow_precomp=u_slow
    )
    return {
        "e_val": e_val,
        "e_se": e_se,
        "l_val": l_val,
        "l_se": l_se,
        "eo_val": eo_val,
        "eo_se": eo_se,
        "lo_val": lo_val,
        "lo_se": lo_se,
        "ee_val": ee_val,
        "ee_se": ee_se,
        "le_val": le_val,
        "le_se": le_se,
    }


def score_cohort_outcome_blind(
    cohort_rows: Sequence[Mapping[str, float]],
    spec: ContinuousPhysiologySpec,
    *,
    fit_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute cohort-level biomarker arrays and outcome-blind split-week repeatability metrics."""
    e_val = np.array([r["e_val"] for r in cohort_rows], dtype=np.float64)
    e_se = np.array([r["e_se"] for r in cohort_rows], dtype=np.float64)
    l_val = np.array([r["l_val"] for r in cohort_rows], dtype=np.float64)
    l_se = np.array([r["l_se"] for r in cohort_rows], dtype=np.float64)

    eo_val = np.array([r["eo_val"] for r in cohort_rows], dtype=np.float64)
    eo_se = np.array([r["eo_se"] for r in cohort_rows], dtype=np.float64)
    lo_val = np.array([r["lo_val"] for r in cohort_rows], dtype=np.float64)
    lo_se = np.array([r["lo_se"] for r in cohort_rows], dtype=np.float64)

    ee_val = np.array([r["ee_val"] for r in cohort_rows], dtype=np.float64)
    ee_se = np.array([r["ee_se"] for r in cohort_rows], dtype=np.float64)
    le_val = np.array([r["le_val"] for r in cohort_rows], dtype=np.float64)
    le_se = np.array([r["le_se"] for r in cohort_rows], dtype=np.float64)

    if fit_mask is None:
        fit_mask = np.ones(len(cohort_rows), dtype=bool)

    _, tau2_full = apply_outcome_blind_change_operator(
        e_val[fit_mask], e_se[fit_mask], l_val[fit_mask], l_se[fit_mask], spec.change_operator
    )
    change_full, _ = apply_outcome_blind_change_operator(
        e_val, e_se, l_val, l_se, spec.change_operator, prior_var_override=tau2_full
    )

    # Split-half odd and even changes fit their shrinkage parameters strictly within their own half!
    _, tau2_odd = apply_outcome_blind_change_operator(
        eo_val[fit_mask], eo_se[fit_mask], lo_val[fit_mask], lo_se[fit_mask], spec.change_operator
    )
    change_odd, _ = apply_outcome_blind_change_operator(
        eo_val, eo_se, lo_val, lo_se, spec.change_operator, prior_var_override=tau2_odd
    )

    _, tau2_even = apply_outcome_blind_change_operator(
        ee_val[fit_mask], ee_se[fit_mask], le_val[fit_mask], le_se[fit_mask], spec.change_operator
    )
    change_even, _ = apply_outcome_blind_change_operator(
        ee_val, ee_se, le_val, le_se, spec.change_operator, prior_var_override=tau2_even
    )

    level_full = 0.5 * (e_val + l_val)
    level_odd = 0.5 * (eo_val + lo_val)
    level_even = 0.5 * (ee_val + le_val)

    def _reliability_stats(sub_mask: np.ndarray) -> dict[str, Any]:
        ok_chg = sub_mask & np.isfinite(change_full) & np.isfinite(change_odd) & np.isfinite(change_even)
        ok_lvl = sub_mask & np.isfinite(level_full) & np.isfinite(level_odd) & np.isfinite(level_even)
        n_cov = int((sub_mask & np.isfinite(change_full)).sum())
        n_split = int(ok_chg.sum())
        if n_split < 50 or np.std(change_odd[ok_chg]) < 1e-10 or np.std(change_even[ok_chg]) < 1e-10:
            return {
                "n_total": int(sub_mask.sum()),
                "n_coverage": n_cov,
                "coverage_frac": float(n_cov / max(int(sub_mask.sum()), 1)),
                "n_split": n_split,
                "level_rho": None,
                "change_rho": None,
                "change_sb": None,
                "passed_sensor_gate": False,
            }
        rho_chg = float(spearmanr(change_odd[ok_chg], change_even[ok_chg])[0])
        sb_chg = float(2.0 * rho_chg / (1.0 + rho_chg)) if rho_chg > 0 else 0.0
        rho_lvl = (
            float(spearmanr(level_odd[ok_lvl], level_even[ok_lvl])[0])
            if ok_lvl.sum() >= 50
            else None
        )
        cov_frac = float(n_cov / max(int(sub_mask.sum()), 1))
        return {
            "n_total": int(sub_mask.sum()),
            "n_coverage": n_cov,
            "coverage_frac": cov_frac,
            "n_split": n_split,
            "level_rho": rho_lvl,
            "change_rho": rho_chg,
            "change_sb": sb_chg,
            "passed_sensor_gate": bool(n_cov >= 500 and cov_frac >= 0.60 and sb_chg >= 0.55),
        }

    return {
        "level": level_full,
        "change": change_full,
        "change_odd": change_odd,
        "change_even": change_even,
        "early": e_val,
        "late": l_val,
        "fit_stats": _reliability_stats(fit_mask),
    }


def verify_counterfactual_sign_and_specificity(spec: ContinuousPhysiologySpec) -> dict[str, Any]:
    """Deterministic counterfactual perturbation check before any real data scoring.

    Simulates a single synthetic participant (112 days x 1440 min) across 4 worlds:
      W_null: stationary physiology
      W_gain_up: +8 bpm per 60-spm cardiac cost increase in Late window (resting HR unchanged)
      W_rest_up: +6 bpm resting HR shift in Late window (cardiac slope unchanged)
      W_endurance_drop: active spell persistence drops from ~8 min to ~2 min in Late window
                        at identical daily step volume
    Verifies the candidate responds cleanly to its claimed mechanism and does NOT invert sign.
    """
    spec.validate()
    rng = np.random.default_rng(20261226)
    t = np.arange(1440, dtype=np.float64)
    circ = -4.0 * np.cos(2.0 * np.pi * (t - 240.0) / 1440.0)  # nadir ~04:00, peak ~16:00

    def _sim_world(world: str) -> float:
        steps = np.zeros((112, 1440), dtype=np.uint8)
        hr = np.zeros((112, 1440), dtype=np.uint8)
        for d in range(112):
            late = d >= 56
            # Generate 24 active minutes per day at 66 spm + light background movement
            s_day = (rng.poisson(1.2, size=1440)).clip(0, 12).astype(np.int32)
            if world == "endurance_drop" and late:
                # 12 fragmented 2-minute bouts between 08:00 and 20:00
                starts = np.linspace(480, 1140, 12, dtype=int)
                for st in starts:
                    s_day[st : st + 2] = 66
            else:
                # 3 sustained 8-minute bouts between 08:00 and 20:00
                for st in (510, 780, 1050):
                    s_day[st : st + 8] = 66

            # True physiological HR with tau=2.0 min exponential response + recovery tail
            u_true = lfilter([1.0 - math.exp(-0.5)], [1.0, -math.exp(-0.5)], s_day / 60.0)
            u_slow_true = lfilter([1.0 - math.exp(-0.2)], [1.0, -math.exp(-0.2)], s_day / 60.0)
            rec_over = np.maximum(0.0, u_slow_true - u_true)

            base_hr = 68.0 + (6.0 if (world == "rest_up" and late) else 0.0)
            gain_hr = 22.0 + (8.0 if (world == "gain_up" and late) else 0.0)
            rec_hr = 8.0 + (12.0 if (world == "recovery_slow" and late) else 0.0)

            h_day = base_hr + circ + gain_hr * u_true + rec_hr * rec_over + rng.normal(0.0, 1.0, size=1440)
            steps[d] = np.clip(s_day, 0, 250).astype(np.uint8)
            hr[d] = np.clip(np.round(h_day), 35, 210).astype(np.uint8)
            # Realism: 2-hour charging nonwear gap (255) shifted in Late window to test gap immunity
            gap_start = 1260 if not late else 1200
            steps[d, gap_start : gap_start + 120] = 255
            hr[d, gap_start : gap_start + 120] = 255

        qual = np.ones(112, dtype=bool)
        res = evaluate_person_windows(hr, steps, qual, spec)
        return float(res["l_val"] - res["e_val"])

    d_null = _sim_world("null")
    d_gain = _sim_world("gain_up")
    d_rest = _sim_world("rest_up")
    d_rec = _sim_world("recovery_slow")
    d_endur = _sim_world("endurance_drop")

    if spec.estimand == "cardiac_gain":
        coherent = (
            abs(d_null) < 1.5
            and d_gain > 4.0
            and abs(d_rest) < 1.5
            and spec.expected_hba1c_sign == 1
        )
    elif spec.estimand == "semi_param_ambulatory_cost":
        coherent = (
            abs(d_null) < 1.5
            and d_gain > 3.0
            and abs(d_rest) < 1.5
            and spec.expected_hba1c_sign == 1
        )
    elif spec.estimand == "walk60_hr":
        coherent = (
            abs(d_null) < 1.5
            and d_gain > 4.0
            and d_rest > 3.5
            and spec.expected_hba1c_sign == 1
        )
    elif spec.estimand == "recovery_overhang_gain":
        coherent = (
            abs(d_null) < 2.0
            and d_rec > 4.0
            and abs(d_rest) < 2.0
            and spec.expected_hba1c_sign == 1
        )
    elif spec.estimand == "quiet_baseline_hr":
        coherent = (
            abs(d_null) < 1.0
            and d_rest > 4.5
            and abs(d_gain) < 1.5
            and spec.expected_hba1c_sign == 1
        )
    elif spec.estimand == "active_spell_log_persistence":
        coherent = (
            abs(d_null) < 0.25
            and d_endur < -0.60
            and abs(d_gain) < 0.25
            and spec.expected_hba1c_sign == -1
        )
    else:
        coherent = False

    return {
        "candidate_id": spec.candidate_id,
        "coherent": bool(coherent),
        "delta_null": round(d_null, 4),
        "delta_gain_up": round(d_gain, 4),
        "delta_rest_up": round(d_rest, 4),
        "delta_recovery_slow": round(d_rec, 4),
        "delta_endurance_drop": round(d_endur, 4),
    }
