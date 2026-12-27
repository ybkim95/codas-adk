"""Clinical utility, TRIPOD+AI benchmarking, epidemiological sensitivity & longitudinal trajectory tools.

Implements the quantitative checks expected by top-tier medical journals (Nature Medicine, NEJM, NEJM AI,
The Lancet) on the discovery share:

* ``incumbent_benchmark``: nested out-of-fold 3-tier comparison — Clinical baseline (M0) vs Clinical +
  Standard Incumbents (M1) vs Clinical + Incumbents + Candidate (M2) — reporting discrimination
  (Harrell's C-index / AUROC / R^2 with bootstrap 95% CI on delta), calibration (intercept, slope,
  Brier score), Decision Curve Analysis (DCA net benefit across risk thresholds), and category-free
  NRI / IDI.
* ``sensitivity_battery``: E-value (point + 95% CI bound), survival landmark lag sensitivity (dropping
  early follow-up to stress-test reverse causation), wear-adherence adjustment attenuation, scale/outlier
  robustness (winsorised 1-99% + rank-normal), and binary/median-split covariate stratification.
* ``discovery_trajectory``: pre-diagnostic matched case-control trajectory and lagged time-varying Cox
  model on monthly wearable blocks (``codas.core.trajectory``).

Domain-neutral: never names a dataset, disease or feature.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from codas.core import analyses
from codas.core.statistics import safe_spearman
from codas.core.survival import cox_ph, cox_ridge, e_value, ipcw_horizon

_Z = 1.959963984540054


def _num(frame: pd.DataFrame, col: str) -> np.ndarray:
    return pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float)


def _rank_normal(x: np.ndarray) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=float)
    ok = np.isfinite(x)
    if ok.sum() < 10:
        return out
    ranks = stats.rankdata(x[ok])
    u = (ranks - 0.5) / len(ranks)
    out[ok] = stats.norm.ppf(np.clip(u, 1e-6, 1 - 1e-6))
    return out


def _winsor(x: np.ndarray, lo_p: float = 1.0, hi_p: float = 99.0) -> np.ndarray:
    ok = np.isfinite(x)
    if ok.sum() < 10:
        return x.copy()
    lo, hi = np.nanpercentile(x[ok], [lo_p, hi_p])
    return np.clip(x, lo, hi)


def _e_value_from_rho(rho: float, se: float | None = None) -> dict[str, float | None]:
    """Convert partial correlation rho to approximate risk-ratio E-value (VanderWeele & Ding 2017)."""
    if not math.isfinite(rho):
        return {"point": None, "ci_bound": None}
    # d = 2*r / sqrt(1 - r^2); RR ≈ exp(0.91 * |d|)
    def _rr(r: float) -> float:
        r = max(-0.98, min(0.98, r))
        d = 2.0 * abs(r) / math.sqrt(max(1.0 - r * r, 1e-6))
        return math.exp(0.91 * d)

    pt = e_value(_rr(rho))
    ci_ev = None
    if se is not None and math.isfinite(se):
        bound = abs(rho) - _Z * se
        ci_ev = 1.0 if bound <= 0 else e_value(_rr(bound))
    return {"point": round(float(pt), 3), "ci_bound": round(float(ci_ev), 3) if ci_ev is not None else None}


def decision_curve(y_true: np.ndarray, prob: np.ndarray,
                   thresholds: list[float] | None = None,
                   sample_weight: np.ndarray | None = None) -> dict[str, Any]:
    """Vickers & Elkin (2006) Decision Curve Analysis: IPCW-capable Net Benefit across clinical risk thresholds."""
    sw_in = np.ones(len(y_true), dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    ok = np.isfinite(y_true) & np.isfinite(prob) & np.isfinite(sw_in) & (sw_in > 0)
    y, p, sw = (y_true[ok] > 0.5).astype(int), np.clip(prob[ok], 1e-6, 1 - 1e-6), sw_in[ok]
    n = len(y)
    total_w = float(np.sum(sw))
    if n < 20 or total_w <= 0 or y.sum() == 0 or y.sum() == n:
        return {"thresholds": [], "note": "insufficient events for decision curve analysis"}
    prev = float(np.sum(sw * y) / total_w)
    if thresholds is None:
        grid = sorted({round(float(np.clip(prev * m, 0.01, 0.85)), 3) for m in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)})
    else:
        grid = [float(t) for t in thresholds if 0.005 <= float(t) <= 0.95]
    rows = []
    for pt in grid:
        w = pt / (1.0 - pt)
        pred_pos = p >= pt
        tp = float(np.sum(sw[pred_pos & (y == 1)]))
        fp = float(np.sum(sw[pred_pos & (y == 0)]))
        nb_model = (tp / total_w) - (fp / total_w) * w
        nb_all = prev - (1.0 - prev) * w
        rows.append({
            "threshold": round(pt, 4),
            "net_benefit_model": round(nb_model, 5),
            "net_benefit_all": round(nb_all, 5),
            "net_benefit_none": 0.0,
            "beats_default": bool(nb_model > max(nb_all, 0.0)),
        })
    return {"prevalence": round(prev, 4), "thresholds": rows}


def reclassification(y_true: np.ndarray, prob_base: np.ndarray, prob_full: np.ndarray,
                     sample_weight: np.ndarray | None = None) -> dict[str, Any]:
    """IPCW-capable category-free Net Reclassification Improvement (NRI) and Integrated Discrimination Improvement (IDI)."""
    sw_in = np.ones(len(y_true), dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    ok = np.isfinite(y_true) & np.isfinite(prob_base) & np.isfinite(prob_full) & np.isfinite(sw_in) & (sw_in > 0)
    y = (y_true[ok] > 0.5).astype(int)
    pb, pf, sw = prob_base[ok], prob_full[ok], sw_in[ok]
    ev, nev = y == 1, y == 0
    if ev.sum() < 5 or nev.sum() < 5:
        return {"nri_total": None, "nri_events": None, "nri_nonevents": None, "idi": None}
    w_ev, w_nev = sw[ev], sw[nev]
    nri_e = float(np.average(pf[ev] > pb[ev], weights=w_ev) - np.average(pf[ev] < pb[ev], weights=w_ev))
    nri_ne = float(np.average(pf[nev] < pb[nev], weights=w_nev) - np.average(pf[nev] > pb[nev], weights=w_nev))
    idi = float((np.average(pf[ev], weights=w_ev) - np.average(pf[nev], weights=w_nev))
                - (np.average(pb[ev], weights=w_ev) - np.average(pb[nev], weights=w_nev)))
    return {
        "nri_total": round(nri_e + nri_ne, 4),
        "nri_events": round(nri_e, 4),
        "nri_nonevents": round(nri_ne, 4),
        "idi": round(idi, 5),
    }


def _calibration_bins(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10,
                      sample_weight: np.ndarray | None = None) -> list[dict[str, float]]:
    """Aggregate quantile calibration curve points (IPCW-weighted predicted mean vs observed rate, small-cell safe)."""
    sw_in = np.ones(len(y_true), dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    ok = np.isfinite(y_true) & np.isfinite(prob) & np.isfinite(sw_in) & (sw_in > 0)
    y = (y_true[ok] > 0.5).astype(float)
    p = np.clip(prob[ok], 1e-6, 1.0 - 1e-6)
    sw = sw_in[ok]
    if len(y) < 100:
        return []
    k = min(n_bins, max(4, len(y) // 40))
    order = np.argsort(p)
    splits = np.array_split(order, k)
    pts: list[dict[str, float]] = []
    for idx in splits:
        if len(idx) < 25:
            continue
        pts.append({
            "predicted": round(float(np.average(p[idx], weights=sw[idx])), 5),
            "observed": round(float(np.average(y[idx], weights=sw[idx])), 5),
        })
    return pts


def _calibration(y_true: np.ndarray, prob: np.ndarray,
                 sample_weight: np.ndarray | None = None) -> dict[str, Any]:
    """IPCW-weighted Brier score, calibration-in-the-large (intercept), calibration slope, and binned curve."""
    from sklearn.linear_model import LogisticRegression
    import sklearn

    sw_in = np.ones(len(y_true), dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    ok = np.isfinite(y_true) & np.isfinite(prob) & np.isfinite(sw_in) & (sw_in > 0)
    y = (y_true[ok] > 0.5).astype(float)
    p = np.clip(prob[ok], 1e-6, 1.0 - 1e-6)
    sw = sw_in[ok]
    if len(y) < 20 or len(np.unique(y)) < 2:
        return {"brier": None, "intercept": None, "slope": None, "bins": []}
    brier = float(np.average((y - p) ** 2, weights=sw))
    logit = np.log(p / (1.0 - p))
    ver = tuple(int("".join(c for c in part if c.isdigit()) or 0) for part in sklearn.__version__.split(".")[:2])
    kw = {"alpha": 1e-6} if ver >= (1, 10) else {"C": 1e6}
    try:
        fit = LogisticRegression(max_iter=500, **kw).fit(logit.reshape(-1, 1), y.astype(int), sample_weight=sw)
        slope = float(fit.coef_[0, 0])
        intercept = float(fit.intercept_[0])
    except Exception:  # noqa: BLE001
        slope, intercept = math.nan, math.nan
    return {
        "brier": round(brier, 5),
        "intercept": round(intercept, 4) if math.isfinite(intercept) else None,
        "slope": round(slope, 4) if math.isfinite(slope) else None,
        "bins": _calibration_bins(y, p, sample_weight=sw),
    }


def _oof_linear(kind: str, x: np.ndarray | None, y: np.ndarray, t: np.ndarray | None,
                folds: int, seed: int, *, horizon_tau: float | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Out-of-fold risk score (and calibrated horizon probability for survival/binary)."""
    import sklearn
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.model_selection import KFold, StratifiedKFold

    ver = tuple(int("".join(c for c in part if c.isdigit()) or 0) for part in sklearn.__version__.split(".")[:2])
    lr_kw = {"alpha": 1.0} if ver >= (1, 10) else {"C": 1.0}
    splitter = (StratifiedKFold(folds, shuffle=True, random_state=seed) if kind != "ols"
                else KFold(folds, shuffle=True, random_state=seed))
    pred = np.zeros(len(y), dtype=float)
    prob = np.zeros(len(y), dtype=float) if kind != "ols" else None
    cox_ipcw_failed = False

    for tr, te in splitter.split(np.zeros(len(y)), y.astype(int) if kind != "ols" else None):
        if x is None or x.shape[1] == 0:
            pred[te] = 0.0 if kind == "cox" else float(np.mean(y[tr]))
            if prob is not None:
                if kind == "cox":
                    ipcw = ipcw_horizon(t[tr], y[tr], tau=horizon_tau)
                    if ipcw is not None and len(np.unique(ipcw[1])) == 2:
                        _, y_tau, w_tau, _ = ipcw
                        prob[te] = float(np.average(y_tau, weights=w_tau))
                    else:
                        cox_ipcw_failed = True
                else:
                    prob[te] = float(np.mean(y[tr]))
            continue
        med = np.nanmedian(x[tr], axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        xtr = np.where(np.isfinite(x[tr]), x[tr], med)
        xte = np.where(np.isfinite(x[te]), x[te], med)
        mu, sd = xtr.mean(axis=0), xtr.std(axis=0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        xtr, xte = (xtr - mu) / sd, (xte - mu) / sd
        if kind == "cox":
            beta = cox_ridge(t[tr], y[tr], xtr, alpha=1.0)
            lp_tr = xtr @ beta
            lp_te = xte @ beta
            pred[te] = lp_te
            # Map Cox linear predictor to calibrated horizon probability via IPCW logistic recalibration at fixed tau.
            # Never silently fall back to timeless binary event indicators when IPCW fails in any fold.
            ipcw = ipcw_horizon(t[tr], y[tr], tau=horizon_tau)
            if ipcw is not None and len(np.unique(ipcw[1])) == 2:
                mask, y_tau, w_tau, _ = ipcw
                cal = LogisticRegression(max_iter=500, **lr_kw).fit(lp_tr[mask].reshape(-1, 1), y_tau, sample_weight=w_tau)
                prob[te] = cal.predict_proba(lp_te.reshape(-1, 1))[:, 1]
            else:
                cox_ipcw_failed = True
        elif kind == "logistic":
            fit = LogisticRegression(max_iter=1000, **lr_kw).fit(xtr, y[tr].astype(int))
            p_te = fit.predict_proba(xte)[:, 1]
            pred[te] = p_te
            prob[te] = p_te
        else:
            pred[te] = LinearRegression().fit(xtr, y[tr]).predict(xte)
    if kind == "cox" and cox_ipcw_failed:
        prob = None
    return pred, prob


def incumbent_benchmark(frame: pd.DataFrame, feature: str, target: str,
                        clinical_covariates: list[str] | tuple[str, ...] = (),
                        incumbents: list[str] | tuple[str, ...] = (),
                        *, time: str | None = None, folds: int = 5, resamples: int = 100,
                        seed: int = 17, horizon_days: float | None = None) -> dict[str, Any]:
    """3-tier TRIPOD+AI clinical-utility benchmark: Clinical (M0) vs +Incumbents (M1) vs +Candidate (M2)."""
    y = _num(frame, target)
    x_cand = _num(frame, feature)
    t = _num(frame, time) if (time and time in frame.columns) else None
    ok = np.isfinite(y) & np.isfinite(x_cand) & (np.isfinite(t) & (t > 0) if t is not None else True)
    if ok.sum() < 40:
        return {"error": f"too few complete observations ({int(ok.sum())}) for incumbent benchmark"}

    yy = y[ok]
    tt = t[ok] if t is not None else None
    kind = "cox" if tt is not None else ("logistic" if analyses._is_binary(yy) else "ols")
    metric_name = {"cox": "c_index", "logistic": "auc", "ols": "r2"}[kind]

    clin_cols = [c for c in clinical_covariates if c in frame.columns and c not in (target, feature, time)]
    inc_cols = [c for c in incumbents if c in frame.columns and c not in (target, feature, time, *clin_cols)]

    def _mat(cols: list[str]) -> np.ndarray | None:
        return np.column_stack([_num(frame, c)[ok] for c in cols]) if cols else None

    eval_ipcw = ipcw_horizon(tt, yy, tau=horizon_days) if (kind == "cox" and tt is not None) else None
    fixed_tau = eval_ipcw[3] if eval_ipcw is not None else horizon_days

    p0, pr0 = _oof_linear(kind, _mat(clin_cols), yy, tt, folds, seed, horizon_tau=fixed_tau)
    p1, pr1 = _oof_linear(kind, _mat([*clin_cols, *inc_cols]), yy, tt, folds, seed, horizon_tau=fixed_tau)
    p2, pr2 = _oof_linear(kind, _mat([*clin_cols, *inc_cols, feature]), yy, tt, folds, seed, horizon_tau=fixed_tau)

    m0 = float(analyses._metric(kind, yy, p0, tt))
    m1 = float(analyses._metric(kind, yy, p1, tt))
    m2 = float(analyses._metric(kind, yy, p2, tt))

    rng = np.random.default_rng(seed)
    d_inc, d_clin = [], []
    n_boot = min(resamples, 80) if kind == "cox" else resamples
    for _ in range(n_boot):
        idx = rng.integers(0, len(yy), len(yy))
        tb = tt[idx] if tt is not None else None
        v0 = analyses._metric(kind, yy[idx], p0[idx], tb)
        v1 = analyses._metric(kind, yy[idx], p1[idx], tb)
        v2 = analyses._metric(kind, yy[idx], p2[idx], tb)
        if math.isfinite(v2) and math.isfinite(v1):
            d_inc.append(v2 - v1)
        if math.isfinite(v2) and math.isfinite(v0):
            d_clin.append(v2 - v0)

    def _ci(vals: list[float]) -> list[float]:
        return [round(float(np.percentile(vals, 2.5)), 5), round(float(np.percentile(vals, 97.5)), 5)] if vals else [math.nan, math.nan]

    out: dict[str, Any] = {
        "feature": feature,
        "model": kind,
        "metric": metric_name,
        "n": int(len(yy)),
        "events": int(yy.sum()) if kind != "ols" else None,
        "clinical_covariates": clin_cols,
        "incumbents": inc_cols,
        "discrimination": {
            "m0_clinical": round(m0, 5) if math.isfinite(m0) else None,
            "m1_clinical_plus_incumbents": round(m1, 5) if math.isfinite(m1) else None,
            "m2_with_candidate": round(m2, 5) if math.isfinite(m2) else None,
            "delta_over_incumbents": round(m2 - m1, 5) if (math.isfinite(m2) and math.isfinite(m1)) else None,
            "delta_over_incumbents_ci95": _ci(d_inc),
            "delta_over_clinical": round(m2 - m0, 5) if (math.isfinite(m2) and math.isfinite(m0)) else None,
            "delta_over_clinical_ci95": _ci(d_clin),
        },
    }

    if kind == "cox":
        if eval_ipcw is None or pr1 is None or pr2 is None:
            reason = (
                f"full-cohort IPCW infeasible at tau={fixed_tau}"
                if eval_ipcw is None
                else f"one or more CV folds failed IPCW horizon calibration at tau={round(float(eval_ipcw[3]), 1)}"
            )
            out["ipcw_weighted"] = False
            out["probability_metrics_status"] = "BLOCKED"
            out["probability_metrics_block_reason"] = reason
            if fixed_tau is not None:
                out["horizon_days"] = round(float(fixed_tau), 1)
        else:
            mask, y_tau, w_tau, tau = eval_ipcw
            y_eval, p1_eval, p2_eval, w_eval = y_tau, pr1[mask], pr2[mask], w_tau
            out["horizon_days"] = round(float(tau), 1)
            out["ipcw_weighted"] = True
            out["probability_metrics_status"] = "OK"
            cal1 = _calibration(y_eval, p1_eval, sample_weight=w_eval)
            cal2 = _calibration(y_eval, p2_eval, sample_weight=w_eval)
            dca1 = decision_curve(y_eval, p1_eval, sample_weight=w_eval)
            dca2 = decision_curve(y_eval, p2_eval, sample_weight=w_eval)
            dca_deltas = []
            for r1, r2 in zip(dca1.get("thresholds") or [], dca2.get("thresholds") or []):
                dca_deltas.append({
                    "threshold": r2["threshold"],
                    "nb_incumbents": r1["net_benefit_model"],
                    "nb_with_candidate": r2["net_benefit_model"],
                    "delta_nb": round(r2["net_benefit_model"] - r1["net_benefit_model"], 5),
                    "candidate_improves": bool(r2["net_benefit_model"] > max(r1["net_benefit_model"], r2["net_benefit_all"], 0.0)),
                })
            out["calibration"] = {
                "incumbents": cal1,
                "with_candidate": cal2,
                "delta_brier": (round(cal2["brier"] - cal1["brier"], 5)
                                if cal1["brier"] is not None and cal2["brier"] is not None else None),
            }
            out["decision_curve"] = {
                "prevalence": dca2.get("prevalence"),
                "thresholds_improved": [d["threshold"] for d in dca_deltas if d["candidate_improves"]],
                "max_delta_nb": round(max((d["delta_nb"] for d in dca_deltas), default=0.0), 5),
                "points": dca_deltas,
            }
            out["reclassification"] = reclassification(y_eval, p1_eval, p2_eval, sample_weight=w_eval)
    elif kind == "logistic" and pr1 is not None and pr2 is not None:
        cal1 = _calibration(yy, pr1)
        cal2 = _calibration(yy, pr2)
        dca1 = decision_curve(yy, pr1)
        dca2 = decision_curve(yy, pr2)
        dca_deltas = []
        for r1, r2 in zip(dca1.get("thresholds") or [], dca2.get("thresholds") or []):
            dca_deltas.append({
                "threshold": r2["threshold"],
                "nb_incumbents": r1["net_benefit_model"],
                "nb_with_candidate": r2["net_benefit_model"],
                "delta_nb": round(r2["net_benefit_model"] - r1["net_benefit_model"], 5),
                "candidate_improves": bool(r2["net_benefit_model"] > max(r1["net_benefit_model"], r2["net_benefit_all"], 0.0)),
            })
        out["calibration"] = {
            "incumbents": cal1,
            "with_candidate": cal2,
            "delta_brier": (round(cal2["brier"] - cal1["brier"], 5)
                            if cal1["brier"] is not None and cal2["brier"] is not None else None),
        }
        out["decision_curve"] = {
            "prevalence": dca2.get("prevalence"),
            "thresholds_improved": [d["threshold"] for d in dca_deltas if d["candidate_improves"]],
            "max_delta_nb": round(max((d["delta_nb"] for d in dca_deltas), default=0.0), 5),
            "points": dca_deltas,
        }
        out["reclassification"] = reclassification(yy, pr1, pr2)
    return out


def _single_effect(frame: pd.DataFrame, x: np.ndarray, y: np.ndarray, t: np.ndarray | None,
                   confounders: list[str]) -> dict[str, Any]:
    """Adjusted Cox HR/SD (survival) or partial Spearman rho (continuous/binary) with 95% CI and p."""
    cov_cols = [c for c in confounders if c in frame.columns]
    cov_mat = np.column_stack([_num(frame, c) for c in cov_cols]) if cov_cols else None
    ok = np.isfinite(x) & np.isfinite(y) & (np.isfinite(t) & (t > 0) if t is not None else True)
    if cov_mat is not None:
        cov_filled = cov_mat.copy()
        for j in range(cov_filled.shape[1]):
            col_v = cov_filled[:, j]
            med = np.nanmedian(col_v[ok]) if np.isfinite(col_v[ok]).any() else 0.0
            cov_filled[:, j] = np.where(np.isfinite(col_v), col_v, med)
    else:
        cov_filled = None
    if ok.sum() < 30:
        return {"status": "too few observations"}
    xv = x[ok]
    sd = float(np.std(xv))
    if sd <= 1e-12:
        return {"status": "zero variance"}
    xz = (xv - float(np.mean(xv))) / sd
    if t is not None:
        if int(y[ok].sum()) < 10:
            return {"status": "too few events"}
        design = xz[:, None] if cov_filled is None else np.column_stack([xz, cov_filled[ok]])
        fit = cox_ph(t[ok], y[ok], design)
        if not np.isfinite(fit.coef[0]):
            return {"status": "did not converge"}
        hr, lo, hi = fit.hazard_ratio(0)
        return {"measure": "hr_per_sd", "effect": round(float(hr), 4), "log_effect": round(float(fit.coef[0]), 4),
                "ci95": [round(float(lo), 4), round(float(hi), 4)], "p": float(f"{fit.p[0]:.3g}"),
                "n": int(ok.sum()), "events": int(y[ok].sum())}
    if cov_filled is not None:
        from codas.core.statistics import partial_spearman
        r, p, _ = partial_spearman(xz, y[ok], cov_filled[ok])
    else:
        r, p, _ = safe_spearman(xz, y[ok])
    if not math.isfinite(r):
        return {"status": "not estimable"}
    z = math.atanh(max(-0.9999, min(0.9999, r)))
    se = 1.0 / math.sqrt(max(int(ok.sum()) - len(cov_cols) - 3, 1))
    lo, hi = math.tanh(z - _Z * se), math.tanh(z + _Z * se)
    return {"measure": "partial_rho", "effect": round(float(r), 4), "ci95": [round(lo, 4), round(hi, 4)],
            "se": round(se, 5), "p": float(f"{p:.3g}"), "n": int(ok.sum())}


def sensitivity_battery(frame: pd.DataFrame, feature: str, target: str,
                        confounders: list[str] | tuple[str, ...] = (),
                        *, time: str | None = None,
                        availability: list[str] | tuple[str, ...] = (),
                        strata_cols: list[str] | tuple[str, ...] = (),
                        lag_days: tuple[int, ...] = (180, 365)) -> dict[str, Any]:
    """NEJM / Lancet epidemiological robustness battery: E-value, landmark lag, wear attenuation,
    scale/outlier robustness, and medication/utilization stratification (small-cell safe)."""
    x = _num(frame, feature)
    y = _num(frame, target)
    t = _num(frame, time) if (time and time in frame.columns) else None
    conf = [c for c in confounders if c in frame.columns and c not in (target, feature, time)]

    primary = _single_effect(frame, x, y, t, conf)
    if "effect" not in primary:
        return {"feature": feature, "error": primary.get("status", "not estimable")}

    # 1. E-value
    if primary["measure"] == "hr_per_sd":
        hr, lo, hi = primary["effect"], primary["ci95"][0], primary["ci95"][1]
        ci_bound = lo if hr >= 1.0 else hi
        ev_ci = 1.0 if (lo <= 1.0 <= hi) else e_value(ci_bound)
        ev = {"point": round(float(e_value(hr)), 3), "ci_bound": round(float(ev_ci), 3)}
    else:
        ev = _e_value_from_rho(primary["effect"], primary.get("se"))

    # 2. Wear-adherence adjustment attenuation
    extra_avail = [c for c in availability if c in frame.columns and c not in conf]
    wear_check: dict[str, Any] = {"status": "no additional availability columns"}
    if extra_avail:
        adj = _single_effect(frame, x, y, t, [*conf, *extra_avail])
        if "effect" in adj:
            base_s = float(primary.get("log_effect", primary["effect"]))
            adj_s = float(adj.get("log_effect", adj["effect"]))
            # Signed attenuation: 1 - (adj / base), so a sign flip yields > 1.0 (>100% attenuated / reversed)
            # instead of falsely appearing unattenuated under abs().
            atten = round(1.0 - (adj_s / base_s), 3) if abs(base_s) > 1e-6 else 0.0
            wear_check = {**adj, "added_columns": extra_avail, "attenuation_fraction": atten,
                          "same_direction": bool(np.sign(base_s) == np.sign(adj_s))}
        else:
            wear_check = adj

    # 3. Landmark / lag sensitivity (reverse-causation stress test for survival)
    lags: list[dict[str, Any]] = []
    if t is not None:
        base_log = primary["log_effect"]
        for lag in lag_days:
            keep = np.isfinite(t) & (t > float(lag))
            if int(keep.sum()) < 40 or int(y[keep].sum()) < 10:
                lags.append({"lag_days": int(lag), "status": "too few events past landmark"})
                continue
            sub = frame.loc[keep].reset_index(drop=True)
            res = _single_effect(sub, x[keep], y[keep], t[keep] - float(lag), conf)
            if "effect" in res:
                retained = round(res["log_effect"] / base_log, 3) if abs(base_log) > 1e-6 else None
                lags.append({"lag_days": int(lag), **res, "retained_fraction": retained,
                             "same_direction": bool(np.sign(res["log_effect"]) == np.sign(base_log))})
            else:
                lags.append({"lag_days": int(lag), **res})

    # 4. Outlier / scale robustness (winsorized 1-99% + rank-inverse-normal)
    wins = _single_effect(frame, _winsor(x), y, t, conf)
    rnorm = _single_effect(frame, _rank_normal(x), y, t, conf)

    # 5. Medication / healthcare-utilization stratification (effects only, never raw small counts)
    strata_out: list[dict[str, Any]] = []
    for col in list(strata_cols)[:6]:
        if col not in frame.columns or col in (target, feature, time):
            continue
        v = _num(frame, col)
        fin = v[np.isfinite(v)]
        if len(fin) < 60:
            continue
        uniq = set(np.unique(fin).tolist())
        if uniq <= {0.0, 1.0}:
            masks = [(f"{col}=0", v == 0.0), (f"{col}=1", v == 1.0)]
        else:
            med = float(np.median(fin))
            masks = [(f"{col}<=median", v <= med), (f"{col}>median", v > med)]
        sub_conf = [c for c in conf if c != col]
        s_rows = []
        for label_s, m in masks:
            if int(m.sum()) < 50:
                continue
            r = _single_effect(frame.loc[m].reset_index(drop=True), x[m], y[m],
                               t[m] if t is not None else None, sub_conf)
            if "effect" in r:
                # Omit raw stratum counts so stratum counts + total never reveal a small cell.
                s_rows.append({"stratum": label_s, "effect": r["effect"], "ci95": r["ci95"], "p": r["p"]})
        if len(s_rows) == 2:
            same = (np.sign(math.log(s_rows[0]["effect"])) == np.sign(math.log(s_rows[1]["effect"]))
                    if primary["measure"] == "hr_per_sd"
                    else np.sign(s_rows[0]["effect"]) == np.sign(s_rows[1]["effect"]))
            strata_out.append({"by": col, "strata": s_rows, "same_direction": bool(same)})

    return {
        "feature": feature,
        "primary": primary,
        "e_value": ev,
        "wear_adherence_stress": wear_check,
        "landmark_lags": lags,
        "scale_robustness": {"winsorized_1_99": wins, "rank_normal": rnorm},
        "clinical_strata": strata_out,
    }


def discovery_trajectory(frame: pd.DataFrame, months: pd.DataFrame, feature: str, target: str,
                         time_col: str, *, block_days: int = 30, lag_days: int = 90,
                         windows: list[tuple[int, int]] | None = None,
                         min_cases: int = 21, confounders: list[str] = (),
                         match_cols: tuple[str, ...] | None = None) -> dict[str, Any]:
    """Pre-diagnostic matched trajectory & lagged time-varying Cox on the discovery share's month store."""
    from codas.core import trajectory

    avail_cols = [c for c in months.columns if c not in ("row", "block", "days")]
    col = feature if feature in avail_cols else None
    if col is None:
        for suf in ("_mean", "_sd", "_median", "_min", "_max", "_p10", "_p90", "_iqr"):
            if feature.endswith(suf) and feature[: -len(suf)] in avail_cols:
                col = feature[: -len(suf)]
                break
    if col is None:
        return {"error": f"No monthly trajectory column maps to {feature!r}; available block columns: {avail_cols[:12]}"}
    if time_col not in frame.columns:
        return {"error": "Trajectory analysis requires a time-to-event outcome with a follow-up time column."}

    y = _num(frame, target)
    t = _num(frame, time_col)
    sd = float(pd.to_numeric(frame[feature], errors="coerce").std()) if feature in frame.columns else float(pd.to_numeric(months[col], errors="coerce").std())
    if not (math.isfinite(sd) and sd > 0):
        return {"error": f"Cannot scale trajectory for {feature!r} (zero/non-finite SD)."}

    people = pd.DataFrame({
        "row": np.arange(len(frame)),
        "start": float(lag_days),
        "end": float(lag_days) + np.where(np.isfinite(t), t, np.nan),
        "event": np.where(np.isfinite(y), y, 0.0),
    })
    # Pick matching covariates dynamically from confounders (fallback to standard demographic names if present).
    chosen_match = list(match_cols) if match_cols is not None else [c for c in ("female", "age") if c in frame.columns]
    if not chosen_match and confounders:
        chosen_match = [c for c in confounders if c in frame.columns][:2]
    for c in chosen_match:
        if c in frame.columns:
            people[c] = _num(frame, c)

    win = windows or [(-36, -24), (-24, -12), (-12, 0)]
    matched = trajectory.matched_trajectory(
        people.dropna(subset=[c for c in chosen_match if c in people.columns]),
        months[["row", "block", col]], col, block_days=block_days, windows=win,
        sd=sd, controls=4, age_caliper=3.0, min_cases=min_cases,
    )

    # Lagged time-varying Cox (6-month lag, 3-month window)
    tv_out: dict[str, Any] = {"status": "not estimated"}
    try:
        iv = trajectory.intervals(people, months[["row", "block", col]], col,
                                  block_days=block_days, lag=6, window=3)
        if len(iv) >= 50 and int(iv["event"].sum()) >= 10:
            x_iv = iv["exposure"].to_numpy(dtype=float) / sd
            cov_cols = [c for c in confounders if c in frame.columns and c not in (target, time_col, feature)]
            if cov_cols:
                cov_m = np.column_stack([_num(frame, c)[iv["row"].to_numpy()] for c in cov_cols])
                for j in range(cov_m.shape[1]):
                    med = np.nanmedian(cov_m[:, j]) if np.isfinite(cov_m[:, j]).any() else 0.0
                    cov_m[:, j] = np.where(np.isfinite(cov_m[:, j]), cov_m[:, j], med)
                design = np.column_stack([x_iv, cov_m])
            else:
                design = x_iv[:, None]
            fit = cox_ph(iv["stop"], iv["event"], design, entry=iv["entry"])
            if np.isfinite(fit.coef[0]):
                hr, lo, hi = fit.hazard_ratio(0)
                tv_out = {"hr_per_sd": round(float(hr), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
                          "p": float(f"{fit.p[0]:.3g}"), "lag_blocks": 6, "window_blocks": 3}
    except Exception as exc:  # noqa: BLE001
        tv_out = {"status": f"not estimated ({type(exc).__name__})"}

    return {"feature": feature, "block_column": col, "block_days": block_days,
            "matched_trajectory": matched, "time_varying_cox": tv_out}


def ph_diagnostics(frame: pd.DataFrame, feature: str, target: str, time_col: str,
                   confounders: list[str] | tuple[str, ...] = ()) -> dict[str, Any]:
    """Proportional Hazards (PH) assumption diagnostics: Schoenfeld residual correlation with event time
    (linear & log-time) plus piecewise early vs late follow-up Cox HR split at median event time."""
    if not time_col or time_col not in frame.columns:
        return {"error": "Proportional hazards diagnostics require a time-to-event outcome."}
    x = _num(frame, feature)
    y = _num(frame, target)
    t = _num(frame, time_col)
    conf = [c for c in confounders if c in frame.columns and c not in (target, feature, time_col)]
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(t) & (t > 0)
    if int(ok.sum()) < 40 or int(y[ok].sum()) < 15:
        return {"error": "Too few events for proportional hazards diagnostics."}

    xv = x[ok]
    sd = float(np.std(xv))
    if sd <= 1e-12:
        return {"error": "Zero variance exposure."}
    xz = (xv - float(np.mean(xv))) / sd
    tv, yv = t[ok], y[ok]

    cov_cols = []
    for c in conf:
        cv = _num(frame, c)[ok]
        med = np.nanmedian(cv) if np.isfinite(cv).any() else 0.0
        cv = np.where(np.isfinite(cv), cv, med)
        csd = float(np.std(cv))
        if csd > 1e-12:
            cov_cols.append((cv - float(np.mean(cv))) / csd)
    design = xz[:, None] if not cov_cols else np.column_stack([xz, *cov_cols])
    fit = cox_ph(tv, yv, design)
    if not np.isfinite(fit.coef[0]):
        return {"error": "Cox model did not converge for PH diagnostics."}

    # Exact Schoenfeld residuals for the exposure (column 0) at each event time
    order = np.argsort(tv)
    ts, ys, xs, lp = tv[order], yv[order], xz[order], design[order] @ fit.coef
    w = np.exp(np.clip(lp - np.max(lp), -50.0, 50.0))
    # Risk-set weighted mean of x at each index (reverse cumsum)
    sum_w = np.cumsum(w[::-1])[::-1]
    sum_wx = np.cumsum((w * xs)[::-1])[::-1]
    exp_x = sum_wx / np.maximum(sum_w, 1e-15)
    ev_mask = ys > 0.5
    schoenfeld = xs[ev_mask] - exp_x[ev_mask]
    ev_times = ts[ev_mask]
    r_lin, p_lin, n_ev = safe_spearman(ev_times, schoenfeld)
    r_log, p_log, _ = safe_spearman(np.log(np.maximum(ev_times, 1e-6)), schoenfeld)

    # Piecewise early vs late follow-up split at median event time
    med_t = float(np.median(ev_times))
    early_y = np.where((yv > 0.5) & (tv <= med_t), 1.0, 0.0)
    early_t = np.minimum(tv, med_t)
    late_mask = tv > med_t
    early_hr = late_hr = None
    try:
        if int(early_y.sum()) >= 10:
            fe = cox_ph(early_t, early_y, design)
            if np.isfinite(fe.coef[0]):
                h, lo, hi = fe.hazard_ratio(0)
                early_hr = {"hr_per_sd": round(float(h), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
                            "p": float(f"{fe.p[0]:.3g}")}
        if int(late_mask.sum()) >= 40 and int(yv[late_mask].sum()) >= 10:
            fl = cox_ph(tv[late_mask] - med_t, yv[late_mask], design[late_mask])
            if np.isfinite(fl.coef[0]):
                h, lo, hi = fl.hazard_ratio(0)
                late_hr = {"hr_per_sd": round(float(h), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
                           "p": float(f"{fl.p[0]:.3g}")}
    except Exception:  # noqa: BLE001
        pass

    p_min = min(v for v in (p_lin, p_log) if math.isfinite(v)) if any(math.isfinite(v) for v in (p_lin, p_log)) else math.nan
    violated = bool(math.isfinite(p_min) and p_min < 0.01)
    return {
        "feature": feature,
        "events": int(n_ev),
        "schoenfeld_rho_time": round(float(r_lin), 4) if math.isfinite(r_lin) else None,
        "schoenfeld_p_time": float(f"{p_lin:.3g}") if math.isfinite(p_lin) else None,
        "schoenfeld_p_log_time": float(f"{p_log:.3g}") if math.isfinite(p_log) else None,
        "ph_assumption_violated": violated,
        "split_day": round(med_t, 1),
        "early_followup": early_hr,
        "late_followup": late_hr,
    }


def missingness_audit(frame: pd.DataFrame, feature: str, target: str,
                      confounders: list[str] | tuple[str, ...] = (),
                      *, time: str | None = None) -> dict[str, Any]:
    """Informative-missingness / MNAR sensitivity audit for covariates with >=5% missingness.
    Tests whether covariate missingness predicts the outcome AND compares complete-case vs missing-indicator
    adjusted effects for ``feature`` (strictly small-cell safe)."""
    x = _num(frame, feature)
    y = _num(frame, target)
    t = _num(frame, time) if (time and time in frame.columns) else None
    conf = [c for c in confounders if c in frame.columns and c not in (target, feature, time)]
    ok_base = np.isfinite(x) & np.isfinite(y) & (np.isfinite(t) & (t > 0) if t is not None else True)
    if int(ok_base.sum()) < 50:
        return {"error": "Too few observations for missingness audit."}

    # Covariates with meaningful missingness (>= 5% and <= 90%)
    informative: list[dict[str, Any]] = []
    miss_cols: list[str] = []
    work = frame.copy()
    for c in conf:
        cv = _num(frame, c)
        miss = (~np.isfinite(cv)).astype(float)
        frac = float(np.mean(miss[ok_base]))
        if 0.05 <= frac <= 0.90:
            ind_name = f"__miss_{c}"
            work[ind_name] = miss
            miss_cols.append(ind_name)
            r_y = _single_effect(work, miss, y, t, [k for k in conf if k != c and float(np.mean(~np.isfinite(_num(frame, k))[ok_base])) < 0.05])
            informative.append({
                "covariate": c,
                "missing_fraction": round(frac, 3),
                "missingness_predicts_outcome": bool("p" in r_y and isinstance(r_y["p"], (int, float)) and r_y["p"] < 0.05),
                "outcome_association_p": r_y.get("p"),
            })

    # Complete-case vs median-imputed + missing-indicator comparison
    cc_mask = ok_base.copy()
    for c in conf:
        cc_mask &= np.isfinite(_num(frame, c))
    cc_est = (_single_effect(frame.loc[cc_mask].reset_index(drop=True), x[cc_mask], y[cc_mask],
                             t[cc_mask] if t is not None else None, conf)
              if int(cc_mask.sum()) >= 50 else {"status": "too few complete cases"})
    ind_est = _single_effect(work, x, y, t, [*conf, *miss_cols])

    shift_frac = None
    same_dir = True
    if "effect" in cc_est and "effect" in ind_est:
        b = float(cc_est.get("log_effect", cc_est["effect"]))
        a = float(ind_est.get("log_effect", ind_est["effect"]))
        same_dir = bool(np.sign(b) == np.sign(a))
        if abs(b) > 1e-6:
            shift_frac = round(abs(a - b) / abs(b), 3)

    return {
        "feature": feature,
        "complete_case_fraction": round(float(np.mean(cc_mask[ok_base])), 3),
        "covariates_with_missingness": informative,
        "complete_case_estimate": {k: cc_est[k] for k in ("measure", "effect", "ci95", "p") if k in cc_est},
        "missing_indicator_estimate": {k: ind_est[k] for k in ("measure", "effect", "ci95", "p") if k in ind_est},
        "relative_effect_shift": shift_frac,
        "same_direction": same_dir,
        "missingness_bias_flag": bool((not same_dir) or (shift_frac is not None and shift_frac > 0.30)),
    }


def equity_audit(frame: pd.DataFrame, feature: str, target: str,
                 confounders: list[str] | tuple[str, ...] = (),
                 strata_cols: list[str] | tuple[str, ...] = (),
                 *, time: str | None = None, folds: int = 4, seed: int = 17) -> dict[str, Any]:
    """TRIPOD+AI demographic equity & subgroup calibration/discrimination audit (small-cell safe: omits raw N)."""
    x = _num(frame, feature)
    y = _num(frame, target)
    t = _num(frame, time) if (time and time in frame.columns) else None
    conf = [c for c in confounders if c in frame.columns and c not in (target, feature, time)]
    ok = np.isfinite(x) & np.isfinite(y) & (np.isfinite(t) & (t > 0) if t is not None else True)
    if int(ok.sum()) < 80:
        return {"error": "Too few observations for equity audit."}

    yy = y[ok]
    tt = t[ok] if t is not None else None
    kind = "cox" if tt is not None else ("logistic" if analyses._is_binary(yy) else "ols")
    metric_name = {"cox": "c_index", "logistic": "auc", "ols": "r2"}[kind]
    mat = np.column_stack([_num(frame, c)[ok] for c in [*conf, feature]])
    eq_ipcw = ipcw_horizon(tt, yy) if (kind == "cox" and tt is not None) else None
    eq_tau = eq_ipcw[3] if eq_ipcw is not None else None
    pred, prob = _oof_linear(kind, mat, yy, tt, folds, seed, horizon_tau=eq_tau)

    sub_frame = frame.loc[ok].reset_index(drop=True)
    y_eval, p_eval = yy, prob
    eval_mask = np.ones(len(yy), dtype=bool)
    w_eval = np.ones(len(yy), dtype=float)
    if kind == "cox" and prob is not None and eq_ipcw is not None:
        eval_mask, y_tau, w_tau, _tau = eq_ipcw
        y_eval = np.full(len(yy), np.nan)
        y_eval[eval_mask] = y_tau
        w_eval = np.full(len(yy), np.nan)
        w_eval[eval_mask] = w_tau

    audits: list[dict[str, Any]] = []
    max_gap = 0.0
    any_flip = False
    for col in list(strata_cols)[:5]:
        if col not in sub_frame.columns or col in (target, feature, time):
            continue
        v = _num(sub_frame, col)
        fin = v[np.isfinite(v)]
        if len(fin) < 80:
            continue
        uniq = set(np.unique(fin).tolist())
        if uniq <= {0.0, 1.0}:
            groups = [(f"{col}=0", v == 0.0), (f"{col}=1", v == 1.0)]
        else:
            med = float(np.median(fin))
            groups = [(f"{col}<=median", v <= med), (f"{col}>median", v > med)]
        rows = []
        sub_conf = [c for c in conf if c != col]
        for label_g, m in groups:
            if int(m.sum()) < 50:
                continue
            eff = _single_effect(sub_frame.loc[m].reset_index(drop=True), _num(sub_frame, feature)[m],
                                 yy[m], tt[m] if tt is not None else None, sub_conf)
            disc = float(analyses._metric(kind, yy[m], pred[m], tt[m] if tt is not None else None))
            brier = None
            if kind != "ols" and p_eval is not None:
                m_cal = m & eval_mask & np.isfinite(y_eval) & np.isfinite(p_eval) & np.isfinite(w_eval) & (w_eval > 0)
                if int(m_cal.sum()) >= 40:
                    brier = round(float(np.average((y_eval[m_cal] - p_eval[m_cal]) ** 2, weights=w_eval[m_cal])), 5)
            rows.append({
                "stratum": label_g,
                "effect": eff.get("effect"),
                "ci95": eff.get("ci95"),
                "p": eff.get("p"),
                metric_name: round(disc, 4) if math.isfinite(disc) else None,
                **({"brier": brier} if brier is not None else {}),
            })
        if len(rows) == 2:
            dvals = [r[metric_name] for r in rows if isinstance(r.get(metric_name), (int, float))]
            gap = round(abs(dvals[0] - dvals[1]), 4) if len(dvals) == 2 else None
            if gap is not None and gap > max_gap:
                max_gap = gap
            e0, e1 = rows[0].get("effect"), rows[1].get("effect")
            same = True
            if isinstance(e0, (int, float)) and isinstance(e1, (int, float)):
                same = bool(np.sign(math.log(e0)) == np.sign(math.log(e1)) if kind == "cox" else np.sign(e0) == np.sign(e1))
            if not same:
                any_flip = True
            audits.append({"by": col, "strata": rows, "discrimination_gap": gap, "same_direction": same})

    return {
        "feature": feature,
        "metric": metric_name,
        "subgroup_audits": audits,
        "max_discrimination_gap": round(max_gap, 4),
        "equity_disparity_flag": bool(any_flip or max_gap > 0.08),
    }


def _km_censoring_left(times: np.ndarray, status: np.ndarray) -> np.ndarray:
    """Left-continuous Kaplan-Meier censoring survival G(t-) evaluated at each sorted time.
    Censoring event is ``status == 0``; primary (1) and competing (2) events leave the censoring risk set."""
    n = len(times)
    g_left = np.ones(n, dtype=float)
    uniq_t, inv = np.unique(times, return_inverse=True)
    # Count censored and total events at each unique time
    n_at_risk = float(n)
    surv = 1.0
    g_at_uniq = np.ones(len(uniq_t), dtype=float)
    for k in range(len(uniq_t)):
        g_at_uniq[k] = surv
        mask = inv == k
        c_k = float(np.sum(status[mask] == 0))
        d_k = float(np.sum(mask))
        if n_at_risk > 0 and c_k > 0:
            surv *= max(1.0 - c_k / n_at_risk, 1e-4)
        n_at_risk -= d_k
    g_left[:] = np.maximum(g_at_uniq[inv], 1e-4)
    return g_left


def _aalen_johansen_cif(times: np.ndarray, status: np.ndarray, horizons: list[float]) -> dict[str, float]:
    """Non-parametric Aalen-Johansen Cumulative Incidence Function for event type 1 at given horizons."""
    order = np.argsort(times, kind="mergesort")
    ts, st = times[order], status[order]
    uniq_t, inv = np.unique(ts, return_inverse=True)
    n_at_risk = float(len(ts))
    s_overall = 1.0
    cif = 0.0
    cif_times = np.empty(len(uniq_t), dtype=float)
    cif_vals = np.empty(len(uniq_t), dtype=float)
    for k, ut in enumerate(uniq_t):
        mask = inv == k
        d1 = float(np.sum(st[mask] == 1))
        d_any = float(np.sum(st[mask] > 0))
        d_tot = float(np.sum(mask))
        if n_at_risk > 0:
            if d1 > 0:
                cif += s_overall * (d1 / n_at_risk)
            if d_any > 0:
                s_overall *= max(0.0, 1.0 - d_any / n_at_risk)
        cif_times[k] = float(ut)
        cif_vals[k] = float(min(1.0, max(0.0, cif)))
        n_at_risk -= d_tot
    out: dict[str, float] = {}
    for h in horizons:
        idx = int(np.searchsorted(cif_times, h, side="right")) - 1
        out[f"t={h:g}"] = round(float(cif_vals[idx]) if idx >= 0 else 0.0, 5)
    return out


def _fine_gray_fit(times: np.ndarray, status: np.ndarray, design: np.ndarray,
                   max_iter: int = 35, tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """O(N log N) Fine-Gray (1999) IPCW subdistribution Cox partial likelihood via damped Newton-Raphson.

    Exploits the exact algebraic factorization of IPCW weights:
        w_ij = 1                          for T_j >= t_i
        w_ij = G(t_i-) / G(T_j-)          for T_j < t_i and status_j == 2
    so S0, S1, S2 at every primary event time reduce to one reverse cumsum + one forward cumsum.
    Returns (coef, se, p_values)."""
    n, p = design.shape
    order = np.argsort(times, kind="mergesort")
    ts = times[order]
    st = status[order]
    x = design[order].astype(float)
    g_left = _km_censoring_left(ts, st)

    # Identify unique time blocks (Breslow tie handling)
    uniq_t, first_idx, counts = np.unique(ts, return_index=True, return_counts=True)
    # Map each unique time block to its start/end indices in sorted arrays
    starts = first_idx
    ends = first_idx + counts
    n_blocks = len(uniq_t)

    # Per-block primary event counts and sum of X for primary events
    ev1 = (st == 1).astype(float)
    ev2 = (st == 2).astype(float)
    inv_g = 1.0 / g_left
    g_block = g_left[starts]

    d1_block = np.add.reduceat(ev1, starts)
    active_blocks = np.where(d1_block > 0)[0]
    if len(active_blocks) == 0:
        return np.full(p, np.nan), np.full(p, np.nan), np.full(p, np.nan)
    x_ev1_block = np.add.reduceat(x * ev1[:, None], starts, axis=0)

    def _eval(beta: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        eta = np.clip(x @ beta, -35.0, 35.0)
        e = np.exp(eta)
        # 1. At-risk component: T_j >= t_block -> sum over blocks >= k
        e_blk = np.add.reduceat(e, starts)
        xe_blk = np.add.reduceat(x * e[:, None], starts, axis=0)
        xx = x[:, :, None] * x[:, None, :]
        xxe_blk = np.add.reduceat(xx * e[:, None, None], starts, axis=0)

        s0_at = np.cumsum(e_blk[::-1])[::-1]
        s1_at = np.cumsum(xe_blk[::-1], axis=0)[::-1]
        s2_at = np.cumsum(xxe_blk[::-1], axis=0)[::-1]

        # 2. Prior competing component: T_j < t_block and status_j == 2 -> strictly before block k
        w2 = ev2 * e * inv_g
        w2_blk = np.add.reduceat(w2, starts)
        xw2_blk = np.add.reduceat(x * w2[:, None], starts, axis=0)
        xxw2_blk = np.add.reduceat(xx * w2[:, None, None], starts, axis=0)

        c0_prev = np.concatenate(([0.0], np.cumsum(w2_blk)[:-1]))
        c1_prev = np.vstack((np.zeros((1, p)), np.cumsum(xw2_blk, axis=0)[:-1]))
        c2_prev = np.concatenate((np.zeros((1, p, p)), np.cumsum(xxw2_blk, axis=0)[:-1]), axis=0)

        # Combine at active event blocks
        ab = active_blocks
        gb = g_block[ab]
        s0 = np.maximum(s0_at[ab] + gb * c0_prev[ab], 1e-15)
        s1 = s1_at[ab] + gb[:, None] * c1_prev[ab]
        s2 = s2_at[ab] + gb[:, None, None] * c2_prev[ab]

        d1 = d1_block[ab]
        mean_x = s1 / s0[:, None]
        ll = float(np.sum(x_ev1_block[ab] @ beta - d1 * np.log(s0)))
        grad = np.sum(x_ev1_block[ab] - d1[:, None] * mean_x, axis=0)
        cov_x = s2 / s0[:, None, None] - mean_x[:, :, None] * mean_x[:, None, :]
        info = np.sum(d1[:, None, None] * cov_x, axis=0)
        return ll, grad, info

    beta = np.zeros(p, dtype=float)
    ll, grad, info = _eval(beta)
    for _ in range(max_iter):
        reg = info + 1e-8 * np.eye(p)
        try:
            step = np.linalg.solve(reg, grad)
        except np.linalg.LinAlgError:
            break
        step = np.clip(step, -2.0, 2.0)
        alpha = 1.0
        accepted = False
        for _ls in range(10):
            cand = beta + alpha * step
            ll_c, grad_c, info_c = _eval(cand)
            if np.isfinite(ll_c) and ll_c >= ll - 1e-9:
                beta, ll, grad, info = cand, ll_c, grad_c, info_c
                accepted = True
                break
            alpha *= 0.5
        if not accepted or float(np.max(np.abs(alpha * step))) < tol:
            break
    try:
        cov = np.linalg.inv(info + 1e-8 * np.eye(p))
        se = np.sqrt(np.maximum(np.diag(cov), 1e-15))
    except np.linalg.LinAlgError:
        se = np.full(p, np.nan)
    z = beta / se
    pvals = 2.0 * stats.norm.sf(np.abs(z))
    return beta, se, pvals


def competing_risk_analysis(
    frame: pd.DataFrame,
    feature: str,
    target: str,
    time_col: str,
    competing_col: str | None = None,
    confounders: list[str] | tuple[str, ...] = (),
    min_events: int = 10,
) -> dict[str, Any]:
    """Competing-risk survival analysis (Fine-Gray IPCW subdistribution HR + Aalen-Johansen CIF)
    compared directly against cause-specific Cox HR.

    Accepts either a separate binary ``competing_col`` (where ``target == 0`` and ``competing == 1``
    is coded as competing event status=2) or a 3-level ``target`` column (0=censored, 1=primary, 2=competing).
    Strictly small-cell safe: reports proportions and effect estimates, never raw counts <= 20."""
    if not time_col or time_col not in frame.columns:
        return {"error": "Competing-risk analysis requires a time-to-event outcome."}
    x = _num(frame, feature)
    y = _num(frame, target)
    t = _num(frame, time_col)
    if competing_col and competing_col in frame.columns:
        comp = _num(frame, competing_col)
        status = np.where(y == 1.0, 1, np.where((y == 0.0) & (comp == 1.0), 2, 0)).astype(float)
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(t) & (t > 0) & np.isfinite(np.where(np.isnan(comp), 0.0, comp))
    else:
        status = np.where(y == 2.0, 2, np.where(y == 1.0, 1, 0)).astype(float)
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(t) & (t > 0)
    if int(ok.sum()) < 40:
        return {"error": "Too few complete observations for competing-risk analysis."}

    st = status[ok].astype(int)
    n_primary = int(np.sum(st == 1))
    n_competing = int(np.sum(st == 2))
    if n_primary < min_events:
        return {"error": f"Too few primary events for competing-risk analysis (need >= {min_events})."}

    xv = x[ok]
    sd = float(np.std(xv))
    if sd <= 1e-12:
        return {"error": "Zero variance exposure."}
    xz = (xv - float(np.mean(xv))) / sd
    tv = t[ok]

    skip = {target, feature, time_col, competing_col or ""}
    conf = [c for c in confounders if c in frame.columns and c not in skip]
    cov_cols = []
    for c in conf:
        cv = _num(frame, c)[ok]
        med = np.nanmedian(cv) if np.isfinite(cv).any() else 0.0
        cv = np.where(np.isfinite(cv), cv, med)
        csd = float(np.std(cv))
        if csd > 1e-12:
            cov_cols.append((cv - float(np.mean(cv))) / csd)
    design = xz[:, None] if not cov_cols else np.column_stack([xz, *cov_cols])

    # 1. Cause-specific Cox HR (primary event only; competing event censored)
    cs_fit = cox_ph(tv, (st == 1).astype(float), design)
    if not np.isfinite(cs_fit.coef[0]):
        return {"error": "Cause-specific Cox model did not converge."}
    cs_hr, cs_lo, cs_hi = cs_fit.hazard_ratio(0)
    cs_beta = float(cs_fit.coef[0])
    cs_p = float(cs_fit.p[0])

    # 2. Competing event cause-specific Cox HR (does the exposure itself strongly predict death?)
    comp_hr_info: dict[str, Any] = {"status": "no competing events"}
    if n_competing >= min_events:
        comp_fit = cox_ph(tv, (st == 2).astype(float), design)
        if np.isfinite(comp_fit.coef[0]):
            ch, clo, chi = comp_fit.hazard_ratio(0)
            comp_hr_info = {"hr_per_sd": round(float(ch), 4),
                            "ci95": [round(float(clo), 4), round(float(chi), 4)],
                            "p": float(f"{comp_fit.p[0]:.3g}")}

    # 3. Fine-Gray IPCW subdistribution HR (when competing events exist; else equals cause-specific)
    if n_competing > 0:
        fg_b, fg_se, fg_p = _fine_gray_fit(tv, st, design)
        fg_beta, fg_s, fg_pv = float(fg_b[0]), float(fg_se[0]), float(fg_p[0])
    else:
        fg_beta, fg_s, fg_pv = cs_beta, float(cs_fit.se[0]), cs_p
    fg_hr = float(math.exp(fg_beta)) if math.isfinite(fg_beta) else math.nan
    fg_lo = float(math.exp(fg_beta - 1.96 * fg_s)) if math.isfinite(fg_beta) and math.isfinite(fg_s) else math.nan
    fg_hi = float(math.exp(fg_beta + 1.96 * fg_s)) if math.isfinite(fg_beta) and math.isfinite(fg_s) else math.nan

    # 4. Aalen-Johansen CIF in top vs bottom quartile (or median split when smaller)
    max_t = float(np.quantile(tv, 0.90))
    horizons = sorted({round(max_t * f, 1) for f in (0.33, 0.67, 1.0) if max_t * f > 0})
    q25, q75 = float(np.quantile(xv, 0.25)), float(np.quantile(xv, 0.75))
    lo_m, hi_m = (xv <= q25), (xv >= q75)
    if int(lo_m.sum()) < 30 or int(hi_m.sum()) < 30:
        med_x = float(np.median(xv))
        lo_m, hi_m = (xv <= med_x), (xv > med_x)
    cif_low = _aalen_johansen_cif(tv[lo_m], st[lo_m], horizons)
    cif_high = _aalen_johansen_cif(tv[hi_m], st[hi_m], horizons)
    last_k = f"t={horizons[-1]:g}" if horizons else ""
    cif_diff_max = round(float(cif_high.get(last_k, 0.0) - cif_low.get(last_k, 0.0)), 5) if last_k else None

    # 5. Competing-risk bias diagnostic (signed log-HR attenuation + direction flip)
    same_dir = bool(np.sign(fg_beta) == np.sign(cs_beta)) if (abs(cs_beta) > 1e-6 and abs(fg_beta) > 1e-6) else True
    attenuation = (round(float(1.0 - fg_beta / cs_beta), 4) if abs(cs_beta) > 0.02 else 0.0)
    competing_ratio = round(float(n_competing / max(n_primary, 1)), 3)
    bias_flag = bool(
        n_competing > 0 and (
            (not same_dir and cs_p < 0.05)
            or (abs(attenuation) >= 0.25 and (fg_pv >= 0.05 or abs(attenuation) >= 0.40))
        )
    )
    return {
        "feature": feature,
        "competing_column": competing_col or "status==2",
        "competing_to_primary_ratio": competing_ratio,
        "competing_rate": round(float(n_competing / len(st)), 4),
        "cause_specific_cox": {
            "hr_per_sd": round(float(cs_hr), 4),
            "ci95": [round(float(cs_lo), 4), round(float(cs_hi), 4)],
            "p": float(f"{cs_p:.3g}"),
        },
        "fine_gray_subdistribution": {
            "shr_per_sd": round(float(fg_hr), 4) if math.isfinite(fg_hr) else None,
            "ci95": [round(float(fg_lo), 4), round(float(fg_hi), 4)] if math.isfinite(fg_lo) else None,
            "p": float(f"{fg_pv:.3g}") if math.isfinite(fg_pv) else None,
        },
        "competing_event_cox": comp_hr_info,
        "aalen_johansen_cif": {"low_exposure": cif_low, "high_exposure": cif_high, "diff_at_max_horizon": cif_diff_max},
        "shr_log_attenuation": attenuation,
        "same_direction": same_dir,
        "competing_risk_bias_flag": bias_flag,
    }
