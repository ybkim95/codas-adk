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
                   thresholds: list[float] | None = None) -> dict[str, Any]:
    """Vickers & Elkin (2006) Decision Curve Analysis: Net Benefit across clinical risk thresholds."""
    ok = np.isfinite(y_true) & np.isfinite(prob)
    y, p = (y_true[ok] > 0.5).astype(int), np.clip(prob[ok], 1e-6, 1 - 1e-6)
    n = len(y)
    if n < 20 or y.sum() == 0 or y.sum() == n:
        return {"thresholds": [], "note": "insufficient events for decision curve analysis"}
    prev = float(y.mean())
    if thresholds is None:
        grid = sorted({round(float(np.clip(prev * m, 0.01, 0.85)), 3) for m in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)})
    else:
        grid = [float(t) for t in thresholds if 0.005 <= float(t) <= 0.95]
    rows = []
    for pt in grid:
        w = pt / (1.0 - pt)
        pred_pos = p >= pt
        tp = float(np.sum(pred_pos & (y == 1)))
        fp = float(np.sum(pred_pos & (y == 0)))
        nb_model = (tp / n) - (fp / n) * w
        nb_all = prev - (1.0 - prev) * w
        rows.append({
            "threshold": round(pt, 4),
            "net_benefit_model": round(nb_model, 5),
            "net_benefit_all": round(nb_all, 5),
            "net_benefit_none": 0.0,
            "beats_default": bool(nb_model > max(nb_all, 0.0)),
        })
    return {"prevalence": round(prev, 4), "thresholds": rows}


def reclassification(y_true: np.ndarray, prob_base: np.ndarray, prob_full: np.ndarray) -> dict[str, Any]:
    """Category-free Net Reclassification Improvement (NRI) and Integrated Discrimination Improvement (IDI)."""
    ok = np.isfinite(y_true) & np.isfinite(prob_base) & np.isfinite(prob_full)
    y = (y_true[ok] > 0.5).astype(int)
    pb, pf = prob_base[ok], prob_full[ok]
    ev, nev = y == 1, y == 0
    if ev.sum() < 5 or nev.sum() < 5:
        return {"nri_total": None, "nri_events": None, "nri_nonevents": None, "idi": None}
    nri_e = float(np.mean(pf[ev] > pb[ev]) - np.mean(pf[ev] < pb[ev]))
    nri_ne = float(np.mean(pf[nev] < pb[nev]) - np.mean(pf[nev] > pb[nev]))
    idi = float((np.mean(pf[ev]) - np.mean(pf[nev])) - (np.mean(pb[ev]) - np.mean(pb[nev])))
    return {
        "nri_total": round(nri_e + nri_ne, 4),
        "nri_events": round(nri_e, 4),
        "nri_nonevents": round(nri_ne, 4),
        "idi": round(idi, 5),
    }


def _calibration_bins(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> list[dict[str, float]]:
    """Aggregate quantile calibration curve points (predicted mean vs observed event rate, small-cell safe)."""
    ok = np.isfinite(y_true) & np.isfinite(prob)
    y = (y_true[ok] > 0.5).astype(float)
    p = np.clip(prob[ok], 1e-6, 1.0 - 1e-6)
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
            "predicted": round(float(np.mean(p[idx])), 5),
            "observed": round(float(np.mean(y[idx])), 5),
        })
    return pts


def _calibration(y_true: np.ndarray, prob: np.ndarray) -> dict[str, Any]:
    """Brier score, calibration-in-the-large (intercept), calibration slope, and binned calibration curve."""
    from sklearn.linear_model import LogisticRegression
    import sklearn

    ok = np.isfinite(y_true) & np.isfinite(prob)
    y = (y_true[ok] > 0.5).astype(float)
    p = np.clip(prob[ok], 1e-6, 1.0 - 1e-6)
    if len(y) < 20 or len(np.unique(y)) < 2:
        return {"brier": None, "intercept": None, "slope": None, "bins": []}
    brier = float(np.mean((y - p) ** 2))
    logit = np.log(p / (1.0 - p))
    ver = tuple(int("".join(c for c in part if c.isdigit()) or 0) for part in sklearn.__version__.split(".")[:2])
    kw = {"alpha": 1e-6} if ver >= (1, 10) else {"C": 1e6}
    try:
        fit = LogisticRegression(max_iter=500, **kw).fit(logit.reshape(-1, 1), y.astype(int))
        slope = float(fit.coef_[0, 0])
        intercept = float(fit.intercept_[0])
    except Exception:  # noqa: BLE001
        slope, intercept = math.nan, math.nan
    return {
        "brier": round(brier, 5),
        "intercept": round(intercept, 4) if math.isfinite(intercept) else None,
        "slope": round(slope, 4) if math.isfinite(slope) else None,
        "bins": _calibration_bins(y, p),
    }


def _oof_linear(kind: str, x: np.ndarray | None, y: np.ndarray, t: np.ndarray | None,
                folds: int, seed: int) -> tuple[np.ndarray, np.ndarray | None]:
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

    for tr, te in splitter.split(np.zeros(len(y)), y.astype(int) if kind != "ols" else None):
        if x is None or x.shape[1] == 0:
            pred[te] = 0.0 if kind == "cox" else float(np.mean(y[tr]))
            if prob is not None:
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
            # Map Cox linear predictor to calibrated horizon probability via IPCW logistic recalibration.
            ipcw = ipcw_horizon(t[tr], y[tr])
            if ipcw is not None and len(np.unique(ipcw[1])) == 2:
                mask, y_tau, w_tau, _ = ipcw
                cal = LogisticRegression(max_iter=500, **lr_kw).fit(lp_tr[mask].reshape(-1, 1), y_tau, sample_weight=w_tau)
                prob[te] = cal.predict_proba(lp_te.reshape(-1, 1))[:, 1]
            elif len(np.unique(y[tr])) == 2:
                cal = LogisticRegression(max_iter=500, **lr_kw).fit(lp_tr.reshape(-1, 1), y[tr].astype(int))
                prob[te] = cal.predict_proba(lp_te.reshape(-1, 1))[:, 1]
            else:
                prob[te] = float(np.mean(y[tr]))
        elif kind == "logistic":
            fit = LogisticRegression(max_iter=1000, **lr_kw).fit(xtr, y[tr].astype(int))
            p_te = fit.predict_proba(xte)[:, 1]
            pred[te] = p_te
            prob[te] = p_te
        else:
            pred[te] = LinearRegression().fit(xtr, y[tr]).predict(xte)
    return pred, prob


def incumbent_benchmark(frame: pd.DataFrame, feature: str, target: str,
                        clinical_covariates: list[str] | tuple[str, ...] = (),
                        incumbents: list[str] | tuple[str, ...] = (),
                        *, time: str | None = None, folds: int = 5, resamples: int = 100,
                        seed: int = 17) -> dict[str, Any]:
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

    p0, pr0 = _oof_linear(kind, _mat(clin_cols), yy, tt, folds, seed)
    p1, pr1 = _oof_linear(kind, _mat([*clin_cols, *inc_cols]), yy, tt, folds, seed)
    p2, pr2 = _oof_linear(kind, _mat([*clin_cols, *inc_cols, feature]), yy, tt, folds, seed)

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

    if kind != "ols" and pr1 is not None and pr2 is not None:
        # For survival, evaluate calibration/DCA/NRI at horizon (IPCW eligible rows) or binary event indicator.
        y_eval = yy
        p1_eval, p2_eval = pr1, pr2
        if tt is not None:
            ipcw = ipcw_horizon(tt, yy)
            if ipcw is not None:
                mask, y_tau, _w, tau = ipcw
                y_eval, p1_eval, p2_eval = y_tau, pr1[mask], pr2[mask]
                out["horizon_days"] = round(float(tau), 1)
        cal1, cal2 = _calibration(y_eval, p1_eval), _calibration(y_eval, p2_eval)
        dca1, dca2 = decision_curve(y_eval, p1_eval), decision_curve(y_eval, p2_eval)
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
        out["reclassification"] = reclassification(y_eval, p1_eval, p2_eval)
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
        r, p = analyses._partial_spearman_complete(xz, y[ok], cov_filled[ok])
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
    stem = feature[: -len("_mean")] if feature.endswith("_mean") else feature
    col = stem if stem in avail_cols else (feature if feature in avail_cols else None)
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
    pred, prob = _oof_linear(kind, mat, yy, tt, folds, seed)

    sub_frame = frame.loc[ok].reset_index(drop=True)
    y_eval, p_eval = yy, prob
    eval_mask = np.ones(len(yy), dtype=bool)
    if kind == "cox" and prob is not None and tt is not None:
        ipcw = ipcw_horizon(tt, yy)
        if ipcw is not None:
            eval_mask, y_tau, _w, _tau = ipcw
            y_eval = np.full(len(yy), np.nan)
            y_eval[eval_mask] = y_tau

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
                m_cal = m & eval_mask & np.isfinite(y_eval) & np.isfinite(p_eval)
                if int(m_cal.sum()) >= 40:
                    brier = round(float(np.mean((y_eval[m_cal] - p_eval[m_cal]) ** 2)), 5)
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
