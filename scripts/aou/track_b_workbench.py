"""Track B Workbench execution: Outcome-Blind Continuous State-Space Gate M -> Locked Clinical Gate C.

Zero BigQuery calls ($0.00). Operates strictly inside AoU Workbench on the existing Share-A
discovery_104a minute tensor (signals.npy, keys.npz) with the frozen D01 70/30 split (seed 105401).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

try:
    from codas.core.physiological_state_space import (
        ContinuousPhysiologySpec,
        apply_outcome_blind_change_operator,
        evaluate_person_windows,
        fit_window_state_space,
        score_cohort_outcome_blind,
        verify_counterfactual_sign_and_specificity,
    )
except ImportError:
    from physiological_state_space import (  # type: ignore[no-redef]
        ContinuousPhysiologySpec,
        apply_outcome_blind_change_operator,
        evaluate_person_windows,
        fit_window_state_space,
        score_cohort_outcome_blind,
        verify_counterfactual_sign_and_specificity,
    )
try:
    from codas.core.signal_overlap import precheck
except ImportError:
    from signal_overlap import precheck  # type: ignore[no-redef]

DISCOVERY_ROOT = Path.home() / "codas_v104_31c5d5ef" / "discovery_104a"
OUT_ROOT = Path.home() / "codas_v10_fresh_20261225" / "track_b_outputs"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def band25(n: int) -> int | str:
    return (int(n) // 25) * 25 if int(n) >= 25 else "<=20"


def rnd(x: float | None, digits: int = 5) -> float | None:
    if x is None or not np.isfinite(x):
        return None
    return round(float(x), digits)


def write_atomic(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".partial")
    txt = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    tmp.write_text(txt, encoding="utf-8")
    tmp.replace(path)
    return sha256_file(path)


def load_verified_minute_tensor() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Verify discovery_104a minute tensor hashes and return (signals, ids, totals, dev_mask)."""
    manifest = json.loads((DISCOVERY_ROOT / "verified_manifest.json").read_text())
    for name in ("signals.npy", "keys.npz"):
        if sha256_file(DISCOVERY_ROOT / name) != manifest[name]:
            raise ValueError(f"Checksum mismatch on {name}")
    keys = np.load(DISCOVERY_ROOT / "keys.npz")
    ids = keys["ids"]
    totals = keys["totals"]
    if not np.array_equal(ids, np.unique(ids)):
        raise ValueError("Participant IDs not sorted unique")
    signals = np.load(DISCOVERY_ROOT / "signals.npy", mmap_mode="r")
    if signals.dtype != np.uint8 or signals.shape != (len(ids), 2, 112, 1440):
        raise ValueError(f"Unexpected signals shape/dtype: {signals.shape}, {signals.dtype}")

    # Exact frozen D01 70/30 participant split (seed 105401)
    dev_mask = np.zeros(len(ids), dtype=bool)
    perm = np.random.default_rng(105401).permutation(len(ids))
    dev_mask[perm[: int(0.7 * len(ids))]] = True
    return signals, ids, totals, dev_mask


def build_qualifying_day_mask(h: np.ndarray, s: np.ndarray, total: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Apply V10.4 + D12 wear-integrity filter (quarantining all-zero intraday vs >=1000 daily conflicts)."""
    hs = (h != 255) & (h >= 30) & (h <= 220)
    ss = (s != 255) & (s <= 250)
    joint = hs & ss
    s_val = np.where(ss, s, 0).astype(np.float64)
    vol = s_val.sum(axis=1)
    # Quarantine D12 all-zero step days that conflict with daily summary >=1000
    d12_conflict = (vol < 100.0) & np.isfinite(total) & (total >= 1000.0)
    qual = (joint.sum(axis=1) >= 600) & (vol >= 100.0) & (vol <= 45000.0) & (~d12_conflict)

    days = np.arange(112)
    e_ok = qual & (days < 56)
    l_ok = qual & (days >= 56)
    e_steps = float(np.mean(vol[e_ok])) if e_ok.sum() >= 14 else float("nan")
    l_steps = float(np.mean(vol[l_ok])) if l_ok.sum() >= 14 else float("nan")
    return qual, e_steps, l_steps


def compute_chronological_order_rank(
    person_block_vals: np.ndarray,
    person_block_ses: np.ndarray,
    change_operator: str,
) -> dict[str, Any]:
    """Compare true chronological (blocks 4..7 minus 0..3) split reliability against all 35 balanced splits of 8x14d blocks.

    person_block_vals: shape (N, 8, 2) where axis=1 is 8 consecutive 14-day blocks and axis=2 is (odd_week, even_week).
    """
    from itertools import combinations

    combos = [c for c in combinations(range(8), 4) if 0 in c]  # 35 unique 4-vs-4 partitions!
    rhos = []
    chron_idx = None
    for idx_c, early_set in enumerate(combos):
        late_set = tuple(b for b in range(8) if b not in early_set)
        if early_set == (0, 1, 2, 3):
            chron_idx = idx_c
        # Precision-weighted mean within each 4-block group for odd (col 0) and even (col 1)
        halves = []
        for col in (0, 1):
            v_e = person_block_vals[:, early_set, col]
            s_e = person_block_ses[:, early_set, col]
            v_l = person_block_vals[:, late_set, col]
            s_l = person_block_ses[:, late_set, col]
            w_e = np.where(np.isfinite(v_e) & (s_e > 0), 1.0 / np.square(s_e), 0.0)
            w_l = np.where(np.isfinite(v_l) & (s_l > 0), 1.0 / np.square(s_l), 0.0)
            ok_e = (w_e > 0).sum(axis=1) >= 2
            ok_l = (w_l > 0).sum(axis=1) >= 2
            mean_e = np.where(ok_e, np.sum(np.nan_to_num(v_e) * w_e, axis=1) / np.maximum(w_e.sum(axis=1), 1e-12), np.nan)
            se_e = np.where(ok_e, 1.0 / np.sqrt(np.maximum(w_e.sum(axis=1), 1e-12)), np.nan)
            mean_l = np.where(ok_l, np.sum(np.nan_to_num(v_l) * w_l, axis=1) / np.maximum(w_l.sum(axis=1), 1e-12), np.nan)
            se_l = np.where(ok_l, 1.0 / np.sqrt(np.maximum(w_l.sum(axis=1), 1e-12)), np.nan)
            chg, _ = apply_outcome_blind_change_operator(mean_e, se_e, mean_l, se_l, change_operator)
            halves.append(chg)
        ok = np.isfinite(halves[0]) & np.isfinite(halves[1])
        if ok.sum() >= 50:
            rhos.append(float(spearmanr(halves[0][ok], halves[1][ok])[0]))
        else:
            rhos.append(float("nan"))

    chron_rho = rhos[chron_idx]
    others = [r for k, r in enumerate(rhos) if k != chron_idx and np.isfinite(r)]
    rank = 1 + sum(1 for r in others if r > chron_rho) if np.isfinite(chron_rho) else None
    return {
        "chronological_rho": rnd(chron_rho),
        "other_34_median_rho": rnd(float(np.median(others)) if others else None),
        "other_34_max_rho": rnd(float(np.max(others)) if others else None),
        "rank_out_of_35": rank,
    }


def run_sensor_phase(specs_path: Path) -> None:
    """Phase 1: 100% Outcome-Blind Sensor Gate M on discovery_104a signals.npy."""
    os.umask(0o077)
    t0 = time.monotonic()
    OUT_ROOT.mkdir(parents=True, exist_ok=True, mode=0o700)
    if (OUT_ROOT / "sensor_gate_summary.json").exists():
        raise FileExistsError("sensor_gate_summary.json already exists; refusing to overwrite.")

    raw_cfg = json.loads(specs_path.read_text(encoding="utf-8"))
    specs = [ContinuousPhysiologySpec(**item) for item in raw_cfg["candidates"]]
    # Enforce unique canonical signatures and counterfactual perturbation coherence BEFORE reading AoU arrays
    seen_sigs: set[str] = set()
    counterfactuals: dict[str, Any] = {}
    for sp in specs:
        sig = sp.canonical_signature()
        if sig in seen_sigs:
            raise ValueError(f"Duplicate canonical formula signature detected for {sp.candidate_id}")
        seen_sigs.add(sig)
        cf = verify_counterfactual_sign_and_specificity(sp)
        if not cf["coherent"]:
            raise ValueError(f"Candidate {sp.candidate_id} failed pre-data counterfactual gate: {cf}")
        counterfactuals[sp.candidate_id] = cf

    # Also add Outcome-Blind Baseline Reference Anchors (not promoted as discoveries; used for decomposition/overlap)
    quiet_anchor = ContinuousPhysiologySpec(
        candidate_id="REF_QUIET_HR",
        origin="investigator_reference_anchor",
        estimand="quiet_baseline_hr",
        workload_transform="log1p60",
        tau_fast_min=2.0,
        tau_slow_min=5.0,
        min_kernel_weight=0.70,
        change_operator="eb_shrunk_change",
        expected_hba1c_sign=1,
        mechanism="Circadian-adjusted quiet baseline HR shift reference.",
        competing_explanation="Autonomic resting tone shift without ambulatory efficiency loss.",
        falsifier="Reference anchor only.",
    )
    all_specs = [*specs, quiet_anchor]

    signals, ids, totals, dev_mask = load_verified_minute_tensor()
    n_people = len(ids)

    per_spec_rows: dict[str, list[dict[str, float]]] = {sp.candidate_id: [] for sp in all_specs}
    lag15_ratios_dev: dict[str, list[float]] = {sp.candidate_id: [] for sp in specs}
    e_steps_arr = np.full(n_people, np.nan)
    l_steps_arr = np.full(n_people, np.nan)

    for idx_p in range(n_people):
        h, s = signals[idx_p]
        qual, es, ls = build_qualifying_day_mask(h, s, totals[idx_p])
        e_steps_arr[idx_p] = es
        l_steps_arr[idx_p] = ls
        for sp in all_specs:
            row = evaluate_person_windows(h, s, qual, sp)
            per_spec_rows[sp.candidate_id].append(row)

        # On first 250 eligible dev participants, compute +15 min shifted HR lag placebo
        if dev_mask[idx_p] and len(lag15_ratios_dev[specs[0].candidate_id]) < 250 and (qual & (np.arange(112) < 56)).sum() >= 14:
            h_shift = np.full_like(h, 255)
            h_shift[:, :-15] = h[:, 15:]
            e_mask = qual & (np.arange(112) < 56)
            for sp in specs:
                if sp.estimand == "active_spell_log_persistence":
                    continue
                base_v = per_spec_rows[sp.candidate_id][-1]["e_val"]
                if not np.isfinite(base_v):
                    continue
                sh_v, _ = fit_window_state_space(h_shift, s, e_mask, sp, min_days=14)
                if np.isfinite(sh_v):
                    if sp.estimand == "walk60_hr":
                        q_v = per_spec_rows["REF_QUIET_HR"][-1]["e_val"]
                        denom = base_v - q_v
                        numer = sh_v - q_v
                    else:
                        denom = base_v
                        numer = sh_v
                    if np.isfinite(denom) and abs(denom) > 1.0:
                        lag15_ratios_dev[sp.candidate_id].append(float(numer / denom))

        if (idx_p + 1) % 400 == 0:
            print(f"[Gate M] processed {idx_p + 1}/{n_people} sensor participants", flush=True)

    d_steps = l_steps_arr - e_steps_arr

    # Score every candidate strictly fitting EB parameters on dev_mask only!
    scored: dict[str, dict[str, Any]] = {}
    for sp in all_specs:
        scored[sp.candidate_id] = score_cohort_outcome_blind(per_spec_rows[sp.candidate_id], sp, fit_mask=dev_mask)

    # Evaluate Dev & Internal repeatability, lag-15 placebo attenuation, and overlap with dSteps & REF_QUIET_HR
    candidate_reports: dict[str, Any] = {}
    quiet_chg = scored["REF_QUIET_HR"]["change"]

    for sp in specs:
        cid = sp.candidate_id
        sc = scored[cid]
        chg = sc["change"]
        chg_odd = sc["change_odd"]
        chg_even = sc["change_even"]
        lvl = sc["level"]

        def _part_metrics(mask: np.ndarray, min_cov: int) -> dict[str, Any]:
            ok_c = mask & np.isfinite(chg)
            ok_s = ok_c & np.isfinite(chg_odd) & np.isfinite(chg_even)
            ok_l = mask & np.isfinite(lvl) & np.isfinite(
                0.5 * (np.array([r["eo_val"] + r["lo_val"] for r in per_spec_rows[cid]]))
            )
            rho_c = float(spearmanr(chg_odd[ok_s], chg_even[ok_s])[0]) if ok_s.sum() >= 50 else float("nan")
            sb_c = float(2.0 * rho_c / (1.0 + rho_c)) if (np.isfinite(rho_c) and rho_c > 0) else 0.0

            lo_lvl = 0.5 * (
                np.array([r["eo_val"] for r in per_spec_rows[cid]])
                + np.array([r["lo_val"] for r in per_spec_rows[cid]])
            )
            le_lvl = 0.5 * (
                np.array([r["ee_val"] for r in per_spec_rows[cid]])
                + np.array([r["le_val"] for r in per_spec_rows[cid]])
            )
            ok_lvl = mask & np.isfinite(lo_lvl) & np.isfinite(le_lvl)
            rho_l = float(spearmanr(lo_lvl[ok_lvl], le_lvl[ok_lvl])[0]) if ok_lvl.sum() >= 50 else float("nan")

            # Pairwise bootstrap 95% CI on (level_rho - change_rho) and change_sb
            ok_both = ok_s & ok_lvl
            sb_ci = [None, None]
            if ok_both.sum() >= 100:
                rng_b = np.random.default_rng(202612)
                idx_b = np.flatnonzero(ok_both)
                draws = rng_b.choice(idx_b, size=(1000, len(idx_b)), replace=True)
                sbs = []
                for b_row in draws[:400]:
                    rc = float(spearmanr(chg_odd[b_row], chg_even[b_row])[0])
                    sbs.append(2.0 * rc / (1.0 + rc) if rc > 0 else 0.0)
                sb_ci = [rnd(float(np.quantile(sbs, 0.025))), rnd(float(np.quantile(sbs, 0.975)))]

            ok_ds = ok_c & np.isfinite(d_steps)
            r_dsteps = float(spearmanr(chg[ok_ds], d_steps[ok_ds])[0]) if ok_ds.sum() >= 50 else None
            ok_qh = ok_c & np.isfinite(quiet_chg)
            r_quiet = float(spearmanr(chg[ok_qh], quiet_chg[ok_qh])[0]) if ok_qh.sum() >= 50 else None

            return {
                "n_partition_band25": band25(int(mask.sum())),
                "n_evaluable_band25": band25(int(ok_c.sum())),
                "coverage_fraction": rnd(float(ok_c.sum() / max(int(mask.sum()), 1)), 4),
                "n_split_evaluable_band25": band25(int(ok_s.sum())),
                "level_split_rho": rnd(rho_l),
                "change_split_rho": rnd(rho_c),
                "change_spearman_brown": rnd(sb_c),
                "change_sb_ci95": sb_ci,
                "level_minus_change_gap": rnd(rho_l - rho_c if (np.isfinite(rho_l) and np.isfinite(rho_c)) else None),
                "corr_with_dSteps": rnd(r_dsteps),
                "corr_with_quiet_hr_change": rnd(r_quiet),
                "passed_partition_gate": bool(
                    ok_c.sum() >= min_cov
                    and np.isfinite(sb_c)
                    and sb_c >= 0.55
                    and (r_dsteps is None or abs(r_dsteps) < 0.85)
                ),
            }

        dev_m = _part_metrics(dev_mask, min_cov=700)
        lag_list = lag15_ratios_dev[cid]
        med_lag_ratio = float(np.median(lag_list)) if len(lag_list) >= 30 else None
        if sp.estimand == "active_spell_log_persistence":
            lag_ok = True
        else:
            lag_ok = bool(med_lag_ratio is not None and abs(med_lag_ratio) < 0.60)

        dev_gate_pass = bool(dev_m["passed_partition_gate"] and lag_ok)
        # Only check out-of-sample internal sensor replication if dev sensor gate passed (or record diagnostic clearly)
        int_m = _part_metrics(~dev_mask, min_cov=300) if dev_gate_pass else _part_metrics(~dev_mask, min_cov=300)
        both_sensor_pass = bool(dev_gate_pass and int_m["passed_partition_gate"])

        candidate_reports[cid] = {
            "origin": sp.origin,
            "estimand": sp.estimand,
            "formula_signature": sp.canonical_signature(),
            "spec_digest": sp.digest(),
            "expected_hba1c_sign": sp.expected_hba1c_sign,
            "counterfactual_audit": counterfactuals[cid],
            "lag15_hr_shift_median_retention_ratio_dev": rnd(med_lag_ratio),
            "lag15_placebo_attenuation_passed": lag_ok,
            "dev_sensor": dev_m,
            "internal_sensor": int_m,
            "passed_dev_sensor_gate": dev_gate_pass,
            "passed_full_gate_m_dev_and_internal": both_sensor_pass,
        }

    # Pre-declared outcome-blind selection of <=2 non-redundant leads for Gate C:
    # Sort passing candidates by pre_outcome_priority_order first, breaking ties by dev change_spearman_brown
    priority_order: list[str] = raw_cfg.get("pre_outcome_priority_order", [sp.candidate_id for sp in specs])
    passing_ids = [
        cid
        for cid in priority_order
        if cid in candidate_reports and candidate_reports[cid]["passed_full_gate_m_dev_and_internal"]
    ]
    for sp in specs:
        if sp.candidate_id not in passing_ids and candidate_reports[sp.candidate_id]["passed_full_gate_m_dev_and_internal"]:
            passing_ids.append(sp.candidate_id)

    # Enforce pairwise non-redundancy (|r| < 0.80 on dev) among selected <=2 clinical leads
    selected_leads: list[str] = []
    for cid in passing_ids:
        if len(selected_leads) >= 2:
            break
        c_arr = scored[cid]["change"]
        redundant = False
        for prev_id in selected_leads:
            p_arr = scored[prev_id]["change"]
            ok_pair = dev_mask & np.isfinite(c_arr) & np.isfinite(p_arr)
            if ok_pair.sum() >= 50 and abs(float(spearmanr(c_arr[ok_pair], p_arr[ok_pair])[0])) >= 0.80:
                redundant = True
                break
        if not redundant:
            selected_leads.append(cid)

    # Overlap diagnostics across all candidates on dev
    valid_overlap_cols = [sp.candidate_id for sp in specs]
    mat_cols = np.column_stack([scored[c]["change"] for c in valid_overlap_cols])
    ok_all = dev_mask & np.isfinite(mat_cols).all(axis=1) & np.isfinite(d_steps)
    overlap_info = None
    if ok_all.sum() >= 100 and len(valid_overlap_cols) >= 2:
        overlap_info = precheck(
            valid_overlap_cols,
            mat_cols[ok_all],
            np.column_stack([np.ones(ok_all.sum()), d_steps[ok_all]]),
        )

    # Save private feature matrix strictly inside Workbench (mode 0600, never exported)
    priv_arrays = {f"{cid}_change": scored[cid]["change"] for cid in scored}
    priv_arrays.update({f"{cid}_level": scored[cid]["level"] for cid in scored})
    priv_arrays["ids"] = ids
    priv_arrays["dev_mask"] = dev_mask
    priv_arrays["d_steps"] = d_steps
    np.savez_compressed(OUT_ROOT / "private_sensor_features.npz", **priv_arrays)
    priv_sha = sha256_file(OUT_ROOT / "private_sensor_features.npz")

    # Reference quiet HR repeatability for comparison
    q_chg = scored["REF_QUIET_HR"]["change"]
    q_odd = scored["REF_QUIET_HR"]["change_odd"]
    q_even = scored["REF_QUIET_HR"]["change_even"]
    ok_qd = dev_mask & np.isfinite(q_odd) & np.isfinite(q_even)
    q_rho_dev = float(spearmanr(q_odd[ok_qd], q_even[ok_qd])[0]) if ok_qd.sum() >= 50 else None

    summary = {
        "study": "TRACK_B_CONTINUOUS_STATE_SPACE_GATE_M",
        "outcome_blind_verified": True,
        "clinical_files_accessed": False,
        "bigquery_queries_run": 0,
        "Total_N_band25": band25(n_people),
        "Dev_N_band25": band25(int(dev_mask.sum())),
        "Internal_N_band25": band25(int((~dev_mask).sum())),
        "reference_quiet_hr_dev_change_rho": rnd(q_rho_dev),
        "reference_quiet_hr_dev_change_sb": rnd(2 * q_rho_dev / (1 + q_rho_dev) if (q_rho_dev and q_rho_dev > 0) else None),
        "candidates": candidate_reports,
        "signal_overlap_dev": overlap_info,
        "selected_for_single_locked_clinical_gate_c": selected_leads,
        "private_features_sha256": priv_sha,
        "specs_sha256": sha256_file(specs_path),
        "script_sha256": sha256_file(Path(__file__)),
        "elapsed_seconds": round(time.monotonic() - t0, 3),
    }
    summary_sha = write_atomic(OUT_ROOT / "sensor_gate_summary.json", summary)
    print("GATE_M_DONE", summary_sha, "selected_leads:", selected_leads, flush=True)


def _bootstrap_ols_beta(
    df: pd.DataFrame,
    target_col: str,
    feature_col: str,
    cov_cols: list[str],
    *,
    n_boot: int = 2000,
    seed: int = 20261226,
) -> dict[str, Any] | None:
    """Standardized partial regression slope with HC3 SE (when leverage < 0.99) + 2,000-draw person bootstrap CI."""
    from scipy.stats import t as student
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    sub = df.dropna(subset=[feature_col, target_col]).copy()
    if len(sub) < 40:
        return None
    z_raw = sub[feature_col].to_numpy(dtype=np.float64)
    if np.std(z_raw) < 1e-9:
        return None
    y = sub[target_col].to_numpy(dtype=np.float64)
    usable_covs = [c for c in cov_cols if c in sub.columns and sub[c].notna().any()]
    x_cov = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(sub[usable_covs]))
    z = (z_raw - z_raw.mean()) / z_raw.std()
    X = np.column_stack([np.ones(len(y)), x_cov, z])
    nuisance = X[:, :-1]
    rank_x = np.linalg.matrix_rank(X)
    if rank_x == np.linalg.matrix_rank(nuisance) or len(y) - rank_x < 10:
        return None

    inv = np.linalg.pinv(X)
    coef = inv @ y
    beta = float(coef[-1])

    # Person-level bootstrap (works even when a covariate has high leverage in small stable-volume subsets!)
    rng = np.random.default_rng(seed)
    n = len(y)
    boot_betas = []
    for _ in range(n_boot):
        ix = rng.integers(0, n, size=n)
        xb = X[ix]
        yb = y[ix]
        if np.std(xb[:, -1]) < 1e-8:
            continue
        # Tiny ridge on nuisance covariates only to prevent singular bootstrap draws
        pen = np.diag([0.0, *([1e-4] * (xb.shape[1] - 2)), 0.0])
        cb = np.linalg.pinv(xb.T @ xb + pen) @ (xb.T @ yb)
        boot_betas.append(float(cb[-1]))
    boot_ci = [rnd(float(np.quantile(boot_betas, 0.025))), rnd(float(np.quantile(boot_betas, 0.975)))]

    # HC3 p-value when leverage is well-behaved, else bootstrap normal/percentile p-value
    lev = (X * inv.T).sum(axis=1)
    if lev.max() < 1.0 - 1e-6:
        se = float(np.linalg.norm(inv[-1, :] * (y - X @ coef) / (1.0 - lev)))
        df_resid = len(y) - rank_x
        p_val = float(2.0 * student.sf(abs(beta / max(se, 1e-12)), df_resid))
    else:
        se = float(np.std(boot_betas, ddof=1))
        p_val = float(2.0 * student.sf(abs(beta / max(se, 1e-12)), max(len(y) - rank_x, 10)))

    return {
        "n_band25": band25(len(sub)),
        "beta_pct_pt_per_sd": rnd(beta),
        "se": rnd(se),
        "p_two_sided": rnd(p_val, 6),
        "boot_ci95": boot_ci,
    }


def run_clinical_phase(specs_path: Path) -> None:
    """Phase 2: Single Pre-Locked Clinical Gate C on D01 dev (and D01 internal ONLY if all dev clinical gates pass)."""
    os.umask(0o077)
    t0 = time.monotonic()
    if (OUT_ROOT / "clinical_gate_summary.json").exists():
        raise FileExistsError("clinical_gate_summary.json already exists; refusing to re-score clinical outcomes.")

    gate_m = json.loads((OUT_ROOT / "sensor_gate_summary.json").read_text(encoding="utf-8"))
    priv = np.load(OUT_ROOT / "private_sensor_features.npz")
    if sha256_file(OUT_ROOT / "private_sensor_features.npz") != gate_m["private_features_sha256"]:
        raise ValueError("private_sensor_features.npz hash mismatch")

    leads: list[str] = gate_m["selected_for_single_locked_clinical_gate_c"]
    if not leads:
        out = {
            "study": "TRACK_B_LOCKED_CLINICAL_GATE_C",
            "status": "STOPPED_AT_GATE_M_NO_CLINICAL_LOOK",
            "d01_dev_clinical_opened": False,
            "d01_internal_clinical_opened": False,
            "promotion": False,
        }
        sha = write_atomic(OUT_ROOT / "clinical_gate_summary.json", out)
        print("GATE_C_STOPPED_AT_GATE_M", sha, flush=True)
        return

    # Import frozen V10.4a / D01 clinical episode & nested-CV utilities inside Workbench
    v104a_dir = str(Path.home() / "codas_v104a_42dee2c")
    if v104a_dir not in sys.path:
        sys.path.insert(0, v104a_dir)
    try:
        import d01_run as d01  # type: ignore[import-not-found]
    except ImportError:
        from scripts.aou import d01_run as d01
    from scripts.aou import v104_score as score

    raw_cfg = json.loads(specs_path.read_text(encoding="utf-8"))
    spec_map = {item["candidate_id"]: ContinuousPhysiologySpec(**item) for item in raw_cfg["candidates"]}

    ids = priv["ids"]
    dev_mask = priv["dev_mask"]
    feat_dict: dict[str, Any] = {
        "quiet_hr_change": priv["REF_QUIET_HR_change"],
        "quiet_hr_level": priv["REF_QUIET_HR_level"],
    }
    for cid in spec_map:
        feat_dict[cid] = priv[f"{cid}_change"]
        feat_dict[f"{cid}_level"] = priv[f"{cid}_level"]
    feat_df = pd.DataFrame(feat_dict, index=pd.Index(ids, name="person_index"))

    # Load D01 DEV clinical episodes ONLY (keeping D01 INTERNAL clinical completely unopened unless dev lead wins!)
    dev_clin = d01.clinical(ids[dev_mask], feat_df)
    cov_base = list(dict.fromkeys(score.RAW))

    dev_results: dict[str, Any] = {}
    raw_pvals: dict[str, float] = {}

    for cid in leads:
        sp = spec_map[cid]
        cov_cols = list(dict.fromkeys(cov_base + [f"{cid}_level"]))
        sub = dev_clin.dropna(subset=[cid, "future_target"]).copy()
        primary = _bootstrap_ols_beta(sub, "future_target", cid, cov_cols)
        decomp_with_quiet = _bootstrap_ols_beta(
            sub, "future_target", cid, list(dict.fromkeys(cov_cols + ["quiet_hr_change", "quiet_hr_level"]))
        )
        stable_sub = sub.loc[(sub["first"] >= 2000.0) & (sub["dSteps"].abs() <= 0.10 * sub["first"])]
        stable_res = _bootstrap_ols_beta(stable_sub, "future_target", cid, cov_cols)
        no_bb_res = _bootstrap_ols_beta(sub.loc[sub["beta_blocker_use"] == 0], "future_target", cid, cov_cols)
        clean_res = _bootstrap_ols_beta(sub.loc[sub["clean"]], "future_target", cid, cov_cols)
        perf = d01.performance(sub.dropna(subset=[f"{cid}_level"]), cid, cov_cols)

        p_val = primary["p_two_sided"] if primary and primary["p_two_sided"] is not None else 1.0
        sign_ok = bool(primary and primary["beta_pct_pt_per_sd"] * sp.expected_hba1c_sign > 0)
        raw_pvals[cid] = p_val if sign_ok else 1.0

        dev_results[cid] = {
            "expected_hba1c_sign": sp.expected_hba1c_sign,
            "n_labeled_dev_band25": band25(len(sub)),
            "primary_adjusted": primary,
            "quiet_hr_controlled_decomposition": decomp_with_quiet,
            "stable_volume_pm10pct": stable_res,
            "no_beta_blocker": no_bb_res,
            "no_lab_conflict": clean_res,
            "nested_5x4_cv_performance": perf,
            "sign_matched": sign_ok,
        }

    # Holm-Bonferroni adjustment across the pre-locked lead family (size k = len(leads) <= 2)
    k_fam = len(leads)
    sorted_ids = sorted(raw_pvals, key=raw_pvals.get)
    holm_p: dict[str, float] = {}
    running_max = 0.0
    for rank_i, cid in enumerate(sorted_ids):
        running_max = min(1.0, max(running_max, (k_fam - rank_i) * raw_pvals[cid]))
        holm_p[cid] = round(running_max, 6)

    # Also test pre-specified continuous Joint Compensated Deterioration interaction (C x P) on D01 dev if an endurance spec exists
    endurance_ids = [c for c, s in spec_map.items() if s.estimand == "active_spell_log_persistence"]
    cost_ids = [c for c in leads if spec_map[c].estimand != "active_spell_log_persistence"]
    joint_interaction_dev = None
    if cost_ids and endurance_ids:
        c_col = cost_ids[0]
        p_col = endurance_ids[0]
        j_sub = dev_clin.dropna(subset=[c_col, p_col, "future_target"]).copy()
        if len(j_sub) >= 60:
            c_z = (j_sub[c_col] - j_sub[c_col].mean()) / max(j_sub[c_col].std(), 1e-9)
            # Flip endurance sign so higher P_decline = worse persistence (matching H2 convention!)
            p_decline = -(j_sub[p_col] - j_sub[p_col].mean()) / max(j_sub[p_col].std(), 1e-9)
            j_sub["P_decline"] = p_decline
            j_sub["CxP_interaction"] = c_z * p_decline
            joint_interaction_dev = {
                "cost_candidate": c_col,
                "endurance_candidate": p_col,
                "n_joint_dev_band25": band25(len(j_sub)),
                "interaction_beta": _bootstrap_ols_beta(
                    j_sub,
                    "future_target",
                    "CxP_interaction",
                    list(dict.fromkeys(cov_base + [c_col, "P_decline"])),
                ),
            }

    # Check strict promotion eligibility for D01 internal clinical evaluation
    promoted_to_internal: list[str] = []
    for cid, res in dev_results.items():
        res["holm_p"] = holm_p[cid]
        sens_ok = all(
            x is not None and x["beta_pct_pt_per_sd"] * res["expected_hba1c_sign"] > 0
            for x in (res["stable_volume_pm10pct"], res["no_beta_blocker"], res["no_lab_conflict"])
        )
        perf_ok = bool(res["nested_5x4_cv_performance"]["passed"])
        lead_ok = bool(holm_p[cid] < 0.05 and res["sign_matched"] and sens_ok and perf_ok)
        res["passed_all_dev_clinical_gates"] = lead_ok
        if lead_ok:
            promoted_to_internal.append(cid)

    internal_clinical_result = None
    if promoted_to_internal:
        best_cid = min(promoted_to_internal, key=lambda k: holm_p[k])
        int_clin = d01.clinical(ids[~dev_mask], feat_df)
        cov_cols = list(dict.fromkeys(cov_base + [f"{best_cid}_level"]))
        sub_int = int_clin.dropna(subset=[best_cid, "future_target"]).copy()
        sub_dev_train = dev_clin.dropna(subset=[best_cid, f"{best_cid}_level", "future_target"]).copy()
        internal_clinical_result = {
            "lead_candidate": best_cid,
            "n_labeled_internal_band25": band25(len(sub_int)),
            "primary_adjusted": _bootstrap_ols_beta(sub_int, "future_target", best_cid, cov_cols),
            "out_of_sample_performance": d01.performance(
                sub_int.dropna(subset=[f"{best_cid}_level"]), best_cid, cov_cols, train=sub_dev_train
            ),
        }

    out = {
        "study": "TRACK_B_LOCKED_CLINICAL_GATE_C",
        "status": "COMPLETED",
        "bigquery_queries_run": 0,
        "d01_dev_clinical_opened": True,
        "d01_internal_clinical_opened": bool(internal_clinical_result is not None),
        "d01_dev_total_labeled_band25": band25(len(dev_clin)),
        "evaluated_leads": leads,
        "holm_family_size": k_fam,
        "dev_clinical_results": dev_results,
        "joint_cost_x_endurance_interaction_dev": joint_interaction_dev,
        "internal_clinical_replication": internal_clinical_result,
        "promotion_to_sealed_holdout_authorized": False,
        "sensor_gate_summary_sha256": sha256_file(OUT_ROOT / "sensor_gate_summary.json"),
        "specs_sha256": sha256_file(specs_path),
        "script_sha256": sha256_file(Path(__file__)),
        "elapsed_seconds": round(time.monotonic() - t0, 3),
    }
    sha = write_atomic(OUT_ROOT / "clinical_gate_summary.json", out)
    print("GATE_C_DONE", sha, "internal_opened:", out["d01_internal_clinical_opened"], flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("--sensor", "--clinical"):
        raise SystemExit("Usage: python -m scripts.aou.track_b_workbench [--sensor|--clinical] <locked_specs.json>")
    spec_file = Path(sys.argv[2])
    if sys.argv[1] == "--sensor":
        run_sensor_phase(spec_file)
    else:
        run_clinical_phase(spec_file)
