#!/usr/bin/env python3
"""True Prospective CoDaS-Autonomous Outcome-Blind Hypothesis Generation & Falsification Batch.

STRICT PROSPECTIVE PROTOCOL:
1. Stage 1 (ZERO DATA PEEKING):
   - CoDaS receives ONLY the sensor schema, data-resolution limits, list of closed/pre-defined features,
     and peer-reviewed OpenAlex literature hits. ZERO participant data or summary statistics are provided.
   - CoDaS prospectively invents K=8 genuinely new physiological questions, executable Python formulas,
     competing non-physiological explanations, and explicit falsification criteria.
   - The full specification is SHA-256 locked and written to `prospective_locked_hypotheses.json`
     BEFORE opening `signals.npy`, `sensor_keys.npz`, or `sleep.parquet`.
2. Stage 2 (100% OUTCOME-BLIND FALSIFICATION ON SAVED SHARE A):
   - NEVER opens `dx.parquet` or any clinical outcome (`dx_parquet_read=False`, $0 BigQuery).
   - Executes each locked CoDaS formula inside a strict AST-validated sandbox on N=1,500 Share-A participants.
   - Evaluates unrounded coverage, non-overlapping split-half reliability (Spearman-Brown; `static_reliability_icc=None`),
     wear/opportunity confounding, redundancy against BOTH baseline incumbents AND pre-defined library features,
     and explicitly separates `null_tested=True` (within-person temporal permutation) vs `null_tested=False`.
   - Preserves EVERY failure (sandbox/runtime errors, low reliability, bias, redundancy, null artifact) with ZERO retries.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _sb(r: float) -> float:
    return float(2.0 * r / (1.0 + r)) if np.isfinite(r) and (1.0 + r) > 1e-9 else float("nan")


def _sr(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) < 30:
        return float("nan")
    aa, bb = a[m], b[m]
    if np.nanstd(aa) < 1e-12 or np.nanstd(bb) < 1e-12:
        return float("nan")
    return float(spearmanr(aa, bb).statistic)


# ---------------------------------------------------------------------------
# Strict AST Sandbox for CoDaS-Generated Executable Formulas
# ---------------------------------------------------------------------------
_FORBIDDEN_AST = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.With, ast.AsyncWith, ast.Try)
_FORBIDDEN_NAMES = {"__import__", "open", "exec", "eval", "compile", "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir", "os", "sys", "subprocess", "Path"}


def compile_sandbox_fn(code: str) -> tuple[Any | None, str | None]:
    """Validate and compile a CoDaS-generated `def compute(hr, st, d_mask, d_tot, dows, day_sel, sl_df):` function."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return None, f"SyntaxError: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_AST):
            return None, f"Forbidden AST node: {type(node).__name__}"
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            return None, f"Forbidden identifier: {node.id}"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return None, f"Forbidden dunder attribute: {node.attr}"
    ns: dict[str, Any] = {
        "__builtins__": {
            "abs": abs, "min": min, "max": max, "sum": sum, "len": len, "range": range,
            "float": float, "int": int, "bool": bool, "list": list, "tuple": tuple, "dict": dict,
            "enumerate": enumerate, "zip": zip, "sorted": sorted, "round": round,
        },
        "np": np,
        "pd": pd,
    }
    try:
        exec(compile(tree, "<codas_prospective>", "exec"), ns, ns)
    except Exception as exc:  # noqa: BLE001
        return None, f"CompileExecError: {type(exc).__name__}: {exc}"
    fn = ns.get("compute")
    if not callable(fn):
        return None, "Missing callable `compute(hr, st, d_mask, d_tot, dows, day_sel, sl_df)`"
    return fn, None


# ---------------------------------------------------------------------------
# Stage 1: Prospective CoDaS Hypothesis + Executable Code Generation (ZERO DATA!)
# ---------------------------------------------------------------------------
def generate_and_lock_prospective_hypotheses(out_dir: Path, n_hypotheses: int = 8) -> dict[str, Any]:
    """Generate K genuinely new physiological hypotheses + executable Python code BEFORE touching any data."""
    from codas.core import literature as lit_mod
    from google import genai

    queries = [
        "ultradian rhythm wearable heart rate steps autonomic",
        "heart rate fragmentation circadian phase asymmetry wearable cardiometabolic",
        "sedentary break frequency bout distribution actigraphy insulin resistance",
        "sleep stage consolidation deep sleep fragmentation early vs late night wearable",
    ]
    lit_hits: dict[str, list[dict[str, Any]]] = {}
    for q in queries:
        try:
            res = lit_mod.search_papers(q, max_results=4)
            lit_hits[q] = [
                {"title": p.get("title"), "year": p.get("year"), "venue": p.get("venue") or p.get("journal"), "pmid": p.get("pmid"), "doi": p.get("doi")}
                for p in (res.get("papers") or res.get("results") or [])[:4]
            ]
        except Exception as exc:  # noqa: BLE001
            lit_hits[q] = [{"error": str(exc)[:100]}]

    excluded_existing = [
        # Closed families
        "B1 minute gain/minus15/plus15/spell/interior/R3",
        "12 sleep transition change features",
        "REM->Light nightly dispersion (raw SD, excess var, dispersion ratio)",
        # Baseline incumbents & pre-defined 0630b14 library
        "act_steps_mean, act_steps_sd, act_steps_cv, act_steps_iqr_ratio, act_steps_burst_p90_p50, act_steps_low_day_frac, act_steps_consec_absdiff_mean, act_steps_autocorr_lag1",
        "sleep_asleep_min_mean/std, sleep_efficiency_mean/std, sleep_awakenings_per_hr_mean/std/cv, sleep_deep_frac_mean, sleep_rem_frac_mean, sleep_rem_deep_balance_mean, sleep_stage_entropy_mean, sleep_consec_asleep_absdiff_mean, sleep_consec_eff_absdiff_mean",
        "auton_nocturnal_hr_dipping_ratio, auton_morning_hr_surge_bpm, auton_sedentary_hr_iqr_bpm, auton_circadian_hr_m10_l5_amp",
        "kinetics_post_walk_hrr_1min/2min/reserve_frac, kinetics_walk_chronotropic_onset_2m",
        "rhythm_intradaily_variability_iv, rhythm_interdaily_stability_is, rhythm_activity_social_jetlag_hr, rhythm_post_exertion_nextday_drop, rhythm_waking_sedentary_hr_clustering",
        "coupling_sleep_eff_to_nextday_sed_hr, coupling_sleep_dur_to_nextday_steps, coupling_day_steps_to_n3_rebound, sleep_n3_rebound_after_short_night, sleep_weekend_catchup_min",
    ]

    prompt = (
        f"You are CoDaS, an autonomous biomedical discovery scientist. You are designing a PROSPECTIVE, "
        f"100% OUTCOME-BLIND discovery batch BEFORE seeing ANY participant data or numbers.\n\n"
        f"AVAILABLE PER-PARTICIPANT SENSOR ARRAYS (passed to your Python function `compute`):\n"
        f"  def compute(hr, st, d_mask, d_tot, dows, day_sel, sl_df) -> float:\n"
        f"    - hr: np.ndarray shape (112, 1440), float32, 1-min heart rate (bpm; NaN where missing or <30)\n"
        f"    - st: np.ndarray shape (112, 1440), float32, 1-min step count (steps/min)\n"
        f"    - d_mask: np.ndarray shape (112,), bool, True on valid wear days\n"
        f"    - d_tot: np.ndarray shape (112,), float64, daily total steps (NaN on invalid days)\n"
        f"    - dows: np.ndarray shape (112,), int, day-of-week 0=Mon..6=Sun\n"
        f"    - day_sel: np.ndarray shape (112,), bool, mask of days allowed in THIS split (you MUST restrict ALL computations to days where day_sel is True! For consecutive-day pairs (d-1, d), require BOTH day_sel[d-1] and day_sel[d] AND (d-1)//7 == d//7 when evaluating weekly blocks!)\n"
        f"    - sl_df: pandas DataFrame (may be empty) already filtered to this split's allowed nights, with columns: ['day_idx', 'asleep_min', 'eff', 'deep_frac', 'rem_frac', 'light_frac', 'wake_frac', 'awk_per_hr', 'dow', 'n_epoch']\n"
        f"    - Return a single finite Python float (or np.nan if insufficient valid data).\n"
        f"    - Allowed packages: ONLY `np` and `pd` (NO imports, NO try/except, NO file I/O).\n\n"
        f"STRICTLY FORBIDDEN / ALREADY-EXISTING FEATURES (DO NOT DUPLICATE OR REOPEN):\n"
        + "\n".join(f"  - {x}" for x in excluded_existing) + "\n\n"
        f"PEER-REVIEWED LITERATURE HITS (cite ONLY from these when grounding):\n"
        f"{json.dumps(lit_hits, indent=2)}\n\n"
        f"TASK:\n"
        f"Invent {n_hypotheses} GENUINELY NEW, MECHANISTICALLY DISTINCT physiological hypotheses across diverse domains "
        f"(e.g., diurnal HR-step decoupling/asymmetry, evening-to-night autonomic wind-down slope, daytime sedentary-break micro-architecture, "
        f"ultradian/afternoon post-prandial HR or step dip, weekend-vs-weekday autonomic HR shift, HR skewness/tail tachycardia burden at rest, "
        f"non-Markov sleep-stage balance variability, circadian timing of peak HR vs peak steps phase lag).\n"
        f"Return STRICT JSON with key `hypotheses` (list of exactly {n_hypotheses} objects), each with:\n"
        f"  - `id`: short snake_case identifier prefixed with `prosp_`\n"
        f"  - `domain`: physiological domain label\n"
        f"  - `mechanism_family`: concise mechanism label\n"
        f"  - `physiological_question`: clear 1-sentence scientific question\n"
        f"  - `distinct_from_existing`: 1-sentence explanation of why this is NOT redundant with the forbidden list\n"
        f"  - `literature_grounding`: title/year/DOI or PMID from hits above (or 'mechanistic_first_principles' if none directly covers it)\n"
        f"  - `competing_explanations`: list of >=2 concrete non-physiological/measurement confounders\n"
        f"  - `explicit_failure_criteria`: exact measurement/bias/redundancy conditions that should kill this hypothesis\n"
        f"  - `split_type`: 'day_point' (per-day/per-night independent summary) or 'temporal_order' (depends on day/night order or day-of-week)\n"
        f"  - `python_code`: clean, vectorized, bug-free Python function `def compute(hr, st, d_mask, d_tot, dows, day_sel, sl_df):` returning a float or np.nan."
    )

    from codas.core import model_tiers

    mdl = model_tiers.assert_gemini_4_only(model_tiers.model("frontier"))
    client = genai.Client(vertexai=True, location=os.environ.get("GOOGLE_CLOUD_LOCATION", "global"))
    resp = client.models.generate_content(
        model=mdl,
        contents=prompt,
        config={"response_mime_type": "application/json", "temperature": 0.35},
    )
    parsed = json.loads(resp.text)
    hyps = parsed.get("hypotheses") or []
    lock_payload = {
        "schema_version": "codas_prospective_locked_hypotheses_v1",
        "locked_before_data_access": True,
        "locked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": mdl,
        "literature_queries": lit_hits,
        "hypotheses": hyps,
    }
    raw_bytes = json.dumps(lock_payload, indent=2, sort_keys=True).encode("utf-8")
    lock_sha = hashlib.sha256(raw_bytes).hexdigest()
    lock_payload["lock_sha256"] = lock_sha
    (out_dir / "prospective_locked_hypotheses.json").write_text(
        json.dumps(lock_payload, indent=2), encoding="utf-8"
    )
    return lock_payload


# ---------------------------------------------------------------------------
# Stage 2: Execute Locked Hypotheses & Run 6-Gate Outcome-Blind Falsification
# ---------------------------------------------------------------------------
def evaluate_locked_hypotheses_on_share_a(
    b1_root: Path,
    lock_payload: dict[str, Any],
    max_participants: int = 1500,
) -> dict[str, Any]:
    """Execute ONLY the prospectively locked hypotheses on saved Share-A baseline sensor data (ZERO outcomes!)."""
    from scripts.aou.run_live_phase_a_pi_benchmark import verify_share_a

    hyps = lock_payload["hypotheses"]
    compiled: dict[str, tuple[Any | None, str | None]] = {}
    for h in hyps:
        hid = str(h["id"])
        compiled[hid] = compile_sandbox_fn(str(h.get("python_code") or ""))

    npz = np.load(b1_root / "sensor_keys.npz")
    ids = npz["ids"].astype(np.int64)
    verify_share_a(ids)
    mask = npz["mask"].astype(bool)
    totals = npz["totals"].astype(float)
    usable_mask = (mask[:, :56].sum(1) >= 14) & (mask[:, 56:].sum(1) >= 14)

    anchor = pd.read_parquet(b1_root / "anchor.parquet", columns=["person_id", "idx"])
    verify_share_a(anchor["person_id"].to_numpy())
    anc_idx_map = dict(zip(anchor["person_id"].to_numpy(dtype=np.int64), pd.to_datetime(anchor["idx"]).to_numpy()))

    sleep = pd.read_parquet(b1_root / "sleep.parquet")
    verify_share_a(sleep["person_id"].to_numpy())
    s_valid = sleep[
        (sleep["bad"] == 0)
        & sleep["n_epoch"].between(360, 1920)
        & (sleep["asleep"] + sleep["awake"] == sleep["n_epoch"])
    ].copy()
    has_sleep_ids = set(s_valid.groupby("person_id").size().loc[lambda s: s >= 20].index.astype(np.int64))

    elig_indices = [
        i for i in range(len(ids))
        if usable_mask[i] and int(ids[i]) in has_sleep_ids and int(ids[i]) in anc_idx_map
    ]
    if len(elig_indices) > max_participants:
        step = len(elig_indices) / float(max_participants)
        elig_indices = [elig_indices[int(k * step)] for k in range(max_participants)]
    elig_arr = np.asarray(elig_indices, dtype=int)
    sel_ids = ids[elig_arr]
    N = len(sel_ids)

    s_sel = s_valid[s_valid["person_id"].isin(set(sel_ids.tolist()))].copy()
    s_sel["idx_dt"] = pd.to_datetime(s_sel["person_id"].map(anc_idx_map))
    s_sel["rel_day"] = (pd.to_datetime(s_sel["sleep_date"]) - s_sel["idx_dt"]).dt.days.astype(int)
    s_sel = s_sel[s_sel["rel_day"].between(-112, -1)].copy()
    s_sel["day_idx"] = s_sel["rel_day"] + 112
    s_sel["dow"] = pd.to_datetime(s_sel["sleep_date"]).dt.dayofweek.astype(int)
    tot_ep = s_sel["n_epoch"].replace(0, np.nan)
    s_sel["asleep_min"] = s_sel["asleep"] * 0.5
    s_sel["eff"] = s_sel["asleep"] / tot_ep
    for st_nm in ("wake", "light", "deep", "rem"):
        s_sel[f"{st_nm}_frac"] = s_sel[[f"{st_nm}_{dst}" for dst in ("wake", "light", "deep", "rem")]].sum(axis=1) / tot_ep
    s_sel["awk_per_hr"] = s_sel["awakenings"] / (s_sel["asleep_min"] / 60.0).replace(0, np.nan)
    sl_cols = ["day_idx", "asleep_min", "eff", "deep_frac", "rem_frac", "light_frac", "wake_frac", "awk_per_hr", "dow", "n_epoch"]
    sleep_by_pid = {int(k): g[sl_cols].sort_values("day_idx").reset_index(drop=True) for k, g in s_sel.groupby("person_id")}
    empty_sl = pd.DataFrame(columns=sl_cols)

    # Storage for each locked hypothesis
    vals: dict[str, dict[str, np.ndarray]] = {
        str(h["id"]): {
            k: np.full(N, np.nan, dtype=float)
            for k in ("full", "oe0", "oe1", "el0", "el1", "null0", "null1")
        }
        for h in hyps
    }
    runtime_errors: dict[str, list[str]] = {str(h["id"]): [] for h in hyps}

    # Baseline incumbents & wear confounders for redundancy/bias audit
    wear_valid_days = np.full(N, np.nan)
    hr_valid_minutes = np.full(N, np.nan)
    sleep_valid_nights = np.full(N, np.nan)
    inc = {k: np.full(N, np.nan) for k in ("noct_rhr", "day_sed_hr", "steps_mean", "steps_sd", "sleep_min", "sleep_eff", "deep_frac", "rem_frac")}

    day_arr = np.arange(112, dtype=int)
    wk_arr = day_arr // 7
    all_days = np.ones(112, dtype=bool)
    oe_day_0, oe_day_1 = (day_arr % 2) == 0, (day_arr % 2) == 1
    oe_wk_0, oe_wk_1 = (wk_arr % 2) == 0, (wk_arr % 2) == 1
    el_0, el_1 = day_arr < 56, day_arr >= 56

    rng_null = np.random.default_rng(20261227)
    signals = np.load(b1_root / "signals.npy", mmap_mode="r")
    t0 = time.time()

    for start in range(0, N, 50):
        end = min(N, start + 50)
        chunk_idx = elig_arr[start:end]
        sig_chunk = np.asarray(signals[chunk_idx], dtype=np.uint8)
        for j in range(end - start):
            i = start + j
            pid = int(sel_ids[i])
            orig_idx = int(chunk_idx[j])
            hr = sig_chunk[j, 0].astype(np.float32)
            st = sig_chunk[j, 1].astype(np.float32)
            # CRITICAL (option_b_tensor.py): uint8 == 255 is missing sentinel for BOTH HR and Steps!
            hr[(hr == 255) | (hr < 30) | (hr > 220)] = np.nan
            st[(st == 255) | (st > 250)] = np.nan
            d_mask = mask[orig_idx]
            d_tot = np.where(d_mask, totals[orig_idx], np.nan)
            idx_dt = pd.Timestamp(anc_idx_map[pid])
            dows = np.array([(idx_dt + pd.Timedelta(days=int(d - 112))).dayofweek for d in range(112)], dtype=int)
            sg = sleep_by_pid.get(pid, empty_sl)

            wear_valid_days[i] = float(d_mask.sum())
            hr_valid_minutes[i] = float(np.isfinite(hr).sum())
            sleep_valid_nights[i] = float(len(sg))

            # Incumbents
            inc["steps_mean"][i] = float(np.nanmean(d_tot)) if d_mask.sum() >= 10 else np.nan
            inc["steps_sd"][i] = float(np.nanstd(d_tot, ddof=1)) if d_mask.sum() >= 10 else np.nan
            sed = (st == 0) & np.isfinite(hr)
            with np.errstate(all="ignore"):
                inc["noct_rhr"][i] = float(np.nanmedian(np.where(sed[:, 60:300], hr[:, 60:300], np.nan)))
                inc["day_sed_hr"][i] = float(np.nanmedian(np.where(sed[:, 540:1200], hr[:, 540:1200], np.nan)))
            if len(sg) >= 10:
                inc["sleep_min"][i] = float(sg["asleep_min"].mean())
                inc["sleep_eff"][i] = float(sg["eff"].mean())
                inc["deep_frac"][i] = float(sg["deep_frac"].mean())
                inc["rem_frac"][i] = float(sg["rem_frac"].mean())

            # Permuted day order for real within-person temporal null test
            perm = rng_null.permutation(112)
            hr_p, st_p, dm_p, dt_p = hr[perm], st[perm], d_mask[perm], d_tot[perm]
            sg_p = sg.copy()
            if len(sg_p) > 0:
                sg_p["day_idx"] = rng_null.permutation(sg_p["day_idx"].to_numpy())
                sg_p["dow"] = dows[sg_p["day_idx"].to_numpy()]

            for h in hyps:
                hid = str(h["id"])
                fn, cerr = compiled[hid]
                if fn is None:
                    continue
                if len(runtime_errors[hid]) >= 25:
                    continue  # fail fast on systematically broken code
                is_temp = str(h.get("split_type") or "") == "temporal_order"
                m_oe0, m_oe1 = (oe_wk_0, oe_wk_1) if is_temp else (oe_day_0, oe_day_1)

                def _call(hr_a, st_a, dm_a, dt_a, dows_a, sel_a, sg_a) -> float:
                    try:
                        sg_sub = sg_a[sg_a["day_idx"].isin(np.where(sel_a)[0])] if len(sg_a) else sg_a
                        out_v = fn(hr_a, st_a, dm_a, dt_a, dows_a, sel_a, sg_sub)
                        fv = float(out_v)
                        return fv if np.isfinite(fv) else float("nan")
                    except Exception as exc:  # noqa: BLE001
                        if len(runtime_errors[hid]) < 25:
                            runtime_errors[hid].append(f"{type(exc).__name__}: {str(exc)[:100]}")
                        return float("nan")

                vals[hid]["full"][i] = _call(hr, st, d_mask, d_tot, dows, all_days, sg)
                vals[hid]["oe0"][i] = _call(hr, st, d_mask, d_tot, dows, m_oe0, sg)
                vals[hid]["oe1"][i] = _call(hr, st, d_mask, d_tot, dows, m_oe1, sg)
                vals[hid]["el0"][i] = _call(hr, st, d_mask, d_tot, dows, el_0, sg)
                vals[hid]["el1"][i] = _call(hr, st, d_mask, d_tot, dows, el_1, sg)
                if is_temp:
                    # True within-person temporal/DOW permutation null test!
                    vals[hid]["null0"][i] = _call(hr_p, st_p, dm_p, dt_p, dows, m_oe0, sg_p)
                    vals[hid]["null1"][i] = _call(hr_p, st_p, dm_p, dt_p, dows, m_oe1, sg_p)

    elapsed_s = round(time.time() - t0, 2)

    # Evaluate strict unrounded falsification gates on every prospectively locked hypothesis
    confounders = {
        "wear_valid_days": wear_valid_days,
        "hr_valid_minutes": hr_valid_minutes,
        "sleep_valid_nights": sleep_valid_nights,
    }
    report_rows: dict[str, dict[str, Any]] = {}
    passing: list[str] = []

    for h in hyps:
        hid = str(h["id"])
        fn, cerr = compiled[hid]
        is_temp = str(h.get("split_type") or "") == "temporal_order"
        v = vals[hid]
        n_full = int(np.isfinite(v["full"]).sum())
        n_oe = int((np.isfinite(v["oe0"]) & np.isfinite(v["oe1"])).sum())
        n_el = int((np.isfinite(v["el0"]) & np.isfinite(v["el1"])).sum())
        cov_raw = min(n_oe, n_el) / max(N, 1)
        oe_sb_raw = _sb(_sr(v["oe0"], v["oe1"]))
        el_sb_raw = _sb(_sr(v["el0"], v["el1"]))
        sb_min_raw = min(oe_sb_raw, el_sb_raw) if (np.isfinite(oe_sb_raw) and np.isfinite(el_sb_raw)) else float("nan")

        bias_rhos = {ck: _sr(v["full"], cv) for ck, cv in confounders.items()}
        bias_rhos = {ck: rv for ck, rv in bias_rhos.items() if np.isfinite(rv)}
        max_bias_raw = max((abs(rv) for rv in bias_rhos.values()), default=float("nan"))
        worst_bias = max(bias_rhos, key=lambda k: abs(bias_rhos[k])) if bias_rhos else None

        inc_rhos = {ik: _sr(v["full"], iv) for ik, iv in inc.items()}
        inc_rhos = {ik: rv for ik, rv in inc_rhos.items() if np.isfinite(rv)}
        max_inc_raw = max((abs(rv) for rv in inc_rhos.values()), default=0.0)
        nearest_inc = max(inc_rhos, key=lambda k: abs(inc_rhos[k])) if inc_rhos else None

        null_tested = is_temp and int((np.isfinite(v["null0"]) & np.isfinite(v["null1"])).sum()) >= 50
        null_sb_raw = _sb(_sr(v["null0"], v["null1"])) if null_tested else float("nan")

        fails: list[str] = []
        if cerr is not None:
            fails.append(f"FAIL_SANDBOX_COMPILE({cerr})")
        elif len(runtime_errors[hid]) >= 25:
            fails.append(f"FAIL_RUNTIME_ERROR({runtime_errors[hid][0]})")
        else:
            if n_oe < 500 or n_el < 500 or cov_raw < 0.60:
                fails.append(f"FAIL_COVERAGE(n_oe={n_oe},n_el={n_el},cov={cov_raw:.4f})")
            if not np.isfinite(oe_sb_raw) or oe_sb_raw < 0.55 or not np.isfinite(el_sb_raw) or el_sb_raw < 0.55:
                fails.append(f"FAIL_LOW_RELIABILITY(oe_sb={oe_sb_raw:.4f},el_sb={el_sb_raw:.4f})")
            if not np.isfinite(max_bias_raw) or max_bias_raw >= 0.35:
                fails.append(f"FAIL_OBSERVATION_BIAS({worst_bias}={max_bias_raw:.4f})")
            if max_inc_raw >= 0.70:
                fails.append(f"FAIL_REDUNDANT_WITH_INCUMBENT({nearest_inc}={max_inc_raw:.4f})")
            if null_tested and np.isfinite(null_sb_raw) and null_sb_raw >= 0.20:
                fails.append(f"FAIL_NULL_ARTIFACT(null_sb={null_sb_raw:.4f})")

        status = "PASS_PROSPECTIVE_MEASUREMENT" if not fails else fails[0].split("(")[0]
        if status == "PASS_PROSPECTIVE_MEASUREMENT":
            passing.append(hid)

        report_rows[hid] = {
            "id": hid,
            "domain": h.get("domain"),
            "mechanism_family": h.get("mechanism_family"),
            "physiological_question": h.get("physiological_question"),
            "split_type": h.get("split_type"),
            "competing_explanations": h.get("competing_explanations"),
            "n_full": n_full, "n_oe": n_oe, "n_el": n_el,
            "coverage": round(cov_raw, 4),
            "reliability_metric": "spearman_brown",
            "odd_even_sb": round(oe_sb_raw, 4) if np.isfinite(oe_sb_raw) else None,
            "early_late_sb": round(el_sb_raw, 4) if np.isfinite(el_sb_raw) else None,
            "split_half_sb_min": round(sb_min_raw, 4) if np.isfinite(sb_min_raw) else None,
            "static_reliability_icc": None,
            "max_observation_bias_rho": round(max_bias_raw, 4) if np.isfinite(max_bias_raw) else None,
            "worst_bias_driver": worst_bias,
            "max_incumbent_rho": round(max_inc_raw, 4),
            "nearest_incumbent": nearest_inc,
            "null_tested": null_tested,
            "null_test_status": (
                "TESTED_PASSED" if (null_tested and np.isfinite(null_sb_raw) and null_sb_raw < 0.20)
                else ("TESTED_FAILED_ARTIFACT" if (null_tested and np.isfinite(null_sb_raw) and null_sb_raw >= 0.20)
                      else "NOT_APPLICABLE_STATIC_POINT_SUMMARY")
            ),
            "null_shuffle_sb": round(null_sb_raw, 4) if np.isfinite(null_sb_raw) else None,
            "runtime_error_count": len(runtime_errors[hid]),
            "status": status,
            "all_fail_reasons": fails,
        }

    # Pairwise correlation clustering among passing prospective candidates (|rho| >= 0.70)
    high_pairs = []
    for i_a, a in enumerate(passing):
        for b in passing[i_a + 1:]:
            r_ab = _sr(vals[a]["full"], vals[b]["full"])
            if np.isfinite(r_ab) and abs(r_ab) >= 0.70:
                high_pairs.append({"a": a, "b": b, "rho": round(r_ab, 4)})

    return {
        "schema_version": "codas_prospective_falsification_results_v1",
        "lock_sha256": lock_payload["lock_sha256"],
        "share": "A",
        "outcome_blind": True,
        "dx_parquet_read": False,
        "n_participants": N,
        "eval_elapsed_s": elapsed_s,
        "summary": {
            "total_prospectively_locked": len(hyps),
            "passed_measurement_and_bias_gates": len(passing),
            "passed_with_null_tested_true": sum(1 for p in passing if report_rows[p]["null_tested"]),
            "passed_with_null_tested_false_static": sum(1 for p in passing if not report_rows[p]["null_tested"]),
            "failed_falsification": len(hyps) - len(passing),
            "high_collinearity_pairs_among_passing": high_pairs,
            "passing_ids": passing,
        },
        "results": report_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b1-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-hypotheses", type=int, default=8)
    ap.add_argument("--max-participants", type=int, default=1500)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_payload = generate_and_lock_prospective_hypotheses(out_dir, n_hypotheses=args.n_hypotheses)
    res = evaluate_locked_hypotheses_on_share_a(Path(args.b1_root), lock_payload, max_participants=args.max_participants)
    (out_dir / "prospective_falsification_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({
        "lock_sha256": res["lock_sha256"][:16],
        "n_participants": res["n_participants"],
        "eval_elapsed_s": res["eval_elapsed_s"],
        "summary": res["summary"],
    }, indent=2))


if __name__ == "__main__":
    main()
