#!/usr/bin/env python3
"""Single-Cohort Share-A Full E2E Pilot Runner (`root_agent`, $0 BigQuery cost, 100% Holdout-Sealed).

Runs the entire hardened 6-phase CoDaS orchestrator on cached Share-A `option_b1_multimodal` data
(`incident_cvd_hf`, `survival_time_days`, `n=5,982`, `448` events, plus `share_a_sleep_markov_aux.parquet`)
with atomic checkpointing, full ADK JSONL event tracing (`trace.jsonl`), strict AoU small-cell masking,
and forensic execution telemetry (`execution.json`).

NEVER opens Share B (`bucket < 500`), `sealed/`, `*holdout*`, or `holdout_ledger.jsonl`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from google.adk.apps.app import App
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types


_FORBIDDEN_PATH_TOKENS = ("share_b", "shareb", "holdout", "sealed")


def _assert_share_a_safe(path: Path) -> None:
    low = str(path.resolve()).lower()
    for tok in _FORBIDDEN_PATH_TOKENS:
        if tok in low:
            raise RuntimeError(f"SEALED HOLDOUT GUARD: refusing forbidden path {path}")


def load_prospective_wide_bridge(batch_dir: Path, materialized_cols: set[str]) -> dict[str, Any]:
    """Cryptographically verify a Stage-1 Wide prospective outcome-blind batch (`prospective_locked_hypotheses.json`
    + `prospective_falsification_results.json`) and return ONLY passing, materialized candidates + receipts."""
    import hashlib

    _assert_share_a_safe(batch_dir)
    lock_p = batch_dir / "prospective_locked_hypotheses.json"
    res_p = batch_dir / "prospective_falsification_results.json"
    if not lock_p.exists() or not res_p.exists():
        raise RuntimeError(f"WIDE->DEEP BRIDGE FAILED: missing locked hypotheses or falsification results in {batch_dir}")
    lock_j = json.loads(lock_p.read_text(encoding="utf-8"))
    res_j = json.loads(res_p.read_text(encoding="utf-8"))
    lock_sha = str(lock_j.get("lock_sha256") or "")
    # Recompute canonical SHA-256 over the pre-lock payload (excluding lock_sha256 itself)
    lock_check_obj = {k: v for k, v in lock_j.items() if k != "lock_sha256"}
    actual_sha = hashlib.sha256(json.dumps(lock_check_obj, indent=2, sort_keys=True).encode("utf-8")).hexdigest()
    if not lock_sha or lock_sha != actual_sha or str(res_j.get("lock_sha256") or "") != lock_sha:
        raise RuntimeError("WIDE->DEEP BRIDGE FAILED: prospective lock_sha256 mismatch or tampered batch artifact.")
    if res_j.get("outcome_blind") is not True or res_j.get("dx_parquet_read") is not False:
        raise RuntimeError("WIDE->DEEP BRIDGE FAILED: prospective batch must certify outcome_blind=True and dx_parquet_read=False.")

    passing_mat: list[str] = []
    passing_unmat: list[str] = []
    receipts_out: dict[str, dict[str, Any]] = {}
    for hid, row in (res_j.get("results") or {}).items():
        if not isinstance(row, dict) or row.get("status") != "PASS_PROSPECTIVE_MEASUREMENT":
            continue
        if hid in materialized_cols:
            passing_mat.append(hid)
            receipts_out[hid] = {
                "status": "PASS_STATIC_RELIABILITY",
                "gate_m_mode": "STATE_CHANGE" if row.get("split_type") == "temporal_order" else "TRAIT",
                "reliability_metric": "spearman_brown",
                "split_half_sb_min": row.get("split_half_sb_min"),
                "static_reliability_icc": None,
                "null_tested": bool(row.get("null_tested")),
                "null_test_status": row.get("null_test_status"),
                "max_wear_rho": row.get("max_observation_bias_rho"),
                "eligible_n": row.get("n_el"),
                "formula": f"prospective_locked:{lock_sha[:12]}:{hid}",
                "input_sha256": lock_sha,
                "origin": "codas_prospective_wide_batch",
            }
        else:
            passing_unmat.append(hid)
    return {
        "lock_sha256": lock_sha,
        "passing_materialized": passing_mat,
        "passing_unmaterialized": passing_unmat,
        "receipts": receipts_out,
    }


async def _run_pilot(
    *,
    csv_path: Path,
    sleep_signals_path: Path | None,
    day_signals_path: Path | None,
    out_dir: Path,
    target_column: str,
    survival_time_column: str,
    confounders: list[str],
    max_rounds: int,
    prospective_batch_dir: Path | None = None,
) -> dict[str, Any]:
    _assert_share_a_safe(csv_path)
    if sleep_signals_path is not None:
        _assert_share_a_safe(sleep_signals_path)
    if day_signals_path is not None:
        _assert_share_a_safe(day_signals_path)

    import pandas as pd
    from codas.agents import agent as agent_mod
    from codas.aou.privacy import mask_small_counts, mask_small_counts_in_text

    # Strict schema, closed-family, leakage-column, cryptographic hash, & alignment preflight BEFORE any model call
    import hashlib
    all_cols = list(pd.read_csv(csv_path, nrows=0).columns)
    is_survival = bool(str(survival_time_column or "").strip())
    req_cols = [target_column, *([survival_time_column] if is_survival else []), *confounders]
    missing_req = [c for c in req_cols if c not in all_cols]
    if missing_req:
        raise RuntimeError(f"PREFLIGHT FAILED: required design column(s) missing from {csv_path.name}: {missing_req}")
    hdr_df = pd.read_csv(csv_path, usecols=req_cols)
    if "has_specimen_active_day" in all_cols or "person_id" in all_cols:
        raise RuntimeError("PREFLIGHT FAILED: disallowed column ('has_specimen_active_day' or 'person_id') present in cohort CSV.")
    leak_prefixes = ("future_", "dt_", "total_fitbit_", "death_dt", "last_visit")
    leaked_cols = [c for c in all_cols if c != target_column and (c in {"death_dt", "last_visit"} or c.startswith(leak_prefixes))]
    if leaked_cols:
        raise RuntimeError(
            f"PREFLIGHT FAILED: post-anchor / future-timing leakage column(s) present in {csv_path.name}: {leaked_cols[:8]}."
        )
    closed_b1_prefixes = ("min_gain", "min_minus15", "min_plus15", "min_spell", "min_interior", "min_vol_rel_change", "min_wear_days_delta")
    closed_b1_found = [c for c in all_cols if c.startswith(closed_b1_prefixes)]
    if closed_b1_found:
        raise RuntimeError(
            f"PREFLIGHT FAILED: closed B1 minute column(s) present in clinical cohort CSV: {closed_b1_found[:6]}. "
            "B1 minute families are CLOSED per docs/B1.md and must remain excluded."
        )
    stale_synth = [c for c in all_cols if c.startswith(("syn_", "phen_", "dsl_"))]
    if stale_synth:
        raise RuntimeError(
            f"PREFLIGHT FAILED: source cohort CSV {csv_path.name} already contains prior synthesized column(s): {stale_synth[:6]}. "
            "Use a clean immutable source CSV."
        )
    if "nocturnal_rhr_bpm" in all_cols:
        _rhr_chk = pd.to_numeric(pd.read_csv(csv_path, usecols=["nocturnal_rhr_bpm"])["nocturnal_rhr_bpm"], errors="coerce")
        if (_rhr_chk > 220.0).any() or (_rhr_chk < 30.0).any():
            raise RuntimeError(
                f"PREFLIGHT FAILED: nocturnal_rhr_bpm contains sentinel/non-physiological values outside [30, 220] bpm "
                f"(min={_rhr_chk.min()}, max={_rhr_chk.max()}). Mask uint8=255 sentinels before running discovery."
            )

    def _sha256_file_preflight(fp: Path) -> str:
        h = hashlib.sha256()
        with fp.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    # Mandatory cohort_manifest.json with full file-level SHA-256 verification (blocks missing manifest, row reversal, substitution, mixed builds)
    ALLOWED_BUILD_VERSIONS = {"v10.5-strict-share-a-no-b1-minute"}
    t_vals = pd.to_numeric(hdr_df[target_column], errors="coerce")
    if is_survival:
        if t_vals.isna().any() or not set(t_vals.astype(float).unique()).issubset({0.0, 1.0}):
            raise RuntimeError(f"PREFLIGHT FAILED: survival target column '{target_column}' must be strictly finite binary {{0, 1}}.")
        fu_vals = pd.to_numeric(hdr_df[survival_time_column], errors="coerce")
        if fu_vals.isna().any() or (fu_vals < 31.0).any() or (fu_vals > 2500.0).any():
            raise RuntimeError(
                f"PREFLIGHT FAILED: survival time '{survival_time_column}' must be finite and within [31.0, 2500.0] "
                f"(observed min={fu_vals.min()}, max={fu_vals.max()}, na={int(fu_vals.isna().sum())})."
            )
        n_events_total: int | None = int(t_vals.fillna(0).sum())
        n_censored_total: int | None = int(len(hdr_df) - n_events_total)
    else:
        if t_vals.isna().any() or float(t_vals.std()) < 1e-6:
            raise RuntimeError(f"PREFLIGHT FAILED: continuous target column '{target_column}' must be finite and non-constant.")
        n_events_total = None
        n_censored_total = None
    man_path = csv_path.parent / "cohort_manifest.json"
    if not man_path.exists():
        raise RuntimeError(f"PREFLIGHT FAILED: required cohort_manifest.json missing alongside {csv_path.name}.")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    bver = str(man.get("build_version") or "").strip()
    if bver not in ALLOWED_BUILD_VERSIONS:
        raise RuntimeError(f"PREFLIGHT FAILED: disallowed cohort_manifest.json build_version={bver!r} (allowed={sorted(ALLOWED_BUILD_VERSIONS)}).")
    actual_csv_sha = _sha256_file_preflight(csv_path)
    if not man.get("csv_sha256") or actual_csv_sha != man.get("csv_sha256"):
        raise RuntimeError(
            f"PREFLIGHT FAILED: CSV SHA-256 mismatch (manifest={man.get('csv_sha256')} vs actual={actual_csv_sha}). "
            "Row reversal, modification, or mismatched build blocked."
        )
    if int(man.get("n_rows", -1)) != len(hdr_df):
        raise RuntimeError(f"PREFLIGHT FAILED: manifest n_rows={man.get('n_rows')} != actual {len(hdr_df)}.")
    if sleep_signals_path is not None or man.get("sleep_aux_sha256"):
        if sleep_signals_path is None or not sleep_signals_path.exists():
            raise RuntimeError(f"PREFLIGHT FAILED: required sleep auxiliary parquet missing: {sleep_signals_path}.")
        actual_sleep_sha = _sha256_file_preflight(sleep_signals_path)
        if not man.get("sleep_aux_sha256") or actual_sleep_sha != man.get("sleep_aux_sha256"):
            raise RuntimeError(
                f"PREFLIGHT FAILED: sleep_aux SHA-256 mismatch (manifest={man.get('sleep_aux_sha256')} vs actual={actual_sleep_sha})."
            )
        sl_hdr = pd.read_parquet(sleep_signals_path, columns=["row", "day"])
        if int(man.get("sleep_aux_rows", -1)) != len(sl_hdr):
            raise RuntimeError(f"PREFLIGHT FAILED: manifest sleep_aux_rows={man.get('sleep_aux_rows')} != actual {len(sl_hdr)}.")
        if len(sl_hdr) > 0:
            r_num = pd.to_numeric(sl_hdr["row"], errors="coerce")
            d_num = pd.to_numeric(sl_hdr["day"], errors="coerce")
            if r_num.isna().any() or d_num.isna().any() or not (r_num % 1 == 0).all() or not (d_num % 1 == 0).all():
                raise RuntimeError("PREFLIGHT FAILED: sleep_aux 'row' and 'day' must be finite non-null integers.")
            r_int = r_num.astype(int)
            d_int = d_num.astype(int)
            if int(r_int.min()) < 0 or int(r_int.max()) >= len(hdr_df):
                raise RuntimeError(
                    f"PREFLIGHT FAILED: sleep_aux row range [{int(r_int.min())}, {int(r_int.max())}] "
                    f"out of bounds for cohort n_rows={len(hdr_df)}."
                )
            if int(d_int.max()) > -1:
                raise RuntimeError(f"PREFLIGHT FAILED: post-index sleep day max={int(d_int.max())} > -1.")
            if sl_hdr.duplicated(subset=["row", "day"]).any():
                raise RuntimeError("PREFLIGHT FAILED: duplicate (row, day) in sleep_aux.")
            if "sleep_valid_nights" in all_cols:
                svn = pd.to_numeric(pd.read_csv(csv_path, usecols=["sleep_valid_nights"])["sleep_valid_nights"], errors="coerce").fillna(0).round().astype(int)
                aux_cnt = r_int.value_counts().reindex(range(len(hdr_df)), fill_value=0).astype(int)
                mism = int((svn.to_numpy() != aux_cnt.to_numpy()).sum())
                if mism > 0:
                    raise RuntimeError(f"PREFLIGHT FAILED: {mism} row(s) misaligned between CSV sleep_valid_nights and sleep_aux (full 0..N-1 reindex).")

    out_dir.mkdir(parents=True, exist_ok=True)
    # Work on a run-local copy so synthesize_phenotype never mutates the source cohort CSV across runs.
    import shutil
    working_csv = out_dir / f"working_{csv_path.name}"
    shutil.copy2(csv_path, working_csv)
    trace_path = out_dir / "trace.jsonl"
    ckpt_path = out_dir / "e2e_checkpoint.json"

    has_missing_conf = any(hdr_df[c].isna().any() for c in confounders if c in hdr_df.columns)
    neg_ctrl_cols = sorted(set(man.get("negative_control_columns") or []) | {c for c in all_cols if c.startswith("neg_ctrl_")})
    # Include ALL baseline EHR clinical covariates/labs (baseline_*, med_*, has_wgs) in context_columns so they are
    # NEVER screened as candidate wearable biomarkers YET remain available to CodeAct/multivariable sensitivity checks.
    med_context_cols = sorted(
        c for c in all_cols
        if c not in {target_column, survival_time_column}
        and (c.startswith(("med_", "baseline_")) or c == "has_wgs")
    )
    avail_cols = [c for c in ("wear_valid_days", "sleep_valid_nights") if c in all_cols]
    initial_state: dict[str, Any] = {
        "csv_path": str(working_csv),
        "survival_time_column": survival_time_column if is_survival else "",
        "adjusted_screen": True,
        "covariate_imputations": 5 if has_missing_conf else 0,
        "negative_control_columns": neg_ctrl_cols,
        "context_columns": med_context_cols,
        "availability_columns": avail_cols,
        "output_dir": str(out_dir),
        "checkpoint_path": str(ckpt_path),
        "literature_cache": str(out_dir / "literature_cache.jsonl"),
        "literature_store": {},
        "a_priori_hypotheses": [],
        "rounds": [],
        "round_limit": int(max_rounds),
        "allow_literature": True,
        "testable_predictions": [
            "negative_controls_null",
            "survives_lag",
            "adherence_robust",
            "attenuation_below_half_after_incumbent",
        ],
        "optional_tables_note": (
            "Attached Share-A cached multimodal stores (ZERO holdout / Share-B access, $0 BQ cost):\n"
            + (
                f"- Primary baseline cohort: `{csv_path.name}` (incident `{target_column}`, survival time `{survival_time_column}`, baseline confounders `{', '.join(confounders)}`).\n"
                if is_survival else
                f"- Primary baseline cohort: `{csv_path.name}` (prospective continuous `{target_column}`, no survival time column, baseline confounders `{', '.join(confounders)}`).\n"
            )
            + (f"- Negative control column(s) (ONLY for `run_negative_control_audit`, blocked from EDA/screening): `{', '.join(neg_ctrl_cols)}`.\n" if neg_ctrl_cols else "")
            + (f"- Baseline medication indicators (available for `run_drug_naive_sensitivity`): `{', '.join(med_context_cols)}`.\n" if med_context_cols else "")
            + (f"- Auxiliary `tables['sleep']` (`sleep_signals_path`): `{sleep_signals_path.name}` (30s sleep-stage Markov transition nights).\n" if sleep_signals_path else "")
            + (f"- Auxiliary `tables['day']` (`day_signals_path`): `{day_signals_path.name}` (daily baseline signals).\n" if day_signals_path else "")
        ),
    }
    if sleep_signals_path is not None and sleep_signals_path.exists():
        initial_state["sleep_signals_path"] = str(sleep_signals_path)
    if day_signals_path is not None and day_signals_path.exists():
        initial_state["day_signals_path"] = str(day_signals_path)
        initial_state["days_path"] = str(day_signals_path)
    # Fail-closed Gate M measurement receipt & clinical allowlist binding (REQUIRED before any model call)
    gm_path = csv_path.parent / "gate_m_baseline_receipts.json"
    if not gm_path.exists():
        raise RuntimeError(
            f"PREFLIGHT FAILED: required gate_m_baseline_receipts.json missing alongside {csv_path.name}. "
            "Run the outcome-blind Gate M measurement stage before clinical discovery."
        )
    gm_art = json.loads(gm_path.read_text(encoding="utf-8"))
    if gm_art.get("outcome_blind") is not True or not gm_art.get("criteria"):
        raise RuntimeError("PREFLIGHT FAILED: gate_m_baseline_receipts.json must declare outcome_blind=True and frozen criteria.")
    if str(gm_art.get("build_version") or "").strip() != bver:
        raise RuntimeError(
            f"PREFLIGHT FAILED: gate_m_baseline_receipts.json build_version={gm_art.get('build_version')!r} != manifest {bver!r}."
        )
    if str(gm_art.get("csv_sha256") or "") != actual_csv_sha:
        raise RuntimeError("PREFLIGHT FAILED: gate_m_baseline_receipts.json csv_sha256 mismatch.")
    if sleep_signals_path is not None and str(gm_art.get("sleep_aux_sha256") or "") != actual_sleep_sha:
        raise RuntimeError("PREFLIGHT FAILED: gate_m_baseline_receipts.json sleep_aux_sha256 mismatch.")
    gm_allowed = list(gm_art.get("allowed_clinical_features") or [])
    if not gm_allowed:
        raise RuntimeError("PREFLIGHT FAILED: gate_m_baseline_receipts.json has empty allowed_clinical_features.")
    missing_from_csv = [c for c in gm_allowed if c not in all_cols]
    if missing_from_csv:
        raise RuntimeError(
            f"PREFLIGHT FAILED: allowed_clinical_features contains column(s) absent from {csv_path.name}: {missing_from_csv}. "
            "Only materialized CSV columns with bound receipts may enter allowed_clinical_features."
        )
    gm_receipts = dict(gm_art.get("measurement_receipts") or {})
    for feat in gm_allowed:
        rec = gm_receipts.get(feat)
        if not isinstance(rec, dict):
            raise RuntimeError(f"PREFLIGHT FAILED: allowed feature {feat!r} missing measurement receipt.")
        if not str(rec.get("formula") or "").strip() or rec.get("eligible_n") is None or not str(rec.get("input_sha256") or "").strip():
            raise RuntimeError(
                f"PREFLIGHT FAILED: receipt for {feat!r} must bind formula, eligible_n, and input_sha256."
            )
        if "static_reliability_icc" in rec and rec.get("static_reliability_icc") is not None and rec.get("reliability_metric") == "spearman_brown":
            raise RuntimeError(
                f"PREFLIGHT FAILED: receipt for {feat!r} stores Spearman-Brown SB in static_reliability_icc; use split_half_sb_min instead."
            )
    initial_state["enforce_gate_m_allowlist"] = True
    initial_state["measurement_receipts"] = gm_receipts
    initial_state["allowed_clinical_features"] = gm_allowed
    if prospective_batch_dir is not None:
        bridge = load_prospective_wide_bridge(prospective_batch_dir, all_cols)
        initial_state["prospective_wide_handoff"] = {
            "lock_sha256": bridge["lock_sha256"],
            "passing_materialized": bridge["passing_materialized"],
            "passing_unmaterialized": bridge["passing_unmaterialized"],
        }
        for pf in bridge["passing_materialized"]:
            if pf not in initial_state["allowed_clinical_features"]:
                initial_state["allowed_clinical_features"].append(pf)
            initial_state["measurement_receipts"][pf] = bridge["receipts"][pf]

    svc = InMemorySessionService()
    app = App(name="codas_e2e_share_a_pilot", root_agent=agent_mod.root_agent)
    runner = Runner(app=app, session_service=svc)
    session = await svc.create_session(
        app_name="codas_e2e_share_a_pilot",
        user_id="researcher",
        state=initial_state,
    )

    omitted_confs = ", ".join(man.get("omitted_baseline_confounders") or ["age", "sex", "bmi", "medications", "device_model"])
    endpoint_desc = (
        f"incident `{target_column}` (administrative-censored survival time `{survival_time_column}` <= 2500d, zero fabricated 365d follow-up; "
        if is_survival else
        f"prospective continuous `{target_column}` (fixed future horizon, no survival time column; "
    )
    prompt = (
        f"Run a full, rigorous, falsification-first CoDaS scientific discovery on reused Share-A for "
        f"{endpoint_desc}"
        f"baseline confounders: {', '.join(confounders)}; "
        f"NOTE omitted baseline confounders not available in this store: {omitted_confs} — "
        f"explicitly report these omissions and NEVER claim reused Share-A as independent validation or clinical utility). "
        "STRICT SCIENTIFIC & FALSIFICATION RULES:\n"
        "1. Closed families (B1 minute gain/minus15/plus15/spell/interior, B1.R3, 12 sleep-transition CHANGE hypotheses, "
        "and REM->Light nightly dispersion that failed Gate M) remain CLOSED and excluded.\n"
        "2. Gate M fail-closed allowlist is ACTIVE: ONLY candidates with passing pre-outcome measurement receipts "
        "(or newly synthesized phenotypes that pass Gate M split-half repeatability & wear checks) may enter clinical evaluation.\n"
        "3. Autonomously invent and critique genuinely DISTINCT mechanistic hypotheses grounded in high-impact literature "
        "(distinguishing investigator-materialized baseline features vs CoDaS-autonomous constructs, and distinct mechanisms vs simple transforms). "
        "Freeze family, falsifiers, direction, horizon, and strong incumbents before outcome scoring.\n"
        "4. Evaluate allowed candidates on identical complete-case samples against strong incumbents with "
        "participant-grouped CV & in-fold preprocessing, multiple testing, administrative censoring, and two lag controls (180d & 365d). "
        "Preserve all rejections, measurement failures, nulls, inconclusives, and caveats honestly."
    )

    t0 = time.monotonic()
    last_author = None
    last_t = t0
    agent_timings: list[dict[str, Any]] = []
    agent_event_counts: Counter[str] = Counter()
    usage_totals = {"prompt_tokens": 0, "output_tokens": 0, "thought_tokens": 0, "calls": 0}
    models_used: Counter[str] = Counter()
    n_events = 0

    with trace_path.open("w", encoding="utf-8") as tf:
        async for ev in runner.run_async(
            user_id="researcher",
            session_id=session.id,
            new_message=types.Content(role="user", parts=[types.Part(text=prompt)]),
        ):
            n_events += 1
            now = time.monotonic()
            author = str(getattr(ev, "author", None) or "unknown")
            agent_event_counts[author] += 1
            branch = str(getattr(ev, "branch", None) or "")

            if author != last_author:
                if last_author is not None:
                    agent_timings.append({"agent": last_author, "elapsed_s": round(now - last_t, 2)})
                last_author = author
                last_t = now
                print(f"[t={now - t0:7.1f}s] >>> AGENT: {author}" + (f" [{branch}]" if branch else ""), flush=True)

            content = getattr(ev, "content", None)
            parts = getattr(content, "parts", None) or []
            fcalls = []
            fresps = []
            text_chunks = []
            for p in parts:
                fc = getattr(p, "function_call", None)
                if fc is not None:
                    fcalls.append(str(getattr(fc, "name", "") or ""))
                fr = getattr(p, "function_response", None)
                if fr is not None:
                    resp = getattr(fr, "response", None)
                    status = "ok"
                    err_snip = ""
                    if isinstance(resp, dict):
                        if resp.get("status") == "BLOCKED":
                            status = "blocked"
                            err_snip = str(resp.get("reason") or resp.get("error") or "")[:180]
                        elif resp.get("error"):
                            status = "error"
                            err_snip = str(resp.get("error") or "")[:180]
                    fresps.append({"name": str(getattr(fr, "name", "") or ""), "status": status, "error": err_snip})
                tx = getattr(p, "text", None)
                if tx:
                    text_chunks.append(str(tx))

            if fcalls:
                print(f"[t={now - t0:7.1f}s]     {author} -> CALL {fcalls}", flush=True)
            if fresps:
                print(f"[t={now - t0:7.1f}s]     {author} <- RESP {[(x['name'], x['status']) for x in fresps]}", flush=True)

            um = getattr(ev, "usage_metadata", None)
            u_rec = None
            if um is not None:
                pt = int(getattr(um, "prompt_token_count", 0) or 0)
                ot = int(getattr(um, "candidates_token_count", 0) or 0)
                tt = int(getattr(um, "thoughts_token_count", 0) or 0)
                mv = str(getattr(ev, "model_version", None) or getattr(um, "model_version", None) or "").strip()
                usage_totals["calls"] += 1
                usage_totals["prompt_tokens"] += pt
                usage_totals["output_tokens"] += ot
                usage_totals["thought_tokens"] += tt
                if mv:
                    models_used[mv] += 1
                u_rec = {"prompt": pt, "output": ot, "thought": tt, **({"model": mv} if mv else {})}

            rec = {
                "idx": n_events,
                "elapsed_s": round(now - t0, 2),
                "author": author,
                "branch": branch,
                "function_calls": fcalls,
                "function_responses": fresps,
                "usage": u_rec,
                "text_preview": mask_small_counts_in_text(" ".join(text_chunks).strip()[:600]),
            }
            tf.write(json.dumps(mask_small_counts(rec), ensure_ascii=False) + "\n")
            tf.flush()

    if last_author is not None:
        agent_timings.append({"agent": last_author, "elapsed_s": round(time.monotonic() - last_t, 2)})
    elapsed_total = round(time.monotonic() - t0, 2)

    final_sess = await svc.get_session(
        app_name="codas_e2e_share_a_pilot",
        user_id="researcher",
        session_id=session.id,
    )
    st = dict(final_sess.state)

    tool_ledger = list(st.get("tool_event_ledger") or [])
    err_by_tool: Counter[str] = Counter()
    err_by_cause: Counter[str] = Counter()
    gen_failures = []
    n_ok = 0
    n_blocked = 0
    for e in tool_ledger:
        if not isinstance(e, dict):
            continue
        disp = str(e.get("disposition") or "")
        if disp == "OK":
            n_ok += 1
        elif disp == "BLOCKED":
            n_blocked += 1
        elif disp == "GENUINE_FAILURE":
            err_by_tool[str(e.get("tool") or "unknown")] += 1
            err_by_cause[str(e.get("primary_cause") or "unknown")] += 1
            gen_failures.append({
                k: e.get(k) for k in ("event_id", "agent", "round", "tool", "primary_cause", "is_retry", "attempt_number")
            })
    t_total = len(tool_ledger)
    eda_ledger = list(st.get("deep_eda_ledger") or [])
    plots = sorted(str(p.name) for p in (out_dir / "eda_plots").glob("*.png")) if (out_dir / "eda_plots").exists() else []
    syn = list(st.get("synthesized_phenotypes") or [])

    agents_set = set(agent_event_counts.keys())
    execution = {
        "elapsed_s": elapsed_total,
        "n_events": n_events,
        "usage_totals": usage_totals,
        "models_used": dict(models_used),
        "agent_event_counts": dict(agent_event_counts),
        "agent_timings": agent_timings,
        "target_column": st.get("target_column"),
        "survival_time_column": st.get("survival_time_column"),
        "adjusted_screen": bool(st.get("adjusted_screen")),
        "censoring_summary": {
            "n_total": len(hdr_df),
            "n_events": n_events_total,
            "n_censored": n_censored_total,
            "cox_analyses_count": sum(
                1 for a in (st.get("analyses") or [])
                if isinstance(a, dict) and "cox" in str((a.get("result") or {}).get("model") or a.get("tool") or "").lower()
            ),
        },
        "confounder_columns": st.get("confounder_columns") or [],
        "rounds_completed": len(st.get("rounds") or []),
        "convergence_trajectory": st.get("convergence_trajectory") or [],
        "last_convergence_verdict": st.get("last_convergence_verdict") or {},
        "memory_stats": st.get("memory_stats") or {},
        "tool_event_summary": {
            "total": t_total,
            "ok": n_ok,
            "blocked": n_blocked,
            "genuine_failures": len(gen_failures),
            "error_rate": round(len(gen_failures) / max(t_total, 1), 4),
            "errors_by_tool": dict(err_by_tool),
            "errors_by_cause": dict(err_by_cause),
            "failures": gen_failures[:50],
        },
        "deep_eda": {
            "total": len(eda_ledger),
            "ok": sum(1 for e in eda_ledger if isinstance(e, dict) and e.get("status") == "ok"),
            "err": sum(1 for e in eda_ledger if isinstance(e, dict) and e.get("status") == "error"),
            "plots": plots,
        },
        "literature": {
            "papers_retrieved": len(st.get("literature_store") or {}),
            "papers_read_deeply": len(st.get("papers_read_deeply") or []),
        },
        "synthesized_phenotypes": [
            {k: s.get(k) for k in ("name", "column", "panel", "generation", "parent_column", "reliability_icc", "max_wear_rho", "max_incumbent_rho")}
            for s in syn
        ],
        "a_priori_hypotheses_count": len(st.get("a_priori_hypotheses") or []),
        "hypothesis_review_count": len(st.get("hypothesis_review") or []),
        "debates_count": len(st.get("candidate_debates") or st.get("debates") or []),
        "squads_and_gates_fired": {
            "eda_squad": bool({"eda_geometry_analyst", "eda_validity_analyst"} & agents_set),
            "literature_squad": len({"lit_physiology_scholar", "lit_sleep_circadian_scholar", "lit_clinical_omics_scholar"} & agents_set),
            "dual_track": bool({"statistical_interpreter", "ml_interpreter"} & agents_set),
            "methodological_specialist": "methodological_specialist" in agents_set,
            "phenotype_evolver": "phenotype_evolver" in agents_set,
            "candidate_debate": "candidate_judge" in agents_set,
            "deep_research_gate": bool({"mechanism_agent", "novelty_agent"} & agents_set),
            "strategy_and_artifacts": bool({"strategy_agent", "artifact_agent"} & agents_set),
            "report_reviser": "report_reviser_pass" in agents_set or "report_reviser" in agents_set,
            "lessons_agent": "lessons_agent" in agents_set,
        },
        "grounding_audit": st.get("verification_audit") or st.get("report_grounding_audit") or st.get("grounding_audit") or {},
        "grounding_issues": st.get("grounding_issues") or {},
        "evidence_id_integrity": __import__("codas.agents.tools", fromlist=["verify_evidence_id_integrity"]).verify_evidence_id_integrity(list(st.get("analyses") or [])),
        "checkpoint_exists": True,
    }

    plot_records = []
    if (out_dir / "eda_plots").exists():
        for pp in sorted((out_dir / "eda_plots").glob("*.png")):
            plot_records.append({"filename": pp.name, "sha256": _sha256_file_preflight(pp)[:16], "bytes": pp.stat().st_size})
    working_cols = list(pd.read_csv(working_csv, nrows=0).columns)
    csv_syn_cols = sorted(c for c in working_cols if c.startswith(("syn_", "phen_", "dsl_")))
    rec_syn_cols = sorted(str(s.get("column") or "") for s in syn if isinstance(s, dict) and s.get("column"))
    syn_lineage_audit = {
        "csv_synthesized_count": len(csv_syn_cols),
        "state_synthesized_count": len(rec_syn_cols),
        "missing_from_state": sorted(set(csv_syn_cols) - set(rec_syn_cols)),
        "missing_from_csv": sorted(set(rec_syn_cols) - set(csv_syn_cols)),
    }

    # Save final AoU-masked checkpoint and complete evidence ledger (including Phase D-F analyses, full tool ledger & grounding audits)
    from codas.agents.runtime import save_checkpoint as _save_final_ckpt
    _save_final_ckpt(st, ckpt_path)
    final_ledger = mask_small_counts({
        "cohort_manifest": man,
        "omitted_baseline_confounders": man.get("omitted_baseline_confounders") or ["age", "sex", "bmi", "medications", "device_model"],
        "evidence_id_integrity": execution["evidence_id_integrity"],
        "synthesized_lineage_audit": syn_lineage_audit,
        "plot_provenance": plot_records,
        "verification_audit": execution["grounding_audit"],
        "grounding_issues": execution["grounding_issues"],
        "candidate_debates": list(st.get("candidate_debates") or []),
        "tool_event_ledger_full": tool_ledger,
        "analyses_index": [
            {
                "analysis_id": a.get("analysis_id") or (a.get("result") or {}).get("analysis_id"),
                "tool": a.get("tool"),
                "feature": (a.get("args") or {}).get("feature") or (a.get("result") or {}).get("feature"),
                "round": a.get("round"),
                "result_sha256": a.get("result_sha256") or (a.get("result") or {}).get("result_sha256"),
            }
            for a in (st.get("analyses") or []) if isinstance(a, dict)
        ],
    })
    (out_dir / "final_evidence_ledger.json").write_text(json.dumps(final_ledger, indent=2, ensure_ascii=False), encoding="utf-8")

    execution["cohort_manifest"] = man
    execution["synthesized_lineage_audit"] = syn_lineage_audit
    execution["plot_provenance"] = plot_records
    masked_exec = mask_small_counts(execution)
    (out_dir / "execution.json").write_text(json.dumps(masked_exec, indent=2, ensure_ascii=False), encoding="utf-8")

    report_md = mask_small_counts_in_text(str(st.get("report") or ""))
    (out_dir / "report.md").write_text(report_md, encoding="utf-8")

    print(
        f"[DONE] elapsed={elapsed_total}s events={n_events} rounds={masked_exec['rounds_completed']} "
        f"tool_err={masked_exec['tool_event_summary']['genuine_failures']}/{t_total} "
        f"({masked_exec['tool_event_summary']['error_rate']*100:.1f}%) "
        f"eda_ok={masked_exec['deep_eda']['ok']} eda_err={masked_exec['deep_eda']['err']} "
        f"papers={masked_exec['literature']['papers_retrieved']}",
        flush=True,
    )
    return masked_exec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        default=str(Path.home() / "codas_v10_fresh_20261225" / "phase_a_pi_benchmark" / "option_b1_multimodal" / "share_a_multimodal_cvd_hf.csv"),
    )
    parser.add_argument(
        "--sleep-parquet",
        default=str(Path.home() / "codas_v10_fresh_20261225" / "phase_a_pi_benchmark" / "option_b1_multimodal" / "share_a_sleep_markov_aux.parquet"),
    )
    parser.add_argument("--days-path", default="")
    parser.add_argument(
        "--out-dir",
        default=str(Path.home() / "codas_v10_fresh_20261225" / "e2e_share_a_pilot"),
    )
    parser.add_argument("--target", default="incident_cvd_hf")
    parser.add_argument("--time-col", default="followup_days")
    parser.add_argument(
        "--confounders",
        default="baseline_htn,baseline_t2d,baseline_ckd,baseline_copd,prior_ehr_visits_1y,wear_valid_days",
    )
    parser.add_argument("--max-rounds", type=int, default=4)
    parser.add_argument("--prospective-batch-dir", default="", help="Optional Stage-1 Wide prospective batch dir (cryptographically verified)")
    parser.add_argument("--max-macro-pivots", type=int, default=0, help="Optional Phase B->A macro pivot cycles on 0 validated candidates")
    args = parser.parse_args()

    os.environ["CODAS_VERTEX_FLEX"] = "0"
    os.environ["CODAS_ALLOW_LITERATURE"] = "1"
    os.environ["CODAS_AOU_MODE"] = "1"
    if args.max_macro_pivots > 0:
        os.environ["CODAS_MAX_MACRO_PIVOTS"] = str(int(args.max_macro_pivots))

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"ERROR: Share-A CSV not found at {csv_path}", file=sys.stderr)
        sys.exit(2)
    sleep_path = Path(args.sleep_parquet) if args.sleep_parquet and Path(args.sleep_parquet).exists() else None
    days_path = Path(args.days_path) if args.days_path and Path(args.days_path).exists() else None
    prosp_dir = Path(args.prospective_batch_dir) if args.prospective_batch_dir else None
    confs = [c.strip() for c in args.confounders.split(",") if c.strip()]

    asyncio.run(_run_pilot(
        csv_path=csv_path,
        sleep_signals_path=sleep_path,
        day_signals_path=days_path,
        out_dir=Path(args.out_dir),
        target_column=args.target,
        survival_time_column=args.time_col,
        confounders=confs,
        max_rounds=args.max_rounds,
        prospective_batch_dir=prosp_dir,
    ))


if __name__ == "__main__":
    main()
