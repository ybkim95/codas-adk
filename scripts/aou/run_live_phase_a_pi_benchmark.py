"""Live Phase A Top-Tier PI Hypothesis Engine Benchmark on AoU Workbench (100% Discovery Share-A, Outcome-Blind).

Builds the real Share-A Multimodal Atlas table from ``option_b1`` (minute-level HRxSteps state-space features +
30-second sleep-stage Markov transitions + daily activity/wear summaries + baseline comorbidities + hard clinical
endpoint target) — OR runs on the existing ``v7_heart_failure`` cohort for a direct apples-to-apples comparison
against the legacy Phase A baseline — and executes ONLY Phase A (``data_understanding``: scout -> data_analyst
[iterative outcome-blind Python EDA & plots] -> literature_scholar [top-journal search & OA full-text XML reader]
-> hypotheses_agent [frontier combinatorial PI] -> hypothesis_reviewer -> hypothesis_gate).

Zero Holdout access. Zero outcome inspection during Phase A. Exports strictly masked aggregate summaries only.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

M = 2147483647


def verify_share_a(ids: np.ndarray) -> None:
    arr = np.asarray(ids, dtype=np.int64)
    if arr.ndim != 1 or len(arr) == 0 or (arr <= 0).any():
        raise ValueError("Invalid person_id array")
    h = (arr % M) * 48271 % M
    bucket = (((h * h) % M) * 48271 % M) % 1000
    if (bucket < 500).any():
        raise ValueError("HOLDOUT FIREWALL VIOLATION: Share-B (bucket < 500) participant detected!")


def _build_option_b1_multimodal_cohort(b1_root: Path, out_dir: Path) -> dict[str, Any]:
    """Assemble a 100% Share-A multimodal discovery cohort from cached ``option_b1`` artifacts ($0 BQ cost)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    anchor = pd.read_parquet(b1_root / "anchor.parquet")
    flags = pd.read_parquet(b1_root / "flags.parquet")
    dx = pd.read_parquet(b1_root / "dx.parquet")
    sleep = pd.read_parquet(b1_root / "sleep.parquet")
    for name, df in (("anchor", anchor), ("flags", flags), ("dx", dx), ("sleep", sleep)):
        verify_share_a(df["person_id"].to_numpy())

    npz = np.load(b1_root / "sensor_keys.npz")
    ids = npz["ids"].astype(np.int64)
    verify_share_a(ids)
    mask = npz["mask"].astype(bool)
    totals = npz["totals"].astype(float)
    usable = (mask[:, :56].sum(1) >= 14) & (mask[:, 56:].sum(1) >= 14)
    usable_ids = ids[usable]

    # Load all minute-level continuous state-space chunks (early & late windows)
    chunk_dir = b1_root / "state_chunks"
    sr_path = b1_root / "state_report.json"
    code_prefix = ""
    if sr_path.exists():
        try:
            code_prefix = str(json.loads(sr_path.read_text(encoding="utf-8")).get("code") or "")[:12]
        except Exception:
            code_prefix = ""
    chunk_files = sorted(
        [p for p in chunk_dir.glob("*.json") if (not code_prefix or p.name.startswith(code_prefix))],
        key=lambda p: int(p.stem.split("_")[-1]),
    )
    if not chunk_files:
        chunk_files = sorted(chunk_dir.glob("*.json"), key=lambda p: int(p.stem.split("_")[-1]))
    state_rows: list[dict[str, Any]] = []
    for cf in chunk_files:
        raw = json.loads(cf.read_text(encoding="utf-8"))
        entries = raw if isinstance(raw, list) else []
        for item in entries:
            # option_b_state.py writes [person_dict, [vol_rel_change, wear_days_delta]] per participant
            if isinstance(item, list) and len(item) >= 1 and isinstance(item[0], dict):
                rec = item[0]
                ctrl = item[1] if (len(item) >= 2 and isinstance(item[1], (list, tuple))) else None
            elif isinstance(item, dict):
                rec = item
                ctrl = None
            else:
                continue
            row_d: dict[str, Any] = {}
            for sig in ("gain", "minus15", "plus15", "spell", "interior"):
                sd = rec.get(sig)
                if not isinstance(sd, dict):
                    continue
                ev = sd.get("e_val", sd.get("early_val"))
                lv = sd.get("l_val", sd.get("late_val"))
                ese = sd.get("e_se", sd.get("early_se"))
                lse = sd.get("l_se", sd.get("late_se"))
                row_d[f"min_{sig}_early"] = float(ev) if ev is not None and np.isfinite(ev) else np.nan
                row_d[f"min_{sig}_late"] = float(lv) if lv is not None and np.isfinite(lv) else np.nan
                row_d[f"min_{sig}_se_mean"] = (
                    0.5 * (float(ese) + float(lse))
                    if (ese is not None and lse is not None and np.isfinite(ese) and np.isfinite(lse))
                    else np.nan
                )
                if np.isfinite(row_d[f"min_{sig}_early"]) and np.isfinite(row_d[f"min_{sig}_late"]):
                    row_d[f"min_{sig}_mean"] = 0.5 * (row_d[f"min_{sig}_early"] + row_d[f"min_{sig}_late"])
                    row_d[f"min_{sig}_delta"] = row_d[f"min_{sig}_late"] - row_d[f"min_{sig}_early"]
                else:
                    row_d[f"min_{sig}_mean"] = np.nan
                    row_d[f"min_{sig}_delta"] = np.nan
            if ctrl and len(ctrl) >= 2:
                row_d["min_vol_rel_change"] = float(ctrl[0]) if ctrl[0] is not None and np.isfinite(ctrl[0]) else np.nan
                row_d["min_wear_days_delta"] = float(ctrl[1]) if ctrl[1] is not None and np.isfinite(ctrl[1]) else np.nan
            state_rows.append(row_d)

    if len(state_rows) != len(usable_ids):
        raise RuntimeError(f"State chunk count ({len(state_rows)}) != usable tensor IDs ({len(usable_ids)})")
    min_df = pd.DataFrame(state_rows)
    min_df.insert(0, "person_id", usable_ids)

    # Add daily step volume, variability, and wear summaries directly from sensor_keys.npz
    u_mask = mask[usable]
    u_tot = np.where(u_mask, totals[usable], np.nan)
    with np.errstate(all="ignore"):
        min_df["wear_valid_days"] = u_mask.sum(axis=1).astype(float)
        min_df["act_steps_mean"] = np.nanmean(u_tot, axis=1)
        min_df["act_steps_sd"] = np.nanstd(u_tot, axis=1)
        min_df["act_steps_early_mean"] = np.nanmean(u_tot[:, :56], axis=1)
        min_df["act_steps_late_mean"] = np.nanmean(u_tot[:, 56:], axis=1)
        min_df["act_steps_delta"] = min_df["act_steps_late_mean"] - min_df["act_steps_early_mean"]

    # 30-second sleep-stage Markov transition summaries per person (strictly pre-index 112-day window)
    states = ("wake", "light", "deep", "rem")
    trans_cols = [f"{a}_{b}" for a in states for b in states]
    s_valid = sleep[
        (sleep["bad"] == 0)
        & sleep["n_epoch"].between(360, 1920)
        & (sleep["asleep"] + sleep["awake"] == sleep["n_epoch"])
    ].copy()
    # Compute per-night transition rates (transitions / source-state epochs) AND denominator/noise controls
    for src_st in states:
        denom = s_valid[[f"{src_st}_{dst}" for dst in states]].sum(axis=1).replace(0, np.nan)
        s_valid[f"{src_st}_denom"] = denom
        s_valid[f"inv_{src_st}_denom"] = 1.0 / denom
        for dst_st in states:
            if src_st != dst_st:
                s_valid[f"rate_{src_st}_{dst_st}"] = s_valid[f"{src_st}_{dst_st}"] / denom
    s_valid["sleep_asleep_min"] = s_valid["asleep"] * 0.5
    s_valid["sleep_efficiency"] = s_valid["asleep"] / s_valid["n_epoch"].replace(0, np.nan)
    s_valid["sleep_awakenings_per_hr"] = s_valid["awakenings"] / (s_valid["sleep_asleep_min"] / 60.0).replace(0, np.nan)

    rate_cols = [f"rate_{a}_{b}" for a in states for b in states if a != b]
    agg_cols = rate_cols + ["sleep_asleep_min", "sleep_efficiency", "sleep_awakenings_per_hr"]
    grp = s_valid.groupby("person_id")
    sleep_agg = grp[agg_cols].agg(["mean", "std"])
    sleep_agg.columns = [f"sleep_{c}_{fn}" for c, fn in sleep_agg.columns]
    sleep_agg["sleep_valid_nights"] = grp.size().astype(float)
    # Explicit per-state denominator controls (contributing nights, mean epochs, mean 1/denom)
    # and binomial-sampling-noise-adjusted excess SD so small-denominator noise is never mistaken for instability.
    for src_st in states:
        sleep_agg[f"sleep_{src_st}_denom_nights"] = grp[f"{src_st}_denom"].count().astype(float)
        sleep_agg[f"sleep_{src_st}_denom_mean"] = grp[f"{src_st}_denom"].mean()
        sleep_agg[f"sleep_{src_st}_inv_denom_mean"] = grp[f"inv_{src_st}_denom"].mean()
        pooled_denom = grp[f"{src_st}_denom"].sum().replace(0, np.nan)
        for dst_st in states:
            if src_st == dst_st:
                continue
            pooled_p = (grp[f"{src_st}_{dst_st}"].sum() / pooled_denom).clip(0.0, 1.0)
            obs_var = sleep_agg[f"sleep_rate_{src_st}_{dst_st}_std"] ** 2
            binom_noise_var = pooled_p * (1.0 - pooled_p) * sleep_agg[f"sleep_{src_st}_inv_denom_mean"]
            # Unclipped signed excess variance (mean 0 under constant p across any denominator; avoids sqrt(max(0,.)) bias)
            sleep_agg[f"sleep_rate_{src_st}_{dst_st}_excess_var"] = obs_var - binom_noise_var
            sleep_agg[f"sleep_rate_{src_st}_{dst_st}_dispersion_ratio"] = (
                obs_var / binom_noise_var.replace(0.0, np.nan)
            ) - 1.0
    sleep_agg = sleep_agg.reset_index()

    # Merge anchor & flags (strictly pre-index covariates + incident major cardiometabolic endpoint AFTER idx+30d)
    base = min_df.merge(anchor, on="person_id", how="inner").merge(flags, on="person_id", how="inner")
    base = base.merge(sleep_agg, on="person_id", how="left")

    # Define hard clinical composite endpoint strictly > 30 days after idx (and baseline prevalent flags <= idx)
    # 10 SNOMED roots: HF(84114007), MI(22298006), Stroke(432504007), AFib(49436004), CAD(53741008),
    # CKD(709044004), T2D(44054006), HTN(59621000), COPD(13645005), AKI(14669001)
    idx_map = base.set_index("person_id")["idx"]
    dx_m = dx[dx["person_id"].isin(idx_map.index)].copy()
    dx_m["idx"] = dx_m["person_id"].map(idx_map)
    dx_m["lag_first"] = (pd.to_datetime(dx_m["first_dx"]) - pd.to_datetime(dx_m["idx"])).dt.days
    dx_m["lag_second"] = (pd.to_datetime(dx_m["second_dx"]) - pd.to_datetime(dx_m["idx"])).dt.days

    cvd_codes = {"84114007", "22298006", "432504007", "49436004", "53741008"}
    prevalent_cvd = set(dx_m.loc[dx_m["concept_code"].isin(cvd_codes) & (dx_m["lag_first"] <= 30), "person_id"])
    prevalent_htn = set(dx_m.loc[(dx_m["concept_code"] == "59621000") & (dx_m["lag_first"] <= 0), "person_id"])
    prevalent_t2d = set(dx_m.loc[(dx_m["concept_code"] == "44054006") & (dx_m["lag_first"] <= 0), "person_id"])
    prevalent_ckd = set(dx_m.loc[(dx_m["concept_code"] == "709044004") & (dx_m["lag_first"] <= 0), "person_id"])
    prevalent_copd = set(dx_m.loc[(dx_m["concept_code"] == "13645005") & (dx_m["lag_first"] <= 0), "person_id"])

    inc_cvd_rows = dx_m[dx_m["concept_code"].isin(cvd_codes) & (dx_m["lag_first"] > 30)]
    inc_cvd_first = inc_cvd_rows.groupby("person_id")["lag_first"].min()

    base["baseline_htn"] = base["person_id"].isin(prevalent_htn).astype(int)
    base["baseline_t2d"] = base["person_id"].isin(prevalent_t2d).astype(int)
    base["baseline_ckd"] = base["person_id"].isin(prevalent_ckd).astype(int)
    base["baseline_copd"] = base["person_id"].isin(prevalent_copd).astype(int)
    base["prior_ehr_visits_1y"] = pd.to_numeric(base["prior_n"], errors="coerce").fillna(0.0)
    # NOTE: Do NOT include has_specimen_active_day — option_b_recovery.py same_day_active lacks baseline date cap (specimen_date <= idx).

    # Restrict to baseline-CVD-free participants with EHR linkage for prospective incident CVD/HF discovery
    ADMIN_HORIZON_DAYS = 2500.0
    cohort = base[(~base["person_id"].isin(prevalent_cvd)) & (base["has_ehr_data"] == 1)].copy()
    last_v_lag = (pd.to_datetime(cohort["last_visit"]) - pd.to_datetime(cohort["idx"])).dt.days
    death_lag = (pd.to_datetime(cohort["death_dt"]) - pd.to_datetime(cohort["idx"])).dt.days
    # Verified censoring time from observed death_dt / last_visit ONLY (ZERO fabricated 365d imputation!)
    obs_censor = pd.concat([last_v_lag, death_lag], axis=1).min(axis=1, skipna=True)
    event_lag = cohort["person_id"].map(inc_cvd_first)
    # Joint event + time resolution: event counts only if observed on/before censoring AND <= ADMIN_HORIZON_DAYS
    has_event_before_censor = event_lag.notna() & (obs_censor.isna() | (event_lag <= obs_censor))
    raw_time = pd.Series(np.where(has_event_before_censor, event_lag, obs_censor), index=cohort.index, dtype=float)
    n_dropped_unobserved = int(raw_time.isna().sum())
    valid_fu = raw_time.notna() & (raw_time >= 31.0)
    cohort = cohort[valid_fu].copy()
    raw_time = raw_time[valid_fu]
    has_ev = has_event_before_censor[valid_fu]
    # Administrative censoring at ADMIN_HORIZON_DAYS: events > 2500d are administratively censored (event=0, time=2500d)
    n_admin_censored_events = int((has_ev & (raw_time > ADMIN_HORIZON_DAYS)).sum())
    cohort["incident_cvd_hf"] = (has_ev & (raw_time <= ADMIN_HORIZON_DAYS)).astype(int)
    cohort["followup_days"] = raw_time.clip(upper=ADMIN_HORIZON_DAYS)

    # Strict Share-A isolation: NEVER read mixed-share (Share A + Share B) multi-omics manifest files.
    olink_overlap = None

    # Drop raw date/ID/post-index leakage columns before saving discovery CSV (row-indexed, zero person_id in CSV)
    drop_leak = [
        "idx", "follow_n", "last_visit", "first_visit", "death_dt", "same_day_active", "specimen_days",
        "has_specimen_active_day",
        "has_ehr_data", "has_fitbit", "has_fitbit_heart_rate_intraday", "has_fitbit_steps_intraday",
        "has_fitbit_sleep_level", "has_whole_genome_variant", "has_lr_whole_genome_variant", "has_array_data",
        "early_n", "late_n", "prior_n",
    ]
    cohort = cohort.reset_index(drop=True)
    # Save bounded sleep-night auxiliary table aligned by anonymized row index (0..N-1) and
    # integer relative day to baseline index (preserves chronological ordering & inter-night gaps with zero calendar dates).
    pid_to_row = dict(zip(cohort["person_id"].to_numpy(), cohort.index.to_numpy()))
    pid_to_idx = dict(zip(cohort["person_id"].to_numpy(), pd.to_datetime(cohort["idx"]).to_numpy()))
    sleep_aux = s_valid[s_valid["person_id"].isin(pid_to_row)].copy()
    sleep_aux["row"] = sleep_aux["person_id"].map(pid_to_row).astype(int)
    sleep_aux["day"] = (
        pd.to_datetime(sleep_aux["sleep_date"]) - pd.to_datetime(sleep_aux["person_id"].map(pid_to_idx))
    ).dt.days.astype(int)
    sleep_aux = sleep_aux.drop(columns=["person_id", "sleep_date"], errors="ignore")
    sleep_aux = sleep_aux.sort_values(["row", "day"], kind="mergesort").reset_index(drop=True)
    sleep_aux_path = out_dir / "share_a_sleep_markov_aux.parquet"
    sleep_aux.to_parquet(sleep_aux_path, index=False)

    # Save anonymized cohort CSV (no person_id!) + build manifest tying CSV & sleep_aux row alignment together
    cohort_clean = cohort.drop(columns=["person_id", *drop_leak], errors="ignore")
    csv_path = out_dir / "share_a_multimodal_cvd_hf.csv"
    cohort_clean.to_csv(csv_path, index=False)

    import hashlib
    manifest = {
        "csv_name": csv_path.name,
        "n_rows": int(len(cohort_clean)),
        "n_cols": int(cohort_clean.shape[1]),
        "n_events": int(cohort_clean["incident_cvd_hf"].sum()),
        "n_admin_censored_events": n_admin_censored_events,
        "n_dropped_unobserved_followup": n_dropped_unobserved,
        "sleep_aux_name": sleep_aux_path.name,
        "sleep_aux_rows": int(len(sleep_aux)),
        "sleep_aux_participants": int(sleep_aux["row"].nunique()) if len(sleep_aux) else 0,
        "sleep_aux_max_row": int(sleep_aux["row"].max()) if len(sleep_aux) else -1,
        "sleep_aux_day_range": [int(sleep_aux["day"].min()), int(sleep_aux["day"].max())] if len(sleep_aux) else [],
    }
    manifest["cohort_build_sha256"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    manifest_path = out_dir / "cohort_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "csv_path": str(csv_path),
        "sleep_signals_path": str(sleep_aux_path),
        "manifest_path": str(manifest_path),
        "cohort_build_sha256": manifest["cohort_build_sha256"],
        "n_rows": int(len(cohort_clean)),
        "n_cols": int(cohort_clean.shape[1]),
        "n_events": int(cohort_clean["incident_cvd_hf"].sum()),
        "n_admin_censored_events": n_admin_censored_events,
        "n_dropped_unobserved_followup": n_dropped_unobserved,
        "olink_overlap_share_a": olink_overlap,
        "sleep_aux_nights": int(len(sleep_aux)),
    }


async def _run_phase_a_live(
    *,
    csv_path: str,
    target_column: str,
    survival_time_column: str,
    confounders: list[str],
    out_dir: Path,
    sleep_signals_path: str = "",
    day_signals_path: str = "",
    hour_signals_path: str = "",
    optional_tables_note: str = "",
    goal: str = "",
) -> dict[str, Any]:
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types

    from codas.agents import agent as agent_mod
    from codas.aou.privacy import mask_small_counts, mask_small_counts_in_text

    session_service = InMemorySessionService()
    initial_state: dict[str, Any] = {
        "csv_path": csv_path,
        "survival_time_column": survival_time_column,
        "adjusted_screen": True,
        "output_dir": str(out_dir),
        "checkpoint_path": str(out_dir / "phase_a_checkpoint.json"),
        "literature_cache": str(out_dir / "literature_cache.jsonl"),
        "literature_store": {},
        "a_priori_hypotheses": [],
        "rounds": [],
        "optional_tables_note": optional_tables_note,
        "testable_predictions": [
            "negative_controls_null",
            "survives_lag",
            "adherence_robust",
            "attenuation_below_half_after_incumbent",
        ],
    }
    if sleep_signals_path:
        initial_state["sleep_signals_path"] = sleep_signals_path
    if day_signals_path:
        initial_state["day_signals_path"] = day_signals_path
    if hour_signals_path:
        initial_state["hour_signals_path"] = hour_signals_path

    session = await session_service.create_session(
        app_name="codas_phase_a_pi_benchmark",
        user_id="researcher",
        state=initial_state,
    )
    runner = Runner(
        agent=agent_mod.data_understanding,
        app_name="codas_phase_a_pi_benchmark",
        session_service=session_service,
    )

    prompt_msg = goal or (
        f"Discover truly novel, Nature/Nature Medicine-grade, mechanistically grounded hypotheses for "
        f"incident {target_column} (survival time: {survival_time_column}; baseline confounders: "
        f"{', '.join(confounders)}). First run deep outcome-blind Python EDA & diagnostic plots across "
        f"all available wearable, minute-level state-space, and 30-second sleep-Markov resolutions; then "
        f"conduct a deep top-journal & open-access full-text literature review to map unresolved paradoxes; "
        f"then recombine both insights into sharp, falsifiable, non-obvious hypotheses."
    )

    t0 = time.monotonic()
    agent_timings: list[dict[str, Any]] = []
    usage_totals = {"prompt_tokens": 0, "output_tokens": 0, "thought_tokens": 0, "calls": 0}
    last_author = None
    last_t = t0

    async for event in runner.run_async(
        user_id="researcher",
        session_id=session.id,
        new_message=types.Content(role="user", parts=[types.Part(text=prompt_msg)]),
    ):
        now = time.monotonic()
        author = getattr(event, "author", None) or "unknown"
        if author != last_author:
            if last_author is not None:
                agent_timings.append({"agent": last_author, "elapsed_s": round(now - last_t, 2)})
            last_author = author
            last_t = now
            print(f"[t={now - t0:6.1f}s] >>> AGENT: {author}", flush=True)
        content = getattr(event, "content", None)
        parts = getattr(content, "parts", None) or []
        fcalls = [getattr(p.function_call, "name", "") for p in parts if getattr(p, "function_call", None)]
        fresps = [getattr(p.function_response, "name", "") for p in parts if getattr(p, "function_response", None)]
        if fcalls:
            print(f"[t={now - t0:6.1f}s]     {author} -> CALL {fcalls}", flush=True)
        if fresps:
            print(f"[t={now - t0:6.1f}s]     {author} <- RESP {fresps}", flush=True)
        um = getattr(event, "usage_metadata", None)
        if um is not None:
            usage_totals["calls"] += 1
            usage_totals["prompt_tokens"] += int(getattr(um, "prompt_token_count", 0) or 0)
            usage_totals["output_tokens"] += int(getattr(um, "candidates_token_count", 0) or 0)
            usage_totals["thought_tokens"] += int(getattr(um, "thoughts_token_count", 0) or 0)

    if last_author is not None:
        agent_timings.append({"agent": last_author, "elapsed_s": round(time.monotonic() - last_t, 2)})
    elapsed_total = round(time.monotonic() - t0, 2)

    final_session = await session_service.get_session(
        app_name="codas_phase_a_pi_benchmark",
        user_id="researcher",
        session_id=session.id,
    )
    st = dict(final_session.state)

    # Assemble strictly masked aggregate audit report (zero participant data!)
    plots = sorted(str(p.name) for p in (out_dir / "eda_plots").glob("*.png")) if (out_dir / "eda_plots").exists() else []
    eda_ledger = list(st.get("deep_eda_ledger") or [])
    eda_ok = sum(1 for e in eda_ledger if isinstance(e, dict) and e.get("status") == "ok")
    eda_err = sum(1 for e in eda_ledger if isinstance(e, dict) and e.get("status") == "error")
    tool_ledger = list(st.get("tool_event_ledger") or [])
    t_gen_fail = sum(1 for e in tool_ledger if isinstance(e, dict) and e.get("disposition") == "GENUINE_FAILURE")
    t_blocked = sum(1 for e in tool_ledger if isinstance(e, dict) and e.get("disposition") == "BLOCKED")
    t_ok = sum(1 for e in tool_ledger if isinstance(e, dict) and e.get("disposition") == "OK")
    t_total = len(tool_ledger)
    report = {
        "elapsed_s": elapsed_total,
        "agent_timings": agent_timings,
        "usage_totals": usage_totals,
        "target_column": st.get("target_column"),
        "confounder_columns": st.get("confounder_columns") or [],
        "deep_eda_calls": len(eda_ledger),
        "deep_eda_ok": eda_ok,
        "deep_eda_err": eda_err,
        "deep_eda_plots": plots,
        "deep_eda_ledger": [
            {k: e.get(k) for k in ("id", "name", "agent", "status", "question", "tables_available", "metrics", "detail")}
            for e in eda_ledger
        ],
        "memory_stats": st.get("memory_stats") or {},
        "tool_event_summary": {
            "total": t_total,
            "ok": t_ok,
            "genuine_failures": t_gen_fail,
            "blocked": t_blocked,
            "error_rate": round(t_gen_fail / max(t_total, 1), 4),
        },
        "data_memo": mask_small_counts_in_text(str(st.get("data_memo") or "")),
        "literature_papers_retrieved": len(st.get("literature_store") or {}),
        "papers_read_deeply": st.get("papers_read_deeply") or [],
        "literature_synthesis": mask_small_counts_in_text(str(st.get("literature_synthesis") or "")),
        "synthesized_phenotypes": [
            {k: s.get(k) for k in ("name", "column", "panel", "reliability_icc", "rationale", "code")}
            for s in (st.get("synthesized_phenotypes") or [])
        ],
        "a_priori_hypotheses": st.get("a_priori_hypotheses") or [],
        "withdrawn_hypotheses": st.get("withdrawn_hypotheses") or [],
        "hypothesis_review": st.get("hypothesis_review") or [],
        "flagged_hypothesis_reviews": st.get("flagged_hypothesis_reviews") or [],
    }
    return mask_small_counts(report)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["option_b1_multimodal", "v7_heart_failure"], default="option_b1_multimodal")
    parser.add_argument("--b1-root", default=str(Path.home() / "codas_v10_fresh_20261225" / "option_b1"))
    parser.add_argument("--out-dir", default=str(Path.home() / "codas_v10_fresh_20261225" / "phase_a_pi_benchmark"))
    args = parser.parse_args()

    os.environ["CODAS_ALLOW_LITERATURE"] = "1"
    os.environ["CODAS_AOU_MODE"] = "1"
    out_dir = Path(args.out_dir) / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "option_b1_multimodal":
        meta = _build_option_b1_multimodal_cohort(Path(args.b1_root), out_dir)
        opt_note = (
            "Attached high-resolution Share-A multimodal stores (100% outcome-blind in Phase A):\n"
            f"- Main table: {meta['n_rows']} baseline-CVD-free Share-A Fitbit participants x {meta['n_cols']} columns "
            "(minute-level HRxSteps state-space early/late gain, plus15 recovery, minus15 pre-exertion, active-spell "
            "endurance, interior slope; 30-second sleep-stage Markov transition rates wake/light/deep/rem; daily step "
            "volume/SD/wear; baseline HTN/T2D/CKD/COPD & EHR visit counts).\n"
            f"- Auxiliary `tables['sleep']` (`sleep_signals_path`): {meta['sleep_aux_nights']} person-nights of 30s "
            "sleep-stage Markov transitions (awakenings, asleep/awake epochs, all 16 state transitions).\n"
            "- AoU v9 Controlled Tier Multi-Omics Context (downstream mechanistic/causal triangulation available in Phase B/D; "
            "mixed-share omics manifests are NEVER read during Share-A cohort assembly): "
            "Olink Explore HT 5,420 plasma proteins + precomputed multi-ancestry SuSiE fine-mapped cis-pQTLs & blood RNA-seq eQTLs."
        )
        res = asyncio.run(_run_phase_a_live(
            csv_path=meta["csv_path"],
            target_column="incident_cvd_hf",
            survival_time_column="followup_days",
            confounders=["baseline_htn", "baseline_t2d", "baseline_ckd", "baseline_copd",
                         "prior_ehr_visits_1y", "wear_valid_days"],
            out_dir=out_dir,
            sleep_signals_path=meta["sleep_signals_path"],
            optional_tables_note=opt_note,
        ))
        res["cohort_meta"] = meta
    else:
        v7_dir = Path.home() / "codas-adk" / ".codas_runs" / "c2025q4r6_v7"
        # Strip any pre-existing legacy syn_* columns so upgraded Phase A starts from the exact raw baseline
        v7_df = pd.read_csv(v7_dir / "v7_heart_failure.csv")
        v7_raw_cols = [c for c in v7_df.columns if not str(c).startswith("syn_")]
        v7_clean_csv = out_dir / "v7_heart_failure_clean_baseline.csv"
        v7_df[v7_raw_cols].to_csv(v7_clean_csv, index=False)
        res = asyncio.run(_run_phase_a_live(
            csv_path=str(v7_clean_csv),
            target_column="heart_failure",
            survival_time_column="followup_days",
            confounders=["age", "female", "bmi_cov", "sbp_cov", "dbp_cov", "hr_cov",
                         "antihypertensive_use", "beta_blocker_use", "statin_use",
                         "glucose_lowering_use", "ehr_visits", "act_days"],
            out_dir=out_dir,
            day_signals_path=str(v7_dir / "v7_heart_failure.days.parquet"),
            hour_signals_path=str(v7_dir / "v7_heart_failure.hours.parquet"),
            optional_tables_note=(
                "Attached high-resolution Share-A stores: `tables['day']` (daily wearable panel) and "
                "`tables['hour']` (96-bin hourly diurnal HR & step profile store). Note: `competing_death` "
                "is a competing-risk outcome column and MUST be excluded from EDA and predictors."
            ),
        ))

    report_path = out_dir / "live_phase_a_pi_benchmark_report.json"
    report_path.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print(json.dumps({
        "mode": args.mode,
        "report_path": str(report_path),
        "elapsed_s": res["elapsed_s"],
        "usage_totals": res["usage_totals"],
        "deep_eda_calls": res["deep_eda_calls"],
        "deep_eda_plots": res["deep_eda_plots"],
        "literature_papers_retrieved": res["literature_papers_retrieved"],
        "papers_read_deeply": res["papers_read_deeply"],
        "n_hypotheses": len(res["a_priori_hypotheses"]),
        "n_withdrawn": len(res["withdrawn_hypotheses"]),
        "reviews_summary": [
            {"feature": r.get("feature"), "scores": r.get("scores")}
            for r in (res["hypothesis_review"] or [])
        ],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
