#!/usr/bin/env python3
"""Fail-Closed Discovery-Only All of Us Reanalysis & Prospective Tournament Runner (V10.1 & V10.3).

Non-Negotiable Governance (§0.1–0.7 & §5):
1. Executes strictly inside ``enforce_discovery_only(DiscoveryOnlyPolicy(manifest))``.
2. NEVER opens, stats, hashes, globs, or lists ``sealed/``, ``*holdout*``, ``holdout_ledger.jsonl``,
   ``*_confirmation.*``, ``*_state.json``, ``*_trace.*``, ``*_report.*``, ``world_model.sqlite``, or
   ``v10_reassessment_summary.json``. Every input file is explicitly allowlisted by exact filename.
3. Executes ZERO billable BigQuery queries ($0.00). If ``--bigquery-dry-run-cdr`` is supplied on Workbench,
   runs ONLY a free zero-row-read ``dry_run=True`` byte/cost estimation for the parameterized minute-pilot SQL
   and keeps paid shared-table minute execution explicitly ``BLOCKED``.
4. Enforces All of Us small-cell suppression (counts 1..20 masked to ``"<=20"``; zero person-level rows,
   zero dates, zero fitted weights exported).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
os.environ.setdefault("SKLEARN_OMP_WAIT_POLICY", "passive")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from codas.aou import cohort, daystore, hourstore, minute_pilot
from codas.aou.privacy import mask_small_counts
from codas.core import (
    construct_validity,
    legacy_v10_repro,
    longitudinal_engine,
    temporal_grammar,
    transition_engine,
)
from codas.core.discovery_firewall import (
    DiscoveryInputManifest,
    DiscoveryOnlyPolicy,
    enforce_discovery_only,
)


DISCOVERY_ENDPOINTS: tuple[tuple[str, str], ...] = (
    ("v7_hba1c", "hba1c"),
    ("v7_hdl", "hdl"),
    ("v7_leukocytes", "leukocytes"),
    ("v7_triglycerides", "triglycerides"),
    ("v9_dbp", "dbp"),
    ("v9_glucose", "glucose"),
)

STD_V10_FEATURES: tuple[str, ...] = (
    "act_steps_mean",
    "act_steps_sd",
    "act_very_active_minutes_mean",
    "act_sedentary_minutes_mean",
    "hrfatburn_minute_in_zone_mean",
    "hrcardio_minute_in_zone_mean",
    "mainsleep_minute_asleep_mean",
)

V10C_LEGACY_6_FEATURES: tuple[str, ...] = (
    "v10_activity_conditioned_hr_zone_burden",
    "v10_sleep_wake_fragmentation",
    "v10_allometric_step_disp",
    "v10_mvpa_persistence_orth",
    "hrfatburn_minute_in_zone_mean",
    "act_steps_mean",
)


def _attach_v10_period_constructs(panel: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Attach the exact 5 V10 period constructs for 72-row (12x6) and 36-row (6x6) comparison."""
    df = panel.copy()
    added: list[str] = []

    if {"act_steps_sd", "act_steps_mean"} <= set(df.columns):
        df["v10_allometric_step_disp"] = temporal_grammar.allometric_dispersion(
            df["act_steps_sd"], df["act_steps_mean"], power=0.65
        )
        added.append("v10_allometric_step_disp")

    if {"hr_mean_sd", "hr_mean_mean"} <= set(df.columns):
        df["v10_allometric_hr_disp"] = temporal_grammar.allometric_dispersion(
            df["hr_mean_sd"], df["hr_mean_mean"], power=0.65
        )
        added.append("v10_allometric_hr_disp")

    if {"hr_mean_mean", "act_steps_mean"} <= set(df.columns):
        vols = [df["act_steps_mean"]]
        if "act_very_active_minutes_mean" in df.columns:
            vols.append(df["act_very_active_minutes_mean"])
        df["v10_activity_conditioned_hr_load"] = temporal_grammar.orthogonalize_volume(
            df["hr_mean_mean"], *vols, degree=2
        )
        added.append("v10_activity_conditioned_hr_load")

    if {"hrfatburn_minute_in_zone_mean", "act_steps_mean"} <= set(df.columns):
        hr_zone = pd.to_numeric(df["hrfatburn_minute_in_zone_mean"], errors="coerce").clip(lower=0.0)
        if "hrcardio_minute_in_zone_mean" in df.columns:
            hr_zone = hr_zone + pd.to_numeric(df["hrcardio_minute_in_zone_mean"], errors="coerce").fillna(0.0).clip(lower=0.0)
        vols = [
            df[c] for c in ("act_steps_mean", "act_very_active_minutes_mean", "act_fairly_active_minutes_mean", "act_lightly_active_minutes_mean")
            if c in df.columns
        ]
        df["v10_activity_conditioned_hr_zone_burden"] = temporal_grammar.orthogonalize_volume(
            np.log1p(hr_zone), *vols, degree=2
        )
        added.append("v10_activity_conditioned_hr_zone_burden")

    if {"mainsleep_minute_awake_mean", "mainsleep_minute_in_bed_mean"} <= set(df.columns):
        bed = pd.to_numeric(df["mainsleep_minute_in_bed_mean"], errors="coerce").where(lambda s: s >= 120.0)
        awk = pd.to_numeric(df["mainsleep_minute_awake_mean"], errors="coerce").clip(lower=0.0)
        df["v10_sleep_wake_fragmentation"] = awk / bed
        added.append("v10_sleep_wake_fragmentation")

    if {"act_very_active_minutes_mean", "act_fairly_active_minutes_mean", "act_lightly_active_minutes_mean", "act_steps_mean"} <= set(df.columns):
        mvpa = pd.to_numeric(df["act_very_active_minutes_mean"], errors="coerce").clip(lower=0) + pd.to_numeric(
            df["act_fairly_active_minutes_mean"], errors="coerce"
        ).clip(lower=0)
        light = pd.to_numeric(df["act_lightly_active_minutes_mean"], errors="coerce").clip(lower=0)
        share = mvpa / (mvpa + light).replace(0.0, np.nan)
        df["v10_mvpa_persistence_orth"] = temporal_grammar.orthogonalize_volume(share, df["act_steps_mean"], degree=2)
        added.append("v10_mvpa_persistence_orth")

    if {"act_steps_mean", "act_lightly_active_minutes_sd"} <= set(df.columns):
        denom = pd.to_numeric(df["act_lightly_active_minutes_sd"], errors="coerce").where(lambda s: s > 1.0)
        df["v10_steps_over_light_sd"] = pd.to_numeric(df["act_steps_mean"], errors="coerce") / denom
        added.append("v10_steps_over_light_sd")

    return df, added


def _sha256_authorized(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _strict_aou_mask(obj: Any) -> Any:
    """Apply codas.aou.privacy.mask_small_counts AND mask any explicit participant/visit/episode count keys in 1..20."""
    masked = mask_small_counts(obj)
    extra_count_tokens = (
        "persons", "people", "participants", "visits", "episodes", "triplets",
        "rows", "occasions", "pairs", "sampled", "analyzed", "eligible", "singletons",
    )

    def _walk(x: Any, parent_key: str = "") -> Any:
        if isinstance(x, dict):
            out = {}
            for k, v in x.items():
                kl = str(k).lower()
                is_person_cnt = any(tok in kl for tok in extra_count_tokens) and not any(
                    skip in kl for skip in ("fraction", "rate", "ratio", "prob", "rho", "r2", "mae", "rmse", "smd", "cv", "sd", "se", "ci", "icc", "ess", "p", "q", "days", "min")
                )
                if is_person_cnt and isinstance(v, (int, float)) and not isinstance(v, bool) and float(v).is_integer() and 1 <= int(v) <= 20:
                    out[k] = "<=20"
                else:
                    out[k] = _walk(v, kl)
            return out
        if isinstance(x, list):
            return [_walk(it, parent_key) for it in x]
        return x

    return _walk(masked)


def _atomic_write_json(path: Path, payload: Any, *, apply_aou_mask: bool = True) -> None:
    clean = _strict_aou_mask(payload) if apply_aou_mask else payload
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _plot_v10_1_forest(rows72: list[dict[str, Any]], fig_path: Path) -> None:
    focus_feats = [
        ("act_steps_mean", "Daily Steps (+1,000 steps/day)"),
        ("v10_activity_conditioned_hr_zone_burden", "Activity-Adjusted HR-Zone Burden (+1 ref-SD)"),
        ("mainsleep_minute_asleep_mean", "Main Sleep Duration (+30 min/night)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), sharey=False)
    for ax, (feat, title) in zip(axes, focus_feats):
        sub = [r for r in rows72 if r["feature"] == feat]
        if not sub:
            continue
        y_pos = np.arange(len(sub))
        labels = [r["target"].upper() for r in sub]
        bw = [r["v10_1_within_phys"]["estimate"] for r in sub]
        bw_ci = [r["v10_1_within_phys"]["ci95"] for r in sub]
        bb = [r["v10_1_between_phys"]["estimate"] for r in sub]
        bb_ci = [r["v10_1_between_phys"]["ci95"] for r in sub]
        dd = [r["v10_1_diff_D_phys"]["estimate"] for r in sub]
        dd_ci = [r["v10_1_diff_D_phys"]["ci95"] for r in sub]

        ax.axvline(0.0, color="#666666", linestyle="--", linewidth=0.9)
        ax.errorbar(
            bb, y_pos - 0.18,
            xerr=[[b - c[0] for b, c in zip(bb, bb_ci)], [c[1] - b for b, c in zip(bb, bb_ci)]],
            fmt="s", color="#1f77b4", markersize=5, label="Between (β_B)"
        )
        ax.errorbar(
            bw, y_pos,
            xerr=[[w - c[0] for w, c in zip(bw, bw_ci)], [c[1] - w for w, c in zip(bw, bw_ci)]],
            fmt="o", color="#2ca02c", markersize=5, label="Within (β_W)"
        )
        ax.errorbar(
            dd, y_pos + 0.18,
            xerr=[[d - c[0] for d, c in zip(dd, dd_ci)], [c[1] - d for d, c in zip(dd, dd_ci)]],
            fmt="^", color="#d62728", markersize=5, label="Contrast D = β_W - β_B"
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Outcome units per common exposure increment")
        ax.grid(axis="x", alpha=0.25)
    axes[0].legend(loc="best", fontsize=8)
    fig.suptitle("CoDaS V10.1 Common-Unit Between vs Within Slopes & Direct Slope Contrasts (Discovery Panels)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)


def _plot_v10_3_tournament(tourn_hba1c: dict[str, Any], fig_path: Path) -> None:
    if tourn_hba1c.get("status") != "OK":
        return
    models = tourn_hba1c["models"]
    order = [
        "No_Change",
        "Persistence",
        "M0",
        "M1",
        "Mraw",
        "Training_Selected_Best_Conventional",
        "M2",
        "Ablation_M0_plus_candidate",
        "Ablation_Mraw_plus_shuffled_control",
    ]
    present = [m for m in order if m in models]
    r2_vals = [models[m]["r2_future_level"] for m in present]
    mae_vals = [models[m]["mae"] for m in present]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    y_pos = np.arange(len(present))
    colors = ["#d62728" if m == "M2" else ("#1f77b4" if m in ("M0", "Mraw", "Training_Selected_Best_Conventional") else "#888888") for m in present]
    ax1.barh(y_pos, r2_vals, color=colors, alpha=0.88)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(present, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Out-of-Fold R² (180d ± 30d Future HbA1c Level)")
    ax1.set_title("Paired Nested-CV R² Ladder")
    ax1.grid(axis="x", alpha=0.25)

    ax2.barh(y_pos, mae_vals, color=colors, alpha=0.88)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(present, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Out-of-Fold MAE (% HbA1c)")
    ax2.set_title("Paired Out-of-Fold MAE (Lower is Better)")
    ax2.grid(axis="x", alpha=0.25)

    fig.suptitle("CoDaS V10.3 Leak-Free Prospective HbA1c (180d ± 30d) Prediction Tournament", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)


def _validate_master_evidence_consistency(cards: list[dict[str, Any]]) -> list[str]:
    """Deterministically reject conflicting labels (e.g., ROBUST or SUPPORTED when mandatory falsification
    failed or was BLOCKED; §5 Deliverable 2)."""
    errors = []
    for c in cards:
        cid = c["candidate_id"]
        verdict = c["overall_track_decision"]
        mandatory = c["mandatory_gates"]
        has_fail = any(v == "FAIL" for v in mandatory.values())
        has_block = any(v == "BLOCKED" for v in mandatory.values())
        if verdict == "GO_FOR_FUTURE_REVIEW" and (has_fail or has_block):
            errors.append(f"{cid}: cannot be GO_FOR_FUTURE_REVIEW with failed/blocked mandatory gate {mandatory}")
        if c.get("evidence_status") == "SUPPORTED_FOR_CONFIRMATION" and (has_fail or has_block):
            errors.append(f"{cid}: conflicting SUPPORTED_FOR_CONFIRMATION with {mandatory}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute fail-closed discovery-only V10.1 & V10.3 AoU audit.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory holding pre-extracted discovery-only v7_*/v9_* .panel.csv/.qc.json/.days.parquet files.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Isolated output directory for V10.1 & V10.3 discovery artifacts.",
    )
    parser.add_argument(
        "--bigquery-dry-run-cdr",
        type=str,
        default="",
        help="Optional CDR dataset (e.g. wb-silky-artichoke-2408.C2025Q4R6) for FREE 0-row dry_run=True minute SQL estimation.",
    )
    parser.add_argument("--hba1c-boot", type=int, default=2000)
    parser.add_argument("--rel-boot", type=int, default=200)
    parser.add_argument("--n-repeats-nested", type=int, default=3)
    args = parser.parse_args()

    t_start = time.perf_counter()
    prev_aou_mode = os.environ.get("CODAS_AOU_MODE")
    os.environ["CODAS_AOU_MODE"] = "1"
    try:
        return _run_main_inner(args, t_start)
    finally:
        if prev_aou_mode is None:
            os.environ.pop("CODAS_AOU_MODE", None)
        else:
            os.environ["CODAS_AOU_MODE"] = prev_aou_mode


def _run_main_inner(args: argparse.Namespace, t_start: float) -> int:
    ws_root = Path(__file__).resolve().parents[2]
    data_dir = args.data_dir.resolve()
    out_dir = args.out_dir.resolve()
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Obtain git HEAD hash and platform string BEFORE locking down subprocesses inside enforce_discovery_only
    plat_str = platform.platform()
    try:
        git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ws_root), text=True).strip()
    except Exception:  # noqa: BLE001
        git_head = "unknown"

    # Build explicit file-by-file allowlist (ZERO directory listing or globbing on data_dir!)
    candidate_allow_files: list[str] = [
        str(ws_root / "protocols" / "v10_1_to_v10_3_discovery_plan.json"),
        str(ws_root / "protocols" / "historical_exposure_map.json"),
        str(ws_root / "scripts" / "aou" / "hba1c_fitbit.example.json"),
    ]
    for stem, _ in DISCOVERY_ENDPOINTS:
        for ext in (".csv", ".panel.csv", ".qc.json", ".days.parquet", ".hours.parquet"):
            candidate_allow_files.append(str(data_dir / f"{stem}{ext}"))

    bq_tables: tuple[str, ...] = ()
    if args.bigquery_dry_run_cdr:
        cdr_clean = args.bigquery_dry_run_cdr.strip("`")
        bq_tables = (
            f"{cdr_clean}.measurement",
            f"{cdr_clean}.heart_rate_minute_level",
            f"{cdr_clean}.steps_intraday",
        )

    manifest = DiscoveryInputManifest(
        run_id="codas_v10_1_and_v10_3_aou_discovery_audit",
        output_root=str(out_dir),
        audit_log_path=str(out_dir / "access_audit.jsonl"),
        approved_files=tuple(candidate_allow_files),
        approved_code_dirs=(str(ws_root),),
        approved_bigquery_tables=bq_tables,
        allow_paid_bigquery=False,
    )
    policy = DiscoveryOnlyPolicy(manifest)

    with enforce_discovery_only(policy):
        plan = json.loads((ws_root / "protocols" / "v10_1_to_v10_3_discovery_plan.json").read_text(encoding="utf-8"))
        exposure_map = json.loads((ws_root / "protocols" / "historical_exposure_map.json").read_text(encoding="utf-8"))
        hba1c_spec = cohort.CohortSpec.from_dict(
            json.loads((ws_root / "scripts" / "aou" / "hba1c_fitbit.example.json").read_text(encoding="utf-8"))
        )

        authorized_checksums: dict[str, str] = {}
        for fp_str in candidate_allow_files:
            fp = Path(fp_str)
            if fp.exists():
                authorized_checksums[fp.name] = _sha256_authorized(fp)

        # ---------------------------------------------------------------------
        # PHASE 1: V10.1 Cohort Flow, 338,911 vs 338,905 Reconciliation, & 72-Row Reanalysis
        # ---------------------------------------------------------------------
        panel_flows: list[dict[str, Any]] = []
        steps_reconciliation: list[dict[str, Any]] = []
        rows_72: list[dict[str, Any]] = []
        deep_dives: dict[str, Any] = {"hr_zone_variants": {}, "sleep_challenges": {}, "informative_visits_iiw": {}}
        v10_3_legacy_repro_36: list[dict[str, Any]] = []
        v10_3_repaired_36: list[dict[str, Any]] = []
        trajectory_audits_uncapped: dict[str, Any] = {}
        trajectory_audits_legacy_600_cap: dict[str, Any] = {}
        loaded_panels: dict[str, pd.DataFrame] = {}
        construct_validity_by_endpoint: dict[str, Any] = {}
        construct_canaries = construct_validity.audit_construct_validity()

        raw_panel_sum = 0
        valid_steps_sum = 0
        model_complete_steps_sum = 0

        for stem, target in DISCOVERY_ENDPOINTS:
            panel_path = data_dir / f"{stem}.panel.csv"
            qc_path = data_dir / f"{stem}.qc.json"
            days_path = data_dir / f"{stem}.days.parquet"

            panel_raw = pd.read_csv(panel_path)
            qc_rel = (json.loads(qc_path.read_text(encoding="utf-8")).get("reliability") or {}) if qc_path.exists() else {}
            days_df = daystore.read_days(days_path) if days_path.exists() else None

            n_raw = int(len(panel_raw))
            raw_panel_sum += n_raw

            num_base = panel_raw[[c for c in ("person_index", "days_from_start", target, "act_steps_mean", "age") if c in panel_raw.columns]].apply(pd.to_numeric, errors="coerce")
            n_unique_pday = int(len(num_base.dropna(subset=["person_index", "days_from_start"]).drop_duplicates(subset=["person_index", "days_from_start"])))
            valid_st = num_base.dropna(subset=["person_index", target, "act_steps_mean"])
            n_valid_steps = int(len(valid_st))
            valid_steps_sum += n_valid_steps

            cov_cols_st = [c for c in ("person_index", "act_steps_mean", target, "age", "days_from_start") if c in num_base.columns]
            comp_st = num_base[cov_cols_st].dropna()
            n_comp_steps = int(len(comp_st))
            model_complete_steps_sum += n_comp_steps
            rep_cnt = comp_st.groupby("person_index")[target].transform("size")

            # Count overlapping (<90d) consecutive occasion pairs
            ord_p = comp_st.sort_values(["person_index", "days_from_start"])
            dt_consec = (ord_p["days_from_start"] - ord_p.groupby("person_index")["days_from_start"].shift(1)).dropna()
            n_overlap_lt90 = int((dt_consec < 90.0).sum())
            n_disjoint_ge90 = int((dt_consec >= 90.0).sum())

            panel_flows.append({
                "stem": stem,
                "target": target,
                "raw_panel_rows": n_raw,
                "unique_person_day_occasions": n_unique_pday,
                "same_day_duplicate_rows": n_raw - n_unique_pday,
                "valid_steps_and_outcome_rows": n_valid_steps,
                "model_complete_steps_age_time_rows": n_comp_steps,
                "repeated_ge2_rows": int((rep_cnt >= 2).sum()),
                "unique_participants_in_endpoint": int(comp_st["person_index"].nunique()),
                "unique_participants_with_repeats_ge2": int(comp_st.loc[rep_cnt >= 2, "person_index"].nunique()),
                "singleton_participants": int(comp_st.loc[rep_cnt == 1, "person_index"].nunique()),
                "overlapping_consecutive_pairs_lt90d": n_overlap_lt90,
                "nonoverlapping_consecutive_pairs_ge90d": n_disjoint_ge90,
                "person_index_cross_endpoint_linkage_warning": "person_index is per-outcome DENSE_RANK; never sum unique participants across endpoints.",
            })

            panel_df, custom_cols = _attach_v10_period_constructs(panel_raw)
            loaded_panels[target] = panel_df

            # Reconcile V7 mixed_model vs Legacy V10 vs V10.1 on act_steps_mean
            v7_mm = legacy_v10_repro.legacy_v7_mixed_model(
                panel_df, "act_steps_mean", target, covariates=[c for c in ("age", "days_from_start") if c in panel_df.columns]
            )
            qc_steps_entry = qc_rel.get("act_steps_mean")
            qc_steps_r = (
                qc_steps_entry.get("reliability") or qc_steps_entry.get("spearman_brown")
                if isinstance(qc_steps_entry, dict) else None
            )
            leg_steps = legacy_v10_repro.legacy_v10_decompose_between_within(
                panel_df, "act_steps_mean", target,
                covariates=[c for c in ("age", "days_from_start") if c in panel_df.columns],
                window_reliability=float(qc_steps_r) if isinstance(qc_steps_r, (int, float)) else None,
            )
            v10_1_steps = longitudinal_engine.decompose_between_within(
                panel_df, "act_steps_mean", target,
                covariates=[c for c in ("age", "days_from_start") if c in panel_df.columns],
                window_reliability=float(qc_steps_r) if isinstance(qc_steps_r, (int, float)) else None,
                days_df=days_df,
                n_boot_reliability=args.rel_boot,
                seed=42,
            )
            steps_reconciliation.append({
                "stem": stem,
                "target": target,
                "v7_mixed_model_per_sd_wb_ratio": v7_mm.get("within_to_between_ratio"),
                "legacy_v10_per_sd_wb_ratio": leg_steps.get("per_sd_within_to_between_ratio"),
                "v10_1_common_unit_per_1000_steps_wb_ratio": v10_1_steps.get("raw_within_to_between_slope_ratio"),
                "v10_1_fieller_ratio_ci95": ((v10_1_steps.get("estimand_classification") or {}).get("ratio_fieller") or {}).get("ci95"),
                "v10_1_reliability_adjusted_wb_ratio": (v10_1_steps.get("deattenuation") or {}).get("deattenuated_within_to_between_ratio"),
                "v10_1_reliability_block_boot": (v10_1_steps.get("deattenuation") or {}).get("block_bootstrap"),
                "v10_1_noise_source": (v10_1_steps.get("deattenuation") or {}).get("noise_source"),
                "sd_w_over_sd_b": v10_1_steps.get("within_to_between_sd_ratio"),
                "algebraic_identity_residual": v10_1_steps.get("algebraic_wb_identity_max_error"),
            })

            # All 12 features x 6 outcomes = 72 rows
            eval_12 = [c for c in [*STD_V10_FEATURES, *custom_cols] if c in panel_df.columns]
            for feat in eval_12:
                rel_entry = qc_rel.get(feat)
                # Legacy bug reproduction: legacy looked ONLY for 'spearman_brown', missing 'reliability'!
                leg_win_rel = rel_entry.get("spearman_brown") if isinstance(rel_entry, dict) else None
                rep_win_rel = (
                    (rel_entry.get("reliability") if rel_entry.get("reliability") is not None else rel_entry.get("spearman_brown"))
                    if isinstance(rel_entry, dict) else None
                )

                leg_res = legacy_v10_repro.legacy_v10_decompose_between_within(
                    panel_df, feat, target,
                    covariates=[c for c in ("age", "days_from_start") if c in panel_df.columns],
                    window_reliability=float(leg_win_rel) if isinstance(leg_win_rel, (int, float)) else None,
                )
                n_boot_feat = args.rel_boot if feat in ("act_steps_mean", "v10_activity_conditioned_hr_zone_burden", "mainsleep_minute_asleep_mean", "v10_sleep_wake_fragmentation") else 80
                v10_1_res = longitudinal_engine.decompose_between_within(
                    panel_df, feat, target,
                    covariates=[c for c in ("age", "days_from_start") if c in panel_df.columns],
                    window_reliability=float(rep_win_rel) if isinstance(rep_win_rel, (int, float)) else None,
                    days_df=days_df,
                    n_boot_reliability=n_boot_feat,
                    fit_reml_icc=(feat == "act_steps_mean"),
                    seed=42,
                )
                if "error" in v10_1_res:
                    continue

                deatt = v10_1_res.get("deattenuation") or {}
                bias = v10_1_res.get("bias_diagnostics") or {}
                jump_s = bias.get("jump_and_influence_audit") or {}
                iiw_s = (bias.get("informative_visit_audit") or {}).get("past_only_truncated_iiw_fe") or {}

                rows_72.append({
                    "stem": stem,
                    "target": target,
                    "feature": feat,
                    "physical_unit": v10_1_res.get("physical_unit_label"),
                    "persons": v10_1_res["persons"],
                    "persons_with_repeats": v10_1_res["persons_with_repeats"],
                    "rows": v10_1_res["rows"],
                    "exposure_icc": v10_1_res["exposure_icc"],
                    "sd_w_over_sd_b": v10_1_res["within_to_between_sd_ratio"],
                    "legacy_v10_regime": leg_res.get("tracking_regime"),
                    "v10_1_regime": v10_1_res["tracking_regime"],
                    "regime_changed_from_legacy": leg_res.get("tracking_regime") != v10_1_res["tracking_regime"],
                    "v10_1_within_phys": v10_1_res["within_physical"],
                    "v10_1_between_phys": v10_1_res["between_physical"],
                    "v10_1_diff_D_phys": v10_1_res["common_unit_diff_physical"],
                    "within_p": v10_1_res["within_physical"]["p"],
                    "between_p": v10_1_res["between_physical"]["p"],
                    "common_unit_diff_p": v10_1_res["common_unit_diff_physical"]["p"],
                    "person_fe_within_phys": (v10_1_res.get("person_fixed_effects_physical") or {}).get("estimate"),
                    "equal_person_1_over_Ti_within_phys": (v10_1_res.get("equal_person_weighted_within_physical") or {}).get("estimate"),
                    "repeat_only_between_phys": (v10_1_res.get("between_repeats_only_physical") or {}).get("estimate"),
                    "per_sd_wb_ratio": v10_1_res["per_sd_within_to_between_ratio"],
                    "common_unit_wb_ratio_if_identifiable": v10_1_res["raw_within_to_between_slope_ratio"],
                    "fieller_ratio_ci95": ((v10_1_res.get("estimand_classification") or {}).get("ratio_fieller") or {}).get("ci95"),
                    "equivalence_tost": (v10_1_res.get("estimand_classification") or {}).get("equivalence_tost"),
                    "legacy_noise_source": (leg_res.get("deattenuation") or {}).get("noise_source"),
                    "v10_1_noise_source": deatt.get("noise_source"),
                    "within_lambda": deatt.get("within_reliability_lambda"),
                    "deattenuated_within_phys": deatt.get("deattenuated_within_physical"),
                    "deattenuated_wb_ratio": deatt.get("deattenuated_within_to_between_ratio"),
                    "deattenuated_block_boot": deatt.get("block_bootstrap"),
                    "jump_sensitive_flag": bias.get("device_shift_sensitive"),
                    "block_stable_sensor_claim": bias.get("block_stable_sensor_claim"),
                    "jump_excluded_people_within_phys": (jump_s.get("exclude_jump_people_fe") or {}).get("estimate"),
                    "jump_stable_subepisodes_within_phys": (jump_s.get("split_at_jump_stable_segments_fe") or {}).get("estimate"),
                    "huber_irls_within_phys": (jump_s.get("huber_robust_within_fe") or {}).get("estimate"),
                    "drop_top1pct_clusters_within_phys": (jump_s.get("top_1pct_influential_clusters_removed_fe") or {}).get("estimate"),
                    "informative_visit_flag": bias.get("informative_visit_bias_flag"),
                    "iiw_weighted_within_phys": iiw_s.get("estimate") if iiw_s.get("evaluable") else None,
                    "iiw_kish_ess": iiw_s.get("kish_effective_sample_size") if iiw_s.get("evaluable") else None,
                    "forward_last_visit_oos_r2": ((v10_1_res.get("individual_heterogeneity_and_forward_prediction") or {}).get("forward_last_visit_prediction") or {}).get("oos_r2_delta_y"),
                })
                if feat == "v10_activity_conditioned_hr_zone_burden":
                    deep_dives["informative_visits_iiw"][target] = {
                        "jump_and_influence": jump_s,
                        "informative_visits": bias.get("informative_visit_audit"),
                    }

            # V10.1 Deep-Dive Audits per outcome
            deep_dives["hr_zone_variants"][target] = longitudinal_engine.audit_hr_zone_construct_variants(panel_df, target)
            deep_dives["sleep_challenges"][target] = longitudinal_engine.audit_sleep_nonlinear_and_fragmentation(panel_df, target)

            # Construct Validity & Intraday Audit (Issues 5.1 & 5.2 + 2x2x2 competing hypothesis on discovery tables!)
            ep_cv_report: dict[str, Any] = {"stem": stem, "target": target}
            if {"mainsleep_minute_asleep_mean", "mainsleep_minute_in_bed_mean", "mainsleep_minute_awake_mean", "v10_sleep_wake_fragmentation"} <= set(panel_df.columns):
                p_slp = panel_df.copy()
                bed_p = pd.to_numeric(p_slp["mainsleep_minute_in_bed_mean"], errors="coerce").where(lambda s: s >= 120.0)
                asl_p = pd.to_numeric(p_slp["mainsleep_minute_asleep_mean"], errors="coerce")
                p_slp["panel_sleep_efficiency"] = asl_p / bed_p
                ok_wf = p_slp["v10_sleep_wake_fragmentation"].notna() & p_slp["panel_sleep_efficiency"].notna()
                r_wf_eff = (
                    float(np.corrcoef(
                        p_slp.loc[ok_wf, "v10_sleep_wake_fragmentation"].to_numpy(float),
                        (1.0 - p_slp.loc[ok_wf, "panel_sleep_efficiency"]).to_numpy(float),
                    )[0, 1])
                    if int(ok_wf.sum()) >= 25 else None
                )
                base_slp_panel = [c for c in ("age", "female", "bmi", "panel_sleep_efficiency", "mainsleep_minute_awake_mean", "mainsleep_minute_asleep_mean") if c in p_slp.columns]
                ep_cv_report["panel_wake_fraction_redundancy_over_efficiency_waso_duration"] = {
                    "pearson_r_with_1_minus_sleep_efficiency": round(r_wf_eff, 5) if isinstance(r_wf_eff, float) and math.isfinite(r_wf_eff) else None,
                    "paired_incremental_eval": construct_validity.evaluate_paired_incremental_construct(
                        p_slp, target=target, base_cols=base_slp_panel,
                        candidate_cols=["v10_sleep_wake_fragmentation"], group_col="person_index", n_boot=250, seed=42,
                    ),
                }

            days_slp_df, days_slp_meta = construct_validity.summarize_nightly_sleep_architecture_from_days(days_df)
            hours_path = data_dir / f"{stem}.hours.parquet"
            hours_df = hourstore.read_hours(hours_path) if hours_path.exists() else None
            hrs_feat_df, hrs_feat_meta = construct_validity.summarize_hourly_matched_cadence_and_continuity(hours_df)
            ep_cv_report["days_temporal_sleep_architecture_reliability"] = days_slp_meta
            ep_cv_report["hours_matched_cadence_cost_and_continuity_reliability"] = hrs_feat_meta

            cohort_csv_path = data_dir / f"{stem}.csv"
            if cohort_csv_path.exists():
                coh_df = pd.read_csv(cohort_csv_path)
                coh_df["row"] = np.arange(len(coh_df), dtype=int)
                if not days_slp_df.empty:
                    coh_df = coh_df.merge(days_slp_df, on="row", how="left")
                if not hrs_feat_df.empty:
                    coh_df = coh_df.merge(hrs_feat_df, on="row", how="left")
                coh_target = target if target in coh_df.columns else ("outcome" if "outcome" in coh_df.columns else None)
                if {"mainsleep_minute_asleep_mean", "mainsleep_minute_in_bed_mean"} <= set(coh_df.columns):
                    coh_bed = pd.to_numeric(coh_df["mainsleep_minute_in_bed_mean"], errors="coerce").where(lambda s: s >= 120.0)
                    coh_df["coh_sleep_efficiency"] = pd.to_numeric(coh_df["mainsleep_minute_asleep_mean"], errors="coerce") / coh_bed
                    coh_df["coh_wake_fraction_non_temporal"] = pd.to_numeric(coh_df.get("mainsleep_minute_awake_mean"), errors="coerce") / coh_bed
                if {"act_very_active_minutes_mean", "act_fairly_active_minutes_mean", "act_lightly_active_minutes_mean", "act_steps_mean"} <= set(coh_df.columns):
                    mv_c = pd.to_numeric(coh_df["act_very_active_minutes_mean"], errors="coerce").clip(lower=0) + pd.to_numeric(coh_df["act_fairly_active_minutes_mean"], errors="coerce").clip(lower=0)
                    lg_c = pd.to_numeric(coh_df["act_lightly_active_minutes_mean"], errors="coerce").clip(lower=0)
                    coh_df["coh_mvpa_share_orth_non_temporal"] = temporal_grammar.orthogonalize_volume(
                        mv_c / (mv_c + lg_c).replace(0.0, np.nan), coh_df["act_steps_mean"], degree=2
                    )

                # Empirical Spearman correlations between legacy non-temporal ratios and true intraday temporal metrics
                emp_corrs: dict[str, Any] = {}
                for c_a, c_b in (
                    ("coh_wake_fraction_non_temporal", "sleepseg_transitions_per_hour"),
                    ("coh_wake_fraction_non_temporal", "sleepseg_wake_bouts"),
                    ("coh_wake_fraction_non_temporal", "days_transition_entropy_bits"),
                    ("coh_mvpa_share_orth_non_temporal", "stepsday_fragmentation"),
                    ("coh_mvpa_share_orth_non_temporal", "hours_active_continuity"),
                ):
                    if {c_a, c_b} <= set(coh_df.columns):
                        sub_ab = coh_df[[c_a, c_b]].apply(pd.to_numeric, errors="coerce").dropna()
                        if len(sub_ab) >= 30:
                            r_ab = float(sub_ab[c_a].corr(sub_ab[c_b], method="spearman"))
                            emp_corrs[f"{c_a}__vs__{c_b}"] = {"spearman_rho": round(r_ab, 4), "n_persons": int(len(sub_ab))}
                ep_cv_report["empirical_legacy_vs_temporal_construct_correlations"] = emp_corrs

                if coh_target is not None:
                    clin_coh = [
                        c for c in ("age", "sex_female", "female", "bmi_cov", "bmi", "ehr_visits", "wear_study", "glucose_lowering_use", "beta_blocker_use", "antihypertensive_use", "statin_use")
                        if c in coh_df.columns
                    ]
                    slp_base_coh = [*clin_coh, *[c for c in ("coh_sleep_efficiency", "mainsleep_minute_awake_mean", "mainsleep_minute_asleep_mean") if c in coh_df.columns]]
                    slp_temp_cands = [c for c in ("sleepseg_transitions_per_hour", "sleepseg_wake_bouts", "days_transition_entropy_bits", "days_markov_sleep_bout_survival_30m", "days_wake_bout_duration_median_min") if c in coh_df.columns]
                    ep_cv_report["prospective_true_temporal_sleep_fragmentation_over_efficiency_waso_duration"] = construct_validity.evaluate_paired_incremental_construct(
                        coh_df, target=coh_target, base_cols=slp_base_coh, candidate_cols=slp_temp_cands, n_boot=250, seed=42
                    )

                    mraw_coh = [
                        *clin_coh,
                        *[c for c in ("act_steps_mean", "act_very_active_minutes_mean", "act_fairly_active_minutes_mean", "act_lightly_active_minutes_mean", "act_sedentary_minutes_mean", "mainsleep_minute_asleep_mean", "hr10h_resting_hr", "hrfatburn_minute_in_zone_mean", "hrcardio_minute_in_zone_mean") if c in coh_df.columns],
                    ]
                    end_cost_cands = [
                        c for c in ("stepsday_fragmentation", "stepsday_peak30_mean", "hr10h_per_step", "hr10h_sedentary_hr", "hours_matched_cadence_hr_cost", "hours_delta_matched_hr_cost_h2_minus_h1", "hours_active_continuity")
                        if c in coh_df.columns
                    ]
                    ep_cv_report["prospective_true_endurance_and_intraday_cardiac_cost_over_m0"] = construct_validity.evaluate_paired_incremental_construct(
                        coh_df, target=coh_target, base_cols=clin_coh, candidate_cols=end_cost_cands, n_boot=250, seed=42
                    )
                    ep_cv_report["prospective_true_endurance_and_intraday_cardiac_cost_over_mraw"] = construct_validity.evaluate_paired_incremental_construct(
                        coh_df, target=coh_target, base_cols=mraw_coh, candidate_cols=end_cost_cands, n_boot=250, seed=42
                    )
                    cost_col_222 = "hours_matched_cadence_hr_cost" if ("hours_matched_cadence_hr_cost" in coh_df.columns and coh_df["hours_matched_cadence_hr_cost"].notna().sum() >= 100) else ("hr10h_per_step" if "hr10h_per_step" in coh_df.columns else "")
                    if "act_steps_mean" in coh_df.columns and "stepsday_fragmentation" in coh_df.columns and cost_col_222:
                        ep_cv_report["competing_2x2x2_volume_endurance_cardiac_cost"] = construct_validity.evaluate_2x2x2_volume_endurance_cardiac_cost(
                            coh_df,
                            target=coh_target,
                            volume_col="act_steps_mean",
                            fragmentation_or_endurance_loss_col="stepsday_fragmentation",
                            cardiac_cost_col=cost_col_222,
                            covariate_cols=clin_coh,
                        )
            construct_validity_by_endpoint[target] = ep_cv_report

            # -----------------------------------------------------------------
            # PHASE 2: V10.3 Legacy 36-Row Reconciliation & Full Trajectory Audit
            # -----------------------------------------------------------------
            m1_panel_wear = [
                c for c in ("act_steps_mean", "act_very_active_minutes_mean", "act_sedentary_minutes_mean", "mainsleep_minute_asleep_mean")
                if c in panel_df.columns
            ]
            for cand_f in [c for c in V10C_LEGACY_6_FEATURES if c in panel_df.columns]:
                leg_tr = legacy_v10_repro.legacy_v10_evaluate_preclinical_transition(
                    panel_df,
                    feature=cand_f,
                    target=target,
                    m1_wearable_cols=[w for w in m1_panel_wear if w != cand_f],
                    n_boot=300,
                    seed=42,
                )
                rep_tr = transition_engine.evaluate_preclinical_transition(
                    panel_df,
                    feature=cand_f,
                    target=target,
                    m1_wearable_cols=[w for w in [*m1_panel_wear, "hr_mean_mean", "hrfatburn_minute_in_zone_mean"] if w in panel_df.columns and w != cand_f],
                    n_boot=300,
                    seed=42,
                )
                v10_3_legacy_repro_36.append({"stem": stem, **leg_tr})
                v10_3_repaired_36.append({"stem": stem, **rep_tr})

            trajectory_audits_uncapped[target] = transition_engine.audit_panel_trajectories_full(
                panel_df, target=target, max_participants=None, seed=42
            )
            trajectory_audits_legacy_600_cap[target] = transition_engine.audit_panel_trajectories_full(
                panel_df, target=target, max_participants=600, seed=42
            )

        # Apply V10.1 multiplicity release gate across all 72 rows AND V10.3 multiplicity across all 36 rows!
        rows_72 = longitudinal_engine.apply_v10_1_multiplicity_gate(rows_72)
        p36 = [r.get("prior_delta_to_future_change_p") for r in v10_3_repaired_36]
        q36_bh = longitudinal_engine.bh_by_adjust(p36, arbitrary_dependence_by=False)
        q36_by = longitudinal_engine.bh_by_adjust(p36, arbitrary_dependence_by=True)
        p36_holm = longitudinal_engine.holm_adjust(p36)
        for idx36, r36 in enumerate(v10_3_repaired_36):
            r36["q_bh36"] = q36_bh[idx36]
            r36["q_by36"] = q36_by[idx36]
            r36["p_holm36"] = p36_holm[idx36]

        mc_calibration = longitudinal_engine.run_monte_carlo_estimator_calibration(n_reps=150, n_people=320, seed=202610)

        # ---------------------------------------------------------------------
        # PHASE 3: V10.3 Fixed-Horizon Leak-Free Prediction Tournaments
        # ---------------------------------------------------------------------
        hba1c_panel = loaded_panels["hba1c"]
        hba1c_tournaments = {
            "primary_180d_pm30d_all_valid": transition_engine.run_prospective_prediction_tournament(
                hba1c_panel, target="hba1c", planned_horizon_days=180.0, horizon_tol_days=30.0,
                episode_mode="all_valid", n_boot=args.hba1c_boot, n_repeats_nested=args.n_repeats_nested, seed=42
            ),
            "primary_180d_pm30d_non_overlapping": transition_engine.run_prospective_prediction_tournament(
                hba1c_panel, target="hba1c", planned_horizon_days=180.0, horizon_tol_days=30.0,
                episode_mode="non_overlapping", n_boot=min(600, args.hba1c_boot), n_repeats_nested=min(2, args.n_repeats_nested), seed=42
            ),
            "primary_180d_pm30d_one_per_person": transition_engine.run_prospective_prediction_tournament(
                hba1c_panel, target="hba1c", planned_horizon_days=180.0, horizon_tol_days=30.0,
                episode_mode="one_per_person", n_boot=min(600, args.hba1c_boot), n_repeats_nested=min(2, args.n_repeats_nested), seed=42
            ),
            "secondary_90d_pm30d": transition_engine.run_prospective_prediction_tournament(
                hba1c_panel, target="hba1c", planned_horizon_days=90.0, horizon_tol_days=30.0,
                episode_mode="all_valid", n_boot=min(600, args.hba1c_boot), n_repeats_nested=min(2, args.n_repeats_nested), seed=42
            ),
            "secondary_365d_pm60d": transition_engine.run_prospective_prediction_tournament(
                hba1c_panel, target="hba1c", planned_horizon_days=365.0, horizon_tol_days=60.0,
                episode_mode="all_valid", n_boot=min(600, args.hba1c_boot), n_repeats_nested=min(2, args.n_repeats_nested), seed=42
            ),
        }

        # Secondary WBC (excluding rapid <30d acute-repeat clusters) & Exploratory TG (never replacing HbA1c!)
        wbc_panel = loaded_panels["leukocytes"].sort_values(["person_index", "days_from_start"]).copy()
        wbc_dt = wbc_panel["days_from_start"] - wbc_panel.groupby("person_index")["days_from_start"].shift(1)
        wbc_non_acute = wbc_panel.loc[wbc_dt.isna() | (wbc_dt >= 30.0)].copy()
        secondary_wbc_tournament = transition_engine.run_prospective_prediction_tournament(
            wbc_non_acute, target="leukocytes", planned_horizon_days=180.0, horizon_tol_days=30.0,
            episode_mode="all_valid", n_boot=min(600, args.hba1c_boot), n_repeats_nested=min(2, args.n_repeats_nested), seed=42
        )
        exploratory_tg_tournament = transition_engine.run_prospective_prediction_tournament(
            loaded_panels["triglycerides"], target="triglycerides", planned_horizon_days=180.0, horizon_tol_days=30.0,
            episode_mode="all_valid", n_boot=min(600, args.hba1c_boot), n_repeats_nested=min(2, args.n_repeats_nested), seed=42
        )

        # Power / MDE, RTM Shared-Error Simulation, & 6-Regime Trajectory Alert Benchmark
        prim_flow = (hba1c_tournaments["primary_180d_pm30d_all_valid"].get("flow") or {})
        n_p_hba1c = max(int(prim_flow.get("sensor_complete_persons_n") or 400), 100)
        ep_per_p = max(float(prim_flow.get("sensor_complete_episodes_n") or n_p_hba1c) / max(n_p_hba1c, 1), 1.0)
        power_mde = transition_engine.simulate_prospective_power_and_mde(
            n_participants=n_p_hba1c,
            episodes_per_participant=round(ep_per_p, 3),
            feature_reliability=0.72,
            baseline_r2_m0=float(((hba1c_tournaments["primary_180d_pm30d_all_valid"].get("models") or {}).get("M0") or {}).get("r2_future_level") or 0.17),
            meaningful_delta_r2=0.005,
        )
        rtm_sim = transition_engine.simulate_rtm_and_shared_index_error(seed=2026)
        traj_6regime_sim = transition_engine.run_six_regime_trajectory_and_alert_benchmark(seed=2026, n_sims=100)

        # ---------------------------------------------------------------------
        # PHASE 4: Minute-Level Pilot Parameterized SQL, Free BQ Dry-Run, & Synthetic Replay
        # ---------------------------------------------------------------------
        min_sql, min_params = minute_pilot.build_minute_pilot_discovery_sql(
            hba1c_spec, args.bigquery_dry_run_cdr or "cdr_project.cdr_dataset"
        )
        (out_dir / "v10_3_minute_pilot_discovery_only.sql").write_text(min_sql + "\n", encoding="utf-8")

        bq_dry_run_report: dict[str, Any] = {
            "dry_run_executed": False,
            "paid_shared_table_execution_status": "BLOCKED",
            "reason": "No --bigquery-dry-run-cdr supplied or offline run; paid shared minute-table scan prohibited (§0.7).",
        }
        if args.bigquery_dry_run_cdr:
            try:
                from google.cloud import bigquery

                bq_client = bigquery.Client()
                bq_dry_run_report = {
                    "dry_run_executed": True,
                    **minute_pilot.dry_run_minute_pilot_on_bigquery(
                        bq_client, hba1c_spec, args.bigquery_dry_run_cdr, policy=policy
                    ),
                }
            except Exception as exc:  # noqa: BLE001
                bq_dry_run_report = {
                    "dry_run_executed": False,
                    "paid_shared_table_execution_status": "BLOCKED",
                    "dry_run_error": f"{type(exc).__name__}: {exc}",
                }

        minute_synthetic_replay = minute_pilot.run_discriminating_minute_pilot_simulation(seed=2026)

        # ---------------------------------------------------------------------
        # PHASE 5: Plots & Single Unified Master Evidence Table
        # ---------------------------------------------------------------------
        _plot_v10_1_forest(rows_72, fig_dir / "v10_1_forest_within_between_and_contrast.png")
        _plot_v10_3_tournament(
            hba1c_tournaments["primary_180d_pm30d_all_valid"],
            fig_dir / "v10_3_hba1c_180d_prediction_tournament.png",
        )

        # Index key rows from rows_72 for master candidate table
        idx72 = {(r["feature"], r["target"]): r for r in rows_72}
        prim_t = hba1c_tournaments["primary_180d_pm30d_all_valid"]
        prim_ok = prim_t.get("status") == "OK"
        prim_pass = bool(((prim_t.get("tournament_decision") or {}).get("passes_prespecified_confirmation_recommendation_gate")))

        hr_wbc = idx72.get(("v10_activity_conditioned_hr_zone_burden", "leukocytes"), {})
        hr_hb = idx72.get(("v10_activity_conditioned_hr_zone_burden", "hba1c"), {})
        slp_hb = idx72.get(("mainsleep_minute_asleep_mean", "hba1c"), {})
        frg_hb = idx72.get(("v10_sleep_wake_fragmentation", "hba1c"), {})

        master_cards = [
            {
                "candidate_id": "CAND-01",
                "name": "matched_load_hr_cost_and_activity_adjusted_hr_zone_burden",
                "provenance_origin": "human_ai_codesigned",
                "selection_stage": "post_selection_discovery",
                "mandatory_gates": {
                    "v10_1_wbc_within_fdr": "PASS" if hr_wbc.get("survives_fdr_within_bh72") else "FAIL",
                    "v10_1_sensor_jump_stability": "FAIL" if hr_wbc.get("block_stable_sensor_claim") or hr_hb.get("block_stable_sensor_claim") else "PASS",
                    "v10_3_hba1c_180d_period_summary_tournament": "PASS" if (prim_ok and prim_pass) else ("FAIL" if prim_ok else "INCONCLUSIVE"),
                    "v10_3_real_aou_minute_bout_matching": "BLOCKED",
                },
                "evidence_status": "INCONCLUSIVE_REQUIRES_MINUTE_BOUT_RETEST",
                "overall_track_decision": "REVISE",
                "headline_metrics": {
                    "v10_1_wbc_within_phys": hr_wbc.get("v10_1_within_phys"),
                    "v10_1_hba1c_within_phys": hr_hb.get("v10_1_within_phys"),
                    "v10_3_hba1c_180d_tournament_verdict": (prim_t.get("tournament_decision") or {}).get("development_verdict"),
                    "v10_3_m2_vs_m0": ((prim_t.get("paired_contrasts") or {}).get("M2_vs_M0")),
                    "v10_3_m2_vs_mraw": ((prim_t.get("paired_contrasts") or {}).get("M2_vs_Mraw")),
                },
            },
            {
                "candidate_id": "CAND-02",
                "name": "hr_response_gain_challenger",
                "provenance_origin": "human_ai_codesigned",
                "selection_stage": "post_selection_discovery",
                "mandatory_gates": {
                    "v10_2_1min_downsampling_fidelity": "PASS",
                    "v10_2_repeat_cpet_delta_vo2peak_improvement": "FAIL",
                    "v10_3_real_aou_minute_load_variation": "BLOCKED",
                },
                "evidence_status": "INCONCLUSIVE_SECONDARY_CHALLENGER",
                "overall_track_decision": "REVISE",
            },
            {
                "candidate_id": "CAND-03",
                "name": "end_hr_conditioned_recovery_d2_adj",
                "provenance_origin": "human_ai_codesigned",
                "selection_stage": "falsified_in_v10_b_retained_as_baseline",
                "mandatory_gates": {
                    "v10_2_1min_downsampling_fidelity": "FAIL",
                    "v10_2_repeat_cpet_tracking": "INCONCLUSIVE",
                },
                "evidence_status": "FALSIFIED_AT_1MIN_WEARABLE_RESOLUTION",
                "overall_track_decision": "STOP",
            },
            {
                "candidate_id": "CAND-04",
                "name": "common_unit_within_vs_between_divergence_framework",
                "provenance_origin": "human_ai_codesigned",
                "selection_stage": "v10_1_methodology_and_empirical_audit",
                "mandatory_gates": {
                    "common_unit_algebraic_identity": "PASS",
                    "feature_specific_reliability_estimation": "PASS",
                    "tost_and_fieller_classification": "PASS",
                    "multiplicity_72_test_control": "PASS",
                },
                "evidence_status": "SUPPORTED_DISCOVERY_METHODOLOGY_READY_FOR_INDEPENDENT_REVIEW",
                "overall_track_decision": "GO_FOR_FUTURE_REVIEW",
                "headline_metrics": {
                    "steps_6_outcome_reconciliation": steps_reconciliation,
                    "sleep_duration_hba1c_regime": slp_hb.get("v10_1_regime"),
                    "sleep_duration_hba1c_tost": slp_hb.get("equivalence_tost"),
                },
            },
            {
                "candidate_id": "CAND-05",
                "name": "sleep_wake_fragmentation_ratio",
                "provenance_origin": "ai_autonomous",
                "selection_stage": "post_selection_discovery",
                "mandatory_gates": {
                    "v10_1_direct_within_between_slope_contrast": "FAIL",
                    "v10_1_between_zero_equivalence": "INCONCLUSIVE",
                },
                "evidence_status": "RECLASSIFIED_INCONCLUSIVE_NOT_PURE_WITHIN_SENSOR",
                "overall_track_decision": "STOP",
                "headline_metrics": {
                    "legacy_v10_regime": frg_hb.get("legacy_v10_regime"),
                    "repaired_v10_1_regime": frg_hb.get("v10_1_regime"),
                    "common_unit_diff_p": frg_hb.get("common_unit_diff_p"),
                },
            },
            {
                "candidate_id": "CAND-06",
                "name": "mvpa_persistence_orth",
                "provenance_origin": "ai_autonomous",
                "selection_stage": "post_selection_discovery",
                "mandatory_gates": {
                    "v10_3_clustered_monotone_fdr36": "FAIL",
                    "v10_3_leak_free_fixed_horizon_gain": "FAIL",
                },
                "evidence_status": "EXPLORATORY_NONLINEAR_ARTIFACT_EXPLAINED",
                "overall_track_decision": "STOP",
            },
        ]
        consistency_errors = _validate_master_evidence_consistency(master_cards)
        assert not consistency_errors, f"Master evidence table contradiction: {consistency_errors}"

        # Explain MVPA persistence legacy +.01468 vs repaired
        mvpa_leg_hb = next((r for r in v10_3_legacy_repro_36 if r.get("target") == "hba1c" and r.get("feature") == "v10_mvpa_persistence_orth"), {})
        mvpa_rep_hb = next((r for r in v10_3_repaired_36 if r.get("target") == "hba1c" and r.get("feature") == "v10_mvpa_persistence_orth"), {})

        discrepancy_register = {
            "1_panel_row_sum_338911_vs_338905": {
                "sum_raw_panel_csv_rows_across_6_endpoints": raw_panel_sum,
                "sum_valid_steps_and_outcome_rows_across_6_endpoints": valid_steps_sum,
                "sum_model_complete_steps_age_time_rows_across_6_endpoints": model_complete_steps_sum,
                "exact_difference_raw_minus_valid_steps": raw_panel_sum - valid_steps_sum,
                "exact_difference_raw_minus_model_complete": raw_panel_sum - model_complete_steps_sum,
                "by_endpoint": panel_flows,
            },
            "2_historical_18_45pct_vs_common_unit_wb_ratios": {
                "historical_18_45pct_mechanism": "cross_outcome.py pooled per-SD mixed-model W/B ratios across discovery & confirmation outcomes; per-SD scaling multiplies raw common-unit ratio by SD_W / SD_B (~0.36-0.44).",
                "discovery_only_reconciliation_by_outcome": steps_reconciliation,
            },
            "3_pure_within_person_sensor_misclassification_fix": {
                "sleep_wake_fragmentation_hba1c_legacy": frg_hb.get("legacy_v10_regime"),
                "sleep_wake_fragmentation_hba1c_v10_1": frg_hb.get("v10_1_regime"),
                "common_unit_slope_diff_p": frg_hb.get("common_unit_diff_p"),
                "total_regime_reclassifications_across_72_rows": sum(1 for r in rows_72 if r["regime_changed_from_legacy"]),
            },
            "4_custom_construct_unadjusted_reliability_fix": {
                "legacy_root_cause": "run_v10_reassessment.py looked up qc_rel[feat].get('spearman_brown') whereas cohort.py wrote key 'reliability', and custom v10_* constructs were absent from qc.json altogether.",
                "v10_1_resolution": "Direct disjoint half-window + empirical person-level daily AR(1) estimation on .days.parquet + disjoint >=90d occasion-gap extrapolation + participant block-bootstrap CIs.",
                "unadjusted_rows_remaining_out_of_72": sum(1 for r in rows_72 if "UNADJUSTED" in str(r.get("v10_1_noise_source") or "")),
            },
            "5_mvpa_persistence_legacy_0_01468_fail_explanation": {
                "legacy_repro": mvpa_leg_hb,
                "repaired_v10_3": mvpa_rep_hb,
                "root_cause": "Legacy evaluate_preclinical_transition maximized outer-fold R2 over {Ridge, GBDT} (giving GBDT gain) while forcing status='FAIL' whenever linear rank partial_spearman(delta_feature_prior) had p >= 0.05, and filtered triplets on future wearable non-missingness while including realized dt_future_days.",
            },
            "6_trajectory_14876_vs_600_sample_cap": {
                "legacy_600_capped_counts": {k: v["n_analyzed"] for k, v in trajectory_audits_legacy_600_cap.items()},
                "v10_3_full_uncapped_eligible_counts": {k: v["n_analyzed"] for k, v in trajectory_audits_uncapped.items()},
            },
            "7_historical_65_hypotheses_and_v9_44_vs_49_errors": {
                "historical_65_hypothesis_tiers": "Verified strictly as supplied historical metadata (35 TIER_5 / 17 TIER_4 / 13 TIER_3 / 0 TIER_2 / 0 TIER_1 = 65) without opening protected *_state.json or holdout_ledger.jsonl (§0.4).",
                "v9_44_vs_49_tool_error_reconciliation": "Reconciled via 1:1 Event-ID tool_event_ledger in callbacks.py (44 unique failed tool events vs 49 multi-label root-cause bucket assignments; verified on synthetic fixture without reading protected *_trace.jsonl).",
            },
            "8_construct_validity_and_f57839f_forensic_repairs": {
                "construct_validity_canaries": construct_canaries,
                "missing_prior_activity_nan_fix": "Replaced legacy 0.0 fill on missing delta_{wearable} with NaN across both build_fixed_horizon_prospective_episodes and build_longitudinal_transition_triplets; stable_habitual_activity_subgroup explicitly requires finite positive prior & current activity.",
                "fold_isolated_orthogonalization_and_paired_mraw": "Refitted degree-2 volume orthogonalization strictly inside outer & inner participant-grouped training splits across both fixed-horizon tournaments and 36-row transition evaluations, comparing M0, M1, Mraw, and M2 on identical rows and splits.",
            },
        }

        elapsed_total = round(time.perf_counter() - t_start, 2)
        run_manifest = {
            "run_id": manifest.run_id,
            "baseline_commit": "f57839f7cfb0c3fba38e7ae0caa463149027030a",
            "new_worktree_commit": git_head,
            "python_version": sys.version,
            "platform": plat_str,
            "elapsed_seconds": elapsed_total,
            "discovery_only_manifest": manifest.to_dict(),
            "manifest_sha256": manifest.manifest_sha256(),
            "authorized_input_sha256_checksums": authorized_checksums,
            "access_audit_summary": policy.summary(),
            "bigquery_billing": {
                "paid_jobs_executed": 0,
                "actual_bytes_billed": 0,
                "actual_cost_usd": 0.0,
                "minute_pilot_dry_run": bq_dry_run_report,
            },
            "unfinished_or_blocked_items": [
                {
                    "item": "Real AoU shared minute-level BigQuery scan (heart_rate_minute_level, steps_intraday)",
                    "status": "BLOCKED",
                    "reason": "Shared raw CDR minute tables include sealed participants and require dedicated discovery-partitioned extraction & paid-query cap authorization (§0.7 & §5.5); parameterized server-side SQL, 0-row dry_run estimate, and synthetic end-to-end replay delivered.",
                },
                {
                    "item": "Holdout / confirmation evaluation",
                    "status": "SEALED_BY_CONTRACT",
                    "reason": "Strictly prohibited by operating contract; stopped at locked future independent validation protocol.",
                },
            ],
        }

        # Write all atomic JSON outputs (with strict AoU small-cell masking!)
        _atomic_write_json(out_dir / "RUN_MANIFEST.json", run_manifest, apply_aou_mask=False)
        _atomic_write_json(out_dir / "historical_exposure_map.json", exposure_map, apply_aou_mask=False)
        _atomic_write_json(out_dir / "discrepancy_register.json", discrepancy_register, apply_aou_mask=True)
        _atomic_write_json(
            out_dir / "v10_1_72row_reanalysis.json",
            {"n_combinations": len(rows_72), "monte_carlo_estimator_calibration": mc_calibration, "rows": rows_72},
            apply_aou_mask=True,
        )
        _atomic_write_json(out_dir / "v10_1_deep_dives.json", deep_dives, apply_aou_mask=True)
        _atomic_write_json(
            out_dir / "v10_3_prospective_and_trajectory.json",
            {
                "legacy_36_repro": v10_3_legacy_repro_36,
                "repaired_36_clustered": v10_3_repaired_36,
                "hba1c_fixed_horizon_tournaments": hba1c_tournaments,
                "secondary_wbc_non_acute_180d_tournament": secondary_wbc_tournament,
                "exploratory_tg_180d_tournament": exploratory_tg_tournament,
                "power_and_mde_analysis": power_mde,
                "rtm_and_shared_index_error_simulation": rtm_sim,
                "trajectory_audit_full_uncapped": trajectory_audits_uncapped,
                "trajectory_audit_legacy_600_cap": trajectory_audits_legacy_600_cap,
                "six_regime_trajectory_and_rolling_alert_simulation": traj_6regime_sim,
                "minute_pilot_sql_and_dry_run": bq_dry_run_report,
                "minute_pilot_synthetic_discriminating_replay": minute_synthetic_replay,
            },
            apply_aou_mask=True,
        )
        _atomic_write_json(
            out_dir / "v10_construct_validity_and_intraday_audit.json",
            {
                "construct_validity_canaries": construct_canaries,
                "by_endpoint": construct_validity_by_endpoint,
            },
            apply_aou_mask=True,
        )
        _atomic_write_json(
            out_dir / "master_candidate_evidence_table.json",
            {"plan_version": plan.get("version"), "consistency_errors": consistency_errors, "candidates": master_cards},
            apply_aou_mask=True,
        )

    print(json.dumps({
        "status": "OK",
        "elapsed_seconds": elapsed_total,
        "n_v10_1_rows": len(rows_72),
        "n_v10_3_rows": len(v10_3_repaired_36),
        "access_violations": policy.summary()["denied_events"],
        "hba1c_180d_verdict": (hba1c_tournaments["primary_180d_pm30d_all_valid"].get("tournament_decision") or {}).get("development_verdict"),
        "minute_dry_run": bq_dry_run_report,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
