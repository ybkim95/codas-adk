#!/usr/bin/env python3
"""Execute CoDaS V10.2 Independent External Physiological Validation under Discovery-Only Firewall (§3.1-§3.4).

Runs:
1. 19-Scenario Mechanistic ODE & Sensor-Artifact Falsification Suite across 5 seeds,
2. PhysioNet Málaga CPET v1.0.1 validation (`992` tests, `857` people, `575,087` breaths, `116` repeat people),
3. CDC NHANES 1999–2004 validation (`14,417` records, extended `BPQ` clinical baseline, single-marker & drop-one
   ablations, Leave-One-Cycle-Out transport, and 6-year MEC survey-weighted PSU-clustered sensitivity),
4. Prospective candidate freeze (`matched_load_hr_cost` working candidate, `hr_response_gain` challenger),
5. Generates publication-grade agreement, error, and ablation plots + JSON/Markdown tables in an isolated output root.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from codas.core import external_physiology as ext_phys, reserve_engine as re_eng
from codas.core.discovery_firewall import DiscoveryInputManifest, DiscoveryOnlyPolicy, enforce_discovery_only


def _plot_v10_2_figures(malaga: dict[str, Any], nhanes: dict[str, Any], out_dir: Path) -> list[str]:
    figs_dir = out_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # Figure 1: Málaga 1-min Repeat-CPET ΔVO2peak Out-of-Fold MAE & R² Comparison + Phase Sensitivity
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    d_cands = malaga["individual_delta_vo2peak_prediction_1min_first_to_last"]["without_baseline_cpet"]
    names = ["No-Change (0)", "Base (Age/Sex/ΔWt/ΔPreHR)"]
    maes = [d_cands["no_change_zero_model"]["mae"], d_cands["base_comparator_model"]["mae"]]
    for k, lbl in (
        ("matched_load_hr_cost", "+ ΔMatched-Load HR Cost"),
        ("hr_at_ref_load", "+ ΔHR at Ref Load"),
        ("hr_response_gain", "+ ΔHR Response Gain"),
        ("end_hr_conditioned_recovery", "+ ΔConditioned D2"),
    ):
        if k in d_cands.get("candidates", {}):
            names.append(lbl)
            maes.append(d_cands["candidates"][k]["mae_ml_kg_min"])
    y_pos = np.arange(len(names))
    axes[0].barh(y_pos, maes, color=["#888888", "#666666", "#1f77b4", "#4c9be8", "#2ca02c", "#d62728"][: len(names)])
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(names, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Out-of-Fold MAE for Individual ΔVO2peak (mL/kg/min)")
    axes[0].set_title("Málaga Repeat CPET (N=116): ΔVO2peak Error")

    ph = malaga["phase_offset_0_59s_and_time_weighted_downsampling"]
    ph_keys = ["hr_response_gain", "hr_at_ref_load", "matched_load_hr_cost", "end_hr_conditioned_recovery"]
    meds = [ph[k]["spearman_rho_median_iqr_min"][0] for k in ph_keys]
    mins = [ph[k]["spearman_rho_median_iqr_min"][3] for k in ph_keys]
    x_p = np.arange(len(ph_keys))
    axes[1].bar(x_p - 0.17, meds, width=0.34, label="Median across 0–59s offsets", color="#1f77b4")
    axes[1].bar(x_p + 0.17, mins, width=0.34, label="Worst-case offset min", color="#ff7f0e")
    axes[1].set_xticks(x_p)
    axes[1].set_xticklabels(["HR Gain", "HR@8km/h", "Matched Cost", "Cond. D2"], fontsize=9)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Spearman ρ (1-min vs Breath-by-Breath)")
    axes[1].set_title("1-Min Time-Weighted Downsampling Fidelity")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    p1 = figs_dir / "v10_2_malaga_repeat_error_and_phase_fidelity.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    saved.append(str(p1))

    # Figure 2: NHANES 1999-2004 Common-Sample Single-Marker Additions & LOCO Transport on Resting DBP
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    sing = nhanes["common_sample_single_marker_additions_dbp"]
    m_order = [
        ("matched_load_hr_cost_6mets", "Matched-Load HR Cost (6 METs)"),
        ("hr_at_6mets_supported", "HR at 6 METs (Supported)"),
        ("hr_response_gain_per_met", "HR Response Gain (bpm/MET)"),
        ("end_hr_conditioned_recovery", "End-HR Conditioned D2"),
        ("post_activity_recovery", "Unadjusted D2 Recovery"),
        ("stage2_hr_raw", "Raw Stage-2 Exercise HR"),
    ]
    labels, ests, err_lo, err_hi = [], [], [], []
    for k, lbl in m_order:
        if k in sing:
            d = sing[k]["delta_r2"]
            ci = sing[k]["delta_r2_psu_ci95"]
            labels.append(lbl)
            ests.append(d)
            err_lo.append(max(0.0, d - ci[0]))
            err_hi.append(max(0.0, ci[1] - d))
    yp = np.arange(len(labels))
    ax.errorbar(ests, yp, xerr=[err_lo, err_hi], fmt="o", color="#1f77b4", ecolor="#333333", capsize=4)
    ax.axvline(0.0, color="#aa0000", linestyle="--", linewidth=1.0)
    ax.set_yticks(yp)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Incremental ΔR² over Extended Clinical Baseline (Age, Sex, BMI, RHR, METs, HTN Hx, BP Meds)")
    ax.set_title("NHANES 1999–2004 Single-Marker Additions on Resting DBP (95% PSU CI)")
    fig.tight_layout()
    p2 = figs_dir / "v10_2_nhanes_single_marker_ablations.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    saved.append(str(p2))
    return saved


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run CoDaS V10.2 External Physiological Validation (Discovery-Only).")
    ap.add_argument("--external-dir", default="/Users/ybkim95/codas_aou/codas-adk/.external_data")
    ap.add_argument("--out", default="/Users/ybkim95/codas_aou/codas_v10_runs/v10_2_external_validation")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    repo_root = Path(__file__).resolve().parents[1]
    ext_dir = Path(args.external_dir).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = DiscoveryInputManifest(
        run_id="v10_2_external_physiology_validation",
        output_root=str(out_dir),
        audit_log_path=str(out_dir / "access_audit.jsonl"),
        approved_public_dirs=(str(ext_dir / "malaga"), str(ext_dir / "nhanes")),
        approved_code_dirs=(str(repo_root / "codas"), str(repo_root / "scripts"), str(repo_root / "protocols")),
        allow_paid_bigquery=False,
    )
    policy = DiscoveryOnlyPolicy(manifest, worker_id="v10_2_runner")

    with enforce_discovery_only(policy):
        sim19 = re_eng.run_extended_19_scenario_simulation_suite()
        malaga = ext_phys.run_malaga_cpet_validation(ext_dir / "malaga")
        nhanes = ext_phys.run_nhanes_1999_2004_validation(ext_dir / "nhanes")
        selection = ext_phys.select_prospective_candidate_from_v10_2(malaga, nhanes, sim19)
        figs = _plot_v10_2_figures(malaga, nhanes, out_dir)

        payload: dict[str, Any] = {
            "schema_version": "v10.2.external_physiology.1",
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "feature_dictionary": re_eng.PHYSIOLOGY_FEATURE_DICTIONARY,
            "simulation_19_scenarios": sim19,
            "malaga_cpet_v1_0_1": malaga,
            "nhanes_1999_2004": nhanes,
            "prospective_candidate_selection": selection,
            "figures": figs,
        }
        out_json = out_dir / "v10_2_external_physiology_results.json"
        tmp_json = out_dir / "v10_2_external_physiology_results.json.tmp"
        tmp_json.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        tmp_json.replace(out_json)

    print(json.dumps({
        "status": "OK",
        "elapsed_seconds": payload["elapsed_seconds"],
        "all_19_simulations_passed": sim19["all_19_passed"],
        "malaga_flow": malaga["cohort_flow"],
        "malaga_legacy_disentanglement": malaga["legacy_v10b_disentanglement"],
        "nhanes_flow": {k: v for k, v in nhanes["cohort_flow"].items() if k != "by_cycle"},
        "nhanes_dbp_evaluations": nhanes["dbp_bundle_evaluations"],
        "prospective_selection": selection,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
