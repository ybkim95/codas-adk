#!/usr/bin/env python3
"""CoDaS V10 Non-Destructive Discovery Reassessment (P0 Audit + V10-A + V10-C).

Strict Governance & Holdout Firewall Guarantees:
1. Preserves ALL existing v7_* / v8_* / v9_* files and ``holdout_ledger.jsonl`` untouched (verifies
   ``holdout_ledger.jsonl`` SHA-256 before and after execution and writes ONLY into ``<out>/v10_reassessment/``).
2. Runs V10-A (Between-vs-Within Reassessment & Griliches-Hausman De-attenuation) and V10-C (Prospective
   Preclinical Transition & 3-Model Trajectory Regime Classification) STRICTLY on discovery-share
   ``*.panel.csv`` and ``*.qc.json`` tables — ZERO sealed holdout reads and ZERO BigQuery jobs ($0.00).
3. Enforces All of Us small-cell masking (all counts 1-20 masked via ``mask_small_counts``; zero participant rows).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from codas.aou.privacy import mask_small_counts  # noqa: E402
from codas.core import (  # noqa: E402
    claim_adjudicator,
    longitudinal_engine,
    outcome_semantics,
    provenance,
    temporal_grammar,
    transition_engine,
)


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _attach_period_constructs(panel: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Attach volume-orthogonal and scale-free V10 period constructs to a discovery panel table."""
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

    # Period realization of V10-B Activity-Conditioned Cardiac Cost: elevated HR-zone minutes orthogonalized
    # against physical movement volume (steps + very/fairly/lightly active minutes)!
    if {"hrfatburn_minute_in_zone_mean", "act_steps_mean"} <= set(df.columns):
        hr_zone = pd.to_numeric(df["hrfatburn_minute_in_zone_mean"], errors="coerce").clip(lower=0.0)
        if "hrcardio_minute_in_zone_mean" in df.columns:
            hr_zone = hr_zone + pd.to_numeric(df["hrcardio_minute_in_zone_mean"], errors="coerce").fillna(0.0).clip(lower=0.0)
        vols = [df[c] for c in ("act_steps_mean", "act_very_active_minutes_mean", "act_fairly_active_minutes_mean", "act_lightly_active_minutes_mean") if c in df.columns]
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


def run_reassessment(run_dir: Path) -> dict[str, Any]:
    from codas.core.discovery_firewall import assert_discovery_entrypoint_allowed

    assert_discovery_entrypoint_allowed(
        "scripts.aou.run_v10_reassessment.run_reassessment",
        "Legacy reassessment hashes holdout_ledger.jsonl and reads *_state.json; use run_v10_1_discovery_audit.py instead.",
    )
    # Imports and firewall denials must have no process-wide side effects.
    # Force privacy on before any file I/O, even if a caller set the flag to 0.
    os.environ["CODAS_AOU_MODE"] = "1"
    ledger_path = run_dir / "holdout_ledger.jsonl"
    sha_before = _sha256(ledger_path)

    out_sub = run_dir / "v10_reassessment"
    out_sub.mkdir(parents=True, exist_ok=True)

    # 1. P0: 16-Outcome V10 8-Axis Adjudication & Provenance Backfill (read-only over *_state.json)
    adjudicated_outcomes: dict[str, Any] = {}
    tier_counts: dict[str, int] = {}
    axis_grade_totals: dict[str, dict[str, int]] = {ax: {} for ax in claim_adjudicator.EVIDENCE_AXES}

    for st_path in sorted(run_dir.glob("v*_*_state.json")):
        stem = st_path.name[: -len("_state.json")]
        st = json.loads(st_path.read_text(encoding="utf-8"))
        conf = st.get("confirmation") or {}
        hyps = conf.get("hypotheses") or []
        syn_by_col = {s.get("column"): s for s in (st.get("synthesized_phenotypes") or []) if isinstance(s, dict) and s.get("column")}
        deb_by_feat = {d.get("feature"): d for d in (st.get("candidate_debates") or []) if isinstance(d, dict) and d.get("feature")}
        prov = provenance.backfill_provenance_from_state(st, code_version="v10")

        hyp_cards = []
        for h in hyps:
            feat = str(h.get("feature") or "")
            adj = claim_adjudicator.adjudicate_claim(
                h,
                synthesized_record=syn_by_col.get(feat),
                debate_record=deb_by_feat.get(feat),
            )
            t = adj["permitted_claim_tier"]
            tier_counts[t] = tier_counts.get(t, 0) + 1
            for ax, gr in adj["evidence_matrix"].items():
                axis_grade_totals[ax][gr] = axis_grade_totals[ax].get(gr, 0) + 1
            hyp_cards.append({
                "feature": feat,
                "role": h.get("role"),
                "effect": h.get("hr_per_sd") if "hr_per_sd" in h else h.get("rho"),
                "ci95": h.get("ci95"),
                "p_one_sided": h.get("p_one_sided"),
                "replicated": h.get("replicated"),
                "reproduced": h.get("reproduced"),
                "robust": h.get("robust"),
                "falsification_failed": h.get("falsification_failed"),
                "v9_claim_tier": (h.get("claim_adjudication") or {}).get("permitted_claim_tier"),
                "v10_claim_tier": t,
                "incremental_value": adj["incremental_value"],
                "prediction_delta": adj["incremental_details"].get("prediction_delta"),
                "prediction_delta_ci95": adj["incremental_details"].get("prediction_delta_ci95"),
                "evidence_matrix": adj["evidence_matrix"],
                "unresolved_contradictions": adj["unresolved_contradictions"],
                "origin": ((prov.get("entries") or {}).get(feat) or {}).get("origin", "ai_autonomous"),
            })

        adjudicated_outcomes[stem] = {
            "outcome": outcome_semantics.get_semantics(stem, is_survival=bool(st.get("survival_time_column"))).outcome_name,
            "va_score_pct": (st.get("verification_audit") or {}).get("score_pct"),
            "tool_error_telemetry": st.get("tool_error_telemetry"),
            "provenance_summary": prov.get("summary"),
            "positive_controls": conf.get("positive_controls"),
            "hypotheses": hyp_cards,
        }

    # 2. V10-A & V10-C on Discovery-Share Repeated-Measure Panels ONLY (zero sealed/ access!)
    v10a_rows: list[dict[str, Any]] = []
    v10c_transitions: list[dict[str, Any]] = []
    v10c_trajectories: dict[str, Any] = {}

    std_features = [
        "act_steps_mean",
        "act_steps_sd",
        "act_very_active_minutes_mean",
        "act_sedentary_minutes_mean",
        "hrfatburn_minute_in_zone_mean",
        "hrcardio_minute_in_zone_mean",
        "mainsleep_minute_asleep_mean",
    ]

    for panel_path in sorted(run_dir.glob("v*_*.*panel.csv")):
        if "sealed" in panel_path.parts or "holdout" in panel_path.name:
            continue
        stem = panel_path.name[: -len(".panel.csv")]
        target = stem.split("_", 1)[1]
        panel_raw = pd.read_csv(panel_path)
        if target not in panel_raw.columns or "person_index" not in panel_raw.columns:
            continue

        qc_path = run_dir / f"{stem}.qc.json"
        qc_rel = (json.loads(qc_path.read_text(encoding="utf-8")).get("reliability") or {}) if qc_path.exists() else {}

        panel_df, custom_cols = _attach_period_constructs(panel_raw)
        eval_cols = [c for c in [*std_features, *custom_cols] if c in panel_df.columns]

        for feat in eval_cols:
            rel_entry = qc_rel.get(feat)
            win_rel = rel_entry.get("spearman_brown") if isinstance(rel_entry, dict) else (rel_entry if isinstance(rel_entry, (int, float)) else None)
            res = longitudinal_engine.decompose_between_within(
                panel_df, feat, target,
                covariates=[c for c in ("age", "days_from_start") if c in panel_df.columns],
                window_reliability=float(win_rel) if isinstance(win_rel, (int, float)) else None,
            )
            if "error" in res:
                continue
            deatt = res.get("deattenuation") or {}
            bias = res.get("bias_diagnostics") or {}
            v10a_rows.append({
                "stem": stem,
                "target": target,
                "feature": feat,
                "is_v10_construct": feat.startswith("v10_"),
                "persons": res["persons"],
                "persons_with_repeats": res["persons_with_repeats"],
                "rows": res["rows"],
                "exposure_icc": res["exposure_icc"],
                "sd_w_over_sd_b": res["within_to_between_sd_ratio"],
                "between_per_sd": round(res["between"]["estimate"], 5),
                "between_p": res["between"]["p"],
                "within_per_sd": round(res["within"]["estimate"], 5),
                "within_p": res["within"]["p"],
                "per_sd_wb_ratio": res["per_sd_within_to_between_ratio"],
                "raw_wb_ratio": res["raw_within_to_between_slope_ratio"],
                "common_unit_diff_D": round(res["common_unit_slope_diff"]["estimate"], 6),
                "common_unit_diff_p": res["common_unit_slope_diff"]["p"],
                "within_lambda": deatt.get("within_reliability_lambda"),
                "deattenuated_wb_ratio": deatt.get("deattenuated_within_to_between_ratio"),
                "deattenuated_diff_p": (deatt.get("deattenuated_slope_diff") or {}).get("p"),
                "noise_source": deatt.get("noise_source"),
                "visit_freq_rho": bias.get("visit_frequency_outcome_rho"),
                "informative_visit_flag": bias.get("informative_visit_bias_flag"),
                "device_shift_sensitive": bias.get("device_shift_sensitive"),
                "tracking_regime": res["tracking_regime"],
            })

        # V10-C Prospective Preclinical Transition (earlier -> index Δfeature predicting future index -> future Δtarget)
        m1_panel_wear = [
            c for c in ("act_steps_mean", "act_very_active_minutes_mean", "act_sedentary_minutes_mean",
                        "mainsleep_minute_asleep_mean")
            if c in panel_df.columns
        ]
        for cand_f in [c for c in ("v10_activity_conditioned_hr_zone_burden", "v10_sleep_wake_fragmentation", "v10_allometric_step_disp", "v10_mvpa_persistence_orth", "hrfatburn_minute_in_zone_mean", "act_steps_mean") if c in panel_df.columns]:
            tr_res = transition_engine.evaluate_preclinical_transition(
                panel_df, feature=cand_f, target=target,
                m1_wearable_cols=[w for w in m1_panel_wear if w != cand_f],
                n_boot=300, seed=42,
            )
            v10c_transitions.append({"stem": stem, **tr_res})

        # V10-C 3-Model Trajectory Regime Distribution among participants with >=6 repeated clinical lab visits
        if "days_from_start" in panel_df.columns:
            sub_t = panel_df[["person_index", "days_from_start", target]].apply(pd.to_numeric, errors="coerce").dropna()
            cnts = sub_t.groupby("person_index")[target].transform("size")
            sub6 = sub_t.loc[cnts >= 6]
            uniq_p6 = np.sort(sub6["person_index"].unique())
            if len(uniq_p6) > 600:
                rng_p = np.random.default_rng(42)
                sampled_p6 = set(rng_p.choice(uniq_p6, size=600, replace=False).tolist())
                sub6 = sub6.loc[sub6["person_index"].isin(sampled_p6)]
            regime_counts = {"no_change": 0, "gradual_drift": 0, "changepoint_transition": 0}
            n_eval = 0
            for _, g in sub6.groupby("person_index"):
                mod = transition_engine.compare_trajectory_models(
                    g["days_from_start"].to_numpy(float), g[target].to_numpy(float), min_points=6
                )
                sel = mod.get("selected_model")
                if sel in regime_counts:
                    regime_counts[sel] += 1
                    n_eval += 1
            if n_eval > 0:
                v10c_trajectories[stem] = {
                    "target": target,
                    "n_participants_ge6_visits": n_eval,
                    "regime_fractions": {k: round(v / n_eval, 4) for k, v in regime_counts.items()},
                    "regime_counts": regime_counts,
                }

    sha_after = _sha256(ledger_path)
    assert sha_before == sha_after, "CRITICAL: holdout_ledger.jsonl SHA-256 changed during V10 discovery reassessment!"

    payload = mask_small_counts({
        "holdout_ledger_sha256_unchanged": True,
        "holdout_ledger_sha256": sha_after,
        "n_outcomes_adjudicated": len(adjudicated_outcomes),
        "v10_claim_tier_distribution": tier_counts,
        "v10_eight_axis_grade_totals": axis_grade_totals,
        "outcomes": adjudicated_outcomes,
        "v10a_within_between_reassessment": v10a_rows,
        "v10c_preclinical_transitions": v10c_transitions,
        "v10c_trajectory_regimes": v10c_trajectories,
    })

    out_json = out_sub / "v10_reassessment_summary.json"
    out_json.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Run non-destructive CoDaS V10 discovery reassessment.")
    ap.add_argument("--out", default=".codas_runs/c2025q4r6_v7", help="Existing CoDaS run directory")
    args = ap.parse_args()
    res = run_reassessment(Path(args.out))
    print(json.dumps({
        "holdout_ledger_sha256_unchanged": res["holdout_ledger_sha256_unchanged"],
        "n_outcomes_adjudicated": res["n_outcomes_adjudicated"],
        "v10_claim_tier_distribution": res["v10_claim_tier_distribution"],
        "n_v10a_decompositions": len(res["v10a_within_between_reassessment"]),
        "n_v10c_transitions": len(res["v10c_preclinical_transitions"]),
    }, indent=2))


if __name__ == "__main__":
    main()
