"""Cross-Outcome Discovery Synthesis with Outcome Semantics & Formula-Preserving Construct Keys.

Uncovers pan-disease/pan-biomarker physiological principles on a unified Adverse-Health-Risk axis
(so higher protective HDL + lower triglycerides/HbA1c/WBC + lower incident disease hazard are
recognized as ONE concordant cardiometabolic health principle rather than a false contradiction),
while surfacing genuine directional contradictions (e.g. beta-blocker-confounded resting HR in HF
vs positive risk in CKD/tachycardia) and between-vs-within longitudinal tracking patterns.
Domain-agnostic (zero ``codas.aou`` imports).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from codas.core import outcome_semantics as sem_mod
from codas.core.world_model import construct_key


def synthesize_outcomes(states_by_stem: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Build adverse-risk-aligned cross-outcome effect-size matrix, shared principles, and true conflicts."""
    matrix: dict[str, dict[str, dict[str, Any]]] = {}
    outcome_summary: list[dict[str, Any]] = []
    within_between_atlas: list[dict[str, Any]] = []

    for stem, st in sorted(states_by_stem.items()):
        conf = st.get("confirmation") or {}
        hyps = conf.get("hypotheses") or []
        syn = st.get("synthesized_phenotypes") or []
        is_surv = bool(st.get("survival_time_column") or any("hr_per_sd" in h for h in hyps))
        sem = sem_mod.get_semantics(stem, is_survival=is_surv)

        gen_ge1 = sum(1 for s in syn if int(s.get("generation") or 0) >= 1)
        gen_ge2 = sum(1 for s in syn if int(s.get("generation") or 0) >= 2)
        replicated = [h["feature"] for h in hyps if h.get("replicated")]
        reproduced = [h["feature"] for h in hyps if h.get("reproduced")]
        outcome_summary.append({
            "stem": stem,
            "outcome": sem.outcome_name,
            "axis": sem.clinical_axis,
            "adverse_direction": sem.adverse_direction,
            "tested": len(hyps),
            "replicated": len(replicated),
            "reproduced": len(reproduced),
            "synthesized": len(syn),
            "gen_ge1": gen_ge1,
            "gen_ge2": gen_ge2,
            "va_score": (st.get("verification_audit") or {}).get("score_pct"),
        })

        for h in hyps:
            feat = str(h.get("feature") or "")
            if not feat:
                continue
            ckey = construct_key(feat, h.get("definition"))
            is_hr = "hr_per_sd" in h and h.get("hr_per_sd") is not None
            eff = h.get("hr_per_sd") if is_hr else h.get("rho")
            if not isinstance(eff, (int, float)):
                continue
            raw_sign = 1 if ((eff > 1.0) if is_hr else (eff > 0.0)) else (-1 if ((eff < 1.0) if is_hr else (eff < 0.0)) else 0)
            adverse_sign = sem_mod.align_to_adverse_risk(raw_sign, sem)
            p1 = h.get("p_one_sided")
            p2 = h.get("p")
            adj = h.get("claim_adjudication") or {}
            matrix.setdefault(ckey, {})[stem] = {
                "feature": feat,
                "outcome": sem.outcome_name,
                "axis": sem.clinical_axis,
                "measure": "hr_per_sd" if is_hr else "partial_rho",
                "effect": round(float(eff), 4),
                "ci95": h.get("ci95"),
                "raw_sign": raw_sign,
                "adverse_risk_sign": adverse_sign,
                "p_one_sided": p1,
                "p_two_sided": p2,
                "role": h.get("role"),
                "replicated": bool(h.get("replicated")),
                "reproduced": bool(h.get("reproduced")),
                "robust": bool(h.get("robust")),
                "permitted_claim_tier": adj.get("permitted_claim_tier"),
                "incremental_status": adj.get("incremental_value"),
                "genetic_f": (h.get("genetic") or {}).get("f_statistic"),
                "genetic_ivw": ((h.get("genetic") or {}).get("ivw") or {}).get("estimate"),
            }

            # Collect Between-Person vs Within-Person longitudinal tracking comparisons when panel mixed model ran
            wp = h.get("within_person")
            if isinstance(wp, dict) and isinstance(wp.get("within"), dict) and isinstance(wp.get("between"), dict):
                w_est = wp["within"].get("estimate")
                b_est = wp["between"].get("estimate")
                w_p = wp["within"].get("p")
                b_p = wp["between"].get("p")
                if isinstance(w_est, (int, float)) and isinstance(b_est, (int, float)):
                    per_sd_ratio = round(float(w_est) / float(b_est), 4) if abs(float(b_est)) > 1e-9 else None
                    raw_ratio = wp.get("raw_within_to_between_slope_ratio")
                    deatt = wp.get("deattenuation") or {}
                    deatt_ratio = deatt.get("deattenuated_within_to_between_ratio")
                    diff_raw = (wp.get("common_unit_slope_diff") or {}).get("estimate")
                    diff_p = (wp.get("common_unit_slope_diff") or {}).get("p")
                    within_between_atlas.append({
                        "stem": stem,
                        "outcome": sem.outcome_name,
                        "feature": feat,
                        "construct": ckey,
                        "between_estimate": round(float(b_est), 5),
                        "between_p": b_p,
                        "within_estimate": round(float(w_est), 5),
                        "within_p": w_p,
                        "within_to_between_ratio": per_sd_ratio,
                        "within_to_between_sd_ratio": wp.get("within_to_between_sd_ratio"),
                        "raw_within_to_between_slope_ratio": raw_ratio,
                        "deattenuated_within_to_between_ratio": deatt_ratio,
                        "common_unit_slope_diff": round(float(diff_raw), 6) if isinstance(diff_raw, (int, float)) else None,
                        "common_unit_slope_diff_p": diff_p,
                        "tracking_regime": wp.get("tracking_regime"),
                        "tracks_individual_change": bool(isinstance(w_p, (int, float)) and w_p < 0.05 and (b_est == 0 or (w_est * b_est > 0))),
                    })

    shared_principles: list[dict[str, Any]] = []
    directional_conflicts: list[dict[str, Any]] = []
    specific_signals: list[dict[str, Any]] = []

    for ckey, per_out in sorted(matrix.items()):
        nominal = {
            st: rec for st, rec in per_out.items()
            if (isinstance(rec.get("p_one_sided"), (int, float)) and rec["p_one_sided"] < 0.05)
            or (isinstance(rec.get("p_two_sided"), (int, float)) and rec["p_two_sided"] < 0.05)
        }
        adv_signs = {rec["adverse_risk_sign"] for rec in nominal.values() if rec["adverse_risk_sign"] != 0}
        axes = sorted({rec["axis"] for rec in nominal.values()})
        if len(nominal) >= 2 and len(adv_signs) == 1:
            adv_s = next(iter(adv_signs))
            shared_principles.append({
                "construct": ckey,
                "family": ckey,  # backward-compatible alias
                "adverse_risk_direction": adv_s,
                "clinical_meaning": "Higher exposure -> higher adverse clinical risk" if adv_s > 0 else "Higher exposure -> protective / healthier clinical profile",
                "clinical_axes": axes,
                "outcomes_nominal": sorted(nominal.keys()),
                "outcomes_tested": sorted(per_out.keys()),
                "n_replicated": sum(1 for r in per_out.values() if r["replicated"]),
                "n_reproduced": sum(1 for r in per_out.values() if r["reproduced"]),
            })
        elif len(nominal) >= 2 and len(adv_signs) > 1:
            directional_conflicts.append({
                "construct": ckey,
                "family": ckey,
                "adverse_risk_outcomes": sorted(st for st, r in nominal.items() if r["adverse_risk_sign"] > 0),
                "protective_outcomes": sorted(st for st, r in nominal.items() if r["adverse_risk_sign"] < 0),
                "positive_outcomes": sorted(st for st, r in nominal.items() if r["adverse_risk_sign"] > 0),
                "negative_outcomes": sorted(st for st, r in nominal.items() if r["adverse_risk_sign"] < 0),
                "hypothesis": "True adverse-risk polarity divergence across outcomes (e.g. rate-control/beta-blocker confounding, reverse causation, or organ-specific physiology).",
            })
        elif len(nominal) == 1 and len(per_out) >= 1:
            st_only = next(iter(nominal.keys()))
            specific_signals.append({
                "construct": ckey,
                "family": ckey,
                "outcome": st_only,
                "feature": nominal[st_only]["feature"],
                "effect": nominal[st_only]["effect"],
                "adverse_risk_sign": nominal[st_only]["adverse_risk_sign"],
                "p_one_sided": nominal[st_only]["p_one_sided"],
                "replicated": nominal[st_only]["replicated"],
                "permitted_claim_tier": nominal[st_only].get("permitted_claim_tier"),
            })

    return {
        "n_outcomes": len(states_by_stem),
        "outcome_summary": outcome_summary,
        "effect_matrix": matrix,
        "shared_principles": sorted(shared_principles, key=lambda x: (-len(x["outcomes_nominal"]), x["construct"])),
        "directional_conflicts": directional_conflicts,
        "specific_signals": sorted(specific_signals, key=lambda x: float(x.get("p_one_sided") or 1.0)),
        "within_between_atlas": sorted(within_between_atlas, key=lambda x: float(x.get("within_p") or 1.0)),
    }


def synthesis_markdown(report: dict[str, Any]) -> str:
    """Render a publication-grade Markdown cross-outcome synthesis report aligned on clinical risk polarity."""
    lines = [
        "# CoDaS Cross-Outcome Discovery Synthesis (Outcome-Semantics Aligned)",
        "",
        f"Synthesized across **{report.get('n_outcomes', 0)}** completed outcomes on unified **Adverse-Health-Risk polarity** "
        "(higher protective HDL and lower triglycerides/HbA1c/WBC/incident hazard align consistently as protective).",
        "",
        "## 1. Pan-Disease & Pan-Biomarker Shared Physiological Principles",
    ]
    shared = report.get("shared_principles") or []
    if shared:
        lines += ["| Construct | Unified Clinical Polarity | Clinical Axes | Nominal Outcomes (p<0.05) | Replicated | Reproduced |",
                  "|---|---|---|---|---|---|"]
        for s in shared:
            pol = "↑ Adverse Risk" if s["adverse_risk_direction"] > 0 else "↓ Protective / Healthier"
            lines.append(f"| `{s['construct']}` | {pol} | {', '.join(s['clinical_axes'])} | "
                         f"{', '.join(s['outcomes_nominal'])} | {s['n_replicated']} | {s['n_reproduced']} |")
    else:
        lines.append("_No construct reached nominal consistency across >=2 outcomes yet._")

    lines += ["", "## 2. True Cross-Disease Adverse-Risk Contradictions (Confounding / Organ-Specific Leads)"]
    conflicts = report.get("directional_conflicts") or []
    if conflicts:
        for c in conflicts:
            lines.append(f"- **`{c['construct']}`**: adverse-risk in {', '.join(c['adverse_risk_outcomes'])} vs "
                         f"protective-looking in {', '.join(c['protective_outcomes'])} — {c['hypothesis']}")
    else:
        lines.append("_Zero adverse-risk directional contradictions after OutcomeSemantics alignment._")

    wb = report.get("within_between_atlas") or []
    if wb:
        lines += ["", "## 3. Longitudinal Individual-Health Tracking Atlas (Between-Person vs Within-Person)",
                  "| Outcome | Feature | Between/SD (p) | Within/SD (p) | Per-SD W/B | Raw Common-Unit W/B | De-attenuated W/B | Tracks Individual Change |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in wb[:25]:
            bp = f"{r['between_p']:.3g}" if isinstance(r.get("between_p"), (int, float)) else "-"
            wp = f"{r['within_p']:.3g}" if isinstance(r.get("within_p"), (int, float)) else "-"
            rat = f"{r['within_to_between_ratio']:.3f}" if isinstance(r.get("within_to_between_ratio"), (int, float)) else "-"
            raw_rat = f"{r['raw_within_to_between_slope_ratio']:.3f}" if isinstance(r.get("raw_within_to_between_slope_ratio"), (int, float)) else "-"
            de_rat = f"{r['deattenuated_within_to_between_ratio']:.3f}" if isinstance(r.get("deattenuated_within_to_between_ratio"), (int, float)) else "-"
            lines.append(f"| {r['outcome']} | `{r['feature']}` | {r['between_estimate']} ({bp}) | "
                         f"{r['within_estimate']} ({wp}) | {rat} | {raw_rat} | {de_rat} | {'Yes' if r['tracks_individual_change'] else 'No'} |")

    lines += ["", "## 4. Outcome-Specific Biomarker Signals"]
    spec = report.get("specific_signals") or []
    if spec:
        lines += ["| Outcome | Construct | Feature | Raw Effect | One-Sided p | Replicated | Claim Tier |",
                  "|---|---|---|---|---|---|---|"]
        for s in spec[:20]:
            p_str = f"{s['p_one_sided']:.4g}" if isinstance(s.get("p_one_sided"), (int, float)) else "-"
            lines.append(f"| {s['outcome']} | `{s['construct']}` | `{s['feature']}` | {s['effect']} | "
                         f"{p_str} | {s['replicated']} | {s.get('permitted_claim_tier') or '-'} |")
    else:
        lines.append("_None._")
    return "\n".join(lines) + "\n"


def synthesize_directory(out_dir: Path, prefix: str = "") -> dict[str, Any]:
    """Load all masked ``*_state.json`` files in ``out_dir`` (matching ``prefix`` or ``v7_/v8_/v9_``), synthesize, and write report."""
    states: dict[str, dict[str, Any]] = {}
    pattern = f"{prefix}*_state.json" if prefix else "v*_*_state.json"
    for p in sorted(Path(out_dir).glob(pattern)):
        stem = p.name[: -len("_state.json")]
        try:
            states[stem] = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
    report = synthesize_outcomes(states)
    (Path(out_dir) / "cross_outcome_synthesis.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (Path(out_dir) / "cross_outcome_synthesis.md").write_text(synthesis_markdown(report), encoding="utf-8")
    return report
