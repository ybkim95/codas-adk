"""Cross-Outcome Discovery Synthesis: uncovers pan-disease physiological principles,
disease-specific biomarker signatures, and cross-disease directional contradictions across
multiple completed masked outcome runs. Domain-agnostic (zero ``codas.aou`` imports)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from codas.core.world_model import semantic_family


def synthesize_outcomes(states_by_stem: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Build cross-outcome effect-size matrix, pan-disease consistency, specificity, and conflicts."""
    matrix: dict[str, dict[str, dict[str, Any]]] = {}
    outcome_summary: list[dict[str, Any]] = []

    for stem, st in sorted(states_by_stem.items()):
        conf = st.get("confirmation") or {}
        hyps = conf.get("hypotheses") or []
        syn = st.get("synthesized_phenotypes") or []
        gen_ge1 = sum(1 for s in syn if int(s.get("generation") or 0) >= 1)
        replicated = [h["feature"] for h in hyps if h.get("replicated")]
        reproduced = [h["feature"] for h in hyps if h.get("reproduced")]
        outcome_summary.append({
            "stem": stem,
            "tested": len(hyps),
            "replicated": len(replicated),
            "reproduced": len(reproduced),
            "synthesized": len(syn),
            "gen_ge1": gen_ge1,
            "va_score": (st.get("verification_audit") or {}).get("score_pct"),
        })
        for h in hyps:
            feat = str(h.get("feature") or "")
            if not feat:
                continue
            fam = semantic_family(feat)
            is_hr = "hr_per_sd" in h and h.get("hr_per_sd") is not None
            eff = h.get("hr_per_sd") if is_hr else h.get("rho")
            if not isinstance(eff, (int, float)):
                continue
            sign = 1 if ((eff > 1.0) if is_hr else (eff > 0.0)) else (-1 if ((eff < 1.0) if is_hr else (eff < 0.0)) else 0)
            p1 = h.get("p_one_sided")
            p2 = h.get("p")
            matrix.setdefault(fam, {})[stem] = {
                "feature": feat,
                "measure": "hr_per_sd" if is_hr else "partial_rho",
                "effect": round(float(eff), 4),
                "ci95": h.get("ci95"),
                "sign": sign,
                "p_one_sided": p1,
                "p_two_sided": p2,
                "role": h.get("role"),
                "replicated": bool(h.get("replicated")),
                "reproduced": bool(h.get("reproduced")),
                "robust": bool(h.get("robust")),
                "genetic_f": (h.get("genetic") or {}).get("f_statistic"),
                "genetic_ivw": ((h.get("genetic") or {}).get("ivw") or {}).get("estimate"),
            }

    shared_principles: list[dict[str, Any]] = []
    directional_conflicts: list[dict[str, Any]] = []
    specific_signals: list[dict[str, Any]] = []

    for fam, per_out in sorted(matrix.items()):
        nominal = {
            st: rec for st, rec in per_out.items()
            if (isinstance(rec.get("p_one_sided"), (int, float)) and rec["p_one_sided"] < 0.05)
            or (isinstance(rec.get("p_two_sided"), (int, float)) and rec["p_two_sided"] < 0.05)
        }
        signs = {rec["sign"] for rec in nominal.values() if rec["sign"] != 0}
        if len(nominal) >= 2 and len(signs) == 1:
            shared_principles.append({
                "family": fam,
                "direction": next(iter(signs)),
                "outcomes_nominal": sorted(nominal.keys()),
                "outcomes_tested": sorted(per_out.keys()),
                "n_replicated": sum(1 for r in per_out.values() if r["replicated"]),
                "n_reproduced": sum(1 for r in per_out.values() if r["reproduced"]),
            })
        elif len(nominal) >= 2 and len(signs) > 1:
            directional_conflicts.append({
                "family": fam,
                "positive_outcomes": sorted(st for st, r in nominal.items() if r["sign"] > 0),
                "negative_outcomes": sorted(st for st, r in nominal.items() if r["sign"] < 0),
                "hypothesis": "Opposite directions across outcomes indicate potential medication/treatment confounding or organ-specific physiology.",
            })
        elif len(nominal) == 1 and len(per_out) >= 1:
            st_only = next(iter(nominal.keys()))
            specific_signals.append({
                "family": fam,
                "outcome": st_only,
                "feature": nominal[st_only]["feature"],
                "effect": nominal[st_only]["effect"],
                "p_one_sided": nominal[st_only]["p_one_sided"],
                "replicated": nominal[st_only]["replicated"],
            })

    return {
        "n_outcomes": len(states_by_stem),
        "outcome_summary": outcome_summary,
        "effect_matrix": matrix,
        "shared_principles": sorted(shared_principles, key=lambda x: -len(x["outcomes_nominal"])),
        "directional_conflicts": directional_conflicts,
        "specific_signals": sorted(specific_signals, key=lambda x: float(x.get("p_one_sided") or 1.0)),
    }


def synthesis_markdown(report: dict[str, Any]) -> str:
    """Render a publication-grade Markdown cross-outcome synthesis report."""
    lines = [
        "# CoDaS Cross-Outcome Discovery Synthesis",
        "",
        f"Synthesized across **{report.get('n_outcomes', 0)}** completed outcomes (strictly masked sealed-holdout aggregates).",
        "",
        "## 1. Pan-Disease Shared Physiological Principles",
    ]
    shared = report.get("shared_principles") or []
    if shared:
        lines += ["| Construct Family | Direction | Nominal Outcomes (p<0.05) | Replicated | Reproduced |",
                  "|---|---|---|---|---|"]
        for s in shared:
            arrow = "↑ risk/level" if s["direction"] > 0 else "↓ protective/lower"
            lines.append(f"| `{s['family']}` | {arrow} | {', '.join(s['outcomes_nominal'])} | "
                         f"{s['n_replicated']} | {s['n_reproduced']} |")
    else:
        lines.append("_No construct family reached nominal consistency across >=2 outcomes yet._")

    lines += ["", "## 2. Cross-Disease Directional Contradictions (Mechanistic / Confounding Leads)"]
    conflicts = report.get("directional_conflicts") or []
    if conflicts:
        for c in conflicts:
            lines.append(f"- **`{c['family']}`**: positive in {', '.join(c['positive_outcomes'])} vs negative in "
                         f"{', '.join(c['negative_outcomes'])} — {c['hypothesis']}")
    else:
        lines.append("_No cross-disease directional contradictions detected._")

    lines += ["", "## 3. Disease-Specific Biomarker Signals"]
    spec = report.get("specific_signals") or []
    if spec:
        lines += ["| Outcome | Construct Family | Feature | Effect | One-Sided p | Replicated |",
                  "|---|---|---|---|---|---|"]
        for s in spec[:15]:
            p_str = f"{s['p_one_sided']:.4g}" if isinstance(s.get("p_one_sided"), (int, float)) else "-"
            lines.append(f"| {s['outcome']} | `{s['family']}` | `{s['feature']}` | {s['effect']} | {p_str} | {s['replicated']} |")
    else:
        lines.append("_None._")
    return "\n".join(lines) + "\n"


def synthesize_directory(out_dir: Path, prefix: str = "v7_") -> dict[str, Any]:
    """Load all masked ``<prefix>*_state.json`` files in ``out_dir``, synthesize, and write report."""
    states: dict[str, dict[str, Any]] = {}
    for p in sorted(Path(out_dir).glob(f"{prefix}*_state.json")):
        stem = p.name[: -len("_state.json")]
        try:
            states[stem] = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
    report = synthesize_outcomes(states)
    (Path(out_dir) / "cross_outcome_synthesis.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (Path(out_dir) / "cross_outcome_synthesis.md").write_text(synthesis_markdown(report), encoding="utf-8")
    return report
