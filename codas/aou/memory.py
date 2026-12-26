"""Structured cross-outcome knowledge memory for All of Us multi-outcome discovery runs.

Persists aggregate, masked methodological knowledge across outcomes in ``codas_knowledge.jsonl``:
* Cohort-wide confounding and artefact lessons (from ``lessons_agent``).
* High-reliability synthesized Python phenotype recipes (name, code, SHA-256, split-half ICC) that can be
  reused or evolved on subsequent outcomes without reinventing from scratch.
* Pleiotropy vs disease-specificity tracking: counts how many distinct outcomes validated each construct,
  helping agents separate non-specific general-health proxies from genuinely disease-specific biomarkers.

Strictly stores aggregate metadata only (never participant rows or small counts 1-20), and respects Phase A
registration blindness to the current outcome.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from codas.aou.privacy import mask_small_counts, mask_small_counts_in_text

KNOWLEDGE_FILE = "codas_knowledge.jsonl"


def knowledge_path(out_dir: str | Path) -> Path:
    return Path(out_dir).expanduser().resolve() / KNOWLEDGE_FILE


def record_outcome(out_dir: str | Path, stem: str, label: str, state: dict[str, Any],
                   confirmation: dict[str, Any] | None = None) -> dict[str, Any]:
    """Append one outcome's masked aggregate knowledge entry to ``codas_knowledge.jsonl``."""
    rounds = state.get("rounds") or []
    passing = (rounds[-1].get("passing_candidates") if rounds else []) or []
    replicated_set = {
        h.get("feature") for h in (confirmation or {}).get("hypotheses") or []
        if h.get("replicated") or h.get("reproduced")
    }
    validated = [
        {"feature": c.get("feature"), "verdict": c.get("verdict"), "replicated": c.get("feature") in replicated_set}
        for c in passing if c.get("feature") and c.get("verdict") == "validated"
    ]
    recipes = [
        {
            "name": s.get("name"),
            "column": s.get("column"),
            "sha256": s.get("sha256"),
            "code": s.get("code"),
            "rationale": mask_small_counts_in_text(str(s.get("rationale") or "")[:240]),
            "reliability_icc": s.get("reliability_icc"),
            "max_wear_rho": s.get("max_wear_rho"),
            "fitness": (s.get("evolution") or {}).get("fitness"),
        }
        for s in state.get("synthesized_phenotypes") or []
        if s.get("code") and s.get("reliability_icc") is not None and float(s["reliability_icc"]) >= 0.4
    ]
    lessons = [
        mask_small_counts_in_text(str(item.get("lesson") if isinstance(item, dict) else item)[:300])
        for item in state.get("lessons") or []
    ]
    entry = mask_small_counts({
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stem": stem,
        "label": label,
        "validated": validated,
        "negative_history": [
            {"feature": h["feature"], "status": h["status"]}
            for h in state.get("working_hypotheses") or []
            if h.get("feature") and h.get("status") in ("CHALLENGED", "FALSIFIED", "CONCEDED")
        ],
        "recipes": recipes,
        "lessons": [l for l in lessons if l],
    })
    path = knowledge_path(out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, default=str) + "\n")
    return entry


def load_entries(out_dir: str | Path, *, exclude_stem: str | None = None) -> list[dict[str, Any]]:
    path = knowledge_path(out_dir)
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if exclude_stem and item.get("stem") == exclude_stem:
            continue
        out.append(item)
    return out


def summarize_for_prompt(out_dir: str | Path, *, exclude_stem: str | None = None) -> str:
    """Concise prompt-ready cross-outcome knowledge summary (pleiotropy, reusable recipes, lessons)."""
    entries = load_entries(out_dir, exclude_stem=exclude_stem)
    if not entries:
        return ""
    feature_outcomes: dict[str, set[str]] = {}
    recipes_by_sha: dict[str, dict[str, Any]] = {}
    lessons: list[str] = []
    for e in entries:
        stem = str(e.get("stem") or "")
        for v in e.get("validated") or []:
            f = v.get("feature")
            if f:
                feature_outcomes.setdefault(f, set()).add(stem)
        for r in e.get("recipes") or []:
            sha = r.get("sha256")
            if sha and sha not in recipes_by_sha:
                recipes_by_sha[sha] = r
        for l in e.get("lessons") or []:
            if l not in lessons:
                lessons.append(l)

    lines = [f"Cross-outcome knowledge from {len(entries)} earlier outcome(s) on this cohort:"]
    broad = sorted([(f, len(stems)) for f, stems in feature_outcomes.items() if len(stems) >= 3], key=lambda x: -x[1])
    if broad:
        lines.append("- Pleiotropic / general-health markers validated across >=3 outcomes (prioritise signals "
                     "independent of these): " + ", ".join(f"{f} ({n} outcomes)" for f, n in broad[:8]))
    negatives = list(dict.fromkeys(
        f"{e['stem']}/{h['feature']} ({h['status']})" for e in entries
        for h in e.get("negative_history") or []))
    if negatives:
        lines.append("Prior challenges by outcome. Require a new test before revisiting. "
                     "Do not transfer a rejection across outcomes: " + ", ".join(negatives[-12:]))
    if recipes_by_sha:
        top_recipes = sorted(recipes_by_sha.values(),
                             key=lambda r: float(r.get("fitness") or r.get("reliability_icc") or 0.0), reverse=True)[:4]
        lines.append("- High-reliability synthesized feature recipes from earlier outcomes (reusable/evolvable via "
                     "synthesize_phenotype):")
        for r in top_recipes:
            lines.append(f"  * {r.get('name')} (ICC={r.get('reliability_icc')}, wear_rho={r.get('max_wear_rho')}): "
                         f"{r.get('rationale')}")
    if lessons:
        lines.append("- Methodological lessons: " + "; ".join(lessons[-6:]))
    return "\n".join(lines)
