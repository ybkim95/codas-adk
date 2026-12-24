"""5-tier structured scientific novelty classification.

Separates literature-verified novelty from unassessed offline states so an unassessed
established benchmark (e.g. mean daily steps) can never pollute the novel discovery stream,
and an unassessed candidate is never falsely claimed as confirmed-novel.
"""

from __future__ import annotations

from typing import Any


class NoveltyStatus:
    ESTABLISHED = "ESTABLISHED"
    REPLICATION = "REPLICATION"
    EXTENSION = "EXTENSION"
    POTENTIALLY_NOVEL = "POTENTIALLY_NOVEL"
    UNASSESSED = "UNASSESSED"


def classify_novelty(hypothesis: dict[str, Any]) -> dict[str, Any]:
    """Classify a hypothesis into the 5-tier NoveltyStatus plus multi-dimensional novelty flags."""
    known = str(hypothesis.get("knownness") or "").strip().lower()
    declared = str(hypothesis.get("declared_knownness") or "").strip().lower()
    feat = str(hypothesis.get("feature") or "")
    defn = hypothesis.get("definition") or {}
    is_synthesized = bool(feat.startswith("syn_") or "synthesized" in defn or "phenotype" in defn)
    is_temporal = bool(
        is_synthesized
        or any(k in feat.lower() for k in ("recovery", "drift", "coupling", "dip", "surge", "cosinor", "iv", "is_", "rmssd", "instability", "entropy"))
    )

    if known == "established" or (known in ("", "not assessed") and declared == "established"):
        status = NoveltyStatus.ESTABLISHED
        ledger_role_hint = "reference"
    elif known == "emerging":
        status = NoveltyStatus.EXTENSION if is_synthesized else NoveltyStatus.REPLICATION
        ledger_role_hint = "novel"
    elif known == "unexplored":
        status = NoveltyStatus.POTENTIALLY_NOVEL
        ledger_role_hint = "novel"
    else:
        status = NoveltyStatus.UNASSESSED
        ledger_role_hint = "novel"

    return {
        "status": status,
        "ledger_role_hint": ledger_role_hint,
        "dimensions": {
            "feature_novelty": "synthesized_custom" if is_synthesized else "standard_summary",
            "association_novelty": known or "not assessed",
            "temporal_novelty": "dynamic_temporal" if is_temporal else "static_aggregate",
            "mechanistic_novelty": "specified" if hypothesis.get("mechanism_steps") else "unspecified",
        },
        "requires_literature_check": status == NoveltyStatus.UNASSESSED,
    }
