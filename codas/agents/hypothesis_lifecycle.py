"""Living Working-Hypothesis State Machine and Evidence-Driven Belief Revision Engine.

Preserves strict pre-registration integrity (``state['a_priori_hypotheses']`` stays immutable once
discovery opens so sealed-holdout LORD++ control is never compromised), while giving the agent team a
disciplined, versioned scientific belief ledger (``state['working_hypotheses']``) across discovery rounds:

* States: ``PROPOSED`` -> ``UNDER_TEST`` -> ``SUPPORTED`` | ``REFINED`` | ``CHALLENGED`` | ``FALSIFIED`` | ``CONCEDED``.
* Anti-premature-abandonment gate: refuses to mark an a-priori or validated hypothesis ``FALSIFIED`` until
  at least one deeper check beyond a raw univariate screen (non-linear dose-response, subgroup heterogeneity,
  confounder-adjusted survival/multivariable model, or sensitivity battery) has been run on it.
* Evidence-driven refinement: when an initial hypothesis is partially disconfirmed (e.g. threshold/U-shape,
  subgroup-specific effect, incumbent overlap, or stronger synthesized temporal operationalization), records
  the revised operationalization/scope with full provenance and queues the follow-up test.
"""

from __future__ import annotations

import json
from typing import Any

VALID_STATUSES = ("PROPOSED", "UNDER_TEST", "SUPPORTED", "REFINED", "CHALLENGED", "FALSIFIED", "CONCEDED")
_DEEPER_TOOLS = frozenset({
    "dose_response", "subgroup_analysis", "survival_screen", "multivariable_model",
    "nonlinear_model", "incumbent_benchmark", "sensitivity_battery", "ph_diagnostics",
    "missingness_audit", "equity_audit", "mixed_model", "trajectory_analysis",
    "codeact_analysis", "within_between_decomposition", "multiomics_triangulation",
    "competing_risk_analysis", "competing_risk", "interaction_synergy_test",
    "negative_control_audit", "counterfactual_falsification", "drug_naive_sensitivity",
})


def seed_from_preregistered(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Seed ``working_hypotheses`` from registered a-priori hypotheses when discovery opens (idempotent)."""
    existing = list(state.get("working_hypotheses") or [])
    known_ids = {h.get("id") for h in existing}
    known_feats = {h.get("feature") for h in existing}
    for idx, h in enumerate(state.get("a_priori_hypotheses") or [], start=1):
        feat = str(h.get("feature") or "").strip()
        if not feat or feat in known_feats:
            continue
        hid = f"H{idx}"
        while hid in known_ids:
            idx += 1
            hid = f"H{idx}"
        known_ids.add(hid)
        known_feats.add(feat)
        existing.append({
            "id": hid,
            "origin": "a_priori",
            "feature": feat,
            "construct": str(h.get("construct") or ""),
            "direction": h.get("direction"),
            "shape": str(h.get("shape") or "monotone"),
            "incumbent": str(h.get("incumbent") or ""),
            "status": "UNDER_TEST",
            "confidence": 0.5,
            "scope": "full_cohort",
            "refined_feature": None,
            "next_test": "",
            "history": [{
                "round": 0,
                "status": "UNDER_TEST",
                "confidence": 0.5,
                "evidence_ref": "pre_registration",
                "rationale": f"Pre-registered a-priori hypothesis ({h.get('knownness', 'unassessed')}).",
            }],
        })
    state["working_hypotheses"] = existing
    return existing


def _mentions(value: Any, feature: str) -> bool:
    if isinstance(value, dict):
        return feature in value or any(_mentions(v, feature) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_mentions(v, feature) for v in value)
    return isinstance(value, str) and feature in [x.strip() for x in value.split(",")]


def _linked_checks(state, feature, ref):
    """Link decisions to completed, feature-specific checks from this adjustment set."""
    for rec in reversed(state.get("analyses") or []):
        tool = str(rec.get("tool") or "")
        res = rec.get("result")
        if tool.removeprefix("method:") not in _DEEPER_TOOLS:
            continue
        if not isinstance(res, dict) or not res or "error" in res or res.get("evaluable") is False:
            continue
        if any(str(res.get(k, "")).upper().startswith(("BLOCK", "FAIL", "SKIP", "UNDERPOWER", "ERROR", "INCONCLUSIVE"))
               for k in ("status", "evidence_grade")):
            continue
        if sorted(rec.get("confounders") or []) != sorted(state.get("confounder_columns") or []):
            continue
        if ref not in (rec.get("analysis_id"), tool + ":" + feature, "run_" + tool + ":" + feature):
            continue
        if _mentions(rec.get("args"), feature) or _mentions(res, feature):
            yield rec
        elif tool == "codeact_analysis":
            blob = json.dumps({"args": rec.get("args"), "name": res.get("name"), "rationale": res.get("rationale"), "metrics": res.get("metrics")}, default=str)
            if feature in blob:
                yield rec


def update_belief(
    state: dict[str, Any],
    *,
    feature: str,
    new_status: str,
    rationale: str,
    evidence_ref: str,
    confidence: float | None = None,
    refined_feature: str = "",
    refined_scope: str = "",
    next_test: str = "",
    actor: str = "",
) -> dict[str, Any]:
    """Update or create a working hypothesis entry with strict falsification & evidence guards."""
    feat = str(feature or "").strip()
    status = str(new_status or "").strip().upper()
    ev_ref = str(evidence_ref or "").strip()
    why = str(rationale or "").strip()
    if not feat:
        return {"error": "feature is required to update a working hypothesis."}
    if status not in VALID_STATUSES:
        return {"error": f"new_status must be one of {', '.join(VALID_STATUSES)}."}
    if not ev_ref or not why:
        return {"error": "Both evidence_ref (tool/analysis/round citation) and rationale are required."}

    hypotheses = seed_from_preregistered(state)
    entry = next((h for h in hypotheses if h.get("feature") == feat or h.get("refined_feature") == feat
                  or h.get("id") == feat), None)

    key = entry["feature"] if entry else feat
    check = next(_linked_checks(state, key, ev_ref), None)
    previous = (entry or {}).get("history", [])
    terminal = (entry or {}).get("status") in ("FALSIFIED", "CONCEDED")
    if status in ("SUPPORTED", "FALSIFIED", "CONCEDED") or terminal:
        if not check:
            return {"error": "Premature falsification blocked or unsupported update. Cite a completed "
                    "feature-specific check by ANL id or tool:feature, with current confounders."}
    if status == "REFINED" and not (next_test.strip() and (refined_scope.strip() or refined_feature.strip())):
        return {"error": "A refinement requires a changed scope or feature and a discriminating next test."}
    if status == "REFINED" and state.get("outcome_stem") and not check:
        return {"error": "AoU refinement requires a completed check for its parent hypothesis."}
    stamp = ""
    if check:
        import hashlib
        stamp = hashlib.sha256(json.dumps([check["tool"],check.get("args"),check.get("confounders"),
            check.get("result_sha256") or check["result"]], sort_keys=True, default=str).encode()).hexdigest()
        if any(row.get("evidence_key") == stamp for row in previous):
            return {"error": "Evidence already used. Keep the decision or run a new discriminating test."}
    if terminal and (status != "CHALLENGED" or not next_test.strip()):
        return {"error": "Reopen only as CHALLENGED with new evidence and an explicit next test."}
    if status == "SUPPORTED" and any(c.get("status") == "open" and c.get("severity") == "high"
                                    and c.get("feature") == key for c in state.get("open_conflicts") or []):
        return {"error": "Resolve the high-severity conflict before support."}
    if status == "REFINED" and any(row.get("status") == status and
            row.get("refined_feature", "") == refined_feature.strip() and
            row.get("refined_scope", "") == refined_scope.strip() for row in previous):
        return {"error": "Duplicate refinement. Keep the original test family."}

    round_no = len(state.get("rounds") or [])
    conf = (round(max(0.0, min(1.0, float(confidence))), 3) if isinstance(confidence, (int, float))
            else (entry.get("confidence", 0.5) if entry else 0.5))

    if entry is None:
        hid = f"D{len(hypotheses) + 1}"
        entry = {
            "id": hid,
            "origin": "discovery",
            "feature": feat,
            "construct": "",
            "direction": None,
            "shape": "unknown",
            "incumbent": "",
            "status": status,
            "confidence": conf,
            "scope": refined_scope.strip() or "full_cohort",
            "refined_feature": refined_feature.strip() or None,
            "next_test": next_test.strip()[:240],
            "history": [],
        }
        hypotheses.append(entry)
    else:
        entry["status"] = status
        entry["confidence"] = conf
        if refined_feature.strip():
            entry["refined_feature"] = refined_feature.strip()
        if refined_scope.strip():
            entry["scope"] = refined_scope.strip()
        if next_test.strip():
            entry["next_test"] = next_test.strip()[:240]

    entry["history"].append({
        "round": round_no,
        "actor": actor or "agent",
        "status": status,
        "confidence": conf,
        "evidence_ref": ev_ref[:200],
        "evidence_key": stamp,
        "analysis_id": (check or {}).get("analysis_id"),
        "working_only": True,
        "rationale": why[:400],
        **({"refined_feature": refined_feature.strip()} if refined_feature.strip() else {}),
        **({"refined_scope": refined_scope.strip()} if refined_scope.strip() else {}),
        **({"next_test": next_test.strip()[:200]} if next_test.strip() else {}),
    })
    state["working_hypotheses"] = hypotheses
    state["hypothesis_board"] = format_board(hypotheses)
    return {"updated": {k: entry[k] for k in ("id", "feature", "origin", "status", "confidence",
                                              "scope", "refined_feature", "next_test")},
            "revisions": len(entry["history"])}


def format_board(hypotheses: list[dict[str, Any]]) -> str:
    """Compact Markdown summary of the living Working-Hypothesis Ledger for agent prompts."""
    if not hypotheses:
        return "No working hypotheses tracked yet."
    lines = [
        "| id | origin | feature (refined) | status | conf | scope | latest evidence & next test |",
        "|---|---|---|---|---|---|---|",
    ]
    for h in hypotheses[:20]:
        feat = str(h.get("feature") or "")
        if h.get("refined_feature") and h["refined_feature"] != feat:
            feat = f"{feat} -> {h['refined_feature']}"
        last = (h.get("history") or [{}])[-1]
        note = str(last.get("evidence_ref") or "-")
        if h.get("next_test"):
            note += f" | next: {h['next_test'][:90]}"
        lines.append(f"| {h.get('id')} | {h.get('origin', '')[:6]} | {feat} | {h.get('status')} | "
                     f"{h.get('confidence', '-')} | {h.get('scope', 'full')} | {note} |")
    return "\n".join(lines)
