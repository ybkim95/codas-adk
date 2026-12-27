"""Typed Inter-Agent Blackboard, Conflict Resolution Protocol, and Error-Propagation Firewall.

Addresses MAST Category 2 (Inter-Agent Misalignment, lost-in-prose handoffs, unresolved conflicts,
echo chambers, cascading error amplification) by replacing ad-hoc prose-only handoffs with:

* Typed messages (``post_message``): ``challenge``, ``evidence_response``, ``handoff_request``,
  ``rescue_proposal``, ``methodological_alert`` — every message requires an ``evidence_ref``.
* Explicit conflict tracking (``open_conflict`` / ``resolve_conflict``): disagreements between Critic,
  Defender, Statistical, and ML tracks are registered with a concrete deciding test and closed ONLY
  by deterministic empirical evidence.
* Deterministic ``audit_handoff_text`` firewall: scans intermediate agent prose for ungrounded numeric
  claims or unretrieved citations before downstream agents inherit them as ground truth.
"""

from __future__ import annotations

from typing import Any

from codas.agents.grounding import engine_numbers, ungrounded_claims
from codas.core import literature

MESSAGE_TYPES = ("challenge", "evidence_response", "handoff_request", "rescue_proposal", "methodological_alert")
SEVERITIES = ("high", "medium", "low")


def post_message(
    state: dict[str, Any],
    *,
    sender: str,
    to_role: str,
    msg_type: str,
    feature: str,
    summary: str,
    evidence_ref: str,
) -> dict[str, Any]:
    """Post a typed, evidence-referenced message to the shared inter-agent blackboard."""
    mtype = str(msg_type or "").strip().lower()
    if mtype not in MESSAGE_TYPES:
        return {"error": f"msg_type must be one of {', '.join(MESSAGE_TYPES)}."}
    text = str(summary or "").strip()
    ev = str(evidence_ref or "").strip()
    if not text or not ev:
        return {"error": "Both summary and evidence_ref are required (no ungrounded handoffs)."}
    board = [dict(m) for m in (state.get("agent_board") or [])]
    entry = {
        "id": f"M{len(board) + 1}",
        "round": len(state.get("rounds") or []),
        "from": sender or "agent",
        "to": str(to_role or "all").strip(),
        "type": mtype,
        "feature": str(feature or "").strip(),
        "summary": text[:400],
        "evidence_ref": ev[:200],
    }
    board.append(entry)
    state["agent_board"] = board
    state["collaboration_board"] = format_board(board, [dict(c) for c in (state.get("open_conflicts") or [])])
    return {"posted": entry}


def open_conflict(
    state: dict[str, Any],
    *,
    opened_by: str,
    feature: str,
    position_a: str,
    position_b: str,
    deciding_test: str,
    evidence_ref: str,
    severity: str = "high",
) -> dict[str, Any]:
    """Register an explicit inter-agent conflict with the deterministic test required to resolve it."""
    feat = str(feature or "").strip()
    pa, pb = str(position_a or "").strip(), str(position_b or "").strip()
    test = str(deciding_test or "").strip()
    ev = str(evidence_ref or "").strip()
    if not (feat and pa and pb and test and ev):
        return {"error": "open_conflict requires feature, position_a, position_b, deciding_test, and evidence_ref."}
    sev = str(severity or "high").strip().lower()
    if sev not in SEVERITIES:
        sev = "medium"
    conflicts = [dict(c) for c in (state.get("open_conflicts") or [])]
    # Deduplicate same-feature still-open conflict
    for existing in conflicts:
        if existing.get("status") == "open" and existing.get("feature") == feat and existing.get("deciding_test") == test:
            return {"conflict": dict(existing), "note": "identical conflict already open"}
    entry = {
        "id": f"C{len(conflicts) + 1}",
        "round": len(state.get("rounds") or []),
        "opened_by": opened_by or "agent",
        "feature": feat,
        "severity": sev,
        "position_a": pa[:250],
        "position_b": pb[:250],
        "deciding_test": test[:200],
        "evidence_ref": ev[:200],
        "status": "open",
        "resolution": None,
        "resolved_by": None,
        "resolution_evidence": None,
    }
    conflicts.append(entry)
    state["open_conflicts"] = conflicts
    state["collaboration_board"] = format_board(list(state.get("agent_board") or []), conflicts)
    return {"conflict": entry}


def resolve_conflict(
    state: dict[str, Any],
    *,
    conflict_id: str,
    resolved_by: str,
    resolution: str,
    winning_position: str,
    evidence_ref: str,
) -> dict[str, Any]:
    """Close an open conflict with deterministic empirical evidence."""
    cid = str(conflict_id or "").strip().upper()
    res_txt = str(resolution or "").strip()
    ev = str(evidence_ref or "").strip()
    if not (cid and res_txt and ev):
        return {"error": "resolve_conflict requires conflict_id, resolution, and evidence_ref."}
    conflicts = [dict(c) for c in (state.get("open_conflicts") or [])]
    idx = next((i for i, c in enumerate(conflicts) if str(c.get("id") or "").upper() == cid), None)
    if idx is None:
        return {"error": f"Unknown conflict_id {conflict_id!r}."}
    target = dict(conflicts[idx])
    target["status"] = "resolved"
    target["resolved_by"] = resolved_by or "agent"
    target["winning_position"] = str(winning_position or "")[:200]
    target["resolution"] = res_txt[:400]
    target["resolution_evidence"] = ev[:200]
    conflicts[idx] = target
    state["open_conflicts"] = conflicts
    state["collaboration_board"] = format_board([dict(m) for m in (state.get("agent_board") or [])], conflicts)
    return {"resolved": dict(target)}


def audit_handoff_text(state: dict[str, Any], keys: tuple[str, ...] = (
    "statistical_interpretation", "ml_interpretation", "critique", "defense", "mechanisms", "novelty",
)) -> list[dict[str, Any]]:
    """Error-propagation firewall: detect ungrounded numbers or unretrieved citations in intermediate
    agent outputs BEFORE downstream agents treat them as facts."""
    fact_sheet = state.get("fact_sheet")
    vals = engine_numbers(
        fact_sheet,
        (state.get("latest_report") or {}).get("candidates"),
        state.get("rounds"),
        state.get("analyses"),
    )
    # Include numbers from evidence_ledger and synthesized_phenotypes
    def _walk(obj: Any) -> None:
        if isinstance(obj, bool) or obj is None:
            return
        if isinstance(obj, (int, float)) and obj == obj:
            vals.add(float(obj))
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                _walk(v)

    _walk(state.get("evidence_ledger"))
    _walk(state.get("synthesized_phenotypes"))
    store = state.get("literature_store") or {}
    warnings: list[dict[str, Any]] = []
    for k in keys:
        txt = str(state.get(k) or "")
        if not txt:
            continue
        ungrounded, _total = ungrounded_claims(txt, vals)
        unverified = [c for c in literature.tokens(txt) if c not in store]
        if ungrounded or unverified:
            warnings.append({
                "source_key": k,
                "ungrounded_numbers": [{"keyword": kw, "value": v} for kw, v in ungrounded[:8]],
                "unverified_citations": unverified[:8],
            })
    return warnings


def format_board(messages: list[dict[str, Any]], conflicts: list[dict[str, Any]]) -> str:
    """Lossless Markdown collaboration & conflict board: NEVER drops any open conflict."""
    parts: list[str] = []
    open_c = [c for c in conflicts if c.get("status") == "open"]
    closed_c = [c for c in conflicts if c.get("status") == "resolved"]
    if open_c:
        parts.append(f"OPEN INTER-AGENT CONFLICTS ({len(open_c)} active — must be settled empirically, not by rhetoric):")
        for c in open_c:
            parts.append(f"- [{c['id']}|{c['severity']}] {c['feature']}: A=({c['position_a']}) vs "
                         f"B=({c['position_b']}) | deciding test: {c['deciding_test']} (ref: {c['evidence_ref']})")
    if closed_c:
        older = len(closed_c) - 8
        head = f"Resolved conflicts ({len(closed_c)} total" + (f", {older} earlier archived):" if older > 0 else "):")
        parts.append(head)
        for c in closed_c[-8:]:
            parts.append(f"- [{c['id']}] {c['feature']}: {c.get('resolution')} (ref: {c.get('resolution_evidence')})")
    if messages:
        older_m = len(messages) - 12
        head_m = (f"Recent inter-agent blackboard messages ({len(messages)} total"
                  + (f", {older_m} earlier archived):" if older_m > 0 else "):"))
        parts.append(head_m)
        for m in messages[-12:]:
            parts.append(f"- [{m['id']}|R{m['round']}] {m['from']} -> {m['to']} ({m['type']}, {m['feature'] or 'general'}): "
                         f"{m['summary']} [ref: {m['evidence_ref']}]")
    return "\n".join(parts) if parts else "No inter-agent conflicts or blackboard messages yet."
