"""ADK guardrail and observability callbacks for CoDaS agents."""

from __future__ import annotations

import json
import logging
import os
import uuid
from pathlib import Path
from typing import Any

from codas.agents import verifiers
from codas.agents.numeric_audit import verify_and_correct
from codas.aou.privacy import (
    aou_mode,
    mask_small_counts_in_text,
    sanitize_shared_state,
    sanitize_tool_response,
)


LOGGER = logging.getLogger("codas.agents")
# Library logging pattern: a NullHandler so importing never warns, but propagation LEFT ON so the host
# app's logging config (uvicorn / Cloud Run capture root at INFO) actually surfaces the agent trace —
# model calls, tool start/end, and the grounding guardrail. (Previously propagate=False made all of
# this unreachable in production unless a handler was attached to "codas.agents" by name.)
LOGGER.addHandler(logging.NullHandler())
ROOT = Path(__file__).resolve().parents[2]  # repo root (this file is codas/agents/callbacks.py)
ALLOWED_DATA_ROOTS = [
    (ROOT / ".codas_runs").resolve(),
    (ROOT / "examples").resolve(),
]


# The sealed replication shares, and caches that hold every participant, are never an agent's input.
SEALED_DIR_NAME = "sealed"
_TURN_TOOL_COUNTS: dict[tuple[str, str, str, int], int] = {}
_MAX_TRACKED_TURNS = 2000
# Commit / registration / recording tools are NEVER blocked by the per-turn exploration cap so an agent
# that spent calls searching literature or iterating features can always record its final design/verdict.
_TURN_CAP_EXEMPT = frozenset({
    "set_target", "record_data_memo", "declare_confounders", "exclude_features",
    "register_hypotheses", "withdraw_hypothesis", "record_hypothesis_review",
    "record_gap_analysis", "record_debate", "record_lessons",
    "update_working_hypothesis", "post_agent_message", "open_conflict", "resolve_conflict",
})


def _max_tools_per_turn() -> int:
    try:
        return max(0, int(os.getenv("CODAS_MAX_TOOLS_PER_TURN", "24")))
    except ValueError:
        return 24


def _is_allowed_path(value: str) -> bool:
    try:
        path = Path(value).expanduser().resolve()
    except OSError:
        return False
    if SEALED_DIR_NAME in path.parts or path.name.endswith(".holdout.csv"):
        return False
    return any(path == root or root in path.parents for root in ALLOWED_DATA_ROOTS)


def before_tool_guardrail(tool: Any, args: dict[str, Any], tool_context: Any) -> dict[str, Any] | None:
    """Prevent ADK tools from reading arbitrary local files and cap runaway tool-call loops per turn."""
    csv_path = args.get("csv_path")
    if csv_path and not _is_allowed_path(str(csv_path)):
        LOGGER.warning("Blocked tool %s from accessing %s", getattr(tool, "name", tool), csv_path)
        return {
            "error": "Path is outside CoDaS allowed data roots.",
            "allowed_roots": [str(root) for root in ALLOWED_DATA_ROOTS],
        }
    cap = _max_tools_per_turn()
    tool_name = str(getattr(tool, "name", "") or "")
    if cap > 0 and tool_context is not None and tool_name not in _TURN_CAP_EXEMPT:
        inv = str(getattr(tool_context, "invocation_id", "") or "")
        agent_name = str(getattr(tool_context, "agent_name", "") or "")
        branch = str(getattr(tool_context, "branch", "") or "")
        st = getattr(tool_context, "state", None)
        round_no = len(st.get("rounds") or []) if isinstance(st, dict) else 0
        if inv and agent_name:
            key = (inv, agent_name, branch, round_no)
            n = _TURN_TOOL_COUNTS.get(key, 0) + 1
            _TURN_TOOL_COUNTS[key] = n
            if len(_TURN_TOOL_COUNTS) > _MAX_TRACKED_TURNS:
                _TURN_TOOL_COUNTS.pop(next(iter(_TURN_TOOL_COUNTS)))
            if n > cap:
                LOGGER.warning("Tool turn cap (%d) reached for %s", cap, agent_name)
                return {
                    "error": f"Tool call budget for this agent turn ({cap}) reached; synthesize your findings "
                             "from the results already returned instead of calling more tools.",
                }
    LOGGER.info("Tool start: %s args=%s", getattr(tool, "name", tool), {k: v for k, v in args.items() if k != "csv_path"})
    return None


def after_tool_logger(
    tool: Any, args: dict[str, Any], tool_context: Any, tool_response: dict[str, Any]
) -> dict[str, Any] | None:
    """Log deterministic tool completion. Outside AoU mode the response passes through unchanged; in
    AoU mode the model gets a copy with row-level payloads dropped and counts of 1-20 masked, and the
    memory keys the prompts interpolate are masked the same way."""
    status = "error" if isinstance(tool_response, dict) and "error" in tool_response else "ok"
    LOGGER.info("Tool end: %s status=%s", getattr(tool, "name", tool), status)
    if not aou_mode():
        return None
    sanitize_shared_state(getattr(tool_context, "state", None))
    return sanitize_tool_response(tool_response)


def remember_goal(callback_context: Any) -> None:
    """Keep the user's task in memory: later agents see only their own turn plus memory, not the
    conversation, so the goal is read from there ({goal?})."""
    state = getattr(callback_context, "state", None)
    content = getattr(callback_context, "user_content", None)
    if state is None or content is None or state.get("goal"):
        return None
    text = " ".join(p.text for p in (content.parts or []) if getattr(p, "text", None))
    if text:
        state["goal"] = text
    return None


def before_model_logger(callback_context: Any, llm_request: Any) -> None:
    """Log model calls and leave policy enforcement to deterministic tools."""
    LOGGER.info("Model call: agent=%s", getattr(callback_context, "agent_name", "unknown"))
    return None


def _write_numeric_audit(payload: dict[str, Any], state: Any = None) -> None:
    """Persist the numeric verification result to a per-run audit file. Uses the cohort stem in the run
    directory when known so audit files map 1:1 to outcomes instead of scattering random UUID files."""
    try:
        csv_path = str((state or {}).get("csv_path") or "").strip() if isinstance(state, dict) else ""
        if csv_path and not os.getenv("CODAS_AUDIT_DIR"):
            p = Path(csv_path).expanduser().resolve()
            audit_dir = p.parent
            filename = f"numeric_audit_{p.stem}.json"
        else:
            audit_dir = Path(os.getenv("CODAS_AUDIT_DIR", str(ROOT / ".codas_runs")))
            stem = Path(csv_path).stem if csv_path else uuid.uuid4().hex[:12]
            filename = f"numeric_audit_{stem}.json"
        audit_dir.mkdir(parents=True, exist_ok=True)
        path = audit_dir / filename
        path.write_text(json.dumps(payload, indent=2, default=str))
        LOGGER.info("numeric audit written: %s", path)
    except Exception as exc:  # never break a run on the audit file
        LOGGER.debug("numeric audit file skipped: %s", exc)


def report_grounding_audit(callback_context: Any) -> None:
    """Comprehensive deterministic verification guardrail (numeric grounding, citations, cross-analysis
    consistency disclosure, causal/deployment overclaims, TRIPOD+AI completeness, and AoU privacy).
    Stores ``state['verification_audit']`` and backward-compatible ``state['grounding_issues']`` for
    ``GroundingGuardedReviser``, and appends visible warning footers only on final non-repair passes."""
    try:
        state = callback_context.state
        report = str(state.get("report") or "")
        if not report:
            return None
        fact_sheet = state.get("fact_sheet")

        corrected, corrections = verify_and_correct(report, fact_sheet)
        if corrections:
            state["report"] = corrected  # apply the fix so downstream consumers see corrected prose
            report = corrected
            LOGGER.info("numeric verification corrected %d count(s): %s", len(corrections), corrections[:6])

        audit = verifiers.verify_report(report, state)
        state["verification_audit"] = audit
        ungrounded = audit.get("ungrounded") or []
        unverified_citations = audit.get("unverified_citations") or []
        conflict = str(audit.get("chance_conflict") or "")
        undisclosed = audit.get("undisclosed_flags") or []
        overclaims = audit.get("overclaim_flags") or []
        total = int(audit.get("numbers_checked") or 0)

        state["grounding_issues"] = {
            "ungrounded": ungrounded,
            "unverified_citations": unverified_citations,
            "chance_conflict": conflict,
            "undisclosed_flags": undisclosed,
            "overclaim_flags": overclaims,
            "missing_tripod": audit.get("missing_tripod") or [],
            "privacy_issues": audit.get("privacy_issues") or [],
        }
        mid_repair = bool(state.get("_grounding_repair_active"))

        if total:
            LOGGER.info("grounding: %d/%d report statistic-figures verified (audit score %.1f%%)",
                        total - len(ungrounded), total, audit.get("score_pct", 0.0))
            if ungrounded:
                LOGGER.warning("grounding: %d unverified figure(s) in the report (possible fabrication): %s",
                               len(ungrounded), ungrounded[:6])
                if not mid_repair:
                    flagged = ", ".join(f"{x['keyword']} {x['value']:g}" for x in ungrounded[:8])
                    report = report + (
                        "\n\n---\n**Numeric verification.** These figures could not be traced to a value the "
                        f"deterministic engine or a recorded analysis produced and must be checked before use: "
                        f"{flagged}. Every reportable statistic should come from the Fact Sheet or a recorded analysis."
                    )
                    state["report"] = report

        if unverified_citations:
            LOGGER.warning("grounding: %d unretrieved citation key(s) in the report: %s",
                           len(unverified_citations), unverified_citations[:6])
            if not mid_repair:
                report = report + (
                    "\n\n---\n**Citation verification.** These citation keys were not retrieved in this run and "
                    f"must be removed or verified: {', '.join(unverified_citations[:8])}."
                )
                state["report"] = report

        if conflict:
            LOGGER.warning("report claims above-chance prediction that the engine does not support")
            if not mid_repair:
                report = report + "\n\n---\n" + conflict
                state["report"] = report

        if undisclosed and not mid_repair:
            notes = "; ".join(f"{u['feature']} ({u['kind']}: {u['detail']})" for u in undisclosed[:5])
            report = report + (
                "\n\n---\n**Consistency audit.** Automated cross-checks flagged caveats not explicitly addressed "
                f"above: {notes}."
            )
            state["report"] = report

        if overclaims and not mid_repair:
            report = report + (
                "\n\n---\n**Framing audit.** Potential overclaim wording detected "
                f"({', '.join(overclaims[:5])}); observational discovery findings are exploratory only."
            )
            state["report"] = report

        if corrections or total or unverified_citations or undisclosed or overclaims:
            _write_numeric_audit({
                "corrections": corrections,
                "grounding": {"verified": total - len(ungrounded), "total": total,
                              "ungrounded": ungrounded,
                              "unverified_citations": unverified_citations},
                "verification_audit": audit,
            }, state)
    except Exception as exc:  # never break a run on the guardrail
        LOGGER.debug("grounding audit skipped: %s", exc)
    if aou_mode():
        # Outside the try: a failure to mask must stop the run rather than leave a count of 1-20 in
        # the report.
        state = callback_context.state
        if state.get("report"):
            state["report"] = mask_small_counts_in_text(str(state["report"]))
    return None
