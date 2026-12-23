"""ADK guardrail and observability callbacks for CoDaS agents."""

from __future__ import annotations

import json
import logging
import os
import uuid
from pathlib import Path
from typing import Any

from codas.agents.grounding import chance_claim_conflict, engine_numbers, ungrounded_claims
from codas.agents.numeric_audit import verify_and_correct
from codas.core import literature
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


def _is_allowed_path(value: str) -> bool:
    try:
        path = Path(value).expanduser().resolve()
    except OSError:
        return False
    if SEALED_DIR_NAME in path.parts or path.name.endswith(".holdout.csv"):
        return False
    return any(path == root or root in path.parents for root in ALLOWED_DATA_ROOTS)


def before_tool_guardrail(tool: Any, args: dict[str, Any], tool_context: Any) -> dict[str, Any] | None:
    """Prevent ADK tools from reading arbitrary local files."""
    csv_path = args.get("csv_path")
    if csv_path and not _is_allowed_path(str(csv_path)):
        LOGGER.warning("Blocked tool %s from accessing %s", getattr(tool, "name", tool), csv_path)
        return {
            "error": "Path is outside CoDaS allowed data roots.",
            "allowed_roots": [str(root) for root in ALLOWED_DATA_ROOTS],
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
    """Numeric & citation verification guardrail. After a report draft/revision is written:
    (1) correct count near-misses toward the Fact Sheet ground truth; (2) verify remaining statistic-figures
    trace to an engine value; (3) verify every [PMID:...]/[DOI:...] token was retrieved in this run;
    (4) store structured ``state['grounding_issues']`` for the automated repair loop; (5) append a visible
    warning footer only when not mid-repair (standalone call or final pass after retries)."""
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

        engine_vals = engine_numbers(
            fact_sheet,
            (state.get("latest_report", {}) or {}).get("candidates"),
            state.get("rounds"),
            state.get("analyses"),
        )
        ungrounded, total = ungrounded_claims(report, engine_vals)
        store = state.get("literature_store") or {}
        cited = literature.tokens(report)
        unverified_citations = [k for k in cited if k not in store]
        conflict = chance_claim_conflict(report, fact_sheet)

        state["grounding_issues"] = {
            "ungrounded": [{"keyword": k, "value": v} for k, v in ungrounded[:20]],
            "unverified_citations": unverified_citations[:20],
            "chance_conflict": conflict or "",
        }
        mid_repair = bool(state.get("_grounding_repair_active"))

        if total:
            LOGGER.info("grounding: %d/%d report statistic-figures verified against the Fact Sheet",
                        total - len(ungrounded), total)
            if ungrounded:
                LOGGER.warning("grounding: %d unverified figure(s) in the report (possible fabrication): %s",
                               len(ungrounded), ungrounded[:6])
                if not mid_repair:
                    flagged = ", ".join(f"{kw} {val:g}" for kw, val in ungrounded[:8])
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

        if corrections or total or unverified_citations:
            _write_numeric_audit({
                "corrections": corrections,
                "grounding": {"verified": total - len(ungrounded), "total": total,
                              "ungrounded": [{"keyword": k, "value": v} for k, v in ungrounded[:20]],
                              "unverified_citations": unverified_citations[:20]},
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
