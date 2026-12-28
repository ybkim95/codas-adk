"""ADK guardrail and observability callbacks for CoDaS agents."""

from __future__ import annotations

import hashlib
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
    egress_sanitize_text,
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
    "set_target", "record_data_memo", "record_literature_synthesis", "declare_confounders", "exclude_features",
    "register_hypotheses", "withdraw_hypothesis", "record_hypothesis_review",
    "record_gap_analysis", "record_debate", "record_lessons",
    "update_working_hypothesis", "post_agent_message", "open_conflict", "resolve_conflict",
})
_MAX_IDENTICAL_FAILING_RETRIES = 3


class ToolFailureType:
    """Deterministic taxonomy of tool errors for reliability auditing and self-healing telemetry."""

    INVALID_ARGUMENT = "INVALID_ARGUMENT"
    MISSING_COLUMN = "MISSING_COLUMN"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    STATISTICAL_ASSUMPTION = "STATISTICAL_ASSUMPTION"
    NUMERICAL_FAILURE = "NUMERICAL_FAILURE"
    SANDBOX_REJECTION = "SANDBOX_REJECTION"
    TIMEOUT = "TIMEOUT"
    EXTERNAL_API_ERROR = "EXTERNAL_API_ERROR"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    EXPECTED_REJECTION = "EXPECTED_REJECTION"
    IMPLEMENTATION_ERROR = "IMPLEMENTATION_ERROR"


_PREVENTABLE_FAILURES = frozenset({
    ToolFailureType.INVALID_ARGUMENT,
    ToolFailureType.MISSING_COLUMN,
    ToolFailureType.SANDBOX_REJECTION,
    ToolFailureType.BUDGET_EXCEEDED,
    ToolFailureType.IMPLEMENTATION_ERROR,
})


def classify_tool_error_multi(tool_name: str, error_msg: str) -> tuple[str, list[str]]:
    """Return ``(primary_cause, all_matched_causes)`` so every error event has a 1:1 unique primary cause
    while preserving secondary diagnostic labels (reconciling V9's 44 events vs 49 multi-label/turn-cap counts)."""
    msg = str(error_msg or "").lower()
    matched: list[str] = []
    if "tool call budget" in msg or ("budget" in msg and "exhausted" in msg):
        matched.append(ToolFailureType.BUDGET_EXCEEDED)
    if "timeout" in msg or "timed out" in msg or ("exceeded" in msg and "s timeout" in msg):
        matched.append(ToolFailureType.TIMEOUT)
    if "disallowed" in msg or ("sandbox" in msg and ("rejected" in msg or "syntax" in msg or "must return" in msg)):
        matched.append(ToolFailureType.SANDBOX_REJECTION)
    if "not a column" in msg or "unknown feature" in msg or "no monthly trajectory column" in msg or ("not in" in msg and "column" in msg):
        matched.append(ToolFailureType.MISSING_COLUMN)
    if "too few" in msg or "insufficient" in msg or "no observations" in msg or "fewer than" in msg or "zero variance" in msg:
        matched.append(ToolFailureType.INSUFFICIENT_DATA)
    if "converge" in msg or "singular" in msg or "not estimable" in msg or "non-finite" in msg:
        matched.append(ToolFailureType.NUMERICAL_FAILURE)
    if "connection" in msg or "http" in msg or "429" in msg or "temporarily unavailable" in msg or "network" in msg:
        matched.append(ToolFailureType.EXTERNAL_API_ERROR)
    if (
        "registration" in msg or "premature" in msg or "already registered" in msg
        or "at most" in msg or "outcome-blind" in msg
        or "gate m blocked" in msg or "blocked_gate_m" in msg or "blocked_mixed_share_omics" in msg
    ):
        matched.append(ToolFailureType.EXPECTED_REJECTION)
    if "requires a time-to-event" in msg or "no competing-event" in msg or "no discovery-share" in msg:
        matched.append(ToolFailureType.STATISTICAL_ASSUMPTION)
    if "attributeerror" in msg or "nameerror" in msg or "typeerror" in msg or "keyerror" in msg or "valueerror" in msg:
        matched.append(ToolFailureType.IMPLEMENTATION_ERROR)
    if not matched:
        matched.append(ToolFailureType.INVALID_ARGUMENT)
    return matched[0], matched


def classify_tool_error(tool_name: str, error_msg: str) -> str:
    """Classify a tool error message into its unique deterministic primary ToolFailureType."""
    primary, _ = classify_tool_error_multi(tool_name, error_msg)
    return primary


def _record_tool_event_in_state(
    tool_context: Any,
    *,
    tool_name: str,
    args: dict[str, Any] | None,
    disposition: str,
    error_msg: str = "",
    stage: str = "after_tool",
) -> dict[str, Any] | None:
    """Record a 1:1 Event-ID-keyed tool telemetry entry into ``state['tool_event_ledger']`` and update
    ``state['tool_error_telemetry']`` (guaranteeing ``total == sum(by_type.values()) == len(error_event_ids)``)."""
    st = getattr(tool_context, "state", None)
    if st is None or not hasattr(st, "get"):
        return None
    call_id = str(getattr(tool_context, "function_call_id", "") or "")
    agent_name = str(getattr(tool_context, "agent_name", "") or "unknown")
    round_no = len(st.get("rounds") or [])
    args_clean = {k: v for k, v in (args or {}).items() if k != "csv_path"}
    sig = hashlib.sha256(json.dumps([agent_name, round_no, tool_name, args_clean], sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]

    ledger = list(st.get("tool_event_ledger") or [])
    seen_ids = {e.get("event_id"): i for i, e in enumerate(ledger) if isinstance(e, dict) and e.get("event_id")}
    event_id = call_id or f"evt_{len(ledger) + 1:04d}_{sig[:6]}"
    if event_id in seen_ids:
        return ledger[seen_ids[event_id]]

    prior_same = [e for e in ledger if isinstance(e, dict) and e.get("call_signature") == sig]
    is_retry = len(prior_same) > 0
    retry_of = prior_same[0].get("event_id") if is_retry else None

    primary_cause: str | None = None
    multi_causes: list[str] = []
    if disposition in ("GENUINE_FAILURE", "EXPECTED_REJECTION"):
        primary_cause, multi_causes = classify_tool_error_multi(tool_name, error_msg)
        if primary_cause == ToolFailureType.EXPECTED_REJECTION:
            disposition = "EXPECTED_REJECTION"

    entry = {
        "event_id": event_id,
        "agent": agent_name,
        "round": round_no,
        "tool": tool_name,
        "stage": stage,
        "disposition": disposition,
        "is_retry": is_retry,
        "attempt_number": len(prior_same) + 1,
        "retry_of_event_id": retry_of,
        "call_signature": sig,
        "primary_cause": primary_cause,
        "multi_label_causes": multi_causes,
    }
    ledger.append(entry)
    st["tool_event_ledger"] = ledger[-1000:]

    if disposition in ("GENUINE_FAILURE", "EXPECTED_REJECTION") and primary_cause is not None:
        tel = dict(st.get("tool_error_telemetry") or {})
        by_type = dict(tel.get("by_type") or {})
        by_tool = dict(tel.get("by_tool") or {})
        multi_counts = dict(tel.get("multi_label_cause_assignments") or {})
        by_disp = dict(tel.get("by_disposition") or {})
        by_type[primary_cause] = int(by_type.get(primary_cause, 0)) + 1
        by_tool[tool_name] = int(by_tool.get(tool_name, 0)) + 1
        for mc in multi_causes:
            multi_counts[mc] = int(multi_counts.get(mc, 0)) + 1
        by_disp[disposition] = int(by_disp.get(disposition, 0)) + 1
        tel["total"] = int(tel.get("total", 0)) + 1
        tel["retries"] = int(tel.get("retries", 0)) + (1 if is_retry else 0)
        tel["preventable"] = int(tel.get("preventable", 0)) + (1 if primary_cause in _PREVENTABLE_FAILURES else 0)
        tel["by_type"] = by_type
        tel["by_tool"] = by_tool
        tel["by_disposition"] = by_disp
        tel["multi_label_cause_assignments"] = multi_counts
        st["tool_error_telemetry"] = tel
    elif disposition == "BLOCKED":
        blk = dict(st.get("tool_blocked_telemetry") or {"total": 0, "retries": 0, "by_tool": {}})
        by_t = dict(blk.get("by_tool") or {})
        by_t[tool_name] = int(by_t.get(tool_name, 0)) + 1
        blk["total"] = int(blk.get("total", 0)) + 1
        blk["retries"] = int(blk.get("retries", 0)) + (1 if is_retry else 0)
        blk["by_tool"] = by_t
        st["tool_blocked_telemetry"] = blk
    return entry


def _max_tools_per_turn() -> int:
    try:
        return max(0, int(os.getenv("CODAS_MAX_TOOLS_PER_TURN", "120")))
    except ValueError:
        return 120


def _build_recovery_hint(tool_name: str, error_msg: str, state: Any) -> str | None:
    """Generate a deterministic, actionable recovery hint so agents self-correct in 1 step instead of thrashing."""
    low = str(error_msg or "").lower()
    if "cox_ph" in low or "coxresult" in low:
        return (
            "Use cox_ph(time_arr, event_arr, X_2d) OR cox_ph(df, time_col, event_col, x_cols). "
            "Access results via res.coef / res.beta, res.se, res.p, res.hr, or res.hazard_ratio(0) -> (hr, lo, hi)."
        )
    if "not enough values to unpack" in low or "too many values to unpack" in low:
        return "safe_spearman(x, y) and partial_spearman(x, y, cov_2d) return a 3-tuple: (rho, p, n)."
    if any(k in low for k in ("unknown feature", "unknown column", "missing column", "not a column", "keyerror")):
        cols = list(
            ((state.get("dataset_columns") or state.get("column_names")) or [])
            if (state is not None and hasattr(state, "get")) else []
        )
        if cols:
            import difflib
            import re as _re
            m = _re.search(r"['\"]([a-zA-Z0-9_]+)['\"]", str(error_msg or ""))
            if m:
                matches = difflib.get_close_matches(m.group(1), cols, n=5, cutoff=0.45)
                if matches:
                    return f"Closest valid column(s): {', '.join(matches)}."
    if "disallowed identifier: type" in low or "name 'hasattr' is not defined" in low:
        return "Use isinstance(x, ...) instead of type(x)/hasattr(); type() and hasattr() are blocked for sandbox safety."
    if "disallowed import" in low or "disallowed syntax" in low:
        return "Only numpy, pandas, math, scipy (and matplotlib.pyplot in EDA) are allowed; OS/file/network imports are blocked."
    if "no monthly trajectory column" in low:
        return "Pass the exact base signal name shown in available block columns (e.g., 'act_steps' instead of 'act_steps_mean')."
    if "gate m blocked" in low or "blocked_gate_m" in low:
        allowed = list(
            (state.get("allowed_clinical_features") or [])
            if (state is not None and hasattr(state, "get")) else []
        )
        preview = ", ".join(str(c) for c in allowed[:12])
        return (
            "Do NOT retry this feature—it lacks a passing pre-outcome Gate M receipt. "
            f"Use ONLY verified allowed_clinical_features ({len(allowed)} total, e.g.: {preview})."
        )
    if "premature falsification" in low:
        return "Run a completed feature-specific check (e.g. dose_response, subgroup_analysis, codeact_analysis, interaction_synergy_test) with current confounders and cite its ANL id or tool:feature."
    return None


def _is_allowed_path(value: str) -> bool:
    try:
        path = Path(value).expanduser().resolve()
    except OSError:
        return False
    if SEALED_DIR_NAME in path.parts or path.name.endswith(".holdout.csv"):
        return False
    return any(path == root or root in path.parents for root in ALLOWED_DATA_ROOTS)


def _turn_budget_key(tool_context: Any) -> tuple[str, str, str, int, str] | None:
    """Build a consistent per-(invocation, agent, branch, round, debate_candidate) budget key.

    Uses ``hasattr(st, 'get')`` rather than ``isinstance(st, dict)`` because ``google.adk.sessions.State``
    is a mapping wrapper rather than a built-in ``dict``; guarantees ``before_tool_guardrail`` and
    ``after_tool_logger`` share the exact same key and reset cleanly across discovery rounds and debates.
    """
    if tool_context is None:
        return None
    inv = str(getattr(tool_context, "invocation_id", "") or "")
    agent_name = str(getattr(tool_context, "agent_name", "") or "")
    if not (inv and agent_name):
        return None
    branch = str(getattr(tool_context, "branch", "") or "")
    st = getattr(tool_context, "state", None)
    has_st = st is not None and hasattr(st, "get")
    round_no = len(st.get("rounds") or []) if has_st else 0
    debate_cand = str((st.get("debate_candidate") or {}).get("feature") or "") if has_st else ""
    return (inv, agent_name, branch, round_no, debate_cand)


def before_tool_guardrail(tool: Any, args: dict[str, Any], tool_context: Any) -> dict[str, Any] | None:
    """Prevent ADK tools from reading arbitrary local files and cap runaway tool-call loops per turn."""
    csv_path = args.get("csv_path")
    tool_name = str(getattr(tool, "name", tool) or "")
    if csv_path and not _is_allowed_path(str(csv_path)):
        LOGGER.warning("Blocked tool %s from accessing %s", tool_name, csv_path)
        err_msg = "Path is outside CoDaS allowed data roots."
        _record_tool_event_in_state(
            tool_context, tool_name=tool_name, args=args,
            disposition="GENUINE_FAILURE", error_msg=f"disallowed path: {err_msg}", stage="before_tool_guardrail",
        )
        return {
            "error": err_msg,
            "allowed_roots": [str(root) for root in ALLOWED_DATA_ROOTS],
        }
    cap = _max_tools_per_turn()
    if cap > 0 and tool_context is not None and tool_name not in _TURN_CAP_EXEMPT:
        key = _turn_budget_key(tool_context)
        if key is not None:
            n = _TURN_TOOL_COUNTS.get(key, 0) + 1
            _TURN_TOOL_COUNTS[key] = n
            if len(_TURN_TOOL_COUNTS) > _MAX_TRACKED_TURNS:
                _TURN_TOOL_COUNTS.pop(next(iter(_TURN_TOOL_COUNTS)))
            if n > cap:
                LOGGER.warning("Tool turn cap (%d) reached for %s", cap, key[1])
                err_msg = (
                    f"Tool call budget for this agent turn ({cap}) reached (registration notice: expected turn cap); "
                    "synthesize your findings from the results already returned instead of calling more tools."
                )
                _record_tool_event_in_state(
                    tool_context, tool_name=tool_name, args=args,
                    disposition="EXPECTED_REJECTION", error_msg=err_msg, stage="before_tool_guardrail",
                )
                return {"error": err_msg, "status": "BLOCKED", "reason": err_msg, "do_not_retry": True}
    LOGGER.info("Tool start: %s args=%s", getattr(tool, "name", tool), {k: v for k, v in args.items() if k != "csv_path"})
    return None


def after_tool_logger(
    tool: Any, args: dict[str, Any], tool_context: Any, tool_response: dict[str, Any]
) -> dict[str, Any] | None:
    """Log deterministic tool completion, classify tool errors into ``tool_error_telemetry``,
    warn agents when turn tool budget is nearly exhausted, and enforce AoU small-cell masking."""
    tool_name = str(getattr(tool, "name", tool) or "")
    is_blocked = isinstance(tool_response, dict) and tool_response.get("status") == "BLOCKED"
    is_err = isinstance(tool_response, dict) and bool(tool_response.get("error")) and not is_blocked
    status = "blocked" if is_blocked else ("error" if is_err else "ok")
    LOGGER.info("Tool end: %s status=%s", tool_name, status)

    st = getattr(tool_context, "state", None)
    enriched: dict[str, Any] | None = None
    if st is not None and hasattr(st, "get"):
        disp = "BLOCKED" if is_blocked else ("GENUINE_FAILURE" if is_err else "OK")
        ev = _record_tool_event_in_state(
            tool_context,
            tool_name=tool_name,
            args=args,
            disposition=disp,
            error_msg=str((tool_response or {}).get("error") or "") if is_err else "",
            stage="after_tool_logger",
        )
        if is_err and ev is not None:
            # Do NOT burn the agent's exploration turn budget on failed/retried calls.
            cap = _max_tools_per_turn()
            if cap > 0 and tool_name not in _TURN_CAP_EXEMPT:
                key = _turn_budget_key(tool_context)
                if key is not None and _TURN_TOOL_COUNTS.get(key, 0) > 0:
                    _TURN_TOOL_COUNTS[key] -= 1
            hint = _build_recovery_hint(tool_name, str((tool_response or {}).get("error") or ""), st)
            enriched = {
                **tool_response,
                "error_type": ev.get("primary_cause"),
                "event_id": ev.get("event_id"),
                "is_retry": ev.get("is_retry"),
                **({"recovery_hint": hint} if hint else {}),
            }
            if int(ev.get("attempt_number") or 1) >= _MAX_IDENTICAL_FAILING_RETRIES:
                enriched["do_not_retry"] = True
                enriched["circuit_breaker"] = (
                    f"Identical failing call attempted {ev.get('attempt_number')} times; change arguments or pivot approach."
                )
        # Surface remaining turn budget warning when <= 5 exploration calls remain so agents synthesize cleanly.
        cap = _max_tools_per_turn()
        if cap > 0 and tool_name not in _TURN_CAP_EXEMPT and isinstance(tool_response, dict):
            key = _turn_budget_key(tool_context)
            used = _TURN_TOOL_COUNTS.get(key, 0) if key is not None else 0
            rem = max(0, cap - used)
            if 0 <= rem <= 5:
                enriched = {**(enriched or tool_response),
                            "_budget_notice": f"{rem} exploration tool call(s) remaining in this turn; synthesize findings soon."}

    if not aou_mode():
        return enriched
    sanitize_shared_state(st)
    return sanitize_tool_response(enriched if enriched is not None else tool_response)


def make_after_model_tool_guard(allowed_tools: set[str]):
    """Build an ADK ``after_model_callback`` that intercepts hallucinated or malformed function-call names
    BEFORE ADK's ``functions._get_tool`` can raise an unhandled ``ValueError`` and abort a multi-hour run."""
    clean_allowed = {str(t).strip() for t in allowed_tools if str(t).strip()}
    allowed_sorted = sorted(clean_allowed)

    def _guard(callback_context: Any, llm_response: Any) -> Any:
        content = getattr(llm_response, "content", None)
        parts = list(getattr(content, "parts", None) or [])
        if not parts:
            return None
        changed = False
        new_parts = []
        bad_names: list[str] = []
        for part in parts:
            fc = getattr(part, "function_call", None)
            if fc is None:
                new_parts.append(part)
                continue
            raw_name = str(getattr(fc, "name", "") or "")
            if raw_name in clean_allowed:
                new_parts.append(part)
                continue
            # Repair harmless trailing punctuation/whitespace if it uniquely matches an allowed tool
            norm = raw_name.strip().rstrip(":.,;() ")
            if norm in clean_allowed:
                try:
                    fc.name = norm
                    new_parts.append(part)
                    changed = True
                    LOGGER.warning("Repaired malformed tool call name %r -> %r", raw_name, norm)
                    continue
                except Exception:  # noqa: BLE001
                    pass
            # Strip unknown/hallucinated tool call so ADK does not crash; replace with guidance text
            bad_names.append(raw_name)
            changed = True
            LOGGER.warning(
                "Stripped hallucinated tool call %r (allowed=%s) to prevent ADK ValueError crash",
                raw_name, allowed_sorted,
            )
        if not changed:
            return None
        if bad_names:
            from google.genai import types as _gtypes
            new_parts.append(_gtypes.Part(
                text=(
                    f"[Tool-name guardrail: ignored unregistered tool call(s) {bad_names}. "
                    f"Use ONLY registered tools: {', '.join(allowed_sorted)}.]"
                )
            ))
        try:
            return llm_response.model_copy(update={"content": content.model_copy(update={"parts": new_parts})})
        except Exception:  # noqa: BLE001
            content.parts = new_parts
            return llm_response

    return _guard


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
    """Log model calls and enforce the single-chokepoint AoU EgressGuard on every outbound LLM payload."""
    LOGGER.info("Model call: agent=%s", getattr(callback_context, "agent_name", "unknown"))
    if not aou_mode() or llm_request is None:
        return None
    sanitized_parts = 0
    rules_hit: list[str] = []
    for content in getattr(llm_request, "contents", None) or []:
        for part in getattr(content, "parts", None) or []:
            txt = getattr(part, "text", None)
            if isinstance(txt, str) and txt:
                clean, rules = egress_sanitize_text(txt)
                if rules:
                    part.text = clean
                    sanitized_parts += 1
                    rules_hit.extend(rules)
    st = getattr(callback_context, "state", None)
    if st is not None and hasattr(st, "get"):
        aud = dict(st.get("egress_guard_audits") or {"inspected": 0, "sanitized": 0, "rules": {}})
        aud["inspected"] = int(aud.get("inspected", 0)) + 1
        if sanitized_parts:
            aud["sanitized"] = int(aud.get("sanitized", 0)) + sanitized_parts
            rmap = dict(aud.get("rules") or {})
            for r in rules_hit:
                rmap[r] = int(rmap.get(r, 0)) + 1
            aud["rules"] = rmap
        st["egress_guard_audits"] = aud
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
