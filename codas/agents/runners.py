"""Deterministic and orchestrating (BaseAgent) nodes in the CoDaS graph.

Deterministic nodes replace thin LLM wrappers that only invoked a single tool, saving 6-8 model calls per
outcome and removing prompt-compliance failure modes:

* ``SearchRunner`` (``search_agent``): executes ``run_discovery_round`` off the event loop and commits the
  round summary, Fact Sheet and signal map to shared memory.
* ``MethodRunner`` (``method_runner``): runs the next statistical and ML pool methods off the event loop.
* ``GapCheckRunner`` (``gapcheck_agent``): evaluates ``check_convergence`` deterministically and sets
  ``actions.escalate`` when the discovery loop should stop.
* ``ArtifactRunner`` (``artifact_agent``): formats grounded Fact Sheet and candidate tables deterministically
  without LLM hallucination risk.

Control-flow orchestrators close epistemic and verification loops:

* ``HypothesisGate`` (``hypothesis_gate``): inspects ``hypothesis_review`` before discovery opens; only when
  a registered hypothesis receives a critical flaw (score <= 2 on specificity, falsifiability, plausibility,
  testability or artefact_risk) does it invoke ``hypothesis_reviser`` (0 extra LLM calls when all pass).
* ``CandidateDebate`` (``candidate_debate``): runs per-candidate critic -> defender debates concurrently in
  isolated child session contexts, then merges debates and new analyses in deterministic order.
* ``GroundingGuardedReviser`` (``report_reviser``): wraps the report reviser with an automated numeric and
  citation grounding verification-repair loop (up to ``CODAS_GROUNDING_REPAIR_ROUNDS`` retries).
"""

from __future__ import annotations

import asyncio
import json
import os
from types import SimpleNamespace
from typing import Any, AsyncGenerator

from google.adk.agents import BaseAgent
from google.adk.events import Event, EventActions
from google.genai import types

from codas.agents import evidence_ledger, verifiers
from codas.agents.callbacks import report_grounding_audit
from codas.agents.tools import (
    analyses_counts,
    analyses_digest,
    check_convergence,
    debate_candidates,
    run_discovery_round,
    run_method_batch,
)
from codas.aou.privacy import aou_mode, mask_small_counts, mask_small_counts_in_text, sanitize_shared_state

METHODS_PER_ROUND = int(os.getenv("CODAS_METHODS_PER_ROUND", "1"))
DEBATE_CANDIDATES = int(os.getenv("CODAS_DEBATE_CANDIDATES", "5"))
GROUNDING_REPAIR_ROUNDS = int(os.getenv("CODAS_GROUNDING_REPAIR_ROUNDS", "2"))
_CRITICAL_REVIEW_KEYS = ("specificity", "falsifiability", "plausibility", "testability", "artefact_risk")
_CHILD_TEMP_KEYS = {"debate_candidate", "candidate_critique", "candidate_defense", "debate_verdict",
                    "candidate_judgment"}
_DEBATE_TEXT_LIMIT = 4000


def _state_diff(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Keys added or changed between ``before`` and ``after`` (avoids rewriting unchanged keys)."""
    delta: dict[str, Any] = {}
    for k, v in after.items():
        if k not in before or before[k] != v:
            delta[k] = v
    return delta


class SearchRunner(BaseAgent):
    """Deterministic runner for ``run_discovery_round``, computing off the asyncio event loop."""

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        before = dict(ctx.session.state)
        working = dict(before)
        tctx = SimpleNamespace(state=working, actions=SimpleNamespace(escalate=False))
        summary = await asyncio.to_thread(run_discovery_round, tctx)
        delta = _state_diff(before, working)
        if aou_mode():
            sanitize_shared_state(delta)
            summary = mask_small_counts(summary)
        if isinstance(summary, dict) and "error" in summary:
            text = f"Discovery round failed: {summary['error']}"
        else:
            top = ", ".join(f"{c['feature']} (rho={c['rho']}, {c['verdict']})"
                            for c in (summary.get("passing_candidates") or [])[:5]) or "none"
            text = (f"Round {summary.get('round')}: {summary.get('validated_count', 0)} validated "
                    f"(of {summary.get('evaluated_count', 0)} evaluated), "
                    f"{summary.get('ml_metric_name')}={summary.get('ml_metric_value')} "
                    f"(above_chance={summary.get('ml_above_chance')}); top passing: {top}.")
        if aou_mode():
            text = mask_small_counts_in_text(text)
        yield Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                    content=types.Content(role="model", parts=[types.Part(text=text)]),
                    actions=EventActions(state_delta=delta))


class MethodRunner(BaseAgent):
    """Runs the next statistical and ML methods on the latest round's candidates."""

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        state = dict(ctx.session.state)
        try:
            # Off the event loop: the methods take minutes, and a blocked loop holds back the outcome's
            # time limit and every other coroutine until they finish.
            delta = await asyncio.to_thread(run_method_batch, state, METHODS_PER_ROUND)
            text = "Methods run this round:\n" + "\n".join(
                line for line in delta["analyses_digest"].splitlines()
                if f"round {max(len(state.get('rounds') or []) - 1, 0)} " in line) if delta["rounds"] else "No round yet."
        except Exception as exc:  # noqa: BLE001 - a failed method batch must not stop the loop
            delta, text = {"next_methods": []}, f"Method runner could not run: {type(exc).__name__}: {exc}"
        yield Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                    content=types.Content(role="model", parts=[types.Part(text=text)]),
                    actions=EventActions(state_delta=delta))


class GapCheckRunner(BaseAgent):
    """Deterministic loop controller calling ``check_convergence`` and escalating on convergence."""

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        tctx = SimpleNamespace(state=dict(ctx.session.state), actions=SimpleNamespace(escalate=False))
        verdict = check_convergence(tctx)
        reason = str(verdict.get("reason") or "Convergence check completed.")
        if aou_mode():
            reason = mask_small_counts_in_text(reason)
        yield Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                    content=types.Content(role="model", parts=[types.Part(text=reason)]),
                    actions=EventActions(escalate=bool(tctx.actions.escalate)))


class ArtifactRunner(BaseAgent):
    """Deterministic Fact Sheet and candidate table packager (no LLM hallucination risk)."""

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        fs = state.get("fact_sheet") or {}
        rounds = state.get("rounds") or []
        last = rounds[-1] if rounds else {}
        lines = [
            f"### Grounded Discovery Artifacts ({fs.get('target_column', state.get('target_column', 'target'))})",
            f"- Rows: {fs.get('rows', 'n/a')}, Rounds: {len(rounds)}, Validated: {last.get('validated_count', 0)}",
            f"- Held-out ML: {last.get('ml_metric_name', 'n/a')} = {last.get('ml_metric_value', 'n/a')} "
            f"(above chance: {last.get('ml_above_chance', 'n/a')})",
            "",
            "| feature | verdict | rho | q | adjusted_rho | failed_checks |",
            "|---|---|---|---|---|---|",
        ]
        for c in last.get("passing_candidates") or []:
            failed = ", ".join(c.get("failed_checks") or []) or "-"
            lines.append(f"| {c.get('feature')} | {c.get('verdict')} | {c.get('rho')} | {c.get('q')} | "
                         f"{c.get('adjusted_rho')} | {failed} |")
        syn = state.get("synthesized_phenotypes") or []
        if syn:
            lines += ["", f"#### Synthesized temporal phenotypes ({len(syn)})",
                      *(f"- `{s.get('column')}` (ICC={s.get('reliability_icc')}, gen={s.get('generation', 0)}): "
                        f"{s.get('rationale', '')}" for s in syn[:8])]
        board = str(state.get("evidence_board") or "").strip()
        if board and "No candidate evidence" not in board:
            lines += ["", "#### Lossless Evidence Board", "", board]
        md = "\n".join(lines)
        if aou_mode():
            md = mask_small_counts_in_text(md)
        yield Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                    content=types.Content(role="model", parts=[types.Part(text=md)]),
                    actions=EventActions(state_delta={"artifacts": md}))


class HypothesisGate(BaseAgent):
    """Outcome-blind Phase A quality gate: invokes ``hypothesis_reviser`` only when the referee flags
    a critical flaw (score <= 2 on specificity, falsifiability, plausibility, testability or artefact_risk)."""

    conditional_children: bool = True

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        reviews = list(ctx.session.state.get("hypothesis_review") or [])
        flagged = [
            r for r in reviews
            if any(isinstance((r.get("scores") or {}).get(k), (int, float)) and r["scores"][k] <= 2
                   for k in _CRITICAL_REVIEW_KEYS)
        ]
        if not flagged or not self.sub_agents:
            yield Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                        content=types.Content(role="model", parts=[types.Part(
                            text="All registered hypotheses cleared referee quality gate; proceeding.")]))
            return
        yield Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                    content=types.Content(role="model", parts=[types.Part(
                        text=f"Referee flagged {len(flagged)} hypothesis(es) for pre-discovery revision/pruning.")]),
                    actions=EventActions(state_delta={"flagged_hypothesis_reviews": flagged}))
        for agent in self.sub_agents:
            async for event in agent.run_async(ctx):
                yield event


def _analysis_key(rec: dict[str, Any]) -> str:
    return json.dumps({"tool": rec.get("tool"), "args": rec.get("args"),
                       "confounders": sorted(rec.get("confounders") or [])}, sort_keys=True, default=str)


class CandidateDebate(BaseAgent):
    """Debates each final candidate concurrently with isolated child session state (critic -> defender)."""

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        parent_state = dict(ctx.session.state)
        candidates = debate_candidates(parent_state, DEBATE_CANDIDATES)
        if not candidates:
            return
        base_analyses = list(parent_state.get("analyses") or [])
        base_explored = list(parent_state.get("methods_explored") or [])

        async def _debate_one(idx: int, candidate: dict[str, Any]) -> tuple[dict[str, Any], list[Event], dict[str, Any]]:
            child_state = dict(parent_state)
            child_state["analyses"] = list(base_analyses)
            child_state["methods_explored"] = list(base_explored)
            child_state.update(debate_candidate=candidate, candidate_critique="", candidate_defense="",
                               debate_verdict={})
            branch = f"{ctx.branch}.{self.name}_{idx}" if ctx.branch else f"{self.name}_{idx}"
            starter = Event(
                author=self.name,
                invocation_id=ctx.invocation_id,
                branch=branch,
                content=types.Content(role="model", parts=[types.Part(
                    text=f"Debating candidate {candidate['feature']}.")]),
            )
            child_session = ctx.session.model_copy(update={"state": child_state, "events": [starter]})
            sub_ctx = ctx.model_copy(update={"session": child_session, "branch": branch})
            collected: list[Event] = []
            for agent in self.sub_agents:
                async for event in agent.run_async(sub_ctx):
                    child_session.events.append(event)
                    if event.actions and event.actions.state_delta:
                        child_session.state.update(event.actions.state_delta)
                        # Strip child-local keys from forwarded events so parent state is merged cleanly once.
                        cleaned = {k: v for k, v in event.actions.state_delta.items()
                                   if k not in _CHILD_TEMP_KEYS
                                   and k not in ("analyses", "analyses_digest", "analyses_counts", "methods_explored",
                                                 "evidence_ledger", "consistency_flags", "evidence_board")
                                   and (k not in parent_state or parent_state[k] != v)}
                        event = event.model_copy(update={
                            "actions": event.actions.model_copy(update={"state_delta": cleaned})
                        })
                    collected.append(event)
            # Self-healing contract guard: if the final adjudicator omitted record_debate, nudge it once.
            if not child_session.state.get("debate_verdict") and self.sub_agents:
                judge = self.sub_agents[-1]
                nudge = Event(
                    author=self.name,
                    invocation_id=ctx.invocation_id,
                    branch=branch,
                    content=types.Content(role="user", parts=[types.Part(
                        text=f"Reminder: you must call record_debate(feature={candidate['feature']!r}, verdict=..., "
                             "reason=..., evidence=..., confidence=...) to record the final ruling now.")]),
                )
                child_session.events.append(nudge)
                async for event in judge.run_async(sub_ctx):
                    child_session.events.append(event)
                    if event.actions and event.actions.state_delta:
                        child_session.state.update(event.actions.state_delta)
                        cleaned = {k: v for k, v in event.actions.state_delta.items()
                                   if k not in _CHILD_TEMP_KEYS
                                   and k not in ("analyses", "analyses_digest", "analyses_counts", "methods_explored",
                                                 "evidence_ledger", "consistency_flags", "evidence_board")
                                   and (k not in parent_state or parent_state[k] != v)}
                        event = event.model_copy(update={
                            "actions": event.actions.model_copy(update={"state_delta": cleaned})
                        })
                    collected.append(event)
            verdict = child_session.state.get("debate_verdict") or {}
            entry = {
                "feature": candidate["feature"],
                "verdict": verdict.get("verdict", "not recorded"),
                "confidence": verdict.get("confidence", "medium"),
                "judge": verdict.get("judge", "candidate_judge"),
                "reason": verdict.get("reason", ""),
                "evidence": verdict.get("evidence", ""),
                "critique": str(child_session.state.get("candidate_critique") or "")[:_DEBATE_TEXT_LIMIT],
                "defense": str(child_session.state.get("candidate_defense") or "")[:_DEBATE_TEXT_LIMIT],
            }
            return entry, collected, child_session.state

        results = await asyncio.gather(*(_debate_one(i, c) for i, c in enumerate(candidates)))

        debates = list(parent_state.get("candidate_debates") or [])
        seen_keys = {_analysis_key(a) for a in base_analyses}
        merged_analyses = list(base_analyses)
        merged_explored = list(base_explored)

        for candidate, (entry, collected, child_state) in zip(candidates, results):
            yield self._event(ctx, f"Debating candidate {candidate['feature']}.", {})
            for event in collected:
                yield event
            debates.append(entry)
            for rec in child_state.get("analyses") or []:
                rk = _analysis_key(rec)
                if rk not in seen_keys:
                    seen_keys.add(rk)
                    merged_analyses.append(rec)
            for m in child_state.get("methods_explored") or []:
                if m not in merged_explored:
                    merged_explored.append(m)
            yield self._event(ctx, f"Verdict on {candidate['feature']}: {entry['verdict']}.", {})

        delta: dict[str, Any] = {"candidate_debates": debates}
        if len(merged_analyses) > len(base_analyses):
            digest = analyses_digest(merged_analyses)
            delta.update(
                analyses=merged_analyses,
                methods_explored=merged_explored,
                analyses_digest=mask_small_counts_in_text(digest) if aou_mode() else digest,
                analyses_counts=analyses_counts(merged_analyses),
            )
        merged_state = {**parent_state, **delta}
        ledger, flags, board = evidence_ledger.build_ledger(merged_state)
        delta.update(
            evidence_ledger=mask_small_counts(ledger) if aou_mode() else ledger,
            consistency_flags=mask_small_counts(flags) if aou_mode() else flags,
            evidence_board=mask_small_counts_in_text(board) if aou_mode() else board,
        )
        yield self._event(ctx, f"Completed {len(candidates)} candidate debate(s).", delta)

    def _event(self, ctx: Any, text: str, delta: dict[str, Any]) -> Event:
        return Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                     content=types.Content(role="model", parts=[types.Part(text=text)]),
                     actions=EventActions(state_delta=delta))


def _format_grounding_feedback(issues: dict[str, Any] | None) -> str:
    return verifiers.format_repair_feedback(issues)


class GroundingGuardedReviser(BaseAgent):
    """Runs the report reviser and loops up to ``max_repairs`` times until numeric, citation, consistency,
    overclaim, and TRIPOD+AI verification checks pass; appends visible audit footers only if issues persist."""

    output_key: str = "report"
    max_repairs: int = GROUNDING_REPAIR_ROUNDS

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        if not self.sub_agents:
            return
        reviser = self.sub_agents[0]
        attempts = max(1, int(self.max_repairs) + 1)
        for attempt in range(attempts):
            is_last = attempt == attempts - 1
            feedback = _format_grounding_feedback(
                ctx.session.state.get("verification_audit") or ctx.session.state.get("grounding_issues")
            )
            if attempt > 0 and not feedback:
                break
            delta: dict[str, Any] = {"_grounding_repair_active": not is_last,
                                     "grounding_repair_feedback": feedback or "None"}
            ctx.session.state.update(delta)
            yield Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                        content=types.Content(role="model", parts=[types.Part(
                            text=f"Report revision pass {attempt + 1}/{attempts}.")]),
                        actions=EventActions(state_delta=delta))
            async for event in reviser.run_async(ctx):
                if event.actions and event.actions.state_delta:
                    ctx.session.state.update(event.actions.state_delta)
                yield event
            # Re-run deterministic verification suite on the updated report.
            audit_ctx = SimpleNamespace(state=ctx.session.state)
            report_grounding_audit(audit_ctx)
            audit = ctx.session.state.get("verification_audit") or {}
            issues = ctx.session.state.get("grounding_issues") or {}
            clean = (bool(audit.get("passed")) if "passed" in audit else
                     not (issues.get("ungrounded") or issues.get("unverified_citations")
                          or issues.get("chance_conflict") or issues.get("undisclosed_flags")
                          or issues.get("overclaim_flags") or issues.get("privacy_issues")))
            if clean or is_last:
                break
        # Publish final audited report and clear internal repair flag.
        final_delta: dict[str, Any] = {
            "report": ctx.session.state.get("report", ""),
            "_grounding_repair_active": False,
            "grounding_issues": ctx.session.state.get("grounding_issues") or {},
            "verification_audit": ctx.session.state.get("verification_audit") or {},
        }
        yield Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                    content=types.Content(role="model", parts=[types.Part(text="Report verification completed.")]),
                    actions=EventActions(state_delta=final_delta))
