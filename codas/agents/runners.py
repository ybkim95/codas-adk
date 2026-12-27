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
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncGenerator

from google.adk.agents import BaseAgent
from google.adk.events import Event, EventActions
from google.genai import types

from codas.agents import blackboard, evidence_ledger, hypothesis_lifecycle, verifiers
from codas.agents.callbacks import report_grounding_audit
from codas.agents.tools import (
    analyses_counts,
    analyses_digest,
    backscore_synthesized_phenotypes,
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
        await asyncio.to_thread(backscore_synthesized_phenotypes, working)
        # Surprise-driven discovery scan (strictly discovery split, aggregate-only, once on Round 1)
        if not working.get("surprise_scanned") and working.get("csv_path") and working.get("target_column"):
            def _run_surprise() -> dict[str, Any]:
                from codas.core import surprise as surprise_mod
                from codas.core.data import read_csv_dataset

                df = read_csv_dataset(Path(str(working["csv_path"])))
                excl = set(working.get("excluded_columns") or []) | set(working.get("context_columns") or []) | set(working.get("availability_columns") or [])
                excl |= {str(working.get("target_column") or ""), str(working.get("survival_time_column") or ""), str(working.get("competing_event_column") or "")}
                feats = [c for c in df.columns if c not in excl]
                strata = [c for c in (working.get("confounder_columns") or []) if c in df.columns]
                return surprise_mod.scan_surprises(df, feats, str(working["target_column"]), strata)

            try:
                surp = await asyncio.to_thread(_run_surprise)
                working["surprise_scanned"] = True
                working["surprise_findings"] = {k: v for k, v in surp.items() if k != "summary"}
                s_txt = str(surp.get("summary") or "")
                working["surprise_board"] = mask_small_counts_in_text(s_txt) if aou_mode() else s_txt
            except Exception:  # noqa: BLE001
                working["surprise_scanned"] = True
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


class SupervisorMonitor(BaseAgent):
    """Deterministic Orchestrator Monitor inside ``discovery_loop`` (runs right before ``gapcheck_agent``).

    Monitors agent compliance, enforces the cross-agent error-propagation firewall on intermediate prose,
    auto-surfaces unaddressed contradictions as structured conflicts on the Blackboard, and emits a crisp
    ``supervisor_directive`` steering the next round or reporting phase."""

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        state = dict(ctx.session.state)
        round_no = len(state.get("rounds") or [])
        conflicts = [dict(c) for c in state.get("open_conflicts") or []]
        messages = list(state.get("agent_board") or [])
        hyps = hypothesis_lifecycle.seed_from_preregistered(state)

        # 1. Error-propagation firewall on intermediate round prose
        fw_warnings = blackboard.audit_handoff_text(state)

        # 2. Auto-detect unaddressed severe consistency flags -> register structured conflict if none open
        flags = list(state.get("consistency_flags") or [])
        severe_kinds = {"sign_flip", "wear_proxy_risk", "ph_violation", "missingness_bias",
                        "incumbent_collapse", "competing_risk_bias"}
        test_hint = {
            "sign_flip": "run_multivariable_model + run_subgroup_analysis to identify confounder/suppression source",
            "wear_proxy_risk": "run_sensitivity_battery + declare wear-days confounders or synthesize wear-orthogonal construct",
            "ph_violation": "run_ph_diagnostics + 365d landmark lag to distinguish time-varying hazard from reverse causation",
            "missingness_bias": "run_missingness_audit + verify imputed vs complete-case concordance",
            "incumbent_collapse": "run_incumbent_benchmark + synthesize_phenotype orthogonal to standard incumbents",
            "competing_risk_bias": "run_competing_risk_analysis to reconcile cause-specific HR vs Fine-Gray sHR",
        }
        for fl in flags:
            kind = str(fl.get("kind") or "")
            feat = str(fl.get("feature") or "")
            if kind not in severe_kinds or not feat:
                continue
            already = any(c.get("feature") == feat and kind in str(c.get("position_b") or "") for c in conflicts)
            if not already:
                conflicts.append({
                    "id": f"C{len(conflicts) + 1}",
                    "round": round_no,
                    "opened_by": "supervisor_monitor",
                    "feature": feat,
                    "severity": "high" if kind in ("sign_flip", "wear_proxy_risk", "ph_violation", "competing_risk_bias") else "medium",
                    "position_a": f"Candidate {feat} passed discovery screen",
                    "position_b": f"Automated consistency check flagged {kind}: {fl.get('detail')}",
                    "deciding_test": test_hint.get(kind, "targeted sensitivity verification"),
                    "evidence_ref": f"consistency_flag:{kind}",
                    "status": "open",
                    "resolution": None,
                    "resolved_by": None,
                    "resolution_evidence": None,
                })

        # 3. Check silent/missing round outputs
        expected_keys = ("statistical_interpretation", "ml_interpretation", "critique", "defense")
        silent = [k for k in expected_keys if not str(state.get(k) or "").strip()]

        # 4. Early-Exit Fast-Fail detection for null / fully confounded outcomes (scalable cost control)
        open_c = [c for c in conflicts if c.get("status") == "open"]
        rounds = list(state.get("rounds") or [])
        latest_passing = (rounds[-1].get("passing_candidates") if rounds else []) or []
        design_changed = int(state.get("design_revision") or 0) > int((rounds[-1].get("design_revision") or 0) if rounds else 0)
        unscreened = int(state.get("unscreened_features") or 0) > 0
        all_working_closed = bool(hyps) and all(
            h.get("status") in ("FALSIFIED", "CONCEDED") for h in hyps
        )
        any_live_hyp = any(h.get("status") in ("SUPPORTED", "REFINED") for h in hyps)
        fast_fail_enabled = os.getenv("CODAS_FAST_FAIL", "1").strip().lower() not in ("0", "false", "no", "off")
        fast_fail_null = bool(
            fast_fail_enabled
            and not latest_passing
            and not open_c
            and not design_changed
            and not unscreened
            and not any_live_hyp
            and (round_no >= 2 or (round_no >= 1 and all_working_closed))
        )

        # 5. Build concise Supervisor Directive for downstream / next-round agents
        directives: list[str] = [f"Supervisor Monitor (after round {round_no}):"]
        if fw_warnings:
            for w in fw_warnings[:4]:
                nums = ", ".join(f"{x['keyword']} {x['value']:g}" for x in w["ungrounded_numbers"][:4])
                cits = ", ".join(w["unverified_citations"][:4])
                directives.append(f"- [ERROR-PROPAGATION FIREWALL] Do NOT propagate unverified claims from "
                                  f"`{w['source_key']}` ({'nums: ' + nums if nums else ''}"
                                  f"{'; ' if nums and cits else ''}{'cits: ' + cits if cits else ''}). "
                                  "Rely ONLY on the lossless Evidence Board.")
        if open_c:
            directives.append(f"- [CONFLICT RESOLUTION] {len(open_c)} open conflict(s) require empirical resolution:")
            for c in open_c[:5]:
                directives.append(f"  * [{c['id']}] {c['feature']}: run {c['deciding_test']} and call resolve_conflict.")
        if fast_fail_null:
            directives.append("- [FAST-FAIL EARLY EXIT] Zero surviving candidates after adjustment/falsification and "
                              "zero unresolved conflicts; terminating loop cleanly and skipping unnecessary deep "
                              "literature sweeps.")
        untested_ap = [h["feature"] for h in hyps if h.get("origin") == "a_priori" and h.get("status") == "UNDER_TEST"]
        if untested_ap:
            directives.append(f"- [HYPOTHESIS LIFECYCLE] Update working status (SUPPORTED / REFINED / CHALLENGED / "
                              f"FALSIFIED after deeper checks) for: {', '.join(untested_ap[:5])}.")
        if silent:
            directives.append(f"- [COMPLIANCE] Silent step outputs this round: {', '.join(silent)}.")
        if len(directives) == 1:
            directives.append("- All agents compliant; zero firewall alerts and zero open conflicts.")

        directive_text = "\n".join(directives)
        collab_board = blackboard.format_board(messages, conflicts)
        hyp_board = hypothesis_lifecycle.format_board(hyps)
        if aou_mode():
            directive_text = mask_small_counts_in_text(directive_text)
            collab_board = mask_small_counts_in_text(collab_board)
            hyp_board = mask_small_counts_in_text(hyp_board)

        log_entry = {
            "round": round_no,
            "silent_keys": silent,
            "firewall_alerts": len(fw_warnings),
            "open_conflicts": len(open_c),
            "working_hypotheses": len(hyps),
            "fast_fail_null": fast_fail_null,
        }
        # 4b. Dynamic Specialist Routing Hints (used by SpecialistRouter to dispatch frontier CodeAct specialist)
        high_open = [c for c in open_c if c.get("severity") == "high"]
        routing_hints = {
            "invoke_specialist": bool(high_open),
            "reasons": [f"{c['id']}:{c['feature']}" for c in high_open[:4]],
            "round": round_no,
        }
        delta = {
            "open_conflicts": conflicts,
            "collaboration_board": collab_board,
            "working_hypotheses": hyps,
            "hypothesis_board": hyp_board,
            "handoff_firewall_warnings": fw_warnings,
            "supervisor_directive": directive_text,
            "fast_fail_null": fast_fail_null,
            "routing_hints": routing_hints,
            "supervisor_log": list(state.get("supervisor_log") or []) + [log_entry],
        }
        yield Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                    content=types.Content(role="model", parts=[types.Part(text=directive_text)]),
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


class SpecialistRouter(BaseAgent):
    """Dynamic Specialist Router inside ``discovery_loop``: dispatches the frontier CodeAct
    ``methodological_specialist`` ONLY when ``SupervisorMonitor`` detects unresolved high-severity
    conflicts or methodological anomalies (0 extra LLM calls on clean rounds)."""

    conditional_children: bool = True

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        state = dict(ctx.session.state)
        hints = state.get("routing_hints") or {}
        if not hints.get("invoke_specialist") or not self.sub_agents:
            yield Event(
                author=self.name,
                invocation_id=ctx.invocation_id,
                branch=ctx.branch,
                content=types.Content(role="model", parts=[types.Part(
                    text="Specialist router: no high-severity anomalies requiring frontier specialist intervention."
                )]),
            )
            return
        reasons = ", ".join(hints.get("reasons") or [])
        yield Event(
            author=self.name,
            invocation_id=ctx.invocation_id,
            branch=ctx.branch,
            content=types.Content(role="model", parts=[types.Part(
                text=f"Specialist router: dispatching methodological_specialist for high-severity conflict(s): {reasons}."
            )]),
        )
        for agent in self.sub_agents:
            async for event in agent.run_async(ctx):
                yield event


class EvolutionGate(BaseAgent):
    """Mandatory Phenotype Evolution Gate inside ``discovery_loop``: after Round 1 discovery evidence
    and fitness backscoring, dispatches ``phenotype_evolver`` when Gen-0 phenotypes have not yet been
    evolved into Gen-1/Gen-2 descendants (targeting Physiological Resilience, Cross-Modal Decoupling,
    Baseline Drift, incumbent orthogonalization, or wear-bias removal)."""

    conditional_children: bool = True

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        from codas.agents.tools import _SYNTHESIS_BUDGET

        state = dict(ctx.session.state)
        round_no = len(state.get("rounds") or [])
        syn = list(state.get("synthesized_phenotypes") or [])
        has_panels = bool(
            state.get("days_path") or state.get("hours_path")
            or state.get("days_csv_path") or state.get("hours_csv_path")
            or state.get("panel_csv_path") or state.get("minute_signals_path")
        )
        gen_ge1 = sum(1 for s in syn if int(s.get("generation") or 0) >= 1)
        evo_runs = int(state.get("evolution_gate_runs") or 0)
        fast_fail = bool(state.get("fast_fail_null"))

        should_run = bool(
            self.sub_agents
            and has_panels
            and not fast_fail
            and round_no >= 1
            and evo_runs < 2
            and gen_ge1 < 2
            and len(syn) < _SYNTHESIS_BUDGET
        )
        if not should_run:
            yield Event(
                author=self.name,
                invocation_id=ctx.invocation_id,
                branch=ctx.branch,
                content=types.Content(role="model", parts=[types.Part(
                    text=f"EvolutionGate: skipped (round={round_no}, gen>=1={gen_ge1}, total_syn={len(syn)}/{_SYNTHESIS_BUDGET})."
                )]),
            )
            return

        # Build concise failure-informed evolution brief for phenotype_evolver
        lines = [
            f"Mandatory Phenotype Evolution Pass #{evo_runs + 1} (after round {round_no}, budget {len(syn)}/{_SYNTHESIS_BUDGET}):",
            "Current synthesized phenotypes, Gate-M measurement validity & fitness diagnostics:",
        ]
        for s in syn:
            ev = s.get("evolution") or {}
            gm = s.get("measurement_validity_gate") or {}
            warns = ", ".join(s.get("code_audit_warnings") or []) or "none"
            lines.append(
                f"- `{s.get('column')}` (panel={s.get('panel', 'day')}, gen={s.get('generation', 0)}, "
                f"ICC={s.get('reliability_icc')}, gate_m={gm.get('status', 'n/a')}, "
                f"change_sb={gm.get('change_reliability_sb')}, wear_rho={s.get('max_wear_rho')}, "
                f"inc_rho={s.get('max_incumbent_rho')}, fitness={ev.get('fitness')}, "
                f"inc_r2={ev.get('incremental_r2_est')}, resid_p={ev.get('residual_p')}, "
                f"half_ok={ev.get('half_split_consistent')}, code_warnings={warns}, "
                f"reason={s.get('fitness_reason')})"
            )
        lines.append(
            "Mechanism-first & measurement-validity mutation guidance: "
            "(1) if inc_rho >= 0.70, evolve an orthogonal dynamical construct that removes shared volume or resting baseline collinearity; "
            "(2) if gate_m warns on low longitudinal change reliability (change_sb < 0.55) or static ICC, use variance-stabilized / shrinkage / multi-bin aggregation invariant to observation count and calendar shifts; "
            "(3) exploit the highest-resolution longitudinal or intraday store available in optional_tables_note (`minute`, `hour`, `day`, or `period`) and ensure exact mathematical fidelity to the claimed physiological mechanism."
        )
        flags = list(state.get("consistency_flags") or [])
        if flags:
            lines.append("Active failure modes / consistency flags to mutate around:")
            for fl in flags[:6]:
                lines.append(f"  * {fl.get('feature')}: {fl.get('kind')} — {str(fl.get('detail') or '')[:140]}")
        brief = "\n".join(lines)
        if aou_mode():
            brief = mask_small_counts_in_text(brief)
        yield Event(
            author=self.name,
            invocation_id=ctx.invocation_id,
            branch=ctx.branch,
            content=types.Content(role="model", parts=[types.Part(
                text=f"EvolutionGate: dispatching phenotype_evolver (gen>=1={gen_ge1}, total={len(syn)}/{_SYNTHESIS_BUDGET})."
            )]),
            actions=EventActions(state_delta={"evolution_brief": brief, "evolution_gate_runs": evo_runs + 1}),
        )
        for agent in self.sub_agents:
            async for event in agent.run_async(ctx):
                yield event


class DeepResearchGate(BaseAgent):
    """Cost-aware scalable gate around Phase D/E literature sweeps (mechanism || novelty):
    skips expensive multi-query literature searches when ``fast_fail_null`` triggered with zero
    surviving candidates and zero upheld debate verdicts; runs normally on all positive runs."""

    conditional_children: bool = True

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        state = dict(ctx.session.state)
        rounds = list(state.get("rounds") or [])
        latest_passing = (rounds[-1].get("passing_candidates") if rounds else []) or []
        upheld = [d for d in state.get("candidate_debates") or []
                  if str(d.get("verdict") or "").lower() in ("hold", "support", "uphold", "qualify")]
        if state.get("fast_fail_null") and not latest_passing and not upheld:
            note = "Skipped deep literature sweep (fast-fail null outcome: zero surviving candidates after adjustment/falsification)."
            yield Event(
                author=self.name,
                invocation_id=ctx.invocation_id,
                branch=ctx.branch,
                content=types.Content(role="model", parts=[types.Part(text=note)]),
                actions=EventActions(state_delta={"mechanisms": note, "novelty": note}),
            )
            return
        yield Event(
            author=self.name,
            invocation_id=ctx.invocation_id,
            branch=ctx.branch,
            content=types.Content(role="model", parts=[types.Part(
                text="Proceeding to parallel mechanism and novelty literature sweep."
            )]),
        )
        for agent in self.sub_agents:
            async for event in agent.run_async(ctx):
                yield event


class HypothesisGate(BaseAgent):
    """Outcome-blind Phase A quality & novelty gate: invokes ``hypothesis_reviser`` when the referee flags
    a critical validity flaw (score <= 2 on specificity, falsifiability, plausibility, testability or
    artefact_risk), OR when a non-established / synthesized hypothesis scores novelty <= 2, OR when a slate
    of >= 4 registered hypotheses contains zero high-novelty (novelty >= 4) candidates."""

    conditional_children: bool = True

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        reviews = list(state.get("hypothesis_review") or [])
        reg_by_feat = {str(h.get("feature") or ""): h for h in (state.get("a_priori_hypotheses") or []) if isinstance(h, dict)}
        flagged: list[dict[str, Any]] = []
        for r in reviews:
            scores = r.get("scores") or {}
            feat = str(r.get("feature") or "")
            reg = reg_by_feat.get(feat) or {}
            has_validity_flaw = any(
                isinstance(scores.get(k), (int, float)) and scores[k] <= 2
                for k in _CRITICAL_REVIEW_KEYS
            )
            decl_k = str(reg.get("declared_knownness") or "").lower()
            is_claimed_novel = decl_k in {"emerging", "unexplored"} or feat.startswith("syn_")
            nov = scores.get("novelty")
            has_novelty_flaw = bool(is_claimed_novel and isinstance(nov, (int, float)) and nov <= 2)
            has_proximity_dup = bool(r.get("proximity_overlap_with"))
            if has_validity_flaw or has_novelty_flaw or has_proximity_dup:
                entry = dict(r)
                if has_proximity_dup and not has_validity_flaw and not has_novelty_flaw:
                    entry["gate_reason"] = f"proximity_duplicate_with:{r.get('proximity_overlap_with')}"
                elif has_novelty_flaw and not has_validity_flaw:
                    entry["gate_reason"] = "claimed_novel_or_synthesized_scored_low_novelty"
                flagged.append(entry)

        # Portfolio-level novelty guard: a multi-hypothesis registration (>= 4 items) with ZERO novelty >= 4
        # candidates is an all-textbook slate and must be sharpened before spending holdout alpha.
        if not flagged and len(reg_by_feat) >= 4 and reviews:
            max_nov = max(
                (r.get("scores", {}).get("novelty", 0) for r in reviews
                 if isinstance((r.get("scores") or {}).get("novelty"), (int, float))),
                default=0,
            )
            if max_nov < 4:
                flagged = [{**r, "gate_reason": "portfolio_lacks_high_novelty_candidate"} for r in reviews]

        if not flagged or not self.sub_agents:
            yield Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                        content=types.Content(role="model", parts=[types.Part(
                            text="All registered hypotheses cleared referee quality and novelty gate; proceeding.")]))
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

        _ISOLATED_MUTABLE_KEYS = (
            "analyses", "methods_explored", "open_conflicts", "agent_board",
            "working_hypotheses", "tool_event_ledger", "tool_error_telemetry", "tool_blocked_telemetry",
        )
        _STRIP_CHILD_DELTA_KEYS = (
            "analyses", "analyses_digest", "analyses_counts", "methods_explored",
            "evidence_ledger", "consistency_flags", "evidence_board",
            "open_conflicts", "agent_board", "collaboration_board",
            "working_hypotheses", "hypothesis_board",
            "tool_event_ledger", "tool_error_telemetry", "tool_blocked_telemetry",
        )

        async def _debate_one(idx: int, candidate: dict[str, Any]) -> tuple[dict[str, Any], list[Event], dict[str, Any]]:
            child_state = dict(parent_state)
            for mk in _ISOLATED_MUTABLE_KEYS:
                if mk in parent_state and parent_state[mk] is not None:
                    child_state[mk] = copy.deepcopy(parent_state[mk])
            child_state["analyses"] = copy.deepcopy(base_analyses)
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
                                   and k not in _STRIP_CHILD_DELTA_KEYS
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
                                   and k not in _STRIP_CHILD_DELTA_KEYS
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

        # Merge conflict resolutions, new conflicts, blackboard messages, working hypotheses, and tool telemetry
        # deterministically across parallel debate branches (zero lost updates, zero shared-dict races).
        merged_conflicts = [copy.deepcopy(c) for c in parent_state.get("open_conflicts") or []]
        by_cid = {c.get("id"): c for c in merged_conflicts if c.get("id")}
        by_c_sig = {
            (c.get("feature"), c.get("deciding_test"), c.get("position_a")): c
            for c in merged_conflicts
        }
        base_board = [copy.deepcopy(m) for m in parent_state.get("agent_board") or []]
        seen_msg_sigs = {
            (m.get("from"), m.get("to"), m.get("type"), m.get("feature"), m.get("summary"), m.get("evidence_ref"))
            for m in base_board
        }
        merged_board = list(base_board)

        merged_hyps = [copy.deepcopy(h) for h in parent_state.get("working_hypotheses") or []]
        hyps_by_feat = {h.get("feature"): h for h in merged_hyps if h.get("feature")}

        merged_tool_ledger = [copy.deepcopy(e) for e in parent_state.get("tool_event_ledger") or []]
        seen_evt_ids = {e.get("event_id") for e in merged_tool_ledger if isinstance(e, dict) and e.get("event_id")}

        for _cand, (_entry, _collected, child_state) in zip(candidates, results):
            for cc in child_state.get("open_conflicts") or []:
                cid = cc.get("id")
                csig = (cc.get("feature"), cc.get("deciding_test"), cc.get("position_a"))
                if cid in by_cid and by_cid[cid].get("feature") == cc.get("feature"):
                    if cc.get("status") == "resolved" and by_cid[cid].get("status") != "resolved":
                        by_cid[cid].update(copy.deepcopy(cc))
                elif csig not in by_c_sig:
                    new_c = copy.deepcopy(cc)
                    new_c["id"] = f"C{len(merged_conflicts) + 1}"
                    merged_conflicts.append(new_c)
                    by_cid[new_c["id"]] = new_c
                    by_c_sig[csig] = new_c
            for mm in child_state.get("agent_board") or []:
                msig = (mm.get("from"), mm.get("to"), mm.get("type"), mm.get("feature"), mm.get("summary"), mm.get("evidence_ref"))
                if msig not in seen_msg_sigs:
                    seen_msg_sigs.add(msig)
                    new_m = copy.deepcopy(mm)
                    new_m["id"] = f"M{len(merged_board) + 1}"
                    merged_board.append(new_m)
            for ch in child_state.get("working_hypotheses") or []:
                feat = ch.get("feature")
                if feat in hyps_by_feat and ch != hyps_by_feat[feat]:
                    hyps_by_feat[feat].update(copy.deepcopy(ch))
                elif feat and feat not in hyps_by_feat:
                    new_h = copy.deepcopy(ch)
                    merged_hyps.append(new_h)
                    hyps_by_feat[feat] = new_h
            for ev in child_state.get("tool_event_ledger") or []:
                eid = ev.get("event_id") if isinstance(ev, dict) else None
                if eid and eid not in seen_evt_ids:
                    seen_evt_ids.add(eid)
                    merged_tool_ledger.append(copy.deepcopy(ev))

        delta: dict[str, Any] = {
            "candidate_debates": debates,
            "open_conflicts": merged_conflicts,
            "agent_board": merged_board,
        }
        if merged_conflicts or merged_board:
            cb = blackboard.format_board(merged_board, merged_conflicts)
            delta["collaboration_board"] = mask_small_counts_in_text(cb) if aou_mode() else cb
        if merged_hyps != (parent_state.get("working_hypotheses") or []):
            hb = hypothesis_lifecycle.format_board(merged_hyps)
            delta["working_hypotheses"] = merged_hyps
            delta["hypothesis_board"] = mask_small_counts_in_text(hb) if aou_mode() else hb
        if len(merged_tool_ledger) > len(parent_state.get("tool_event_ledger") or []):
            delta["tool_event_ledger"] = merged_tool_ledger[-1000:]
            # Recompute aggregate tool_error_telemetry & tool_blocked_telemetry cleanly from merged_tool_ledger
            by_type: dict[str, int] = {}
            by_tool: dict[str, int] = {}
            by_disp: dict[str, int] = {}
            multi_counts: dict[str, int] = {}
            err_total = err_retries = err_prev = 0
            blk_total = blk_retries = 0
            blk_by_tool: dict[str, int] = {}
            from codas.agents.callbacks import _PREVENTABLE_FAILURES
            for ev in delta["tool_event_ledger"]:
                disp = ev.get("disposition")
                tname = str(ev.get("tool") or "")
                pc = ev.get("primary_cause")
                if disp in ("GENUINE_FAILURE", "EXPECTED_REJECTION") and pc:
                    err_total += 1
                    err_retries += int(bool(ev.get("is_retry")))
                    err_prev += int(pc in _PREVENTABLE_FAILURES)
                    by_type[pc] = by_type.get(pc, 0) + 1
                    by_tool[tname] = by_tool.get(tname, 0) + 1
                    by_disp[disp] = by_disp.get(disp, 0) + 1
                    for mc in ev.get("multi_label_causes") or []:
                        multi_counts[mc] = multi_counts.get(mc, 0) + 1
                elif disp == "BLOCKED":
                    blk_total += 1
                    blk_retries += int(bool(ev.get("is_retry")))
                    blk_by_tool[tname] = blk_by_tool.get(tname, 0) + 1
            if err_total:
                delta["tool_error_telemetry"] = {
                    "total": err_total, "retries": err_retries, "preventable": err_prev,
                    "by_type": by_type, "by_tool": by_tool, "by_disposition": by_disp,
                    "multi_label_cause_assignments": multi_counts,
                }
            if blk_total:
                delta["tool_blocked_telemetry"] = {
                    "total": blk_total, "retries": blk_retries, "by_tool": blk_by_tool,
                }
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
