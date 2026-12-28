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

from google.adk.agents import BaseAgent, LoopAgent, SequentialAgent
from google.adk.events import Event, EventActions
from google.genai import types

from codas.agents import blackboard, evidence_ledger, hypothesis_lifecycle, memory as memory_mod, verifiers
from codas.agents.runtime import save_checkpoint
from codas.agents.callbacks import report_grounding_audit
from codas.agents.tools import (
    analyses_counts,
    analyses_digest,
    backscore_synthesized_phenotypes,
    check_convergence,
    debate_candidates,
    run_discovery_round,
    run_method_batch,
    verify_evidence_id_integrity,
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
                if bool(working.get("enforce_gate_m_allowlist")):
                    allowed_set = set(working.get("allowed_clinical_features") or [])
                    feats = [c for c in feats if c in allowed_set]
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

        # 4d. Live Bottleneck & Repeated-Error Detection + Live Execution Repair Playbook
        tool_events = [e for e in (state.get("tool_event_ledger") or []) if isinstance(e, dict)]
        tel = dict(state.get("tool_error_telemetry") or {})
        by_type = dict(tel.get("by_type") or {})
        by_tool = dict(tel.get("by_tool") or {})
        bottleneck_alerts: list[str] = []
        live_playbook: list[str] = list(state.get("execution_repair_playbook") or [])
        if tool_events:
            by_agent_tot: dict[str, int] = {}
            by_agent_fail: dict[str, int] = {}
            for ev in tool_events:
                ag = str(ev.get("agent") or "unknown")
                by_agent_tot[ag] = by_agent_tot.get(ag, 0) + 1
                if ev.get("disposition") == "GENUINE_FAILURE":
                    by_agent_fail[ag] = by_agent_fail.get(ag, 0) + 1
            for ag, tot_n in by_agent_tot.items():
                fail_n = by_agent_fail.get(ag, 0)
                if tot_n >= 4 and (fail_n / float(tot_n)) >= 0.20:
                    bottleneck_alerts.append(f"agent={ag} genuine_failure_rate={fail_n}/{tot_n} ({fail_n/tot_n:.0%})")
        for tname, cnt in by_tool.items():
            if int(cnt) >= 3:
                bottleneck_alerts.append(f"tool={tname} repeated_errors={cnt}")
        if by_type.get("INVALID_ARGUMENT", 0) >= 2:
            rule = "Verify exact feature names against allowed_clinical_features before clinical calls; never retry BLOCKED_GATE_M columns."
            if rule not in live_playbook:
                live_playbook.append(rule)
        if by_type.get("MISSING_COLUMN", 0) >= 2:
            rule = "Inspect dataset_columns before writing run_codeact_analysis scripts to avoid KeyError/MISSING_COLUMN."
            if rule not in live_playbook:
                live_playbook.append(rule)
        if by_type.get("IMPLEMENTATION_ERROR", 0) >= 2:
            rule = "In CodeAct, guard NaN/constant arrays and unpack safe_spearman(x, y) as 3-tuple (rho, p, n)."
            if rule not in live_playbook:
                live_playbook.append(rule)
        if bottleneck_alerts:
            directives.append(f"- [BOTTLENECK / REPEATED-ERROR ALERT] {'; '.join(bottleneck_alerts[:5])}. Follow Live Execution Repair Playbook.")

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
        stale_med = [
            c for c in open_c
            if c.get("severity") == "medium" and (round_no - int(c.get("round") or 0)) >= 2
        ]
        invoke_spec = bool(high_open or stale_med or fw_warnings)
        spec_reasons = [f"{c['id']}:{c['feature']}" for c in high_open[:4]]
        spec_reasons += [f"stale:{c['id']}:{c['feature']}" for c in stale_med[:2]]
        if fw_warnings:
            spec_reasons.append(f"firewall:{len(fw_warnings)}")
        routing_hints = {
            "invoke_specialist": invoke_spec,
            "reasons": spec_reasons,
            "round": round_no,
        }
        # 4c. Final-round conflict closure: reconcile stale open conflicts on final round so none dangle into Phase D
        max_rounds_cfg = int(os.getenv("CODAS_MAX_DISCOVERY_ROUNDS", "4"))
        if open_c and round_no >= max_rounds_cfg:
            for c in conflicts:
                if c.get("status") == "open":
                    c["status"] = "deferred_unresolved_at_loop_end"
                    c["deferred_reason"] = f"Unresolved at end of discovery round {round_no}; carry explicit caveat to Phase D."
        delta = {
            "open_conflicts": conflicts,
            "collaboration_board": collab_board,
            "working_hypotheses": hyps,
            "hypothesis_board": hyp_board,
            "handoff_firewall_warnings": fw_warnings,
            "supervisor_directive": directive_text,
            "bottleneck_alerts": bottleneck_alerts,
            "execution_repair_playbook": live_playbook[:12],
            "fast_fail_null": fast_fail_null,
            "routing_hints": routing_hints,
            "supervisor_log": list(state.get("supervisor_log") or []) + [log_entry],
        }
        merged_for_mem = {**state, **delta}
        delta.update(memory_mod.compact_session_memory(merged_for_mem))
        ckpt_path = str(state.get("checkpoint_path") or "").strip()
        if ckpt_path:
            try:
                save_checkpoint({**merged_for_mem, **delta}, ckpt_path)
            except Exception:  # noqa: BLE001 - checkpoint error must never crash a healthy round
                pass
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
        traj = list(tctx.state.get("convergence_trajectory") or [])
        gc_delta: dict[str, Any] = {
            "convergence_trajectory": mask_small_counts(traj) if aou_mode() else traj,
            "last_convergence_verdict": mask_small_counts(verdict) if aou_mode() else verdict,
        }
        yield Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                    content=types.Content(role="model", parts=[types.Part(text=reason)]),
                    actions=EventActions(escalate=bool(tctx.actions.escalate), state_delta=gc_delta))


class ArtifactRunner(BaseAgent):
    """Deterministic Fact Sheet and candidate table packager (no LLM hallucination risk)."""

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        fs = state.get("fact_sheet") or {}
        rounds = state.get("rounds") or []
        archived_cycles = state.get("archived_pivot_cycles") or []
        total_rounds_all = sum(int(c.get("rounds_count") or 0) for c in archived_cycles if isinstance(c, dict)) + len(rounds)
        last = rounds[-1] if rounds else {}
        lines = [
            f"### Grounded Discovery Artifacts ({fs.get('target_column', state.get('target_column', 'target'))})",
            f"- Rows: {fs.get('rows', 'n/a')}, Rounds (current cycle): {len(rounds)}, Total rounds (all cycles): {total_rounds_all}, "
            f"Macro pivots: {int(state.get('macro_pivot_count') or 0)}, Validated: {last.get('validated_count', 0)}",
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
            or state.get("day_signals_path") or state.get("hour_signals_path")
            or state.get("sleep_signals_path")
            or state.get("days_csv_path") or state.get("hours_csv_path")
            or state.get("panel_csv_path") or state.get("minute_signals_path")
            or syn
        )
        gen_ge1 = sum(1 for s in syn if int(s.get("generation") or 0) >= 1)
        evo_runs = int(state.get("evolution_gate_runs") or 0)
        fast_fail = bool(state.get("fast_fail_null"))

        should_run = bool(
            self.sub_agents
            and has_panels
            and not fast_fail
            and round_no >= 1
            and evo_runs < 4
            and gen_ge1 < 4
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
    """Outcome-blind Phase A quality & novelty gate: enforces complete referee coverage (refuses to clear
    with 0 or missing reviews), invokes ``hypothesis_reviser`` + ``hypothesis_post_reviewer`` when flagged
    on validity, novelty, proximity duplication, or missing coverage, and re-audits the post-revision slate
    to block/flag any unresolved issues."""

    conditional_children: bool = True

    @staticmethod
    def _audit_slate(
        reg_by_feat: dict[str, dict[str, Any]],
        reviews: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[str]]:
        flagged: list[dict[str, Any]] = []
        issues: list[str] = []
        if not reg_by_feat:
            return [{"feature": "", "gate_reason": "empty_hypothesis_slate"}], ["empty_hypothesis_slate"]
        rev_by_feat = {str(r.get("feature") or ""): r for r in reviews if isinstance(r, dict) and r.get("feature")}
        missing = [f for f in reg_by_feat if f not in rev_by_feat]
        extra = [f for f in rev_by_feat if f not in reg_by_feat]
        if missing:
            issues.append(f"missing_reviews:{','.join(missing)}")
            for f in missing:
                flagged.append({"feature": f, "gate_reason": "missing_referee_review"})
        if extra:
            issues.append(f"stale_reviews_for_unregistered:{','.join(extra)}")
        ranks = [rev_by_feat[f].get("tournament_rank") for f in reg_by_feat if f in rev_by_feat]
        n_reg = len(reg_by_feat)
        if len(ranks) != n_reg or any(r is None or isinstance(r, bool) or not isinstance(r, (int, float)) or int(r) != r for r in ranks) or sorted(int(r) for r in ranks) != list(range(1, n_reg + 1)):
            issues.append(f"invalid_tournament_ranks:{ranks}")
            flagged.append({"feature": next(iter(reg_by_feat)), "gate_reason": "invalid_tournament_ranks"})
        for feat, reg in reg_by_feat.items():
            r = rev_by_feat.get(feat)
            if not r:
                continue
            scores = r.get("scores") or {}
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
                else:
                    entry["gate_reason"] = "critical_validity_flaw"
                flagged.append(entry)
                issues.append(f"{feat}:{entry['gate_reason']}")
        if not flagged and len(reg_by_feat) >= 4 and len(rev_by_feat) == len(reg_by_feat):
            max_nov = max(
                (r.get("scores", {}).get("novelty", 0) for r in rev_by_feat.values()
                 if isinstance((r.get("scores") or {}).get("novelty"), (int, float))),
                default=0,
            )
            if max_nov < 4:
                flagged = [{**r, "gate_reason": "portfolio_lacks_high_novelty_candidate"} for r in rev_by_feat.values()]
                issues.append("portfolio_lacks_high_novelty_candidate")
        return flagged, issues

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        reviews = list(state.get("hypothesis_review") or [])
        reg_by_feat = {str(h.get("feature") or ""): h for h in (state.get("a_priori_hypotheses") or []) if isinstance(h, dict)}
        if not reg_by_feat:
            yield Event(
                author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                content=types.Content(role="model", parts=[types.Part(
                    text="HypothesisGate: BLOCKED — zero registered hypotheses to review."
                )]),
                actions=EventActions(state_delta={
                    "hypothesis_gate_status": "BLOCKED_NO_HYPOTHESES",
                    "unresolved_hypothesis_flaws": ["zero_registered_hypotheses"],
                }),
            )
            return

        flagged, issues = self._audit_slate(reg_by_feat, reviews)
        if not flagged and not issues:
            yield Event(
                author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                content=types.Content(role="model", parts=[types.Part(
                    text="All registered hypotheses cleared referee quality, coverage, rank, and novelty gate; proceeding."
                )]),
                actions=EventActions(state_delta={
                    "hypothesis_gate_status": "CLEARED",
                    "unresolved_hypothesis_flaws": [],
                }),
            )
            return

        if not self.sub_agents:
            yield Event(
                author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                content=types.Content(role="model", parts=[types.Part(
                    text=f"HypothesisGate: BLOCKED — {len(issues)} unresolved referee issue(s): {', '.join(issues[:6])}."
                )]),
                actions=EventActions(state_delta={
                    "flagged_hypothesis_reviews": flagged,
                    "hypothesis_gate_status": "BLOCKED_UNRESOLVED",
                    "unresolved_hypothesis_flaws": issues,
                }),
            )
            return

        max_revs = max(1, int(os.getenv("CODAS_HYP_MAX_REVISIONS", "2")))
        post_flagged, post_issues = flagged, issues
        for rev_pass in range(1, max_revs + 1):
            yield Event(
                author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                content=types.Content(role="model", parts=[types.Part(
                    text=f"Referee flagged {len(post_flagged)} hypothesis issue(s) for pre-discovery revision pass {rev_pass}/{max_revs}."
                )]),
                actions=EventActions(state_delta={"flagged_hypothesis_reviews": post_flagged, "hypothesis_revision_pass": rev_pass}),
            )
            for agent in self.sub_agents:
                async for event in agent.run_async(ctx):
                    if event.actions and event.actions.state_delta:
                        ctx.session.state.update(event.actions.state_delta)
                    yield event

            post_reg = {str(h.get("feature") or ""): h for h in (ctx.session.state.get("a_priori_hypotheses") or []) if isinstance(h, dict)}
            post_rev = list(ctx.session.state.get("hypothesis_review") or [])
            if not post_reg:
                yield Event(
                    author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                    content=types.Content(role="model", parts=[types.Part(
                        text="HypothesisGate POST-REVIEW BLOCKED: zero registered hypotheses remain after revision."
                    )]),
                    actions=EventActions(state_delta={
                        "hypothesis_gate_status": "BLOCKED_NO_HYPOTHESES",
                        "unresolved_hypothesis_flaws": ["empty_hypothesis_slate"],
                    }),
                )
                return
            post_flagged, post_issues = self._audit_slate(post_reg, post_rev)
            if not post_flagged and not post_issues:
                break

        if post_flagged or post_issues:
            yield Event(
                author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                content=types.Content(role="model", parts=[types.Part(
                    text=f"HypothesisGate POST-REVIEW BLOCKED: {len(post_issues)} unresolved issue(s) remain ({', '.join(post_issues[:6])})."
                )]),
                actions=EventActions(state_delta={
                    "hypothesis_gate_status": "BLOCKED_UNRESOLVED",
                    "unresolved_hypothesis_flaws": post_issues,
                    "flagged_hypothesis_reviews": post_flagged,
                }),
            )
        else:
            yield Event(
                author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                content=types.Content(role="model", parts=[types.Part(
                    text="HypothesisGate POST-REVIEW CLEARED: all final registered hypotheses passed referee scoring and ranking."
                )]),
                actions=EventActions(state_delta={
                    "hypothesis_gate_status": "CLEARED",
                    "unresolved_hypothesis_flaws": [],
                    "flagged_hypothesis_reviews": [],
                }),
            )


class PhaseBEntryGate(BaseAgent):
    """Hard conditional boundary guarding Phase B+ (outcome-accessing discovery & reporting).

    Refuses to invoke any downstream sub-agent unless Phase A ``HypothesisGate`` finished with
    ``hypothesis_gate_status == 'CLEARED'``, a non-empty final ``a_priori_hypotheses`` slate,
    complete 1:1 referee reviews, and a valid unique ``1..N`` ``tournament_rank`` permutation."""

    conditional_children: bool = True

    @staticmethod
    def check_ready(state: dict[str, Any]) -> tuple[bool, list[str]]:
        reasons: list[str] = []
        status = str(state.get("hypothesis_gate_status") or "").strip()
        if status != "CLEARED":
            reasons.append(f"hypothesis_gate_status={status or 'MISSING'}")
        reg_by_feat = {
            str(h.get("feature") or ""): h
            for h in (state.get("a_priori_hypotheses") or [])
            if isinstance(h, dict) and str(h.get("feature") or "").strip()
        }
        if not reg_by_feat:
            reasons.append("empty_hypothesis_slate")
        reviews = list(state.get("hypothesis_review") or [])
        flagged, issues = HypothesisGate._audit_slate(reg_by_feat, reviews)
        for iss in issues:
            if iss not in reasons:
                reasons.append(iss)
        if flagged and not issues:
            reasons.append("flagged_hypothesis_reviews_unresolved")
        return (len(reasons) == 0), reasons

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        ok, reasons = self.check_ready(ctx.session.state)
        if not ok:
            yield Event(
                author=self.name,
                invocation_id=ctx.invocation_id,
                branch=ctx.branch,
                content=types.Content(role="model", parts=[types.Part(
                    text=f"{self.name}: BLOCKED before outcome access — {', '.join(reasons[:6])}."
                )]),
                actions=EventActions(state_delta={
                    "phase_b_blocked": True,
                    "phase_b_block_reasons": reasons,
                }),
            )
            return
        for agent in self.sub_agents:
            async for event in agent.run_async(ctx):
                yield event


class GuardedLoopAgent(LoopAgent):
    """ADK ``LoopAgent`` enforcing ``PhaseBEntryGate.check_ready`` before entering any iteration."""

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        ok, reasons = PhaseBEntryGate.check_ready(ctx.session.state)
        if not ok:
            yield Event(
                author=self.name,
                invocation_id=ctx.invocation_id,
                branch=ctx.branch,
                content=types.Content(role="model", parts=[types.Part(
                    text=f"{self.name}: BLOCKED before outcome access — {', '.join(reasons[:6])}."
                )]),
                actions=EventActions(state_delta={
                    "phase_b_blocked": True,
                    "phase_b_block_reasons": reasons,
                }),
            )
            return
        async for event in super()._run_async_impl(ctx):
            yield event


class GuardedSequentialAgent(SequentialAgent):
    """ADK ``SequentialAgent`` enforcing ``PhaseBEntryGate.check_ready`` before running downstream phases."""

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        ok, reasons = PhaseBEntryGate.check_ready(ctx.session.state)
        if not ok:
            yield Event(
                author=self.name,
                invocation_id=ctx.invocation_id,
                branch=ctx.branch,
                content=types.Content(role="model", parts=[types.Part(
                    text=f"{self.name}: BLOCKED before outcome access — {', '.join(reasons[:6])}."
                )]),
                actions=EventActions(state_delta={
                    "phase_b_blocked": True,
                    "phase_b_block_reasons": reasons,
                }),
            )
            return
        async for event in super()._run_async_impl(ctx):
            yield event


def _analysis_key(rec: dict[str, Any]) -> str:
    return json.dumps({"tool": rec.get("tool"), "args": rec.get("args"),
                       "confounders": sorted(rec.get("confounders") or [])}, sort_keys=True, default=str)


class CandidateDebate(BaseAgent):
    """Debates each final candidate concurrently with isolated child session state (critic -> defender)."""

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        parent_state = dict(ctx.session.state)
        raw_candidates = debate_candidates(parent_state, DEBATE_CANDIDATES)
        # Under fail-closed Gate M, auto-concede disallowed/unverified candidates (including any
        # disallowed validated/conditional entries in latest_report) with 0 LLM calls while keeping
        # all real debate slots for Gate-M verified candidates.
        auto_conceded: list[dict[str, Any]] = []
        candidates: list[dict[str, Any]] = []
        if bool(parent_state.get("enforce_gate_m_allowlist")):
            allowed_set = set(parent_state.get("allowed_clinical_features") or [])
            seen_ac: set[str] = set()
            for cand in raw_candidates:
                feat = str(cand.get("feature") or "")
                if feat in allowed_set:
                    candidates.append(cand)
                elif feat and feat not in seen_ac:
                    seen_ac.add(feat)
                    auto_conceded.append({
                        "feature": feat,
                        "verdict": "concede",
                        "reason": f"Auto-conceded before debate: {feat!r} is not in Gate-M verified allowed_clinical_features.",
                        "evidence": "BLOCKED_GATE_M",
                        "confidence": "high",
                    })
            for rep_c in (parent_state.get("latest_report") or {}).get("candidates") or []:
                feat = str(rep_c.get("feature") or "")
                if rep_c.get("verdict") in {"validated", "conditional"} and feat and feat not in allowed_set and feat not in seen_ac:
                    seen_ac.add(feat)
                    auto_conceded.append({
                        "feature": feat,
                        "verdict": "concede",
                        "reason": f"Auto-conceded before debate: {feat!r} is not in Gate-M verified allowed_clinical_features.",
                        "evidence": "BLOCKED_GATE_M",
                        "confidence": "high",
                    })
        else:
            candidates = raw_candidates
        if not raw_candidates and not auto_conceded:
            return
        if auto_conceded and not candidates:
            existing_debates = list(parent_state.get("candidate_debates") or []) + auto_conceded
            yield Event(
                author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                content=types.Content(role="model", parts=[types.Part(
                    text=f"CandidateDebate: auto-conceded {len(auto_conceded)} Gate-M-blocked candidate(s); 0 eligible candidates remain."
                )]),
                actions=EventActions(state_delta={"candidate_debates": existing_debates}),
            )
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
            "candidate_debates": list(debates) + auto_conceded,
            "open_conflicts": merged_conflicts,
            "agent_board": merged_board,
            "evidence_id_integrity": verify_evidence_id_integrity(merged_analyses),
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


class ParallelStateMerger(BaseAgent):
    """Run multiple specialist sub-agents concurrently in isolated deep-copied child sessions, then
    deterministically merge all mutable shared ledgers (zero lost updates, zero shared-dict races,
    zero context overflow!). Replaces raw ADK ``ParallelAgent`` whenever branches mutate shared state."""

    _SHARED_MUTABLE_KEYS: tuple[str, ...] = (
        "analyses", "methods_explored", "open_conflicts", "agent_board", "working_hypotheses",
        "deep_eda_ledger", "literature_store", "papers_read_deeply", "synthesized_phenotypes",
        "allowed_clinical_features", "measurement_receipts", "dataset_columns",
        "tool_event_ledger", "tool_error_telemetry", "tool_blocked_telemetry",
    )

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        if not self.sub_agents:
            return
        parent_state = dict(ctx.session.state)

        async def _run_branch(idx: int, sub: BaseAgent) -> tuple[BaseAgent, list[Event], dict[str, Any]]:
            child_state = dict(parent_state)
            for mk in self._SHARED_MUTABLE_KEYS:
                if mk in parent_state and parent_state[mk] is not None:
                    child_state[mk] = copy.deepcopy(parent_state[mk])
            branch = f"{ctx.branch}.{self.name}_{sub.name}_{idx}" if ctx.branch else f"{self.name}_{sub.name}_{idx}"
            starter = Event(
                author=self.name,
                invocation_id=ctx.invocation_id,
                branch=branch,
                content=types.Content(role="model", parts=[types.Part(text=f"Executing parallel branch {sub.name}.")]),
            )
            child_session = ctx.session.model_copy(update={"state": child_state, "events": [starter]})
            sub_ctx = ctx.model_copy(update={"session": child_session, "branch": branch})
            collected: list[Event] = []
            async for ev in sub.run_async(sub_ctx):
                child_session.events.append(ev)
                if ev.actions and ev.actions.state_delta:
                    child_session.state.update(ev.actions.state_delta)
                    # Strip shared mutable keys from intermediate forwarded deltas so the final merge is atomic
                    cleaned = {
                        k: v for k, v in ev.actions.state_delta.items()
                        if k not in self._SHARED_MUTABLE_KEYS
                        and k not in ("deep_eda_findings", "evidence_ledger", "consistency_flags",
                                      "evidence_board", "collaboration_board", "hypothesis_board",
                                      "analyses_digest", "analyses_counts")
                    }
                    ev = ev.model_copy(update={"actions": ev.actions.model_copy(update={"state_delta": cleaned})})
                collected.append(ev)
            return sub, collected, child_session.state

        results = await asyncio.gather(*(_run_branch(i, s) for i, s in enumerate(self.sub_agents)))

        # Emit collected branch events
        for _sub, collected, _cst in results:
            for ev in collected:
                yield ev

        # Lossless deterministic merge across all concurrent child states
        base_analyses = list(parent_state.get("analyses") or [])
        seen_anl = {_analysis_key(a) for a in base_analyses}
        merged_analyses = list(base_analyses)
        merged_explored = list(parent_state.get("methods_explored") or [])

        merged_eda = [copy.deepcopy(e) for e in (parent_state.get("deep_eda_ledger") or [])]
        seen_eda = {(e.get("agent"), e.get("name"), e.get("sha256"), e.get("status")) for e in merged_eda if isinstance(e, dict)}

        merged_lit = dict(copy.deepcopy(parent_state.get("literature_store") or {}))
        merged_read = list(parent_state.get("papers_read_deeply") or [])

        merged_syn = [copy.deepcopy(s) for s in (parent_state.get("synthesized_phenotypes") or [])]
        seen_syn = {s.get("column") for s in merged_syn if isinstance(s, dict) and s.get("column")}
        merged_allowed = list(parent_state.get("allowed_clinical_features") or [])
        seen_allowed = set(merged_allowed)
        merged_receipts = dict(copy.deepcopy(parent_state.get("measurement_receipts") or {}))
        merged_cols = list(parent_state.get("dataset_columns") or [])
        seen_cols = set(merged_cols)

        merged_conflicts = [copy.deepcopy(c) for c in (parent_state.get("open_conflicts") or [])]
        by_cid = {c.get("id"): c for c in merged_conflicts if c.get("id")}
        by_csig = {(c.get("feature"), c.get("deciding_test"), c.get("position_a")): c for c in merged_conflicts}

        merged_board = [copy.deepcopy(m) for m in (parent_state.get("agent_board") or [])]
        seen_msgs = {
            (m.get("from"), m.get("to"), m.get("type"), m.get("feature"), m.get("summary"), m.get("evidence_ref"))
            for m in merged_board
        }

        merged_hyps = [copy.deepcopy(h) for h in (parent_state.get("working_hypotheses") or [])]
        hyps_by_feat = {h.get("feature"): h for h in merged_hyps if h.get("feature")}

        merged_tools = [copy.deepcopy(e) for e in (parent_state.get("tool_event_ledger") or [])]
        seen_evts = {e.get("event_id") for e in merged_tools if isinstance(e, dict) and e.get("event_id")}

        scalar_outputs: dict[str, Any] = {}
        extra_eda_lines: list[str] = []
        base_eda_txt = str(parent_state.get("deep_eda_findings") or "").strip()
        seen_eda_lines = set(base_eda_txt.splitlines())

        evo_runs_max = int(parent_state.get("evolution_gate_runs") or 0)
        unscreened_max = int(parent_state.get("unscreened_features") or 0)
        design_rev_max = int(parent_state.get("design_revision") or 0)

        for _sub, _collected, cst in results:
            # Capture unique branch output_keys / scalar updates
            for k, v in cst.items():
                if k in self._SHARED_MUTABLE_KEYS or k in ("deep_eda_findings", "evidence_ledger",
                                                           "consistency_flags", "evidence_board",
                                                           "collaboration_board", "hypothesis_board",
                                                           "analyses_digest", "analyses_counts",
                                                           "evolution_gate_runs", "unscreened_features",
                                                           "design_revision"):
                    continue
                if k not in parent_state or parent_state[k] != v:
                    scalar_outputs[k] = v
            evo_runs_max = max(evo_runs_max, int(cst.get("evolution_gate_runs") or 0))
            unscreened_max = max(unscreened_max, int(cst.get("unscreened_features") or 0))
            design_rev_max = max(design_rev_max, int(cst.get("design_revision") or 0))

            for rec in cst.get("analyses") or []:
                rk = _analysis_key(rec)
                if rk not in seen_anl:
                    seen_anl.add(rk)
                    merged_analyses.append(copy.deepcopy(rec))
            for m in cst.get("methods_explored") or []:
                if m not in merged_explored:
                    merged_explored.append(m)
            for e in cst.get("deep_eda_ledger") or []:
                if not isinstance(e, dict):
                    continue
                sig = (e.get("agent"), e.get("name"), e.get("sha256"), e.get("status"))
                if sig not in seen_eda:
                    seen_eda.add(sig)
                    ne = copy.deepcopy(e)
                    if ne.get("status") == "ok":
                        ok_n = sum(1 for x in merged_eda if isinstance(x, dict) and x.get("status") == "ok") + 1
                        ne["id"] = f"EDA{ok_n}"
                    merged_eda.append(ne)
            for ln in str(cst.get("deep_eda_findings") or "").splitlines():
                if ln.strip() and ln not in seen_eda_lines:
                    seen_eda_lines.add(ln)
                    extra_eda_lines.append(ln)
            for pk, pv in (cst.get("literature_store") or {}).items():
                if pk not in merged_lit:
                    merged_lit[pk] = copy.deepcopy(pv)
                elif isinstance(pv, dict) and pv.get("open_access_fulltext"):
                    merged_lit[pk] = {**merged_lit[pk], **copy.deepcopy(pv)}
            for rk in cst.get("papers_read_deeply") or []:
                if rk not in merged_read:
                    merged_read.append(rk)
            for sp in cst.get("synthesized_phenotypes") or []:
                if isinstance(sp, dict) and sp.get("column") and sp["column"] not in seen_syn:
                    seen_syn.add(sp["column"])
                    merged_syn.append(copy.deepcopy(sp))
            for af in cst.get("allowed_clinical_features") or []:
                if af and af not in seen_allowed:
                    seen_allowed.add(af)
                    merged_allowed.append(af)
            for rk_m, rv_m in (cst.get("measurement_receipts") or {}).items():
                if rk_m not in merged_receipts:
                    merged_receipts[rk_m] = copy.deepcopy(rv_m)
            for dc in cst.get("dataset_columns") or []:
                if dc and dc not in seen_cols:
                    seen_cols.add(dc)
                    merged_cols.append(dc)
            for cc in cst.get("open_conflicts") or []:
                cid = cc.get("id")
                csig = (cc.get("feature"), cc.get("deciding_test"), cc.get("position_a"))
                if cid in by_cid and by_cid[cid].get("feature") == cc.get("feature"):
                    if cc.get("status") == "resolved" and by_cid[cid].get("status") != "resolved":
                        by_cid[cid].update(copy.deepcopy(cc))
                elif csig not in by_csig:
                    nc = copy.deepcopy(cc)
                    nc["id"] = f"C{len(merged_conflicts) + 1}"
                    merged_conflicts.append(nc)
                    by_cid[nc["id"]] = nc
                    by_csig[csig] = nc
            for mm in cst.get("agent_board") or []:
                msig = (mm.get("from"), mm.get("to"), mm.get("type"), mm.get("feature"), mm.get("summary"), mm.get("evidence_ref"))
                if msig not in seen_msgs:
                    seen_msgs.add(msig)
                    nm = copy.deepcopy(mm)
                    nm["id"] = f"M{len(merged_board) + 1}"
                    merged_board.append(nm)
            for ch in cst.get("working_hypotheses") or []:
                feat = ch.get("feature")
                if feat in hyps_by_feat and ch != hyps_by_feat[feat]:
                    hyps_by_feat[feat].update(copy.deepcopy(ch))
                elif feat and feat not in hyps_by_feat:
                    nh = copy.deepcopy(ch)
                    merged_hyps.append(nh)
                    hyps_by_feat[feat] = nh
            for ev in cst.get("tool_event_ledger") or []:
                eid = ev.get("event_id") if isinstance(ev, dict) else None
                if eid and eid not in seen_evts:
                    seen_evts.add(eid)
                    merged_tools.append(copy.deepcopy(ev))

        delta: dict[str, Any] = {
            **scalar_outputs,
            "literature_store": merged_lit,
            "papers_read_deeply": merged_read,
            "deep_eda_ledger": merged_eda[-120:],
            "synthesized_phenotypes": merged_syn,
            "allowed_clinical_features": merged_allowed,
            "measurement_receipts": merged_receipts,
            "dataset_columns": merged_cols,
            "open_conflicts": merged_conflicts,
            "agent_board": merged_board,
            "working_hypotheses": merged_hyps,
            "evolution_gate_runs": evo_runs_max,
            "unscreened_features": unscreened_max,
            "design_revision": design_rev_max,
        }
        if extra_eda_lines:
            combined_eda = "\n".join(x for x in [base_eda_txt, *extra_eda_lines] if x)
            delta["deep_eda_findings"] = mask_small_counts_in_text(combined_eda) if aou_mode() else combined_eda
        if len(merged_analyses) > len(base_analyses):
            dig = analyses_digest(merged_analyses)
            delta.update(
                analyses=merged_analyses,
                evidence_id_integrity=verify_evidence_id_integrity(merged_analyses),
                methods_explored=merged_explored,
                analyses_digest=mask_small_counts_in_text(dig) if aou_mode() else dig,
                analyses_counts=analyses_counts(merged_analyses),
            )
        if len(merged_tools) > len(parent_state.get("tool_event_ledger") or []):
            delta["tool_event_ledger"] = merged_tools[-1000:]
        if merged_conflicts or merged_board:
            cb = blackboard.format_board(merged_board, merged_conflicts)
            delta["collaboration_board"] = mask_small_counts_in_text(cb) if aou_mode() else cb
        if merged_hyps != (parent_state.get("working_hypotheses") or []):
            hb = hypothesis_lifecycle.format_board(merged_hyps)
            delta["hypothesis_board"] = mask_small_counts_in_text(hb) if aou_mode() else hb

        merged_state = {**parent_state, **delta}
        if len(merged_analyses) > len(base_analyses) or merged_syn != (parent_state.get("synthesized_phenotypes") or []):
            ledger, flags, board = evidence_ledger.build_ledger(merged_state)
            delta.update(
                evidence_ledger=mask_small_counts(ledger) if aou_mode() else ledger,
                consistency_flags=mask_small_counts(flags) if aou_mode() else flags,
                evidence_board=mask_small_counts_in_text(board) if aou_mode() else board,
            )
            merged_state.update(delta)
        delta.update(memory_mod.compact_session_memory(merged_state))
        yield Event(
            author=self.name,
            invocation_id=ctx.invocation_id,
            branch=ctx.branch,
            content=types.Content(role="model", parts=[types.Part(
                text=f"{self.name}: merged {len(results)} parallel branch(es) cleanly "
                     f"(eda_ok={delta['memory_stats']['n_eda_ok']}, papers={delta['memory_stats']['n_papers']}, "
                     f"analyses={delta['memory_stats']['n_analyses']}, conflicts={delta['memory_stats']['n_open_conflicts']})."
            )]),
            actions=EventActions(state_delta=delta),
        )


class ContractGuardedAgent(BaseAgent):
    """Wraps a critical commit LlmAgent with deterministic post-turn contract verification and
    up to ``max_nudges`` self-healing recovery prompts if the required state key was not populated."""

    required_key: str
    nudge_message: str
    max_nudges: int = 2
    save_checkpoint_after: bool = False

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        if not self.sub_agents:
            return
        child = self.sub_agents[0]
        attempts = 1 + max(0, int(self.max_nudges))
        for attempt in range(attempts):
            if attempt > 0:
                nudge = Event(
                    author=self.name,
                    invocation_id=ctx.invocation_id,
                    branch=ctx.branch,
                    content=types.Content(role="user", parts=[types.Part(text=self.nudge_message)]),
                )
                ctx.session.events.append(nudge)
                yield nudge
            async for ev in child.run_async(ctx):
                if ev.actions and ev.actions.state_delta:
                    ctx.session.state.update(ev.actions.state_delta)
                yield ev
            val = ctx.session.state.get(self.required_key)
            if bool(val):
                break
        if self.save_checkpoint_after:
            ckpt_path = str(ctx.session.state.get("checkpoint_path") or "").strip()
            if ckpt_path:
                try:
                    save_checkpoint(dict(ctx.session.state), ckpt_path)
                except Exception:  # noqa: BLE001
                    pass


class EDAQualityGate(BaseAgent):
    """Phase A deterministic rubric gate & structured visual-plot digest compiler.

    Audits outcome-blind EDA depth (minimum successful scripts & generated plots), compiles a concise
    `eda_visual_plot_digest` linking every PNG figure to its quantitative EDA ledger metrics for
    downstream hypothesis synthesis, and optionally dispatches a remediation sub-agent if rubric fails."""

    min_ok_eda: int = 2
    min_plots: int = 1

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        state = dict(ctx.session.state)
        ledger = [e for e in (state.get("deep_eda_ledger") or []) if isinstance(e, dict)]
        ok_entries = [e for e in ledger if e.get("status") == "ok"]
        from codas.core import vision_inspector

        out_dir_raw = str(state.get("output_dir") or "").strip()
        plots: list[str] = []
        digest_lines: list[str] = []
        vision_reports: list[dict[str, Any]] = []
        for e in ok_entries:
            raw_plots = e.get("plots") or ((e.get("metrics") or {}).get("_plots_saved") if isinstance(e.get("metrics"), dict) else None) or []
            e_plots = [str(p) for p in raw_plots if str(p)]
            plots.extend(e_plots)
            vis_snippets: list[str] = []
            for p_name in e_plots[:2]:
                p_path = Path(p_name)
                if not p_path.is_absolute() and out_dir_raw:
                    cand_a = Path(out_dir_raw) / "eda_plots" / p_name
                    cand_b = Path(out_dir_raw) / p_name
                    p_path = cand_a if cand_a.exists() else cand_b
                if p_path.exists():
                    vrep = vision_inspector.inspect_plot_with_vision(
                        p_path,
                        context_note=f"EDA={e.get('name')} Q={e.get('question')} metrics={json.dumps(e.get('metrics') or {}, default=str)[:200]}",
                    )
                    vision_reports.append(vrep)
                    vis_snippets.append(f"{p_path.name}: {vrep.get('visual_summary', '')[:220]}")
            if e_plots or e.get("metrics"):
                m_str = json.dumps(e.get("metrics") or {}, default=str)[:240]
                v_str = f" | vision=[{'; '.join(vis_snippets)}]" if vis_snippets else ""
                digest_lines.append(
                    f"- [{e.get('id', 'EDA')}] {e.get('name', 'unnamed')} | plots={e_plots}{v_str} | key_metrics={m_str}"
                )
        rubric_gaps: list[str] = []
        if len(ok_entries) < self.min_ok_eda:
            rubric_gaps.append(f"ok_eda={len(ok_entries)} < {self.min_ok_eda}")
        if len(plots) < self.min_plots:
            rubric_gaps.append(f"plots={len(plots)} < {self.min_plots}")

        if rubric_gaps and self.sub_agents:
            for sub in self.sub_agents:
                async for ev in sub.run_async(ctx):
                    if ev.actions and ev.actions.state_delta:
                        ctx.session.state.update(ev.actions.state_delta)
                    yield ev
            ledger = [e for e in (ctx.session.state.get("deep_eda_ledger") or []) if isinstance(e, dict)]
            ok_entries = [e for e in ledger if e.get("status") == "ok"]
            plots = [str(p) for e in ok_entries for p in (e.get("plots") or []) if str(p)]
            rubric_gaps = []
            if len(ok_entries) < self.min_ok_eda:
                rubric_gaps.append(f"ok_eda={len(ok_entries)} < {self.min_ok_eda}")
            if len(plots) < self.min_plots:
                rubric_gaps.append(f"plots={len(plots)} < {self.min_plots}")

        status = "PASS" if not rubric_gaps else "WARN_BELOW_RUBRIC"
        visual_digest = "\n".join(digest_lines[:20]) or "No EDA plots generated."
        if aou_mode():
            visual_digest = mask_small_counts_in_text(visual_digest)
        delta = {
            "eda_quality_rubric": {
                "status": status,
                "ok_eda_count": len(ok_entries),
                "plot_count": len(plots),
                "vision_inspected_count": sum(1 for v in vision_reports if v.get("vision_used")),
                "integrity_verified_count": sum(1 for v in vision_reports if (v.get("integrity") or {}).get("ok")),
                "gaps": rubric_gaps,
            },
            "eda_vision_reports": vision_reports[:10],
            "eda_visual_plot_digest": visual_digest,
        }
        yield Event(
            author=self.name,
            invocation_id=ctx.invocation_id,
            branch=ctx.branch,
            content=types.Content(role="model", parts=[types.Part(
                text=f"EDAQualityGate: {status} (ok_eda={len(ok_entries)}, plots={len(plots)})."
            )]),
            actions=EventActions(state_delta=delta),
        )


class MacroPivotGate(BaseAgent):
    """Phase B -> Phase A Macro Pivot controller.

    Executes ``sub_agents`` (typically ``[data_understanding, discovery_loop]``). If ``max_pivots >= 1``
    and the discovery loop terminates with zero validated/surviving candidates, records the falsified
    hypotheses in ``negative_result_memory``, instructs Phase A to pivot to an orthogonal physiological
    domain, resets round/gate counters, and executes up to ``max_pivots`` macro pivot cycle(s)."""

    max_pivots: int = 0

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        max_p = max(0, int(self.max_pivots))
        for pivot_idx in range(max_p + 1):
            for sub in self.sub_agents:
                if pivot_idx > 0 and getattr(sub, "name", "") == "data_understanding" and getattr(sub, "sub_agents", None):
                    # On MacroPivot re-entry, preserve Scout's locked dataset/target/confounders/exclusions
                    # and re-run only post-Scout Phase A agents (EDA, Literature, Hypothesis design & review).
                    for child in sub.sub_agents:
                        if getattr(child, "name", "") in {"scout_agent", "scout_guarded"}:
                            continue
                        async for ev in child.run_async(ctx):
                            if ev.actions and ev.actions.state_delta:
                                ctx.session.state.update(ev.actions.state_delta)
                            yield ev
                else:
                    async for ev in sub.run_async(ctx):
                        if ev.actions and ev.actions.state_delta:
                            ctx.session.state.update(ev.actions.state_delta)
                        yield ev

            st = dict(ctx.session.state)
            if str(st.get("hypothesis_gate_status") or "") != "CLEARED":
                break
            rounds = list(st.get("rounds") or [])
            latest_val = int(rounds[-1].get("validated_count") or 0) if rounds and isinstance(rounds[-1], dict) else 0
            if latest_val > 0 or pivot_idx >= max_p:
                break

            # All hypotheses falsified / 0 validated -> archive cycle history, lock negative_result_memory & pivot
            prev_hyps = [str(h.get("feature") or "") for h in (st.get("a_priori_hypotheses") or []) if isinstance(h, dict) and h.get("feature")]
            archived = list(st.get("archived_pivot_cycles") or [])
            archived.append({
                "pivot_cycle": pivot_idx,
                "rounds_count": len(rounds),
                "a_priori_features": prev_hyps,
            })
            neg_mem = list(st.get("negative_result_memory") or [])
            neg_mem.append({
                "pivot_cycle": pivot_idx,
                "falsified_features": prev_hyps,
                "reason": "Zero validated candidates survived Phase B falsification; pivoting to orthogonal domain.",
            })
            pivot_delta = {
                "archived_pivot_cycles": archived,
                "negative_result_memory": neg_mem,
                "macro_pivot_count": pivot_idx + 1,
                "macro_pivot_triggered": True,
                "macro_pivot_directive": (
                    f"MACRO PIVOT {pivot_idx + 1}/{max_p}: Prior slate ({', '.join(prev_hyps[:8])}) yielded 0 validated "
                    "candidates. Do NOT repeat those features or mechanisms; synthesize orthogonal constructs from an unexplored axis."
                ),
                "rounds": [],
                "a_priori_hypotheses": [],
                "hypothesis_review": [],
                "hypothesis_gate_status": "",
                "flagged_hypothesis_reviews": [],
                "unresolved_hypothesis_flaws": [],
                "phase_b_blocked": False,
                "phase_b_block_reasons": [],
                "round_converged": False,
                "last_convergence_verdict": {},
            }
            ctx.session.state.update(pivot_delta)
            yield Event(
                author=self.name,
                invocation_id=ctx.invocation_id,
                branch=ctx.branch,
                content=types.Content(role="model", parts=[types.Part(
                    text=f"MacroPivotGate: 0 validated candidates in cycle {pivot_idx}; triggering macro pivot {pivot_idx + 1}/{max_p} back to Phase A."
                )]),
                actions=EventActions(state_delta=pivot_delta),
            )
