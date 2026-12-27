"""Regression tests for the 6 E2E ADK harness, loop, prompt, Gate-M, and multi-omics repairs."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncGenerator

import numpy as np
import pandas as pd
import pytest
from google.adk.agents import BaseAgent
from google.adk.events import Event, EventActions
from google.adk.sessions import Session
from google.genai import types

from codas.agents import agent as agent_mod
from codas.agents import blackboard, callbacks, prompts, runners, tools, verifiers
from codas.core import model_tiers, physiological_state_space as pss


def test_discovery_loop_causal_ordering_and_same_round_fast_fail():
    """Fix #1: supervisor_monitor MUST precede parallel specialist_router ∥ evolution_gate squad, gap_finder_guarded & gapcheck."""
    names = [a.name for a in agent_mod.discovery_loop.sub_agents]
    assert names[0] == "search_agent"
    assert names[-1] == "gapcheck_agent"
    assert (
        names.index("defender_agent")
        < names.index("supervisor_monitor")
        < names.index("post_monitor_squad")
        < names.index("gap_finder_guarded")
        < names.index("gapcheck_agent")
    )
    pm = agent_mod.discovery_loop.sub_agents[names.index("post_monitor_squad")]
    assert isinstance(pm, runners.ParallelStateMerger)
    assert {a.name for a in pm.sub_agents} == {"specialist_router", "evolution_gate"}


def test_candidate_debate_deep_isolation_and_lossless_blackboard_merge():
    """Fix #2: concurrent CandidateDebate branches never race on shared conflict dicts and never drop messages."""
    initial_conflict = {
        "id": "C1",
        "round": 1,
        "opened_by": "critic_agent",
        "feature": "feat_a",
        "severity": "high",
        "position_a": "genuine signal",
        "position_b": "confounded",
        "deciding_test": "multivariable",
        "evidence_ref": "ANL-0001",
        "status": "open",
        "resolution": None,
        "resolved_by": None,
        "resolution_evidence": None,
    }

    class _ConcurrentJudge(BaseAgent):
        async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
            st = ctx.session.state
            feat = st["debate_candidate"]["feature"]
            tctx = SimpleNamespace(state=st, agent_name="candidate_judge", function_call_id=f"fc_{feat}")
            if feat == "feat_a":
                tools.resolve_conflict("C1", "multivariable confirmed independence", "position_a", "ANL-0002", tctx)
            else:
                tools.open_conflict(
                    feat, "univariate hit", "attenuates on wear", "sensitivity_battery", "ANL-0003", tctx,
                )
            tools.post_agent_message("report_agent", "evidence_response", feat, f"Adjudicated {feat}", "ANL-0002", tctx)
            callbacks._record_tool_event_in_state(
                tctx, tool_name="record_debate", args={"feature": feat}, disposition="OK",
            )
            tools.record_debate(feat, "keep", f"{feat} survived checks", "ANL-0002", tctx, confidence="high")
            yield Event(
                author=self.name,
                invocation_id=ctx.invocation_id,
                branch=ctx.branch,
                content=types.Content(role="model", parts=[types.Part(text=f"Ruled on {feat}")]),
                actions=EventActions(state_delta=dict(st)),
            )

    parent_state = {
        "latest_report": {
            "candidates": [
                {"feature": "feat_a", "rho": 0.25, "q_value": 0.001, "verdict": "validated"},
                {"feature": "feat_b", "rho": 0.20, "q_value": 0.003, "verdict": "validated"},
            ]
        },
        "rounds": [{"round": 0, "passing_candidates": [
            {"feature": "feat_a", "rho": 0.25, "q": 0.001, "verdict": "validated"},
            {"feature": "feat_b", "rho": 0.20, "q": 0.003, "verdict": "validated"},
        ]}],
        "open_conflicts": [initial_conflict],
        "agent_board": [],
        "tool_event_ledger": [],
    }
    from google.adk.apps import App
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService

    debate = runners.CandidateDebate(name="candidate_debate", sub_agents=[_ConcurrentJudge(name="candidate_judge")])

    async def _collect():
        sessions = InMemorySessionService()
        await sessions.create_session(app_name="codas_test", user_id="u1", session_id="s1", state=parent_state)
        runner = Runner(app=App(name="codas_test", root_agent=debate), session_service=sessions)
        msg = types.Content(role="user", parts=[types.Part(text="run debate")])
        async for _ev in runner.run_async(user_id="u1", session_id="s1", new_message=msg):
            pass
        cur = await sessions.get_session(app_name="codas_test", user_id="u1", session_id="s1")
        return dict(cur.state)

    final_state = asyncio.run(_collect())
    # Original conflict dict was NOT mutated in place before merge
    assert initial_conflict["status"] == "open"
    # Merged parent state has BOTH resolved C1 and newly opened C2, plus both blackboard messages & tool ledger!
    merged_c = final_state["open_conflicts"]
    assert len(merged_c) == 2
    assert merged_c[0]["id"] == "C1" and merged_c[0]["status"] == "resolved"
    assert merged_c[1]["id"] == "C2" and merged_c[1]["feature"] == "feat_b"
    assert len(final_state["agent_board"]) == 2
    assert len(final_state["tool_event_ledger"]) == 2


def test_model_tiers_proxy_verifiers_import_and_thinking_guard():
    """Fix #3: model_tiers.MODELS works dynamically, verifiers imports cleanly, and FallbackLlm guards thinking."""
    assert model_tiers.MODELS["frontier"] == model_tiers.model("frontier")
    assert model_tiers.MODELS["lite"] == model_tiers.model("lite")
    assert callable(verifiers._live_nli_batch)

    calls: list[tuple[str, Any]] = []

    class _RejectThinkingModel(agent_mod.BaseLlm):
        model: str = "dummy-no-thinking"

        async def generate_content_async(self, llm_request, stream=False):
            tc = getattr(getattr(llm_request, "config", None), "thinking_config", None)
            calls.append((self.model, tc))
            if tc is not None:
                exc = ValueError("400 thinking_config is not supported")
                exc.code = 400  # type: ignore[attr-defined]
                raise exc
            yield agent_mod.LlmResponse(content=types.Content(role="model", parts=[types.Part(text="no-think")]))

    class _ReasoningCapableFallback(agent_mod.BaseLlm):
        model: str = "dummy-with-thinking"

        async def generate_content_async(self, llm_request, stream=False):
            tc = getattr(getattr(llm_request, "config", None), "thinking_config", None)
            calls.append((self.model, tc))
            yield agent_mod.LlmResponse(content=types.Content(role="model", parts=[types.Part(text="with-think")]))

    fb = agent_mod.FallbackLlm(
        model="dummy-no-thinking",
        models=[_RejectThinkingModel(), _ReasoningCapableFallback()],
        tier="frontier",
    )
    req = agent_mod.LlmRequest(
        model="dummy-no-thinking",
        contents=[],
        config=types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_level="MEDIUM")),
    )

    async def _run_fb():
        out = []
        async for r in fb.generate_content_async(req):
            out.append(r)
        return out

    resps = asyncio.run(_run_fb())
    assert len(resps) == 1
    # Must switch to second model WITH thinking intact instead of silently stripping thinking on model 1!
    assert len(calls) == 2
    assert calls[1][0] == "dummy-with-thinking" and calls[1][1] is not None


def test_prompts_are_debiased_from_hardcoded_v10_recipes():
    """Fix #5: HYPOTHESES and phenotype_evolver instructions do not hardcode V10 helper names."""
    for v10_recipe in (
        "hour_activity_adjusted_hr_slope",
        "hour_matched_load_hr_excursion",
        "allometric_dispersion",
    ):
        assert v10_recipe not in prompts.HYPOTHESES
        assert v10_recipe not in agent_mod.phenotype_evolver.instruction


def test_minute_state_space_gate_m_alias_resolution_and_multiomics_triangulation(tmp_path, monkeypatch):
    """Fixes #4 & #6: panel='minute' Gate M + counterfactual gate, short-name alias resolution, and multi-omics."""
    monkeypatch.setattr(callbacks, "ALLOWED_DATA_ROOTS", [tmp_path.resolve()])
    rng = np.random.default_rng(42)
    n_rows = 36
    # Build 4 days early + 4 days late (8 days x 1440 mins) uint8 synthetic minute HR + steps array (N, 2, D, 1440)
    n_days = 8
    arr = np.zeros((n_rows, 2, n_days, 1440), dtype=np.uint8)
    true_shift = rng.normal(0.0, 1.0, n_rows)
    t_grid = np.arange(1440, dtype=np.float64)
    circ = 4.0 * np.sin(2.0 * np.pi * t_grid / 1440.0)
    for i in range(n_rows):
        steps_2d = (rng.poisson(lam=45.0, size=(n_days, 1440)) * (rng.random((n_days, 1440)) < 0.22)).clip(0, 180).astype(np.uint8)
        u_load, _ = pss.gap_safe_ewma(steps_2d, transform="log1p60", tau_min=2.0)
        u_clean = np.nan_to_num(u_load, nan=0.0)
        gains = np.where((np.arange(n_days) >= n_days // 2)[:, None], 18.0 + 4.5 * true_shift[i], 18.0)
        hr_2d = np.clip(np.round(68.0 + circ[None, :] + gains * u_clean + rng.normal(0.0, 1.2, (n_days, 1440))), 40, 200).astype(np.uint8)
        arr[i, 0] = hr_2d
        arr[i, 1] = steps_2d

    sig_path = tmp_path / "signals.npy"
    np.save(sig_path, arr)

    age = rng.uniform(40, 70, n_rows)
    female = rng.integers(0, 2, n_rows)
    y = 5.6 + 0.45 * true_shift + 0.01 * age + rng.normal(0.0, 0.2, n_rows)
    cohort_csv = tmp_path / "cohort.csv"
    pd.DataFrame({
        "participant_id": np.arange(n_rows),
        "age": age,
        "female": female,
        "act_steps_mean": rng.uniform(5000, 9000, n_rows),
        "act_days": rng.integers(45, 56, n_rows),
        "outcome_y": y,
    }).to_csv(cohort_csv, index=False)

    # Build Discovery-share multi-omics table with one planted mediating protein (PROT_GDF15) + 9 noise proteins
    omics_cols = {"participant_id": np.arange(n_rows), "blood_draw_lag_days": rng.normal(0, 30, n_rows)}
    omics_cols["PROT_GDF15"] = 0.85 * true_shift + rng.normal(0.0, 0.25, n_rows)
    for k in range(9):
        omics_cols[f"PROT_NOISE_{k}"] = rng.normal(0.0, 1.0, n_rows)
    omics_csv = tmp_path / "omics.csv"
    pd.DataFrame(omics_cols).to_csv(omics_csv, index=False)

    state: dict[str, Any] = {
        "csv_path": str(cohort_csv),
        "target_column": "outcome_y",
        "confounder_columns": ["age", "female"],
        "availability_columns": ["act_days"],
        "minute_signals_path": str(sig_path),
        "omics_store_path": str(omics_csv),
        "rounds": [{"round": 0, "passing_candidates": []}],  # registration closed
    }
    tctx = SimpleNamespace(state=state, agent_name="statistical_interpreter", function_call_id="fc1")

    from codas.core.assay_alignment import ordered_hash, sha
    ids_digest = ordered_hash(pd.read_csv(cohort_csv))
    state["minute_receipt"] = dict(ordered_keys=ids_digest, share="A", sha256=sha(sig_path))
    state["omics_receipt"] = dict(ordered_keys=ids_digest, share="A", sha256=sha(omics_csv),
        time_source="assay_draw", same_release_linkage=True, max_abs_lag_days=150,
        assays=[k for k in omics_cols if k.startswith("PROT_")])
    before = cohort_csv.read_bytes()
    short = tools.synthesize_phenotype(name="short", code="cardiac_gain", rationale="short fixture", tool_context=tctx, panel="minute")
    assert "canonical" in short["error"] and cohort_csv.read_bytes() == before
    # Exercise full-size orchestration separately from the numerical estimator tests.
    np.save(sig_path, np.tile(arr, (1,1,14,1)))
    state["minute_receipt"]["sha256"] = sha(sig_path)
    def fake_score(*a):
        return dict(change=true_shift,fit_stats=dict(change_sb=.549999,passed_sensor_gate=False))
    monkeypatch.setattr(pss, "score_cohort_outcome_blind", fake_score)
    failed = tools.synthesize_phenotype(name="bad",code="cardiac_gain",rationale="borderline",tool_context=tctx,panel="minute")
    assert "error" in failed and cohort_csv.read_bytes()==before and not state.get("synthesized_phenotypes")
    monkeypatch.setattr(pss,"score_cohort_outcome_blind",lambda *a:dict(change=pd.read_csv(cohort_csv).act_days.to_numpy(),fit_stats=dict(change_sb=.90,passed_sensor_gate=True)))
    leaked=tools.synthesize_phenotype(name="wear_proxy",code="cardiac_gain",rationale="wear leakage",tool_context=tctx,panel="minute")
    assert "error" in leaked and leaked["measurement_validity_gate"]["status"]=="FAIL_MEASUREMENT_VALIDITY"
    assert cohort_csv.read_bytes()==before and not state.get("synthesized_phenotypes")
    monkeypatch.setattr(pss, "score_cohort_outcome_blind", lambda *a: dict(change=true_shift,fit_stats=dict(change_sb=.8,passed_sensor_gate=True)))
    syn_out = tools.synthesize_phenotype(
        name="ambulatory_gain_shift",
        code="cardiac_gain",
        rationale="Within-person early-to-late cardiac transfer gain shift from continuous minute signals",
        tool_context=tctx,
        panel="minute",
    )
    assert "error" not in syn_out, syn_out
    full_col = syn_out["column"]
    assert full_col.startswith("syn_ambulatory_gain_shift_")
    assert syn_out["measurement_validity_gate"]["counterfactual_passed"] is True

    # Short-name alias resolution: calling stability audit & multi-omics with "ambulatory_gain_shift" (omitting hash!)
    stab_out = tools.run_discovery_stability_audit("ambulatory_gain_shift", tctx)
    assert "error" not in stab_out, stab_out

    omics_out = tools.run_multiomics_triangulation("ambulatory_gain_shift", tctx, top_k=5)
    assert "error" not in omics_out, omics_out
    assert omics_out["n_assays_tested"] == 10
    assert omics_out["top_molecular_hits"][0]["assay"] == "PROT_GDF15"
    assert omics_out["top_molecular_hits"][0]["q_fdr"] < 0.05

    state["omics_receipt"]["sha256"]="0"*64
    blocked = tools.run_multiomics_triangulation("ambulatory_gain_shift", tctx, top_k=5)
    assert blocked.get("status")=="BLOCKED", blocked
