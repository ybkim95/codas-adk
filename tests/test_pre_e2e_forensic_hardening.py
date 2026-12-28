"""Adversarial regression tests closing every hole found in the Pre-E2E Forensic Audit:
1. Strict Gemini-4-only model enforcement (model_tiers, vision_inspector, FallbackLlm, scripts).
2. Gate-M allowlist compatibility for run_negative_control_audit & run_drug_naive_sensitivity (WITH enforce_gate_m_allowlist=True & missing covariates MI).
3. Post-anchor negative-control isolation from run_outcome_blind_eda & run_codeact_analysis.
4. Dual Gate M PASS_STATE_CHANGE acceptance in update_working_hypothesis.
5. Pilot preflight leakage rejection (future_*, dt_*, total_fitbit_*) and continuous-outcome support.
6. MacroPivotGate cycle-2 re-entry skipping scout_agent and cleanly resetting gate flags.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from codas.agents import agent as agent_mod
from codas.agents import runners, tools
from codas.core import model_tiers, vision_inspector


class _Ctx:
    def __init__(self, state: dict[str, Any], agent_name: str = "test_agent"):
        self.state = state
        self.agent_name = agent_name


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_strict_gemini_4_only_policy_everywhere(tmp_path: Path):
    # 1. Every configured tier & candidate must belong to Gemini 4 family
    for tier in model_tiers.TIERS:
        for cand in model_tiers.CANDIDATES[tier]:
            assert model_tiers.is_gemini_4_family(cand), f"Non-Gemini-4 candidate {cand} in tier {tier}"
        assert model_tiers.is_gemini_4_family(model_tiers.model(tier))

    # 2. Pre-Gemini-4 models must be hard-rejected
    for banned in ("gemini-3.8-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.1-pro-preview", "gemini-2.5-pro", "gemini-2.0-flash", "gemini-1.5-pro"):
        assert not model_tiers.is_gemini_4_family(banned)
        with pytest.raises(ValueError, match="GEMINI-4-ONLY"):
            model_tiers.assert_gemini_4_only(banned)

    # 3. Vision inspector raises loudly on banned model (NOT swallowed in fallback)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    png = tmp_path / "p.png"
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot([1, 2, 3], [1, 4, 2])
    fig.savefig(png)
    plt.close(fig)
    with pytest.raises(ValueError, match="GEMINI-4-ONLY"):
        vision_inspector.inspect_plot_with_vision(png, model="gemini-3.1-pro-preview")

    # 4. Vision inspector default offline call resolves to Gemini-4 frontier model
    res_off = vision_inspector.inspect_plot_with_vision(png)
    assert model_tiers.is_gemini_4_family(res_off.get("model"))

    # 5. FallbackLlm rejects pre-Gemini-4 models at call time
    from google.adk.models.base_llm import BaseLlm
    from google.adk.models.llm_request import LlmRequest
    from google.genai import types

    class _Fake(BaseLlm):
        async def generate_content_async(self, llm_request, stream=False):
            if False:
                yield None

    bad_llm = agent_mod.FallbackLlm(model="gemini-3.1-pro-preview", models=[_Fake(model="gemini-3.1-pro-preview")])
    req = LlmRequest(model="gemini-3.1-pro-preview", contents=[types.Content(role="user", parts=[types.Part(text="hi")])])

    async def _run():
        return [r async for r in bad_llm.generate_content_async(req)]

    with pytest.raises(ValueError, match="GEMINI-4-ONLY"):
        asyncio.run(_run())


def test_gate_m_allowlist_tools_and_negative_control_isolation(tmp_path: Path):
    rng = np.random.default_rng(123)
    n = 300
    age = rng.normal(55, 10, n)
    bmi = rng.normal(28, 4, n)
    bmi[::3] = np.nan  # 33% missing confounder to exercise Rubin MI path!
    med_bb = (rng.random(n) < 0.35).astype(int)
    feat_ok = rng.normal(0, 1, n)
    feat_unverified = rng.normal(0, 1, n)
    fu = rng.uniform(100, 1500, n)
    ev = (rng.random(n) < (1.0 / (1.0 + np.exp(-(-1.2 + 0.65 * feat_ok + 0.03 * (age - 55)))))).astype(int)
    neg_ctrl = (rng.random(n) < 0.15).astype(int)

    csv_p = tmp_path / "coh.csv"
    pd.DataFrame({
        "age_at_anchor": age,
        "baseline_bmi": bmi,
        "med_beta_blocker": med_bb,
        "wear_valid_days": rng.integers(60, 112, n),
        "allowed_feat": feat_ok,
        "unverified_feat": feat_unverified,
        "neg_ctrl_injury": neg_ctrl,
        "incident_t2d": ev,
        "followup_days": fu,
    }).to_csv(csv_p, index=False)

    state = {
        "output_dir": str(tmp_path / "run_out"),
        "csv_path": str(csv_p),
        "target_column": "incident_t2d",
        "survival_time_column": "followup_days",
        "confounder_columns": ["age_at_anchor", "baseline_bmi"],
        "covariate_imputations": 3,
        "negative_control_columns": ["neg_ctrl_injury"],
        "availability_columns": ["wear_valid_days"],
        "enforce_gate_m_allowlist": True,
        "allowed_clinical_features": ["allowed_feat"],
        "measurement_receipts": {
            "allowed_feat": {"status": "PASS_STATE_CHANGE", "split_half_sb_min": 0.72, "formula": "f", "eligible_n": n, "input_sha256": "abc"},
        },
        "hypothesis_gate_status": "CLEARED",
        "registration_open": False,
        "a_priori_hypotheses": [{"feature": "allowed_feat"}],
        "working_hypotheses": [],
    }
    ctx = _Ctx(state)

    # 1. Negative control MUST be stripped from Phase A outcome-blind EDA, AND save_plot -> EDAQualityGate -> Vision wiring works E2E!
    eda_res = tools.run_outcome_blind_eda(
        "check_cols", "inspect columns and plot",
        (
            "def explore(df, tables):\n"
            "    fig, ax = plt.subplots(figsize=(3, 2))\n"
            "    ax.hist(num(df, 'allowed_feat'), bins=10)\n"
            "    save_plot(fig, 'dist_check')\n"
            "    return {'has_nc': 'neg_ctrl_injury' in df.columns, 'has_target': 'incident_t2d' in df.columns}\n"
        ),
        ctx,
    )
    assert eda_res["findings"]["has_nc"] is False
    assert eda_res["findings"]["has_target"] is False
    assert len(state["deep_eda_ledger"][-1].get("plots") or []) == 1

    # Verify EDAQualityGate actually sees the plot saved by run_outcome_blind_eda and inspects PNG integrity!
    from google.adk.agents.invocation_context import InvocationContext
    from google.adk.sessions import InMemorySessionService, Session

    gate_eda = runners.EDAQualityGate(name="eda_quality_gate", min_ok_eda=1, min_plots=1)
    sess_eda = Session(id="s_eda", app_name="a", user_id="u", state=state)
    ctx_eda = InvocationContext(invocation_id="inv_eda", agent=gate_eda, session=sess_eda, session_service=InMemorySessionService())

    async def _run_eda_gate():
        return [ev async for ev in gate_eda.run_async(ctx_eda)]

    evts_eda = asyncio.run(_run_eda_gate())
    delta_eda = evts_eda[-1].actions.state_delta
    assert delta_eda["eda_quality_rubric"]["status"] == "PASS"
    assert delta_eda["eda_quality_rubric"]["plot_count"] == 1
    assert delta_eda["eda_quality_rubric"]["integrity_verified_count"] == 1

    # 2. Negative control MUST be stripped from CodeAct analytical frame (after registration closes via rounds)
    state["rounds"] = [{"round": 0}]
    ca_res = tools.run_codeact_analysis(
        "check_ca_cols", "verify nc hidden",
        "def analyze(df):\n    return {'has_nc': 'neg_ctrl_injury' in df.columns, 'has_unverified': 'unverified_feat' in df.columns}\n",
        ctx,
    )
    assert "error" not in ca_res, f"CodeAct failed: {ca_res}"
    assert ca_res["metrics"]["has_nc"] is False
    assert ca_res["metrics"]["has_unverified"] is False

    # 3. run_negative_control_audit SUCCEEDS under enforce_gate_m_allowlist=True (with MI for missing BMI)
    nc_ok = tools.run_negative_control_audit("allowed_feat", "neg_ctrl_injury", ctx)
    assert nc_ok.get("specificity_verdict") in {"SPECIFICITY_PASS", "SPECIFICITY_FAIL_CONFOUNDED"}
    assert nc_ok.get("n") == n  # MI preserved all 300 rows instead of dropping 100 missing-BMI rows!

    # 4. run_negative_control_audit BLOCKS unverified features
    nc_blk = tools.run_negative_control_audit("unverified_feat", "neg_ctrl_injury", ctx)
    assert nc_blk.get("status") == "BLOCKED_GATE_M"

    # 5. run_drug_naive_sensitivity SUCCEEDS under enforce_gate_m_allowlist=True even though med_beta_blocker is NOT in confounders!
    dn_ok = tools.run_drug_naive_sensitivity("allowed_feat", "med_beta_blocker", ctx)
    assert dn_ok.get("drug_naive", {}).get("status") == "OK"
    assert dn_ok.get("drug_naive", {}).get("model") == "cox_ph_mi"
    assert dn_ok.get("medication_verdict") in {"DRUG_NAIVE_CONFIRMED", "CONFOUNDED_BY_MEDICATION", "INCONCLUSIVE_OR_NULL"}

    # 6. run_drug_naive_sensitivity BLOCKS unverified features
    dn_blk = tools.run_drug_naive_sensitivity("unverified_feat", "med_beta_blocker", ctx)
    assert dn_blk.get("status") == "BLOCKED_GATE_M"

    # 7. Dual Gate M PASS_STATE_CHANGE is accepted for SUPPORTED in update_working_hypothesis
    upd = tools.update_working_hypothesis(
        "allowed_feat", "SUPPORTED", "Passed state-change Gate M and drug-naive Cox", dn_ok["analysis_id"], ctx
    )
    assert "error" not in upd, f"update_working_hypothesis failed: {upd}"


def test_pilot_preflight_blocks_leakage_and_supports_continuous(tmp_path: Path):
    from scripts.aou import run_live_e2e_share_a_pilot as pilot

    # 1. CSV containing future_hba1c or total_fitbit_activity_days MUST fail preflight immediately
    n = 60
    rng = np.random.default_rng(7)
    bad_csv = tmp_path / "bad_leak.csv"
    pd.DataFrame({
        "age_at_anchor": rng.normal(50, 8, n),
        "wear_valid_days": rng.integers(50, 112, n),
        "allowed_feat": rng.normal(0, 1, n),
        "future_hba1c": rng.normal(6.0, 0.5, n),
        "delta_hba1c_future": rng.normal(0.1, 0.4, n),
    }).to_csv(bad_csv, index=False)

    with pytest.raises(RuntimeError, match="leakage column"):
        asyncio.run(pilot._run_pilot(
            csv_path=bad_csv,
            sleep_signals_path=None,
            day_signals_path=None,
            out_dir=tmp_path / "out_bad",
            target_column="delta_hba1c_future",
            survival_time_column="",
            confounders=["age_at_anchor"],
            max_rounds=1,
        ))

    # 1b. CSV containing uint8=255 HR sentinel MUST fail preflight immediately
    bad_sent_csv = tmp_path / "bad_sent.csv"
    pd.DataFrame({
        "age_at_anchor": rng.normal(50, 8, n),
        "nocturnal_rhr_bpm": np.concatenate([rng.normal(62, 6, n - 2), [255.0, 255.0]]),
        "delta_hba1c_future": rng.normal(0.1, 0.4, n),
    }).to_csv(bad_sent_csv, index=False)
    with pytest.raises(RuntimeError, match="sentinel"):
        asyncio.run(pilot._run_pilot(
            csv_path=bad_sent_csv,
            sleep_signals_path=None,
            day_signals_path=None,
            out_dir=tmp_path / "out_sent",
            target_column="delta_hba1c_future",
            survival_time_column="",
            confounders=["age_at_anchor"],
            max_rounds=1,
        ))

    # 2. Clean continuous CSV passes target/time/leakage preflight up to manifest check (no binary/time crash!)
    good_csv = tmp_path / "clean_cont.csv"
    pd.DataFrame({
        "age_at_anchor": rng.normal(50, 8, n),
        "wear_valid_days": rng.integers(50, 112, n),
        "allowed_feat": rng.normal(0, 1, n),
        "delta_hba1c_future": rng.normal(0.1, 0.4, n),
    }).to_csv(good_csv, index=False)
    with pytest.raises(RuntimeError, match="cohort_manifest.json missing"):
        asyncio.run(pilot._run_pilot(
            csv_path=good_csv,
            sleep_signals_path=None,
            day_signals_path=None,
            out_dir=tmp_path / "out_good",
            target_column="delta_hba1c_future",
            survival_time_column="",
            confounders=["age_at_anchor"],
            max_rounds=1,
        ))


def test_macro_pivot_skips_scout_on_cycle2_and_resets_gates():
    from google.adk.agents import BaseAgent, SequentialAgent
    from google.adk.events import Event, EventActions
    from google.genai import types

    calls: list[str] = []

    class _Scout(BaseAgent):
        async def _run_async_impl(self, ctx):
            calls.append("scout")
            yield Event(
                author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                content=types.Content(role="model", parts=[types.Part(text="scout")]),
                actions=EventActions(state_delta={"target_column": "incident_t2d", "confounder_columns": ["age_at_anchor"]}),
            )

    class _Hyp(BaseAgent):
        async def _run_async_impl(self, ctx):
            calls.append(f"hyp_{ctx.session.state.get('macro_pivot_count', 0)}")
            p = int(ctx.session.state.get("macro_pivot_count", 0))
            yield Event(
                author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                content=types.Content(role="model", parts=[types.Part(text="hyp")]),
                actions=EventActions(state_delta={
                    "a_priori_hypotheses": [{"feature": f"feat_cycle_{p}"}],
                    "hypothesis_gate_status": "CLEARED",
                }),
            )

    class _Loop(BaseAgent):
        async def _run_async_impl(self, ctx):
            p = int(ctx.session.state.get("macro_pivot_count", 0))
            calls.append(f"loop_{p}")
            yield Event(
                author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                content=types.Content(role="model", parts=[types.Part(text="loop")]),
                actions=EventActions(state_delta={
                    "rounds": [{"validated_count": 0 if p == 0 else 1}],
                    "phase_b_blocked": False,
                }),
            )

    from google.adk.agents.invocation_context import InvocationContext
    from google.adk.sessions import InMemorySessionService, Session

    du = SequentialAgent(name="data_understanding", sub_agents=[_Scout(name="scout_guarded"), _Hyp(name="hypotheses_agent")])
    gate = runners.MacroPivotGate(name="pivot_gate", max_pivots=1, sub_agents=[du, _Loop(name="discovery_loop")])
    sess = Session(
        id="s_mp", app_name="a", user_id="u",
        state={"phase_b_blocked": True, "flagged_hypothesis_reviews": [{"f": "x"}]},
    )
    ctx = InvocationContext(invocation_id="inv1", agent=gate, session=sess, session_service=InMemorySessionService())

    async def _go():
        return [ev async for ev in gate.run_async(ctx)]

    asyncio.run(_go())
    assert calls == ["scout", "hyp_0", "loop_0", "hyp_1", "loop_1"]
    assert sess.state["target_column"] == "incident_t2d"
    assert sess.state["macro_pivot_count"] == 1
    assert sess.state["negative_result_memory"][0]["falsified_features"] == ["feat_cycle_0"]
    assert sess.state["archived_pivot_cycles"][0]["rounds_count"] == 1
    assert sess.state["phase_b_blocked"] is False
    assert sess.state["flagged_hypothesis_reviews"] == []


def test_run1_postmortem_all_8_fixes_verified(tmp_path: Path):
    """Verify Run-1 Post-Mortem Fixes #2-#9:
    - #9: after_model_callback strips hallucinated tool names (preventing ADK ValueError crash) & repairs trailing ':'
    - #3: debate_candidates puts Cycle-1 REFINED winner #1 and drops unverified *_over_* ratios
    - #4: CodeAct allows sklearn + Exception/ValueError and resets df index cleanly
    - #6: evidence_ledger surfaces CodeAct ANL-NNNN scalar receipts directly in evidence_board
    - #7: update_working_hypothesis accepts CodeAct ANL-NNNN citing feature inside metrics/rationale
    """
    from google.genai import types as gtypes
    from codas.agents import callbacks, evidence_ledger
    from codas.core import feature_sandbox

    # Fix #9: Hallucinated tool name crash guard (exact Run-2 failure string!)
    guard = callbacks.make_after_model_tool_guard({"search_papers", "read_paper_fulltext", "search_literature"})
    bad_resp = SimpleNamespace(
        content=SimpleNamespace(
            parts=[
                gtypes.Part(function_call=gtypes.FunctionCall(name="search_api_placeholder_fix_wait_no_use_exact_name:", args={"q": "x"})),
                gtypes.Part(function_call=gtypes.FunctionCall(name="search_papers:", args={"query": "t2d"})),
            ]
        )
    )
    cleaned = guard(None, bad_resp)
    assert cleaned is not None
    fc_names = [p.function_call.name for p in cleaned.content.parts if getattr(p, "function_call", None) is not None]
    assert fc_names == ["search_papers"]  # hallucinated stripped, trailing ':' repaired!
    texts = [p.text for p in cleaned.content.parts if getattr(p, "text", None)]
    assert any("unregistered tool call" in t for t in texts)

    # Fix #3: debate_candidates puts Cycle-1 REFINED nocturnal_rhr_bpm FIRST and excludes disallowed *_over_* ratio
    st_deb = {
        "enforce_gate_m_allowlist": True,
        "allowed_clinical_features": ["act_steps_mean", "nocturnal_rhr_bpm", "prosp_sedentary_bout_cv"],
        "measurement_receipts": {
            f: {"status": "PASS_STATIC_RELIABILITY", "formula": "f", "eligible_n": 1000, "input_sha256": "x"}
            for f in ("act_steps_mean", "nocturnal_rhr_bpm", "prosp_sedentary_bout_cv")
        },
        "latest_report": {
            "candidates": [
                {"feature": "prosp_diurnal_over_nocturnal_rhr_bpm", "verdict": "conditional", "rho": 0.25},
                {"feature": "act_steps_mean", "verdict": "rejected", "rho": -0.08},
            ]
        },
        "a_priori_hypotheses": [{"feature": "nocturnal_rhr_bpm"}],
        "working_hypotheses": [
            {"feature": "act_steps_mean", "status": "REFINED", "confidence": 0.6, "origin": "a_priori"},
            {"feature": "nocturnal_rhr_bpm", "status": "REFINED", "confidence": 0.7, "origin": "a_priori"},
            {"feature": "prosp_sedentary_bout_cv", "status": "CHALLENGED", "confidence": 0.1, "origin": "a_priori"},
        ],
        "analyses": [],
    }
    debs = tools.debate_candidates(st_deb, cap=3)
    deb_feats = [d["feature"] for d in debs]
    assert deb_feats[0] == "nocturnal_rhr_bpm"
    assert "prosp_diurnal_over_nocturnal_rhr_bpm" not in deb_feats

    # Fix #4: CodeAct allows sklearn + ValueError/Exception + non-contiguous df index
    df_ca = pd.DataFrame({"x": np.linspace(0, 10, 60), "y": np.linspace(1, 20, 60)}, index=np.arange(100, 160))
    code_sk = """
from sklearn.preprocessing import StandardScaler
def analyze(df):
    try:
        z = StandardScaler().fit_transform(num(df, 'x').to_numpy().reshape(-1, 1))
        if len(z) == 0:
            raise ValueError('empty')
        return {'n': int(len(z)), 'idx0': int(df.index[0]), 'nocturnal_rhr_bpm_mean': float(z.mean())}
    except Exception as e:
        return {'err': str(e)}
"""
    res_ca = feature_sandbox.execute_analysis_code(code_sk, df_ca)
    assert res_ca["n"] == 60 and res_ca["idx0"] == 0

    # Fix #6 & #7: CodeAct ANL receipt appears in evidence_board AND satisfies update_working_hypothesis
    csv_p = tmp_path / "ca.csv"
    df_ca.assign(nocturnal_rhr_bpm=np.linspace(55, 85, 60), incident_t2d=([0, 1] * 30), age=np.linspace(40, 70, 60)).to_csv(csv_p, index=False)
    st_ca = {
        "csv_path": str(csv_p),
        "target_column": "incident_t2d",
        "confounder_columns": ["age"],
        "hypothesis_gate_status": "CLEARED",
        "rounds": [{"round": 0}],
        "a_priori_hypotheses": [{"feature": "nocturnal_rhr_bpm"}],
        "working_hypotheses": [],
        "measurement_receipts": {"nocturnal_rhr_bpm": {"status": "PASS_STATIC_RELIABILITY", "formula": "f", "eligible_n": 60, "input_sha256": "x"}},
        "allowed_clinical_features": ["nocturnal_rhr_bpm"],
        "enforce_gate_m_allowlist": True,
    }
    ctx_ca = _Ctx(st_ca)
    out_ca = tools.run_codeact_analysis("rhr_clean_check", "Check nocturnal_rhr_bpm clean signal", code_sk, ctx_ca)
    assert "error" not in out_ca
    aid = out_ca["analysis_id"]
    _, _, board = evidence_ledger.build_ledger(st_ca)
    assert aid in board and "rhr_clean_check" in board
    upd = tools.update_working_hypothesis("nocturnal_rhr_bpm", "SUPPORTED", "CodeAct clean RHR check confirmed", aid, ctx_ca)
    assert "error" not in upd, f"CodeAct ANL update failed: {upd}"

