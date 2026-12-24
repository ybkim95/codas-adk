"""Regression and integration tests for CoDaS v5 infrastructure upgrades:
1. Full-fidelity trace (thought capture), prompt snapshots (_prompts.jsonl), per-call model_calls ledger.
2. Aggregate-only Python feature synthesis sandbox (AST security, ICC reliability, AlphaEvolve fitness, holdout replay).
3. Clinical utility (3-tier incumbent benchmark, DCA, calibration, NRI/IDI), sensitivity battery, trajectory tool.
4. Lossless Evidence Ledger & automated cross-analysis consistency auditor.
5. Verification suite (TRIPOD+AI, consistency disclosure, causal overclaims, AoU privacy) & reviser repair loop.
6. Structured cross-outcome knowledge memory & modular disease-domain clinical skills.
7. Neutral 3-agent CandidateDebate (Critic -> Defender -> Judge) & deterministic diagnostic figures.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from google.adk.agents.invocation_context import InvocationContext
from google.adk.sessions import InMemorySessionService, Session
from google.genai import types

from codas.agents import agent as agent_module
from codas.agents import callbacks, evidence_ledger, runners, tools, verifiers
from codas.aou import confirm as confirm_mod
from codas.aou import execution, figures, memory, replication, skills, trace
from codas.aou.cohort import CohortSpec, OutcomeSpec, WearableSource
from codas.core import clinical_eval, feature_sandbox


def _inv_ctx(agent_obj, session: Session) -> InvocationContext:
    return InvocationContext(
        invocation_id="inv_v5",
        agent=agent_obj,
        session=session,
        session_service=InMemorySessionService(),
    )


def _synthetic_days_and_cohort(tmp_path: Path, n: int = 240, n_days: int = 28, seed: int = 42):
    rng = np.random.default_rng(seed)
    age = rng.normal(55, 10, n)
    female = rng.integers(0, 2, n).astype(float)
    steps_base = rng.normal(7000, 1500, n)
    rhr_base = rng.normal(66, 7, n)
    # Hidden temporal signal: strong day-to-day RHR reactivity after low-step days
    reactivity = rng.normal(0.0, 1.0, n)
    act_days = rng.integers(min(18, max(5, n_days - 2)), n_days + 1, n).astype(float)

    rows = []
    for r in range(n):
        k = int(act_days[r])
        d_steps = np.clip(rng.normal(steps_base[r], 1200, k), 500, 25000)
        low = (d_steps < np.median(d_steps)).astype(float)
        d_rhr = rhr_base[r] + reactivity[r] * 4.0 * low + rng.normal(0, 1.5, k)
        for d in range(k):
            rows.append({"row": r, "day": d, "weekday": d % 7, "steps": float(d_steps[d]), "rhr": float(d_rhr[d])})
    days = pd.DataFrame(rows)

    lin = 0.75 * reactivity - 0.35 * ((steps_base - 7000) / 1500) + 0.03 * (age - 55)
    rate = 0.0005 * np.exp(lin)
    t_event = rng.exponential(1.0 / np.clip(rate, 1e-6, 0.1))
    t_cens = rng.uniform(400, 1500, n)
    followup = np.minimum(t_event, t_cens)
    event = (t_event <= t_cens).astype(int)

    df = pd.DataFrame({
        "age": age,
        "female": female,
        "act_days": act_days,
        "act_steps_mean": steps_base,
        "hr_rhr_mean": rhr_base,
        "statin_use": rng.integers(0, 2, n).astype(float),
        "outcome_event": event,
        "followup_days": followup,
        "y_cont": 1.2 * reactivity - 0.3 * ((steps_base - 7000) / 1500) + 0.02 * age + rng.normal(0, 0.8, n),
    })
    csv = tmp_path / "cohort.csv"
    days_csv = tmp_path / "cohort.days.csv"
    df.to_csv(csv, index=False)
    days.to_csv(days_csv, index=False)
    return df, days, csv, days_csv


# --- 1. Full-fidelity trace (thoughts), prompt snapshots, and per-call telemetry ----------------

def test_trace_captures_thoughts_prompts_and_per_call_ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("CODAS_AOU_MODE", "1")
    plugin = execution.ExecutionPlugin()
    rec = trace.TraceRecorder(stream_path=tmp_path / "live_trace.jsonl")
    rec.attach(plugin)

    # Simulate model call with prompt snapshot + thought part + text part
    cb_ctx = SimpleNamespace(agent_name="critic_agent", invocation_id="inv1", branch=None)
    dummy_agent = SimpleNamespace(name="critic_agent", instruction="Check {evidence_board?}", sub_agents=[])
    asyncio.run(plugin.before_agent_callback(agent=dummy_agent, callback_context=cb_ctx))
    req = SimpleNamespace(
        model="gemini-4-carbon",
        config=SimpleNamespace(system_instruction="Inspect 12 participants for wear confounding."),
        contents=[types.Content(role="user", parts=[types.Part(text="Check n = 15 cases")])],
        tools_dict={"run_sensitivity_battery": object()},
    )
    asyncio.run(plugin.before_model_callback(callback_context=cb_ctx, llm_request=req))
    resp = SimpleNamespace(
        model_version="gemini-4-carbon",
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=2000, candidates_token_count=150, thoughts_token_count=500, total_token_count=2650,
        ),
    )
    asyncio.run(plugin.after_model_callback(callback_context=cb_ctx, llm_response=resp))
    asyncio.run(plugin.after_agent_callback(agent=dummy_agent, callback_context=cb_ctx))

    thought_part = types.Part(text="Internal reasoning: checking 14 cases for wear proxy.", thought=True)
    text_part = types.Part(text="Critic summary: candidate shows modest wear attenuation.")
    ev = SimpleNamespace(
        author="critic_agent",
        content=types.Content(role="model", parts=[thought_part, text_part]),
        actions=None,
    )
    rec.record(ev)
    files = rec.write(tmp_path, "demo")

    # 1. Thought event recorded in JSONL and rendered as collapsible <details> in Markdown (masked in AoU mode)
    events = [json.loads(line) for line in Path(files["trace_jsonl"]).read_text().splitlines()]
    assert [e["kind"] for e in events] == ["thought", "text"]
    assert "14 cases" not in events[0]["text"] and "<=20" in events[0]["text"]
    md = Path(files["trace_md"]).read_text()
    assert "<details><summary>critic_agent reasoning" in md

    # 2. Prompt snapshots written & masked
    assert "prompts_jsonl" in files
    prompts = [json.loads(line) for line in Path(files["prompts_jsonl"]).read_text().splitlines()]
    assert len(prompts) == 1
    assert prompts[0]["agent"] == "critic_agent"
    assert "12 participants" not in prompts[0]["system_instruction"] and "<=20" in prompts[0]["system_instruction"]
    assert "run_sensitivity_battery" in prompts[0]["tools"]

    # 3. Per-call model_calls ledger in execution.json & slowest calls in execution_md
    exec_json = json.loads(Path(files["execution_json"]).read_text())
    assert len(exec_json["model_calls"]) == 1
    assert exec_json["model_calls"][0]["thoughts"] == 500
    assert "slowest model calls" in Path(files["execution_md"]).read_text()


# --- 2. Sandboxed Python feature synthesis, ICC reliability, AlphaEvolve fitness & replay -------

def test_feature_sandbox_security_gates_block_unsafe_code(tmp_path):
    _df, days, _csv, _days_csv = _synthetic_days_and_cohort(tmp_path, n=60, n_days=14)
    unsafe_cases = [
        "import os\ndef compute(days):\n    return days.groupby('row')['steps'].mean()",
        "def compute(days):\n    return open('/etc/passwd').read()",
        "def compute(days):\n    return days.__class__.__mro__",
        "def compute(days):\n    return eval('1+1')",
        "def helper(days):\n    return days.groupby('row')['steps'].mean()",
    ]
    for code in unsafe_cases:
        assert feature_sandbox.validate_code(code), f"should reject: {code}"
        with pytest.raises(feature_sandbox.SandboxError):
            feature_sandbox.execute(code, days, use_subprocess=False)

    # Non-deterministic code rejected
    nondet = (
        "def compute(days):\n"
        "    g = days.groupby('row')['steps'].mean()\n"
        "    return g + np.random.normal(0, 1, len(g))\n"
    )
    with pytest.raises(feature_sandbox.SandboxError, match="non-deterministic"):
        feature_sandbox.verify_and_compute("rand_feat", nondet, days, use_subprocess=False)

    # Constant feature rejected
    const = "def compute(days):\n    return days.groupby('row')['steps'].mean() * 0.0 + 1.0\n"
    with pytest.raises(feature_sandbox.SandboxError, match="constant"):
        feature_sandbox.verify_and_compute("const_feat", const, days, use_subprocess=False)

    # Legitimate pandas internal lazy imports (e.g. Series.corr(method='spearman')) work without KeyError '__import__'
    lazy_imp = (
        "def compute(days):\n"
        "    return days.groupby('row').apply(lambda g: g['steps'].corr(g['rhr'], method='spearman'), include_groups=False)\n"
    )
    ser = feature_sandbox.execute(lazy_imp, days, use_subprocess=False)
    assert ser.notna().sum() >= 30
    # Unsafe module via _safe_internal_import still blocked
    with pytest.raises(ImportError):
        feature_sandbox._safe_internal_import("os")


def test_synthesize_phenotype_tool_blind_then_evolve_and_holdout_replay(tmp_path, monkeypatch):
    monkeypatch.setenv("CODAS_AOU_MODE", "0")
    df, days, csv, days_csv = _synthetic_days_and_cohort(tmp_path, n=180, n_days=24)

    code_v1 = (
        "def compute(days):\n"
        "    med = days.groupby('row')['steps'].transform('median')\n"
        "    low = days[days['steps'] < med].groupby('row')['rhr'].mean()\n"
        "    high = days[days['steps'] >= med].groupby('row')['rhr'].mean()\n"
        "    return (low - high)\n"
    )
    state = {
        "csv_path": str(csv),
        "days_path": str(days_csv),
        "target_column": "outcome_event",
        "survival_time_column": "followup_days",
        "confounder_columns": ["age", "female"],
        "availability_columns": ["act_days"],
        "context_columns": ["statin_use"],
        "dataset_columns": list(df.columns),
        "eda": {"features": {}},
    }
    ctx = SimpleNamespace(state=state)

    # Phase A (registration open): MUST be strictly outcome-blind!
    res1 = tools.synthesize_phenotype("rhr_low_step_reactivity", code_v1, "RHR surge on low-activity days", ctx)
    assert "error" not in res1, res1
    col1 = res1["column"]
    assert col1.startswith("syn_rhr_low_step_reactivity_")
    assert "evolution" not in res1  # strictly outcome-blind before registration!
    assert isinstance(res1["reliability_icc"], float) and res1["reliability_icc"] > 0.3

    # Register a-priori hypothesis on synthesized column & close registration
    state["rounds"] = [{"round": 0, "passing_candidates": []}]
    code_v2 = (
        "def compute(days):\n"
        "    q40 = days.groupby('row')['steps'].transform(lambda s: s.quantile(0.4))\n"
        "    low = days[days['steps'] <= q40].groupby('row')['rhr'].mean()\n"
        "    high = days[days['steps'] > q40].groupby('row')['rhr'].mean()\n"
        "    return (low - high)\n"
    )
    res2 = tools.synthesize_phenotype("rhr_low_step_q40", code_v2, "Refined Q40 reactivity", ctx, parent_column=col1)
    assert "error" not in res2, res2
    assert "evolution" in res2 and res2["evolution"]["fitness"] > 0
    assert state["synthesized_phenotypes"][-1]["generation"] == 1
    assert state["synthesized_phenotypes"][-1]["parent_column"] == col1

    # Preregister + replay on sealed holdout + verify replication package exports synthesized_features.py
    state["latest_report"] = {"candidates": [{"feature": col1, "rho": 0.35, "q_value": 1e-4, "verdict": "validated"}]}
    prereg = confirm_mod.preregister(state, tmp_path, "syn_test", survival_time="followup_days", discovery_csv=csv)
    assert any(s["column"] == col1 for s in prereg["synthesized_phenotypes"])

    sealed_csv = tmp_path / "sealed.csv"
    df.to_csv(sealed_csv, index=False)
    added = feature_sandbox.add_columns(prereg["synthesized_phenotypes"], days, sealed_csv, use_subprocess=False)
    assert col1 in added
    replayed = pd.read_csv(sealed_csv)
    assert col1 in replayed.columns and replayed[col1].notna().sum() >= 150

    wear = [WearableSource(table="activity_summary", date_column="date", prefix="act", columns=["steps"])]
    spec = CohortSpec(name="syn_test", outcome=OutcomeSpec(name="outcome_event", kind="condition", concept_ids=[12345]),
                      wearables=wear, covariates=[])
    pkg = replication.write_package(tmp_path, spec, "Synthetic", prereg, {}, state, code_version="abc123", cdr="proj.cdr")
    assert (pkg / "synthesized_features.py").exists()
    assert f"def compute_{col1}(" in (pkg / "synthesized_features.py").read_text()


# --- 3. Clinical utility (incumbent benchmark, DCA, calibration, NRI/IDI), sensitivity & trajectory ---

def test_clinical_eval_incumbent_benchmark_sensitivity_and_trajectory(tmp_path, monkeypatch):
    monkeypatch.setenv("CODAS_AOU_MODE", "0")
    df, days, csv, days_csv = _synthetic_days_and_cohort(tmp_path, n=260, n_days=24)
    # Add true reactivity column to CSV
    code = (
        "def compute(days):\n"
        "    med = days.groupby('row')['steps'].transform('median')\n"
        "    return days[days['steps'] < med].groupby('row')['rhr'].mean() - days[days['steps'] >= med].groupby('row')['rhr'].mean()\n"
    )
    s = feature_sandbox.execute(code, days, use_subprocess=False)
    df["rhr_react"] = s.reindex(range(len(df))).to_numpy(dtype=float)
    df.to_csv(csv, index=False)

    # 3a. Survival incumbent benchmark (Cox + IPCW DCA + calibration + NRI/IDI)
    ib_surv = clinical_eval.incumbent_benchmark(
        df, "rhr_react", "outcome_event",
        clinical_covariates=["age", "female"],
        incumbents=["act_steps_mean", "hr_rhr_mean"],
        time="followup_days", folds=4, resamples=40,
    )
    assert ib_surv["metric"] == "c_index"
    assert ib_surv["discrimination"]["delta_over_incumbents"] > 0.02
    assert ib_surv["decision_curve"]["points"]
    assert ib_surv["reclassification"]["idi"] is not None
    assert ib_surv["calibration"]["with_candidate"]["brier"] is not None

    # 3b. Continuous OLS incumbent benchmark
    ib_ols = clinical_eval.incumbent_benchmark(
        df, "rhr_react", "y_cont",
        clinical_covariates=["age", "female"],
        incumbents=["act_steps_mean", "hr_rhr_mean"],
        folds=4, resamples=40,
    )
    assert ib_ols["metric"] == "r2" and ib_ols["discrimination"]["delta_over_incumbents"] > 0.1

    # 3c. Sensitivity battery (E-value, 180d/365d lag, wear attenuation, scale robustness, strata)
    sens = clinical_eval.sensitivity_battery(
        df, "rhr_react", "outcome_event",
        confounders=["age", "female"], time="followup_days",
        availability=["act_days"], strata_cols=["female", "statin_use"],
    )
    assert sens["e_value"]["point"] > 1.5
    assert len(sens["landmark_lags"]) == 2
    assert sens["wear_adherence_stress"]["same_direction"] is True
    assert sens["scale_robustness"]["rank_normal"]["effect"] > 1.0
    assert len(sens["clinical_strata"]) == 2
    # Privacy check: raw counts are omitted from clinical_strata!
    assert all("n" not in st for grp in sens["clinical_strata"] for st in grp["strata"])

    # 3d. Discovery trajectory tool via monthly block store
    rng = np.random.default_rng(7)
    m_rows = []
    for r in range(len(df)):
        for b in range(0, 36):
            val = df["act_steps_mean"].iloc[r] - (800 if df["outcome_event"].iloc[r] == 1 else 0) + rng.normal(0, 300)
            m_rows.append({"row": r, "block": b, "days": 25, "act_steps": float(val)})
    months_csv = tmp_path / "cohort.months.csv"
    pd.DataFrame(m_rows).to_csv(months_csv, index=False)

    state = {
        "csv_path": str(csv),
        "months_csv_path": str(months_csv),
        "month_block_days": 30,
        "cohort_lag_days": 90,
        "target_column": "outcome_event",
        "survival_time_column": "followup_days",
        "confounder_columns": ["age", "female"],
        "availability_columns": ["act_days"],
        "context_columns": ["statin_use"],
        "latest_report": {"candidates": [{"feature": "rhr_react", "rho": 0.35, "q_value": 1e-4, "verdict": "validated"}]},
    }
    ctx = SimpleNamespace(state=state)
    r_ib = tools.run_incumbent_benchmark("rhr_react", ctx)
    r_sb = tools.run_sensitivity_battery("rhr_react", ctx)
    r_tr = tools.run_trajectory_analysis("act_steps_mean", ctx)
    assert "error" not in r_ib and "error" not in r_sb and "error" not in r_tr
    assert "evidence_board" in state and "rhr_react" in state["evidence_board"]


# --- 4. Lossless Evidence Ledger & Automated Consistency Auditor --------------------------------

def test_evidence_ledger_retains_all_analyses_and_flags_contradictions():
    analyses = [{"tool": "dose_response", "args": {"feature": f"filler_{i}"},
                 "result": {"feature": f"filler_{i}", "nonlinearity_p": 0.5, "curve": [{"effect": 1.0}]}}
                for i in range(25)]
    # Early analysis (index 0, far beyond the old 12-line digest window!)
    analyses.insert(0, {
        "tool": "survival_screen",
        "args": {},
        "result": {"results": [{"feature": "cand_x", "hr_per_sd": 1.35, "ci95": [1.15, 1.58], "p": 1e-4, "q": 5e-4}]},
    })
    analyses.extend([
        {"tool": "multivariable_model", "args": {}, "result": {
            "model": "cox", "metric": "c_index", "incremental": {"base_terms": ["age"], "delta": 0.001},
            "coefficients": [{"term": "cand_x", "hr_per_sd": 0.85, "p": 0.04}],
        }},
        {"tool": "incumbent_benchmark", "args": {}, "result": {
            "feature": "cand_x", "metric": "c_index",
            "discrimination": {"delta_over_incumbents": -0.002},
            "decision_curve": {"max_delta_nb": 0.0},
            "reclassification": {}, "calibration": {},
        }},
        {"tool": "sensitivity_battery", "args": {}, "result": {
            "feature": "cand_x",
            "e_value": {"point": 1.30, "ci_bound": 1.12},
            "wear_adherence_stress": {"attenuation_fraction": 0.68, "same_direction": True},
            "landmark_lags": [{"lag_days": 365, "effect": 1.04, "retained_fraction": 0.22, "same_direction": True}],
            "clinical_strata": [],
        }},
        {"tool": "mixed_model", "args": {}, "result": {
            "feature": "cand_x",
            "within": {"estimate": 0.01, "p": 0.62},
            "between": {"estimate": 0.45, "p": 0.001},
        }},
        {"tool": "trajectory_analysis", "args": {}, "result": {
            "feature": "cand_x", "matched_trajectory": {"onset": "prodromal"}, "time_varying_cox": {},
        }},
    ])
    state = {
        "rounds": [{"round": 0, "passing_candidates": [{"feature": "cand_x", "rho": 0.25, "q": 1e-4, "verdict": "validated"}]}],
        "analyses": analyses,
    }
    ledger, flags, board = evidence_ledger.build_ledger(state)
    assert ledger["cand_x"]["survival"]["hr_per_sd"] == 1.35  # early analysis NOT lost!
    kinds = {f["kind"] for f in flags}
    assert {"sign_flip", "incumbent_collapse", "reverse_causation_risk", "wear_proxy_risk",
            "weak_e_value", "between_person_only", "prodromal_onset"} <= kinds
    assert "Automated cross-check consistency flags" in board


# --- 5. Comprehensive Verification Suite + Reviser Repair Loop ----------------------------------

def test_verifiers_detect_overclaims_undisclosed_flags_tripod_and_privacy(monkeypatch):
    monkeypatch.setenv("CODAS_AOU_MODE", "1")
    state = {
        "fact_sheet": {"rows": 500, "ml_metric_value": 0.65, "ml_above_chance": True},
        "rounds": [{"round": 0, "passing_candidates": [{"feature": "cand_x", "rho": 0.28, "q": 0.001, "verdict": "validated"}]}],
        "analyses": [
            {"tool": "sensitivity_battery", "args": {}, "result": {
                "feature": "cand_x", "e_value": {"point": 1.2, "ci_bound": 1.1},
                "wear_adherence_stress": {"attenuation_fraction": 0.72, "same_direction": True},
                "landmark_lags": [], "clinical_strata": [],
            }},
        ],
        "literature_store": {"PMID:11111111": {"key": "PMID:11111111", "title": "Study"}},
    }
    bad_report = (
        "cand_x proves causal impact on disease and is ready for immediate clinical deployment "
        "(rho = 0.28, n = 12 participants) [PMID:99999999]."
    )
    audit = verifiers.verify_report(bad_report, state)
    assert audit["passed"] is False
    assert audit["unverified_citations"] == ["PMID:99999999"]
    assert len(audit["overclaim_flags"]) >= 2
    assert any(f["kind"] == "wear_proxy_risk" for f in audit["undisclosed_flags"])
    assert audit["privacy_issues"]
    fb = verifiers.format_repair_feedback(audit)
    assert "wear_proxy_risk" in fb and "Overclaim language" in fb and "Privacy issue" in fb

    good_report = (
        "In this prospective observational discovery cohort (500 participants, adjusted for confounders with "
        "missing covariate imputation), cand_x showed Spearman rho = 0.28 (95% CI unavailable; exploratory, "
        "hypothesis-generating only). Multivariable benchmark and sensitivity analyses highlighted substantial "
        "wear adherence attenuation (72%) and a modest E-value (1.1), representing major limitations [PMID:11111111]."
    )
    audit_ok = verifiers.verify_report(good_report, state)
    assert audit_ok["passed"] is True, audit_ok
    assert audit_ok["missing_tripod"] == []
    assert audit_ok["score_pct"] == 100.0


# --- 6. Cross-outcome knowledge memory & modular disease-domain skills --------------------------

def test_cross_outcome_memory_and_modular_domain_skills(tmp_path):
    for i, stem in enumerate(("hypertension", "heart_failure", "atrial_fib")):
        st = {
            "rounds": [{"passing_candidates": [{"feature": "act_steps_mean", "verdict": "validated"}]}],
            "synthesized_phenotypes": [{"name": "rhr_react", "column": "syn_rhr_react_12345678",
                                        "sha256": "abc123", "code": "def compute(days): return days.groupby('row')['rhr'].mean()",
                                        "rationale": "RHR reactivity", "reliability_icc": 0.72, "max_wear_rho": 0.08}],
            "lessons": [{"lesson": "act_days is a wear-adherence proxy", "about": ["act_days"]}],
        }
        memory.record_outcome(tmp_path, stem, stem, st)

    summary = memory.summarize_for_prompt(tmp_path, exclude_stem="type2_diabetes")
    assert "Pleiotropic / general-health markers" in summary and "act_steps_mean (3 outcomes)" in summary
    assert "rhr_react" in summary and "ICC=0.72" in summary

    wear = [WearableSource(table="activity_summary", date_column="date", prefix="act", columns=["steps"])]
    spec_cv = CohortSpec(name="atrial_fibrillation", outcome=OutcomeSpec(name="atrial_fibrillation", kind="condition", concept_ids=[1]), wearables=wear)
    assert skills.detect_domain("atrial_fibrillation", "Atrial fibrillation") == "cardiovascular"
    assert skills.detect_domain("hba1c", "HbA1c") == "metabolic"
    assert skills.detect_domain("parkinsons_disease", "Parkinson's") == "neuropsychiatric"
    cv_skill = skills.aou_wearable_skill(spec_cv, "Atrial fibrillation")
    assert "Decision Curve Analysis" in cv_skill and "Beta-blockers" in cv_skill


# --- 7. Neutral 3-agent CandidateDebate & deterministic diagnostic figures ----------------------

def test_three_agent_candidate_debate_with_neutral_judge_and_figures(tmp_path):
    class _Critic(runners.BaseAgent):
        async def _run_async_impl(self, ctx):
            f = ctx.session.state["debate_candidate"]["feature"]
            yield runners.Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                                content=types.Content(role="model", parts=[types.Part(text=f"attack {f}")]),
                                actions=runners.EventActions(state_delta={"candidate_critique": f"attack {f}"}))

    class _Defender(runners.BaseAgent):
        async def _run_async_impl(self, ctx):
            f = ctx.session.state["debate_candidate"]["feature"]
            yield runners.Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                                content=types.Content(role="model", parts=[types.Part(text=f"defend {f}")]),
                                actions=runners.EventActions(state_delta={"candidate_defense": f"defend {f}"}))

    class _Judge(runners.BaseAgent):
        async def _run_async_impl(self, ctx):
            f = ctx.session.state["debate_candidate"]["feature"]
            assert ctx.session.state["candidate_critique"] == f"attack {f}"
            assert ctx.session.state["candidate_defense"] == f"defend {f}"
            yield runners.Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                                content=types.Content(role="model", parts=[types.Part(text=f"ruling {f}")]),
                                actions=runners.EventActions(state_delta={
                                    "debate_verdict": {"feature": f, "verdict": "keep", "confidence": "high",
                                                       "judge": "candidate_judge", "reason": "robust", "evidence": "sens"},
                                }))

    debate = runners.CandidateDebate(name="candidate_debate",
                                     sub_agents=[_Critic(name="c"), _Defender(name="d"), _Judge(name="j")])
    state = {
        "rounds": [{"round": 0, "passing_candidates": [{"feature": "f_alpha", "rho": 0.3, "q": 0.001, "verdict": "validated"}]}],
        "latest_report": {"candidates": [{"feature": "f_alpha", "rho": 0.3, "q_value": 0.001, "verdict": "validated"}]},
    }
    session = Session(id="s", app_name="a", user_id="u", state=state)
    ctx = _inv_ctx(debate, session)

    async def run():
        deltas = {}
        async for ev in debate._run_async_impl(ctx):
            if ev.actions and ev.actions.state_delta:
                deltas.update(ev.actions.state_delta)
        return deltas

    deltas = asyncio.run(run())
    assert deltas["candidate_debates"][0]["judge"] == "candidate_judge"
    assert deltas["candidate_debates"][0]["confidence"] == "high"
    assert "f_alpha" in deltas["evidence_board"]

    # Verify root_agent graph wires candidate_judge as 3rd sub-agent and equips report_reviser_pass with tools
    cd_node = next(a for a in agent_module.reporting.sub_agents if a.name == "candidate_debate")
    assert [a.name for a in cd_node.sub_agents] == ["candidate_critic", "candidate_defender", "candidate_judge"]
    rev_node = next(a for a in agent_module.reporting.sub_agents if a.name == "report_reviser")
    assert len(rev_node.sub_agents[0].tools) >= 4

    # Diagnostic figures generation
    fig_state = {
        "evidence_ledger": {
            "f_alpha": {
                "family": "a_priori", "engine_verdict": "validated",
                "survival": {"hr_per_sd": 1.42, "ci95": [1.18, 1.71]},
                "sensitivity": {"e_value_point": 2.19},
            }
        },
        "analyses": [{
            "tool": "incumbent_benchmark",
            "result": {
                "feature": "f_alpha",
                "decision_curve": {
                    "prevalence": 0.15,
                    "points": [
                        {"threshold": 0.05, "nb_incumbents": 0.10, "nb_with_candidate": 0.11},
                        {"threshold": 0.15, "nb_incumbents": 0.05, "nb_with_candidate": 0.07},
                        {"threshold": 0.25, "nb_incumbents": 0.02, "nb_with_candidate": 0.04},
                    ],
                },
            },
        }],
    }
    figs = figures.generate_figures(fig_state, tmp_path, "demo")
    if figures._has_matplotlib():
        assert Path(figs["fig_effects"]).exists() and Path(figs["fig_dca"]).exists()
        assert json.loads(Path(figs["figures_audit"]).read_text())["aggregate_only"] is True


# --- 8. Harness / Loop / Graph hardening guards -------------------------------------------------

def test_harness_loop_graph_hardening_guards(monkeypatch):
    # 8a. Loop guard: unscreened synthesized/defined feature prevents premature convergence
    actions = SimpleNamespace(escalate=False)
    st_loop = {
        "rounds": [
            {"round": 0, "validated_count": 1, "ml_metric_name": "r2", "ml_metric_value": 0.20, "ml_above_chance": True},
            {"round": 1, "validated_count": 1, "ml_metric_name": "r2", "ml_metric_value": 0.20, "ml_above_chance": True},
        ],
        "unscreened_features": 1,
    }
    res = tools.check_convergence(SimpleNamespace(state=st_loop, actions=actions))
    assert res["converged"] is False and actions.escalate is False
    assert "not yet been screened" in res["reason"]
    # Explicit round_limit (e.g. rehearsal) still takes precedence
    st_loop["round_limit"] = 2
    res_lim = tools.check_convergence(SimpleNamespace(state=st_loop, actions=actions))
    assert res_lim["converged"] is True and actions.escalate is True

    # 8b. Harness guard: per-turn tool-call cap prevents runaway agent loops
    monkeypatch.setenv("CODAS_MAX_TOOLS_PER_TURN", "2")
    callbacks._TURN_TOOL_COUNTS.clear()
    tctx = SimpleNamespace(invocation_id="inv_cap", agent_name="critic_agent", branch="", state={"rounds": []})
    dummy_tool = SimpleNamespace(name="run_subgroup_analysis")
    assert callbacks.before_tool_guardrail(dummy_tool, {"by": "female"}, tctx) is None
    assert callbacks.before_tool_guardrail(dummy_tool, {"by": "age"}, tctx) is None
    blocked = callbacks.before_tool_guardrail(dummy_tool, {"by": "bmi"}, tctx)
    assert blocked is not None and "budget for this agent turn" in blocked["error"]
    # Terminal commit tools (e.g. register_hypotheses) are NEVER blocked by the exploration turn cap
    commit_tool = SimpleNamespace(name="register_hypotheses")
    assert callbacks.before_tool_guardrail(commit_tool, {}, tctx) is None
    callbacks._TURN_TOOL_COUNTS.clear()

    # 8c. Harness self-healing guard: CandidateDebate nudges judge once when record_debate was omitted
    judge_calls = 0

    class _ForgetfulJudge(runners.BaseAgent):
        async def _run_async_impl(self, ctx):
            nonlocal judge_calls
            judge_calls += 1
            f = ctx.session.state["debate_candidate"]["feature"]
            if judge_calls == 1:
                yield runners.Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                                    content=types.Content(role="model", parts=[types.Part(text="Forgot to call tool")]))
            else:
                yield runners.Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                                    content=types.Content(role="model", parts=[types.Part(text="Recorded now")]),
                                    actions=runners.EventActions(state_delta={
                                        "debate_verdict": {"feature": f, "verdict": "caveat", "confidence": "medium",
                                                           "judge": "candidate_judge", "reason": "nudged", "evidence": "e"},
                                    }))

    cd = runners.CandidateDebate(name="candidate_debate", sub_agents=[_ForgetfulJudge(name="candidate_judge")])
    sess = Session(id="s2", app_name="a", user_id="u", state={
        "rounds": [{"round": 0, "passing_candidates": []}],
        "latest_report": {"candidates": [{"feature": "f_retry", "rho": 0.3, "q_value": 0.001, "verdict": "validated"}]},
    })

    async def _run_cd():
        deltas = {}
        async for ev in cd._run_async_impl(_inv_ctx(cd, sess)):
            if ev.actions and ev.actions.state_delta:
                deltas.update(ev.actions.state_delta)
        return deltas

    d_cd = asyncio.run(_run_cd())
    assert judge_calls == 2 and d_cd["candidate_debates"][0]["verdict"] == "caveat"

    # 8d. Graph verification: statistical_interpreter uses REASONING_MODEL; ArtifactRunner includes evidence_board
    assert agent_module.statistical_interpreter.model is agent_module.REASONING_MODEL
    art = runners.ArtifactRunner(name="artifact_agent")
    sess_a = Session(id="s3", app_name="a", user_id="u", state={
        "fact_sheet": {"target_column": "y", "rows": 200},
        "rounds": [{"validated_count": 1, "evaluated_count": 5, "ml_metric_name": "r2", "ml_metric_value": 0.3,
                    "ml_above_chance": True, "passing_candidates": []}],
        "evidence_board": "| feature | ... |\n| f_x | ... |",
        "synthesized_phenotypes": [{"column": "syn_x_1234", "reliability_icc": 0.8, "generation": 1, "rationale": "r"}],
    })

    async def _run_art():
        return [ev async for ev in art._run_async_impl(_inv_ctx(art, sess_a))]

    art_text = asyncio.run(_run_art())[0].content.parts[0].text
    assert "Lossless Evidence Board" in art_text and "syn_x_1234" in art_text


# --- 9. Adversarial red-team stress tests (Jupyter <stdin>, deceptive disclosure, wear-proxy trap) ---

def test_adversarial_red_team_checks(tmp_path):
    import subprocess
    import sys

    # 9a. Jupyter / <stdin> subprocess safety: execute(..., use_subprocess=True) MUST work with no __main__.__file__
    stdin_script = (
        "import numpy as np, pandas as pd\n"
        "from codas.core import feature_sandbox\n"
        "days = pd.DataFrame({'row': np.repeat(np.arange(40), 10), 'day': np.tile(np.arange(10), 40), "
        "'x': np.random.default_rng(0).normal(size=400)})\n"
        "s = feature_sandbox.execute(\"def compute(days):\\n    return days.groupby('row')['x'].mean()\", days, use_subprocess=True)\n"
        "assert len(s) == 40 and s.notna().all()\n"
        "print('STDIN_SUBPROCESS_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-"], input=stdin_script, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0 and "STDIN_SUBPROCESS_OK" in proc.stdout, (proc.stdout, proc.stderr)

    # 9b. Deceptive far-away disclosure trap: mentioning 'wear' 1,200 chars away MUST NOT excuse cand_x
    state = {
        "fact_sheet": {"rows": 500, "ml_metric_value": 0.65, "ml_above_chance": True},
        "rounds": [{"round": 0, "passing_candidates": [{"feature": "cand_x", "rho": 0.28, "q": 0.001, "verdict": "validated"}]}],
        "analyses": [{
            "tool": "sensitivity_battery", "args": {},
            "result": {"feature": "cand_x", "e_value": {"point": 2.5, "ci_bound": 2.0},
                       "wear_adherence_stress": {"attenuation_fraction": 0.75, "same_direction": True},
                       "landmark_lags": [], "clinical_strata": []},
        }],
        "literature_store": {},
    }
    deceptive = (
        "Section 1 discusses wear adherence in general cohort design. " + ("Filler prose sentence. " * 60)
        + "Section 4: cand_x showed strong prospective association (rho = 0.28) across multivariable benchmarks "
        "with no caveats noted in this observational exploratory cohort."
    )
    audit_dec = verifiers.verify_report(deceptive, state)
    assert audit_dec["passed"] is False
    assert any(f["kind"] == "wear_proxy_risk" and f["feature"] == "cand_x" for f in audit_dec["undisclosed_flags"])

    # 9c. Negative-control wear-proxy trap: a pure wear-adherence proxy MUST be exposed by sensitivity_battery
    rng = np.random.default_rng(123)
    n = 600
    age = rng.normal(55, 10, n)
    wear = rng.normal(60, 15, n)
    steps = rng.normal(7000, 1500, n)
    fake_marker = wear + rng.normal(0, 2.0, n)  # 99% pure wear proxy, zero independent physiology
    rate = 0.0006 * np.exp(0.04 * (wear - 60) + 0.02 * (age - 55) - 0.0001 * (steps - 7000))
    t_ev = rng.exponential(1.0 / np.clip(rate, 1e-6, 0.1))
    t_c = rng.uniform(400, 1500, n)
    df_trap = pd.DataFrame({
        "age": age, "act_days": wear, "act_steps_mean": steps, "fake_marker": fake_marker,
        "event": (t_ev <= t_c).astype(int), "followup": np.minimum(t_ev, t_c),
    })
    sens_trap = clinical_eval.sensitivity_battery(
        df_trap, "fake_marker", "event", confounders=["age"], time="followup", availability=["act_days"],
    )
    assert sens_trap["wear_adherence_stress"]["attenuation_fraction"] > 0.65, sens_trap
    ib_trap = clinical_eval.incumbent_benchmark(
        df_trap, "fake_marker", "event", clinical_covariates=["age", "act_days"], incumbents=["act_steps_mean"],
        time="followup", folds=4, resamples=40,
    )
    assert ib_trap["discrimination"]["delta_over_incumbents"] < 0.015, ib_trap

    # 9d. Skills must not hardcode nonexistent covariate column names when a spec lacks them
    wear_src = [WearableSource(table="activity_summary", date_column="date", prefix="act", columns=["steps"])]
    bare_spec = CohortSpec(name="hba1c", outcome=OutcomeSpec(name="hba1c", kind="measurement", concept_ids=[1]),
                           wearables=wear_src, covariates=[])
    sk = skills.aou_wearable_skill(bare_spec, "HbA1c")
    assert "bmi_cov" not in sk and "antidepressant_use" not in sk and "ehr_visits" not in sk
