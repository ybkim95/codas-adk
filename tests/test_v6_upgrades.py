"""Comprehensive unit, adversarial, and domain-verification tests for CoDaS v6:
1. Living Working-Hypothesis Lifecycle & Anti-Premature-Abandonment Gate (with immutable pre-registration).
2. Typed Inter-Agent Blackboard, Conflict Resolution, SupervisorMonitor, and Error-Propagation Firewall.
3. True Role Specialization (calibrated temperatures, zero-fishing Judge, distinct Critic vs Defender tools).
4. 3-Tier Epistemic Verifier: Tier-2 Citation-Topic Alignment (catches real-PMID misattribution) & Tier-3 boundaries.
5. Mandatory Biomedical Analyses: Schoenfeld PH diagnostics (detecting time-varying hazard), informative missingness
   audit, demographic equity & calibration fairness audit, spline/calibration figures & TRIPOD+AI/STROBE checklist.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from google.adk.agents.invocation_context import InvocationContext
from google.adk.sessions import InMemorySessionService, Session

from codas.agents import agent as agent_module
from codas.agents import blackboard, evidence_ledger, hypothesis_lifecycle, runners, tools, verifiers
from codas.aou import figures
from codas.core import clinical_eval


def _inv_ctx(agent_obj, session: Session) -> InvocationContext:
    return InvocationContext(
        invocation_id="inv_v6",
        agent=agent_obj,
        session=session,
        session_service=InMemorySessionService(),
    )


# --- 1. Working-Hypothesis Lifecycle & Anti-Premature-Abandonment -------------------------------

def test_working_hypothesis_blocks_premature_falsification_and_tracks_refinement():
    ap = [{"feature": "rhr_var", "direction": 1, "construct": "autonomic variability",
           "shape": "monotone", "incumbent": "hr_rest_mean", "knownness": "emerging"}]
    state = {
        "a_priori_hypotheses": list(ap),
        "rounds": [{"round": 0, "passing_candidates": []}],
        "analyses": [],
    }
    ctx = SimpleNamespace(state=state, agent_name="statistical_interpreter")

    # Premature falsification on raw screen alone MUST be refused!
    blocked = tools.update_working_hypothesis(
        "rhr_var", "FALSIFIED", "weak univariate rho", "round 0", ctx, confidence=0.1,
    )
    assert "error" in blocked and "Premature falsification blocked" in blocked["error"]

    # Evidence-based REFINEMENT (e.g. non-linear threshold / synthesized construct) succeeds & logs lineage
    ref = tools.update_working_hypothesis(
        "rhr_var", "REFINED", "stronger nonlinear threshold in spline; refining operationalization",
        "dose_response:rhr_var", ctx, confidence=0.72,
        refined_feature="syn_rhr_tail_12345678", refined_scope="age>50",
        next_test="run_incumbent_benchmark on syn_rhr_tail_12345678",
    )
    assert "error" not in ref and ref["updated"]["status"] == "REFINED"
    assert ref["updated"]["refined_feature"] == "syn_rhr_tail_12345678"
    assert "syn_rhr_tail_12345678" in state["hypothesis_board"]

    # Once a deeper check actually exists, FALSIFIED is allowed — AND a_priori_hypotheses stays immutable!
    state["analyses"].append({"tool": "dose_response", "args": {"feature": "rhr_var"},
                              "result": {"feature": "rhr_var", "nonlinearity_p": 0.8}})
    ok_f = tools.update_working_hypothesis(
        "rhr_var", "FALSIFIED", "flat across spline and null in adjusted survival", "dose_response:rhr_var",
        ctx, confidence=0.05,
    )
    assert "error" not in ok_f and ok_f["updated"]["status"] == "FALSIFIED"
    assert state["a_priori_hypotheses"] == ap  # immutable pre-registration preserved!


# --- 2. Inter-Agent Blackboard, Conflict Resolution & SupervisorMonitor + Firewall --------------

def test_blackboard_conflicts_block_convergence_and_supervisor_firewall_catches_hallucinations():
    state = {
        "fact_sheet": {"rows": 500, "ml_metric_value": 0.62, "ml_above_chance": True},
        "rounds": [
            {"round": 0, "validated_count": 1, "ml_metric_name": "c_index", "ml_metric_value": 0.62,
             "ml_above_chance": True, "passing_candidates": [{"feature": "cand_x", "rho": 0.25, "q": 0.001, "verdict": "validated"}]},
            {"round": 1, "validated_count": 1, "ml_metric_name": "c_index", "ml_metric_value": 0.62,
             "ml_above_chance": True, "passing_candidates": [{"feature": "cand_x", "rho": 0.25, "q": 0.001, "verdict": "validated"}]},
        ],
        "analyses": [],
        "literature_store": {"PMID:11111111": {"key": "PMID:11111111", "title": "Real study"}},
        "statistical_interpretation": "cand_x is validated (rho = 0.25).",
        "ml_interpretation": "Model C-index is 0.62.",
        # Hallucinated AUC and fake PMID planted in intermediate critique prose!
        "critique": "cand_x achieved AUC = 0.97 in subgroup [PMID:88888888].",
        "defense": "Standing by cand_x.",
        "consistency_flags": [{"feature": "cand_x", "kind": "sign_flip", "detail": "rho opposes survival HR"}],
    }

    # 2a. Post message requires evidence_ref
    ctx_c = SimpleNamespace(state=state, agent_name="critic_agent")
    assert "error" in tools.post_agent_message("defender_agent", "challenge", "cand_x", "no ref", "", ctx_c)
    posted = tools.post_agent_message("defender_agent", "challenge", "cand_x", "check sign flip", "survival_screen", ctx_c)
    assert posted["posted"]["id"] == "M1"

    # 2b. SupervisorMonitor detects intermediate hallucination (error-propagation firewall) & auto-opens high conflict
    sup = runners.SupervisorMonitor(name="supervisor_monitor")
    sess = Session(id="s_sup", app_name="a", user_id="u", state=state)

    async def _run_sup():
        deltas = {}
        async for ev in sup._run_async_impl(_inv_ctx(sup, sess)):
            if ev.actions and ev.actions.state_delta:
                deltas.update(ev.actions.state_delta)
        return deltas

    delta = asyncio.run(_run_sup())
    assert delta["handoff_firewall_warnings"], "firewall must catch ungrounded AUC 0.97 & fake PMID"
    assert "ERROR-PROPAGATION FIREWALL" in delta["supervisor_directive"]
    assert any(c["feature"] == "cand_x" and c["status"] == "open" for c in delta["open_conflicts"])

    # 2c. Open high-severity conflict prevents premature convergence until empirically resolved
    state.update(delta)
    actions = SimpleNamespace(escalate=False)
    conv1 = tools.check_convergence(SimpleNamespace(state=state, actions=actions))
    assert conv1["converged"] is False and "conflict" in conv1["reason"].lower()

    cid = state["open_conflicts"][0]["id"]
    res_c = tools.resolve_conflict(cid, "Multivariable model confirmed positive HR=1.22", "position_a",
                                   "multivariable_model", SimpleNamespace(state=state, agent_name="candidate_judge"))
    assert res_c["resolved"]["status"] == "resolved"
    # Resolve conflict -> with patience=2, needs a second plateau round (or patience=1 stops immediately)
    import os as _os
    old_p = _os.environ.get("CODAS_CONVERGENCE_PATIENCE")
    _os.environ["CODAS_CONVERGENCE_PATIENCE"] = "1"
    try:
        conv2 = tools.check_convergence(SimpleNamespace(state=state, actions=actions))
        assert conv2["converged"] is True and actions.escalate is True
    finally:
        if old_p is None:
            _os.environ.pop("CODAS_CONVERGENCE_PATIENCE", None)
        else:
            _os.environ["CODAS_CONVERGENCE_PATIENCE"] = old_p


# --- 3. True Role Specialization Beyond System Prompts ------------------------------------------

def test_agent_specialization_temperatures_tools_and_zero_fishing_judge():
    def _temp(a):
        return a.generate_content_config.temperature

    # Creative hypothesis generation has strictly higher temperature than calibrated referees/judges
    assert _temp(agent_module.hypotheses_agent) > _temp(agent_module.hypothesis_reviewer)
    assert _temp(agent_module.hypotheses_agent) > _temp(agent_module.candidate_judge)
    assert _temp(agent_module.candidate_judge) <= 0.15
    assert _temp(agent_module.report_reviewer) <= 0.15

    # Neutral judge has ZERO data-fishing tools — ONLY adjudication tools
    judge_tools = {getattr(t, "__name__", str(t)) for t in agent_module.candidate_judge.tools}
    assert judge_tools == {"record_debate", "resolve_conflict"}

    # Critic vs Defender have genuinely specialized, non-identical toolkits
    critic_tools = {getattr(t, "__name__", str(t)) for t in agent_module.critic_agent.tools}
    defender_tools = {getattr(t, "__name__", str(t)) for t in agent_module.defender_agent.tools}
    assert {"exclude_features", "declare_confounders", "run_ph_diagnostics", "run_missingness_audit", "open_conflict"} <= critic_tools
    assert "exclude_features" not in defender_tools
    assert {"run_dose_response", "run_mixed_model", "update_working_hypothesis", "resolve_conflict"} <= defender_tools

    # Discovery loop runs supervisor_monitor -> specialist_router BEFORE evolution_gate -> gap_finder -> gapcheck_agent
    # so Round-1 fast_fail_null, supervisor_directive, and conflict resolutions steer evolution & gap planning same-round.
    loop_names = [a.name for a in agent_module.discovery_loop.sub_agents]
    assert loop_names[-4:] == ["supervisor_monitor", "post_monitor_squad", "gap_finder_guarded", "gapcheck_agent"]
    pm_names = {a.name for a in agent_module.discovery_loop.sub_agents[-3].sub_agents}
    assert pm_names == {"specialist_router", "evolution_gate"}


# --- 4. 3-Tier Epistemic Verifier: Citation-Topic Alignment & Non-Verifiable Boundaries ---------

def test_epistemic_verifier_catches_misattributed_real_pmid_and_checks_tier3_boundaries():
    state = {
        "fact_sheet": {"rows": 400, "ml_metric_value": 0.65, "ml_above_chance": True},
        "rounds": [{"round": 0, "passing_candidates": [{"feature": "rem_frag", "rho": 0.22, "q": 0.002, "verdict": "validated"}]}],
        "analyses": [],
        "literature_store": {
            "PMID:30000001": {
                "key": "PMID:30000001",
                "title": "Daily step count and glycaemic control in type 2 diabetes",
                "abstract": "Higher daily ambulation steps lower HbA1c via skeletal muscle insulin sensitivity.",
            },
            "PMID:30000002": {
                "key": "PMID:30000002",
                "title": "Sleep fragmentation and incident atrial fibrillation in older adults",
                "abstract": "Nocturnal sleep fragmentation predicts arrhythmia through autonomic dysregulation.",
            },
        },
    }
    # Misattributed real PMID: cites the diabetes step-count paper for a sleep-fragmentation atrial fibrillation claim!
    bad_cite_report = (
        "In this prospective cohort (400 participants, confounder adjusted with imputation), rem_frag showed "
        "rho = 0.22 across multivariable benchmarks with sensitivity limitations. "
        "Nocturnal sleep fragmentation triggers atrial fibrillation via autonomic pathways [PMID:30000001]."
    )
    a_bad = verifiers.verify_report(bad_cite_report, state)
    assert len(a_bad["citation_alignment_warnings"]) == 1
    assert a_bad["citation_alignment_warnings"][0]["citation"] == "PMID:30000001"
    assert "misattribution" in verifiers.format_repair_feedback(a_bad).lower()

    # Properly attributed citation + explicit Tier-3 non-verifiable boundary statement
    good_cite_report = (
        "In this observational cohort (400 participants, confounder adjusted with imputation), rem_frag showed "
        "rho = 0.22 (95% CI unavailable; exploratory only) across multivariable benchmarks with sensitivity limitations. "
        "Nocturnal sleep fragmentation predicts atrial fibrillation via autonomic dysregulation [PMID:30000002]. "
        "Because this observational design cannot establish causality, external cohort validation and prospective "
        "interventional trials are required before clinical translation."
    )
    a_good = verifiers.verify_report(good_cite_report, state)
    assert a_good["citation_alignment_warnings"] == []
    assert a_good["epistemic_classification"]["tier1_deterministic_verified"] is True
    assert a_good["epistemic_classification"]["tier2_citation_alignment_issues"] == 0
    assert a_good["epistemic_classification"]["tier3_non_verifiable_boundaries_acknowledged"] is True


# --- 5. Mandatory Biomedical Analyses (PH, Missingness, Equity) & Publication Outputs -----------

def test_ph_diagnostics_missingness_audit_equity_audit_and_publication_outputs(tmp_path):
    rng = np.random.default_rng(2026)
    n = 900
    age = rng.normal(58, 10, n)
    female = rng.integers(0, 2, n).astype(float)
    x_tv = rng.normal(0, 1, n)

    # 5a. Synthetic time-varying hazard (strong early hazard for t<=200d, ZERO effect after t>200d -> PH violation!)
    t_out = np.empty(n)
    ev_out = np.zeros(n)
    for i in range(n):
        rate_early = 0.0012 * np.exp(1.2 * x_tv[i] + 0.02 * (age[i] - 58))
        t1 = rng.exponential(1.0 / rate_early)
        if t1 <= 200.0:
            t_out[i], ev_out[i] = t1, 1.0
        else:
            rate_late = 0.0010 * np.exp(-0.2 * x_tv[i] + 0.02 * (age[i] - 58))
            t2 = 200.0 + rng.exponential(1.0 / rate_late)
            cens = rng.uniform(500.0, 1400.0)
            t_out[i] = min(t2, cens)
            ev_out[i] = 1.0 if t2 <= cens else 0.0

    # Informative missingness covariate (higher missingness among healthier/lower-risk people)
    lab_cov = rng.normal(0, 1, n)
    miss_prob = np.where(ev_out == 1, 0.10, 0.45)
    lab_cov[rng.random(n) < miss_prob] = np.nan

    # Subgroup reversal feature (positive in female==1, negative in female==0 -> equity disparity!)
    x_flip = np.where(female == 1, x_tv, -x_tv)

    df = pd.DataFrame({
        "age": age, "female": female, "lab_cov": lab_cov,
        "x_tv": x_tv, "x_flip": x_flip, "event": ev_out, "followup": t_out,
    })

    ph = clinical_eval.ph_diagnostics(df, "x_tv", "event", "followup", ["age", "female"])
    assert "error" not in ph and ph["ph_assumption_violated"] is True, ph
    assert ph["early_followup"]["hr_per_sd"] > 2.0 and ph["late_followup"]["hr_per_sd"] < 1.2

    ms = clinical_eval.missingness_audit(df, "x_tv", "event", ["age", "female", "lab_cov"], time="followup")
    assert "error" not in ms
    assert ms["covariates_with_missingness"][0]["missingness_predicts_outcome"] is True

    eq = clinical_eval.equity_audit(df, "x_flip", "event", ["age"], ["female", "age"], time="followup")
    assert "error" not in eq and eq["equity_disparity_flag"] is True
    # Small-cell safety: raw subgroup counts never emitted!
    assert all("n" not in s for grp in eq["subgroup_audits"] for s in grp["strata"])

    # Evidence ledger surfaces ph_violation & equity_disparity automatically
    st = {
        "fact_sheet": {"rows": n},
        "a_priori_hypotheses": [{"feature": "x_tv"}],
        "working_hypotheses": [{"id": "H1", "feature": "x_tv", "status": "CHALLENGED"}],
        "candidate_debates": [{"feature": "x_tv", "verdict": "caveat"}],
        "rounds": [{"round": 0, "passing_candidates": [
            {"feature": "x_tv", "rho": 0.25, "q": 0.001, "verdict": "validated"},
            {"feature": "x_flip", "rho": 0.15, "q": 0.01, "verdict": "validated"},
        ]}],
        "analyses": [
            {"tool": "ph_diagnostics", "args": {"feature": "x_tv"}, "result": ph},
            {"tool": "missingness_audit", "args": {"feature": "x_tv"}, "result": ms},
            {"tool": "equity_audit", "args": {"feature": "x_flip"}, "result": eq},
            {"tool": "dose_response", "args": {"feature": "x_tv"}, "result": {
                "feature": "x_tv", "model": "cox", "measure": "HR", "nonlinearity_p": 0.02,
                "curve": [{"x": -1.5, "effect": 0.7, "ci95": [0.5, 0.9]},
                          {"x": -0.5, "effect": 0.9, "ci95": [0.8, 1.0]},
                          {"x": 0.0, "effect": 1.0, "ci95": [1.0, 1.0]},
                          {"x": 0.5, "effect": 1.3, "ci95": [1.1, 1.5]},
                          {"x": 1.5, "effect": 2.1, "ci95": [1.7, 2.6]}],
            }},
            {"tool": "incumbent_benchmark", "args": {"feature": "x_tv"}, "result": {
                "feature": "x_tv", "metric": "c_index",
                "discrimination": {"delta_over_incumbents": 0.04},
                "calibration": {
                    "incumbents": {"brier": 0.18, "slope": 0.9, "bins": [
                        {"predicted": 0.05, "observed": 0.06}, {"predicted": 0.15, "observed": 0.14},
                        {"predicted": 0.25, "observed": 0.27}, {"predicted": 0.40, "observed": 0.38},
                    ]},
                    "with_candidate": {"brier": 0.15, "slope": 1.01, "bins": [
                        {"predicted": 0.05, "observed": 0.05}, {"predicted": 0.15, "observed": 0.15},
                        {"predicted": 0.25, "observed": 0.25}, {"predicted": 0.40, "observed": 0.41},
                    ]},
                },
                "decision_curve": {"prevalence": 0.2, "points": [
                    {"threshold": 0.05, "nb_incumbents": 0.15, "nb_with_candidate": 0.17},
                    {"threshold": 0.15, "nb_incumbents": 0.10, "nb_with_candidate": 0.13},
                    {"threshold": 0.25, "nb_incumbents": 0.05, "nb_with_candidate": 0.09},
                ]},
                "reclassification": {"nri_total": 0.25, "idi": 0.04},
            }},
        ],
    }
    ledger, flags, _board = evidence_ledger.build_ledger(st)
    kinds = {fl["kind"] for fl in flags}
    assert "ph_violation" in kinds and "equity_disparity" in kinds
    st["evidence_ledger"] = ledger

    # All 4 mandatory diagnostic PNGs + TRIPOD+AI/STROBE checklist generated deterministically!
    figs = figures.generate_figures(st, tmp_path, "v6_demo")
    if figures._has_matplotlib():
        for key in ("fig_effects", "fig_dca", "fig_dose_response", "fig_calibration", "figures_audit"):
            assert key in figs and Path(figs[key]).exists(), (key, figs)
    chk_path = Path(figures.write_tripod_strobe_checklist(st, tmp_path, "v6_demo"))
    chk_txt = chk_path.read_text()
    assert "Proportional hazards (Schoenfeld) diagnostics | PASS" in chk_txt
    assert "Demographic equity & calibration fairness audit | PASS" in chk_txt


# --- 6. End-to-End Null / Wear-Confounder Trap Specificity Test (Full v6 Graph) -----------------

def test_null_wear_trap_specificity_end_to_end_with_v6_graph(tmp_path, monkeypatch):
    """Full end-to-end specificity audit on a pure wear-adherence trap (ZERO true physiological effect):
    verifies Critic detects the wear proxy via sensitivity_battery + ph_diagnostics + missingness_audit,
    declares act_days as confounder, SupervisorMonitor runs cleanly, Judge concedes the trap, and the
    sealed holdout confirms ZERO false discoveries alongside the TRIPOD+AI/STROBE checklist & figures."""
    from codas.aou import cohort, runner
    from codas.aou.cohort import CohortSpec, CovariateSpec, OutcomeSpec, WearableSource
    import sys
    tests_dir = str(Path(__file__).resolve().parent)
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    import test_aou_e2e as e2e_mod
    SCRIPTS, ScriptedLlm, _call, _llm_agents = (
        e2e_mod.SCRIPTS, e2e_mod.ScriptedLlm, e2e_mod._call, e2e_mod._llm_agents,
    )

    for key in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CODAS_AOU_MODE", "1")
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "TRUE")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "aou-workspace-test")
    monkeypatch.setenv("CODAS_AOU_LITERATURE_SEARCH", "0")
    monkeypatch.setattr(tools, "_ROUND_RESAMPLES", 40)

    rng = np.random.default_rng(77)
    n = 1000
    age = rng.normal(56, 11, n)
    female = rng.integers(0, 2, n).astype(float)
    act_days = np.clip(rng.normal(60, 18, n), 15, 90)
    bmi_cov = rng.normal(28, 5, n)
    # Pure wear-adherence traps: strongly correlated with act_days, ZERO independent physiology
    hr_rest_mean = 65.0 + 0.25 * (act_days - 60.0) + rng.normal(0, 2.5, n)
    act_steps_mean = 7000.0 - 100.0 * (act_days - 60.0) + rng.normal(0, 800.0, n)
    sleep_asleep_mean = rng.normal(415.0, 50.0, n)

    rate = 0.00045 * np.exp(0.03 * (age - 56.0) + 0.045 * (act_days - 60.0) - 0.15 * female)
    t_ev = rng.exponential(1.0 / np.clip(rate, 1e-6, 0.1))
    t_c = rng.uniform(500.0, 1400.0, n)
    followup = np.minimum(t_ev, t_c)
    event = (t_ev <= t_c).astype(int)
    bmi_cov[rng.random(n) < np.where(event == 1, 0.10, 0.35)] = np.nan

    df = pd.DataFrame({
        "age": age, "female": female, "bmi_cov": bmi_cov, "act_days": act_days,
        "act_steps_mean": act_steps_mean, "hr_rest_mean": hr_rest_mean,
        "sleep_asleep_mean": sleep_asleep_mean,
        "condition": event, "followup_days": followup,
    })
    out = tmp_path / "v6_null_e2e"
    out.mkdir(parents=True, exist_ok=True)
    csv = out / "null_trap.csv"
    df.iloc[: n // 2].to_csv(csv, index=False)
    hold_p = cohort.holdout_path(csv)
    hold_p.parent.mkdir(parents=True, exist_ok=True)
    df.iloc[n // 2 :].to_csv(hold_p, index=False)

    spec = CohortSpec(
        name="null_trap",
        design="incident",
        window_days=90,
        lag_days=90,
        holdout_fraction=0.5,
        outcome=OutcomeSpec(name="condition", kind="condition", concept_ids=[999999]),
        wearables=[
            WearableSource(table="activity_summary", date_column="date", prefix="act", columns=["steps"]),
            WearableSource(table="heart_rate_summary", date_column="date", prefix="hr", columns=["rest"]),
            WearableSource(table="sleep_daily_summary", date_column="sleep_date", prefix="sleep", columns=["asleep"]),
        ],
        covariates=[CovariateSpec(name="bmi_cov", kind="measurement", concept_ids=[3038553])],
    )

    # Scripted v6 agent team exercising PH, missingness, equity, sensitivity, conflict, belief update & judge concede
    custom_scripts = dict(SCRIPTS)
    custom_scripts.update({
        "scout_agent": [_call("profile_dataset"), _call("preview_columns"),
                        _call("set_target", target_column="condition", confounder_columns_csv="age,female")],
        "data_analyst_agent": [_call("record_data_memo", memo_json=json.dumps({
            "summary": "Wearable summaries with strong wear-adherence correlation.",
            "claims": [{"statement": "hr_rest_mean is summarised", "fields": ["features.hr_rest_mean"],
                        "implication": "must check wear confounding"}],
        }))],
        "hypotheses_agent": [_call("register_hypotheses", hypotheses_json=json.dumps([{
            "feature": "hr_rest_mean", "direction": "positive", "construct": "resting heart rate",
            "incumbent": "act_steps_mean", "shape": "monotone",
            "magnitude": {"measure": "hr_per_sd", "low": 1.05, "high": 1.5, "source": "analogy"},
            "mechanism": ["elevated autonomic tone raises HR", "autonomic dysregulation raises risk"],
            "alternatives": ["wear", "incumbent"], "predictions": [], "citation": "",
            "knownness": "emerging", "relevance": "wearable autonomic marker",
        }]))],
        "hypothesis_reviewer": [_call("record_hypothesis_review", reviews_json=json.dumps([
            {"feature": "hr_rest_mean", "specificity": 4, "falsifiability": 4, "plausibility": 4,
             "novelty": 3, "testability": 4, "artefact_risk": 3, "comment": "must check wear adherence"},
        ]))],
        "statistical_interpreter": [
            _call("run_ph_diagnostics", feature="hr_rest_mean"),
            _call("run_dose_response", feature="hr_rest_mean"),
        ],
        "ml_interpreter": [
            _call("run_incumbent_benchmark", feature="hr_rest_mean"),
            _call("run_equity_audit", feature="hr_rest_mean"),
        ],
        "critic_agent": [
            _call("run_sensitivity_battery", feature="hr_rest_mean"),
            _call("run_missingness_audit", feature="hr_rest_mean"),
            _call("declare_confounders", confounder_columns_csv="act_days",
                  reason="wear adherence confounds both hr_rest_mean and diagnostic ascertainment"),
            _call("open_conflict", feature="hr_rest_mean",
                  position_a="Unadjusted hr_rest_mean passed initial screen",
                  position_b="Sensitivity battery proves severe wear-adherence confounding",
                  deciding_test="re-screen adjusted for act_days", evidence_ref="sensitivity_battery"),
        ],
        "defender_agent": [
            _call("update_working_hypothesis", feature="hr_rest_mean", new_status="FALSIFIED",
                  rationale="Effect collapses completely after adjusting for act_days wear adherence.",
                  evidence_ref="sensitivity_battery:hr_rest_mean", confidence=0.05),
            _call("resolve_conflict", conflict_id="C1",
                  resolution="Confirmed wear-adherence artefact after act_days adjustment",
                  winning_position="position_b", evidence_ref="sensitivity_battery"),
        ],
        "candidate_judge": [_call("record_debate", feature="(the candidate)", verdict="concede",
                                  reason="pure wear-adherence proxy refuted by sensitivity battery",
                                  evidence="sensitivity_battery", confidence="high")],
        "lessons_agent": [_call("record_lessons", lessons_json=json.dumps([
            {"lesson": "act_days strongly confounds wearable summaries via ascertainment", "about": ["act_days"],
             "evidence": "sensitivity_battery"},
        ]))],
    })
    monkeypatch.setattr(e2e_mod, "SCRIPTS", custom_scripts)

    originals = {}
    for a in _llm_agents(agent_module.root_agent):
        originals[a.name] = a.model
        a.model = ScriptedLlm(model="scripted", agent_name=a.name)
    try:
        summary = runner.run_spec(spec, "synthetic.null_trap", label="Null Wear Trap", out_dir=out, csv=csv,
                                  check_schema=False, extra_state={"round_limit": 2})
    finally:
        for a in _llm_agents(agent_module.root_agent):
            a.model = originals[a.name]

    st = json.loads(Path(summary["files"]["state"]).read_text())
    # 1. Zero false discoveries replicated on sealed holdout!
    conf = st["confirmation"]
    assert conf["replicated"] == 0, conf
    assert "act_days" in st["confounder_columns"]
    # 2. All v6 mechanisms executed & persisted cleanly
    assert st["working_hypotheses"][0]["status"] == "FALSIFIED"
    assert any(c["status"] == "resolved" for c in st["open_conflicts"])
    assert len(st["supervisor_log"]) >= 1
    assert "ph_diagnostics" in (st.get("analyses_counts") or "")
    assert "missingness_audit" in (st.get("analyses_counts") or "")
    assert "equity_audit" in (st.get("analyses_counts") or "")
    assert Path(summary["files"]["tripod_strobe_checklist"]).exists()
