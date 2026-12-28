"""Regression and security tests for the upgraded Phase A Top-Tier PI Hypothesis Engine:
1. Outcome-blind iterative Python EDA + diagnostic plotting (zero target/holdout leakage).
2. Full-abstract literature search, top-journal filter, Open-Access JATS full-text section reader,
   and grounded literature synthesis memo.
3. Nature/Nature Medicine novelty & validity HypothesisGate enforcement.
4. Phase A agent graph wiring (scout -> data_analyst -> literature_scholar -> hypotheses -> reviewer -> gate).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from codas.agents import agent as agent_mod, runners, tools
from codas.core import feature_sandbox, literature


def _make_multimodal_cohort(tmp_path: Path) -> tuple[Path, Path, Path]:
    rng = np.random.default_rng(42)
    n = 120
    steps = rng.normal(7500, 2200, n).clip(500, 20000)
    rhr = rng.normal(66, 9, n).clip(45, 105)
    # Hidden orthogonal physiological signal: bimodal recovery latency independent of steps & RHR
    regime = rng.binomial(1, 0.35, n)
    rec_tau = np.where(regime == 1, rng.normal(140, 18, n), rng.normal(65, 12, n))
    wear_hrs = rng.normal(21.5, 2.2, n).clip(8, 24)
    # Outcome columns that MUST be physically stripped before Phase A EDA
    incident_hf = rng.binomial(1, 0.15, n)
    followup_days = rng.uniform(100, 900, n)

    cohort = pd.DataFrame({
        "person_id": np.arange(1, n + 1),
        "age": rng.normal(58, 12, n),
        "female": rng.binomial(1, 0.52, n),
        "bmi": rng.normal(28.5, 5.2, n),
        "act_steps_mean": steps,
        "act_steps_clone": steps * 1.01 + rng.normal(0, 60, n),
        "hr_resting_mean": rhr,
        "hr_recovery_tau": rec_tau,
        "wear_hours_mean": wear_hrs,
        "incident_hf": incident_hf,
        "followup_days": followup_days,
    })
    cohort_path = tmp_path / "cohort_discovery.csv"
    cohort.to_csv(cohort_path, index=False)

    omics = pd.DataFrame({
        "person_id": np.arange(1, n + 1),
        "GDF15": 0.65 * (rec_tau - rec_tau.mean()) / rec_tau.std() + rng.normal(0, 0.7, n),
        "NPPB": 0.45 * (rhr - rhr.mean()) / rhr.std() + rng.normal(0, 0.8, n),
        "IL6": rng.normal(0, 1, n),
        "incident_hf": incident_hf,  # Also placed in aux table to prove aux stripping!
    })
    omics_path = tmp_path / "omics_discovery.parquet"
    omics.to_parquet(omics_path, index=False)

    holdout_path = tmp_path / "holdout_sealed.parquet"
    omics.to_parquet(holdout_path, index=False)
    return cohort_path, omics_path, holdout_path


def test_outcome_blind_eda_physically_strips_outcomes_and_runs_pca_and_plots(tmp_path):
    cohort_path, omics_path, holdout_path = _make_multimodal_cohort(tmp_path)
    state = {
        "csv_path": str(cohort_path),
        "target_column": "incident_hf",
        "survival_time_column": "followup_days",
        "excluded_columns": ["person_id"],
        "omics_store_path": str(omics_path),
        "minute_signals_path": str(holdout_path),  # MUST be ignored because path contains 'holdout'
        "output_dir": str(tmp_path),
    }
    ctx = SimpleNamespace(state=state, agent_name="data_analyst_agent")

    # 1. Adversarial leak attempt: verify target, survival time, and holdout table are physically absent
    leak_code = """
def explore(df, tables):
    return {
        "target_in_df": "incident_hf" in df.columns,
        "time_in_df": "followup_days" in df.columns,
        "target_in_omics": "incident_hf" in tables.get("omics", pd.DataFrame()).columns,
        "holdout_loaded": "minute" in tables,
        "n_cols": int(df.shape[1]),
    }
"""
    res_leak = tools.run_outcome_blind_eda("leak_check", "Check anti-leakage firewall", leak_code, ctx)
    assert "error" not in res_leak, res_leak
    assert res_leak["outcome_blind_verified"] is True
    assert res_leak["findings"]["target_in_df"] is False
    assert res_leak["findings"]["time_in_df"] is False
    assert res_leak["findings"]["target_in_omics"] is False
    assert res_leak["findings"]["holdout_loaded"] is False

    # 2. Deep exploratory analysis: PCA, bimodality audit, cross-modal redundancy, and diagnostic PNG plot
    eda_code = """
def explore(df, tables):
    pca = pca_profile(df[["act_steps_mean", "act_steps_clone", "hr_resting_mean", "hr_recovery_tau", "wear_hours_mean"]], n_components=4)
    dist_tau = distribution_audit(df["hr_recovery_tau"])
    red = cross_modal_redundancy(df[["act_steps_mean", "act_steps_clone", "hr_resting_mean", "hr_recovery_tau"]], max_pairs=4)
    omics_df = tables["omics"]
    rho_gdf15, p_gdf15, n_g = safe_spearman(df["hr_recovery_tau"], omics_df["GDF15"])
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.hist(num(df, "hr_recovery_tau"), bins=20)
    ax.set_title("HR Recovery Tau Distribution")
    plot_name = save_plot(fig, "tau_bimodality")
    return {
        "eff_dim": pca["effective_dimensionality"],
        "tau_bimodality": dist_tau["bimodality_coeff"],
        "top_redundant": red["redundant_pairs"][0],
        "rho_tau_gdf15": round(float(rho_gdf15), 3),
        "plot_name": plot_name,
    }
"""
    res = tools.run_outcome_blind_eda("latent_structure", "Find orthogonal regimes & proteomics links", eda_code, ctx)
    assert "error" not in res, res
    assert res["findings"]["tau_bimodality"] > 0.55
    assert res["findings"]["rho_tau_gdf15"] > 0.35
    assert "act_steps_mean~act_steps_clone" in res["findings"]["top_redundant"] or "act_steps_clone~act_steps_mean" in res["findings"]["top_redundant"]
    saved = res["findings"].get("_plots_saved") or []
    assert len(saved) == 1 and Path(saved[0]).exists() and Path(saved[0]).stat().st_size > 1000
    assert "latent_structure" in state["deep_eda_findings"]


def test_deep_literature_full_abstract_top_journals_and_jats_fulltext(monkeypatch, tmp_path):
    long_abstract = "Background: " + ("A" * 500) + " Results: HR=1.42 per SD independent of steps. " + ("B" * 600) + " Limitations: lacked minute-level resolution."
    sample_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <article><body>
      <sec sec-type="methods"><title>Methods</title><p>We studied 90,000 wearable participants over 5 years.</p></sec>
      <sec sec-type="results"><title>Results</title><p>Chronotropic cost predicted incident heart failure (HR 1.38, 95% CI 1.24-1.53) independent of daily steps.</p></sec>
      <sec sec-type="discussion"><title>Limitations</title><p>Daily summary data could not resolve bout-level endurance or circulating plasma proteins.</p></sec>
    </body></article>
    """
    seen_urls: list[str] = []

    def fake_opener(url: str, timeout: float):
        seen_urls.append(url)
        if url.endswith("/fullTextXML"):
            return 200, sample_xml
        payload = {
            "hitCount": 42,
            "resultList": {"result": [{
                "title": "Wearable physiological cost and heart failure",
                "pmid": "36216933",
                "pmcid": "PMC9550615",
                "doi": "10.1038/s41591-022-02012-w",
                "journalTitle": "Nature Medicine",
                "pubYear": "2022",
                "citedByCount": 450,
                "abstractText": long_abstract,
            }]},
        }
        return 200, json.dumps(payload).encode("utf-8")

    monkeypatch.setattr(literature, "_EUROPE_PMC_UNREACHABLE", False)
    monkeypatch.setattr(literature, "_urlopen", fake_opener)
    monkeypatch.setattr(literature, "_sleep", lambda _: None)
    monkeypatch.setenv("CODAS_ALLOW_LITERATURE", "1")

    state: dict = {"literature_store": {}}
    ctx = SimpleNamespace(state=state)

    # 1. Full abstract preserved (> 400 chars!) and top_journals_only query clause emitted
    found = tools.search_papers("wearable heart failure", ctx, top_journals_only=True, page_size=10, sort="cited")
    assert found["hits"] == 42
    assert len(found["papers"]) == 1
    assert len(found["papers"][0]["abstract"]) > 1000
    assert found["papers"][0]["pmcid"] == "PMC9550615"
    assert any("Nature+Medicine" in u or "Nature%20Medicine" in u for u in seen_urls)

    # 2. Full-text Open-Access JATS section extraction
    ft = tools.read_paper_fulltext("PMID:36216933", ctx)
    assert ft["open_access_fulltext"] is True
    assert "Chronotropic cost" in ft["sections"]["results"]
    assert "bout-level endurance" in ft["sections"]["discussion_limitations"]
    assert "PMID:36216933" in state["papers_read_deeply"]

    # 3. Grounded literature synthesis rejects hallucinated citations and accepts verified ones
    bad_syn = tools.record_literature_synthesis(json.dumps({
        "saturated_findings": ["Daily steps lower mortality"],
        "unresolved_paradoxes": [{"paradox": "Fake", "why_missed": "x", "citations": ["PMID:99999999"]}],
    }), ctx)
    assert "error" in bad_syn and "99999999" in bad_syn["error"]

    good_syn = tools.record_literature_synthesis(json.dumps({
        "saturated_findings": ["Daily step volume inversely predicts HF [PMID:36216933]"],
        "unresolved_paradoxes": [{
            "paradox": "Patients with preserved daily steps still develop HF when bout endurance & autonomic cost degrade",
            "why_missed": "Prior cohorts used daily summaries without minute-level HR-step dynamics or proteomics",
            "citations": ["PMID:36216933"],
        }],
        "cross_domain_bridges": [{
            "bridge": "Minute-level post-exertion HR recovery lag coupled with GDF15/NPPB organ-aging proteomics",
            "domains": ["cardiac physiology", "proteomics"],
            "testable_implication": "Predicts HF beyond steps & RHR and correlates with GDF15/NPPB",
            "citations": ["PMID:36216933"],
        }],
        "methodological_traps": ["Reverse causation within 180 days of HF diagnosis"],
    }), ctx)
    assert good_syn["recorded"] is True
    assert good_syn["verified_citations"] >= 1
    assert "Unresolved Paradoxes" in state["literature_synthesis"]


def test_hypothesis_gate_enforces_novelty_on_claimed_novel_and_all_textbook_slates():
    from google.adk.agents.invocation_context import InvocationContext
    from google.adk.sessions import InMemorySessionService, Session

    calls: list[str] = []

    class _DummyReviser(runners.BaseAgent):
        async def _run_async_impl(self, ctx):
            calls.append("revised")
            yield runners.Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                                content=runners.types.Content(role="model", parts=[runners.types.Part(text="done")]))

    gate = runners.HypothesisGate(name="hypothesis_gate", sub_agents=[_DummyReviser(name="rev")])

    def _run(state):
        session = Session(id="s", app_name="a", user_id="u", state=state)
        ctx = InvocationContext(invocation_id="inv", agent=gate, session=session, session_service=InMemorySessionService())
        async def drain():
            return [e async for e in gate._run_async_impl(ctx)]
        return asyncio.run(drain())

    # 1. Synthesized/claimed-novel hypothesis with novelty <= 2 MUST trigger revision
    calls.clear()
    _run({
        "a_priori_hypotheses": [{"feature": "syn_lazy_ratio_12345678", "declared_knownness": "unexplored"}],
        "hypothesis_review": [{"feature": "syn_lazy_ratio_12345678", "scores": {
            "specificity": 4, "falsifiability": 4, "plausibility": 4, "novelty": 2, "testability": 4, "artefact_risk": 4,
        }}],
    })
    assert len(calls) >= 1 and set(calls) == {"revised"}

    # 2. All-textbook 4-hypothesis slate (zero novelty >= 4) MUST trigger revision
    calls.clear()
    _run({
        "a_priori_hypotheses": [{"feature": f"f{i}", "declared_knownness": "established"} for i in range(4)],
        "hypothesis_review": [{"feature": f"f{i}", "scores": {
            "specificity": 4, "falsifiability": 4, "plausibility": 4, "novelty": 2, "testability": 4, "artefact_risk": 4,
        }} for i in range(4)],
    })
    assert len(calls) >= 1 and set(calls) == {"revised"}

    # 3. Balanced slate (1 reference control novelty=1 + 3 strong novel hypotheses novelty=4-5) PASSES cleanly
    calls.clear()
    _run({
        "a_priori_hypotheses": [
            {"feature": "act_steps_mean", "declared_knownness": "established"},
            {"feature": "syn_h1_aaaa1111", "declared_knownness": "unexplored"},
            {"feature": "syn_h2_bbbb2222", "declared_knownness": "emerging"},
            {"feature": "syn_h3_cccc3333", "declared_knownness": "unexplored"},
        ],
        "hypothesis_review": [
            {"feature": "act_steps_mean", "tournament_rank": 4, "scores": {"specificity": 5, "falsifiability": 5, "plausibility": 5, "novelty": 1, "testability": 5, "artefact_risk": 4}},
            {"feature": "syn_h1_aaaa1111", "tournament_rank": 1, "scores": {"specificity": 4, "falsifiability": 4, "plausibility": 4, "novelty": 5, "testability": 4, "artefact_risk": 4}},
            {"feature": "syn_h2_bbbb2222", "tournament_rank": 2, "scores": {"specificity": 4, "falsifiability": 4, "plausibility": 4, "novelty": 4, "testability": 4, "artefact_risk": 4}},
            {"feature": "syn_h3_cccc3333", "tournament_rank": 3, "scores": {"specificity": 4, "falsifiability": 4, "plausibility": 4, "novelty": 4, "testability": 4, "artefact_risk": 4}},
        ],
    })
    assert calls == []


def test_phase_a_graph_contains_literature_scholar_and_deep_eda_tools():
    names = [a.name for a in agent_mod.data_understanding.sub_agents]
    assert names == [
        "scout_guarded",
        "eda_squad",
        "eda_quality_gate",
        "data_memo_curator_guarded",
        "literature_squad",
        "literature_synthesizer_guarded",
        "hypotheses_guarded",
        "hypothesis_reviewer_guarded",
        "hypothesis_gate",
    ]
    eda_names = [a.name for a in agent_mod.eda_squad.sub_agents]
    assert eda_names == ["eda_geometry_analyst", "eda_validity_analyst"]
    lit_names = [a.name for a in agent_mod.literature_squad.sub_agents]
    assert lit_names == ["lit_physiology_scholar", "lit_sleep_circadian_scholar", "lit_clinical_omics_scholar"]
    for a in agent_mod.eda_squad.sub_agents:
        tset = {getattr(t, "__name__", str(t)) for t in a.tools}
        assert "run_outcome_blind_eda" in tset
    for a in agent_mod.literature_squad.sub_agents:
        tset = {getattr(t, "__name__", str(t)) for t in a.tools}
        assert {"search_papers", "read_paper_fulltext"} <= tset
    synth_tools = {getattr(t, "__name__", str(t)) for t in agent_mod.literature_synthesizer.tools}
    hyp_tools = {getattr(t, "__name__", str(t)) for t in agent_mod.hypotheses_agent.tools}
    rev_tools = {getattr(t, "__name__", str(t)) for t in agent_mod.hypothesis_reviser.tools}
    assert "record_literature_synthesis" in synth_tools
    assert {"run_outcome_blind_eda", "read_paper_fulltext", "synthesize_phenotype"} <= hyp_tools
    assert {"run_outcome_blind_eda", "synthesize_phenotype", "withdraw_hypothesis"} <= rev_tools
    assert [a.name for a in agent_mod.hypothesis_gate.sub_agents] == [
        "hypothesis_reviser",
        "hypothesis_post_reviewer",
    ]


def test_co_scientist_tournament_proximity_and_eda_headroom(monkeypatch, tmp_path):
    from codas.core import feature_sandbox, hypotheses as hyp_mod

    # 1. Tournament rank, proximity overlap, and evolution mutation fields preserve cleanly
    reviews, problems = hyp_mod.review_scores([
        {
            "feature": "syn_sws_fragility",
            "specificity": 4, "falsifiability": 5, "plausibility": 4, "novelty": 5, "testability": 4, "artefact_risk": 4,
            "tournament_rank": 1, "proximity_overlap_with": "none",
            "evolution_mutation": "Restrict to PSG-validated deep_wake + light_rem rates.",
            "comment": "Strongest Nature candidate.",
        },
        {
            "feature": "syn_sws_dup",
            "specificity": 4, "falsifiability": 4, "plausibility": 4, "novelty": 4, "testability": 4, "artefact_risk": 4,
            "tournament_rank": 2, "proximity_overlap_with": "syn_sws_fragility",
            "evolution_mutation": "Withdraw duplicate and pivot to daytime autonomic axis.",
            "comment": "Overlaps heavily with syn_sws_fragility.",
        },
    ], ["syn_sws_fragility", "syn_sws_dup"])
    assert not problems
    assert reviews[0]["tournament_rank"] == 1
    assert "proximity_overlap_with" not in reviews[0]
    assert reviews[1]["proximity_overlap_with"] == "syn_sws_fragility"
    assert "deep_wake" in reviews[0]["evolution_mutation"]

    # 2. HypothesisGate triggers revision on proximity duplicate even when individual scores >= 4
    from google.adk.agents import BaseAgent
    calls: list[str] = []

    class _DummySub(BaseAgent):
        async def run_async(self, ctx):
            calls.append("revised")
            if False:
                yield None

    gate = runners.HypothesisGate(name="hypothesis_gate", sub_agents=[_DummySub(name="dummy")])
    ctx = SimpleNamespace(
        invocation_id="inv", branch=None,
        session=SimpleNamespace(id="sess", state={
            "a_priori_hypotheses": [
                {"feature": "syn_sws_fragility", "declared_knownness": "unexplored"},
                {"feature": "syn_sws_dup", "declared_knownness": "unexplored"},
            ],
            "hypothesis_review": reviews,
        }),
    )
    ctx.model_copy = lambda **kw: ctx
    async def _collect():
        return [e async for e in gate._run_async_impl(ctx)]
    asyncio.run(_collect())
    assert len(calls) >= 1 and set(calls) == {"revised"}

    # 3. Expanded EDA sandbox handles > 120 aggregate scalars cleanly while staying strictly outcome-blind
    df = pd.DataFrame({f"x{i}": np.linspace(0, 1, 40) for i in range(50)})
    df["target"] = np.arange(40) % 2
    code = """
def explore(df, tables):
    out = {}
    for c in list(df.columns)[:45]:
        out[c] = {"mean": float(df[c].mean()), "sd": float(df[c].std()), "q50": float(df[c].median()), "q90": float(df[c].quantile(0.9))}
    return out
"""
    res = feature_sandbox.execute_outcome_blind_eda(
        code, df, {}, blocked_columns=["target"], plot_dir=tmp_path, use_subprocess=False
    )
    assert len(res) == 45 and "target" not in res

    # 4. read_paper_fulltext always returns full unabridged sections cleanly (zero premature skipping/truncation)
    monkeypatch.setenv("CODAS_ALLOW_LITERATURE", "1")
    ctx_lit = SimpleNamespace(state={
        "papers_read_deeply": ["PMID:36216933"],
        "literature_store": {"PMID:36216933": {"key": "PMID:36216933", "title": "Master Nat Med", "journal": "Nature Medicine", "year": 2022}},
    })
    monkeypatch.setattr(literature, "fetch_fulltext_sections", lambda key, **kw: {
        "key": key, "open_access_fulltext": True, "sections": {"results": "FULL " * 2000},
    })
    full = tools.read_paper_fulltext("PMID:36216933", ctx_lit)
    assert full.get("open_access_fulltext") is True and len(full["sections"]["results"]) == 10000
