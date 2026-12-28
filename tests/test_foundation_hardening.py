"""Comprehensive offline regression tests for the CoDaS Foundation Hardening pillars:

1. Unabridged literature retrieval + NCBI PubMed E-utilities & PMC BioC fallbacks.
2. Scientific sandbox import allowlist (with strict security/outcome-isolation invariants),
   CodeAct defensive cox_ph wrapper, CoxResult aliases, and _DEEPER_TOOLS registration.
3. Deterministic interaction_and_synergy_test (Cox + binary/OLS + AoU masking),
   sleep-panel synthesis with split-half ICC, collapsed .csv.gz trajectory repair,
   and concurrent run_method_batch execution.
4. ParallelStateMerger lossless concurrent merging, EvolutionGate & SpecialistRouter triggers,
   adaptive marginal-gain check_convergence, lossless memory compaction & blackboard retention,
   ContractGuardedAgent self-healing nudges + checkpointing, atomic save/load_checkpoint,
   FallbackLlm retry/fallback expansion, flex_enabled default=False, and callback recovery hints /
   turn-budget refund / circuit breaker.
"""

from __future__ import annotations

import asyncio
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncGenerator

import numpy as np
import pandas as pd
import pytest
from google.adk.agents import BaseAgent
from google.adk.events import Event, EventActions
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.sessions import Session
from google.genai import types

from codas.agents import (
    agent as agent_mod,
    blackboard,
    callbacks,
    hypothesis_lifecycle,
    memory as memory_mod,
    runners,
    runtime,
    tools,
)
from codas.core import analyses, data as data_mod, feature_sandbox, literature, model_tiers, survival


class _Ctx:
    def __init__(self, state: dict[str, Any], agent_name: str = "test_agent"):
        self.state = state
        self.agent_name = agent_name
        self.actions = SimpleNamespace(escalate=False)


class _FakePluginManager:
    async def run_before_agent_callback(self, **kw):
        return None

    async def run_after_agent_callback(self, **kw):
        return None

    async def run_on_agent_error_callback(self, **kw):
        return None


class _FakeInvocationCtx:
    def __init__(self, state: dict[str, Any], invocation_id: str = "inv-1", branch: str = ""):
        self.session = Session(id="s1", app_name="codas", user_id="u1", state=state, events=[])
        self.invocation_id = invocation_id
        self.branch = branch
        self.plugin_manager = _FakePluginManager()
        self.end_invocation = False

    def model_copy(self, *, update: dict[str, Any]):
        nxt = _FakeInvocationCtx({}, invocation_id=self.invocation_id, branch=update.get("branch", self.branch))
        nxt.session = update.get("session", self.session)
        nxt.plugin_manager = self.plugin_manager
        nxt.end_invocation = update.get("end_invocation", self.end_invocation)
        return nxt


# ---------------------------------------------------------------------------
# 1. Literature: unabridged abstracts, PubMed E-utils, PMC BioC
# ---------------------------------------------------------------------------

def test_literature_unabridged_abstract_and_pubmed_bioc_fallbacks(monkeypatch, tmp_path):
    long_abs = " ".join(f"word{i}" for i in range(700))  # > 4500 chars
    assert len(long_abs) > 4500

    # OpenAlex reconstruct preserves full unabridged abstract when abstract_chars=None
    inv_idx = {f"word{i}": [i] for i in range(700)}
    full_recon = literature._reconstruct_abstract(inv_idx, max_chars=None)
    assert full_recon is not None and len(full_recon) == len(long_abs)

    # PubMed E-utilities fallback works end-to-end with mocked opener
    esearch_json = json.dumps({"esearchresult": {"count": "1", "idlist": ["39030265"]}}).encode("utf-8")
    efetch_xml = f"""<?xml version="1.0"?>
    <PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation>
          <PMID>39030265</PMID>
          <Article>
            <ArticleTitle>Wearable patterns and incident disease</ArticleTitle>
            <Journal><Title>Nature Medicine</Title><JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue></Journal>
            <Abstract><AbstractText Label="RESULTS">{long_abs}</AbstractText></Abstract>
          </Article>
        </MedlineCitation>
        <PubmedData>
          <ArticleIdList>
            <ArticleId IdType="doi">10.1038/s41591-024-00001-x</ArticleId>
            <ArticleId IdType="pmc">PMC11223344</ArticleId>
          </ArticleIdList>
        </PubmedData>
      </PubmedArticle>
    </PubmedArticleSet>""".encode("utf-8")

    def _fake_opener(url: str, timeout: float = 15.0):
        if "esearch.fcgi" in url:
            return 200, esearch_json
        if "efetch.fcgi" in url:
            return 200, efetch_xml
        raise AssertionError(f"unexpected url: {url}")

    total, papers = literature.pubmed_eutils("wearable disease", opener=_fake_opener)
    assert total == 1 and len(papers) == 1
    assert papers[0].pmid == "39030265"
    assert papers[0].pmcid == "PMC11223344"
    assert papers[0].abstract is not None and len(papers[0].abstract) > 4500

    # PMC BioC JSON structured section extractor
    bioc_payload = [
        {
            "documents": [
                {
                    "passages": [
                        {"infons": {"section_type": "INTRO"}, "text": "Introduction background text spanning wearable medicine."},
                        {"infons": {"section_type": "METHODS"}, "text": "Cohort design included longitudinal repeated-measures Cox models."},
                        {"infons": {"section_type": "RESULTS"}, "text": "Matched cardiac cost preceded incident heart failure over 5 years."},
                        {"infons": {"section_type": "DISCUSS"}, "text": "Device firmware shifts and residual confounding remain key limitations."},
                    ]
                }
            ]
        }
    ]
    secs = literature._extract_bioc_sections(json.dumps(bioc_payload).encode("utf-8"), max_chars=24000)
    assert "results" in secs and "Matched cardiac cost" in secs["results"]
    assert "discussion_limitations" in secs and "Device firmware" in secs["discussion_limitations"]
    assert "methods" in secs and "introduction" in secs

    # literature.search falls back to pubmed_eutils when Europe PMC and OpenAlex are unreachable
    monkeypatch.setattr(literature, "europe_pmc", lambda *a, **kw: (_ for _ in ()).throw(literature.Unreachable("ssl reset")))
    monkeypatch.setattr(literature, "openalex", lambda *a, **kw: (_ for _ in ()).throw(literature.Unreachable("timeout")))
    monkeypatch.setattr(literature, "pubmed_eutils", lambda *a, **kw: (1, papers))
    total_s, found_s = literature.search("wearable disease", cache=literature.Cache(tmp_path / "lit.sqlite"))
    assert total_s == 1
    assert len(found_s) == 1 and found_s[0].abstract is not None and len(found_s[0].abstract) > 4500


def test_read_paper_fulltext_budget_24000(monkeypatch):
    huge = "A" * 22000
    monkeypatch.setattr(
        tools.literature,
        "fetch_fulltext_sections",
        lambda *a, **kw: {"status": "ok", "source": "pmc_bioc", "sections": {"results": huge}, "chars_returned": len(huge), "truncated": False},
    )
    ctx = _Ctx({
        "allow_literature": True,
        "literature_store": {
            "PMID:39030265": {"key": "PMID:39030265", "pmid": "39030265", "pmcid": "PMC11223344", "title": "Test"}
        },
    })
    out = tools.read_paper_fulltext("PMID:39030265", ctx)
    assert out["status"] == "ok"
    assert len(out["sections"]["results"]) == 22000


# ---------------------------------------------------------------------------
# 2. Sandbox allowlist, security invariants, CodeAct cox_ph & CoxResult aliases
# ---------------------------------------------------------------------------

def test_sandbox_allows_scientific_imports_and_blocks_dangerous_imports():
    eda_code = """
import numpy as np
import pandas as pd
from scipy import stats

def explore(df, tables):
    x = pd.to_numeric(df["a"], errors="coerce")
    y = pd.to_numeric(df["b"], errors="coerce")
    r, p = stats.spearmanr(x, y, nan_policy="omit")
    return {"rho": float(r), "p": float(p), "n": int(np.isfinite(x).sum())}
"""
    anl_code = eda_code.replace("def explore(df, tables):", "def analyze(df):")
    assert feature_sandbox.validate_eda_code(eda_code) == []
    assert feature_sandbox.validate_analysis_code(anl_code) == []

    for bad in [
        "import os\ndef analyze(df): return {'x': 1}",
        "import subprocess\ndef analyze(df): return {'x': 1}",
        "def analyze(df): return {'x': len(open('/etc/passwd').read())}",
        "def analyze(df): return {'x': eval('1+1')}",
        "def analyze(df): return {'x': exec('a=1')}",
        "def analyze(df): return {'x': __import__('os').listdir('.')}",
    ]:
        bad_eda = bad.replace("def analyze(df):", "def explore(df, tables):")
        assert feature_sandbox.validate_eda_code(bad_eda) != [], f"should block: {bad_eda}"
        assert feature_sandbox.validate_analysis_code(bad) != [], f"should block: {bad}"

    # Physical outcome stripping in EDA sandbox still holds
    rng = np.random.default_rng(7)
    df = pd.DataFrame({"a": rng.normal(size=120), "b": rng.normal(size=120), "secret_outcome": rng.integers(0, 2, 120)})
    res = feature_sandbox.execute_outcome_blind_eda(
        eda_code, df, blocked_columns={"secret_outcome"}, plot_dir=None
    )
    assert "n" in res and res["n"] == 120 or res.get("summary", {}).get("n") == 120 or res.get("result", {}).get("n") == 120, res
    with pytest.raises(feature_sandbox.SandboxError):
        feature_sandbox.execute_outcome_blind_eda(
            "def explore(df, tables): return {'leak': float(df['secret_outcome'].mean())}",
            df,
            blocked_columns={"secret_outcome"},
            plot_dir=None,
        )


def test_codeact_cox_ph_signatures_cox_result_aliases_and_deeper_tools():
    rng = np.random.default_rng(11)
    n = 250
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    rate = np.exp(0.6 * x1 - 0.2 * x2)
    time = rng.exponential(1.0 / rate)
    event = (time < np.quantile(time, 0.7)).astype(float)
    df = pd.DataFrame({"t": time, "e": event, "x1": x1, "x2": x2})

    wrapped = feature_sandbox._make_codeact_cox_ph(survival.cox_ph)
    r_arr = wrapped(time, event, np.column_stack([x1, x2]))
    r_df = wrapped(df, "t", "e", ["x1", "x2"], penalizer=0.01)
    r_kw = wrapped(df=df, time_col="t", event_col="e", x_cols=["x1", "x2"], penalizer=0.0)

    for fit in (r_arr, r_df, r_kw):
        assert fit.converged
        assert np.allclose(fit.beta, fit.coef)
        assert np.allclose(fit["beta"], fit.coef)
        assert "hazard_ratio" in fit and "p_value" in fit
        assert fit["hazard_ratio"][0] > 1.2

    assert "codeact_analysis" in hypothesis_lifecycle._DEEPER_TOOLS
    assert "interaction_synergy_test" in hypothesis_lifecycle._DEEPER_TOOLS


# ---------------------------------------------------------------------------
# 3. Interaction/Synergy, sleep panel, .csv.gz trajectory repair, parallel batch
# ---------------------------------------------------------------------------

def test_interaction_and_synergy_test_detects_supra_additive_and_masks_aou(monkeypatch):
    rng = np.random.default_rng(42)
    n = 800
    a = rng.normal(size=n)
    b = rng.normal(size=n)
    age = rng.normal(size=n)
    # Strong supra-additive interaction in Cox hazard
    lp = 0.25 * a + 0.25 * b + 0.55 * (a * b) + 0.2 * age
    t = rng.exponential(1.0 / np.exp(lp))
    cens = rng.uniform(0.5, 4.0, size=n)
    obs_t = np.minimum(t, cens)
    obs_e = (t <= cens).astype(int)
    df = pd.DataFrame({"a": a, "b": b, "age": age, "time": obs_t, "event": obs_e})

    res = analyses.interaction_and_synergy_test(df, "a", "b", "event", time_col="time", confounders=["age"])
    assert res["model"] == "cox_ph"
    assert res["interaction_axb"]["p"] < 0.01
    assert res["interaction_axb"]["hr_per_sd"] > 1.2
    assert res["additive_synergy_reri"]["reri"] > 0.3
    assert res["additive_synergy_reri"]["supra_additive"] is True
    assert "RERI=" in analyses.headline("interaction_synergy_test", res)

    # Pure additive data -> interaction p should not be extreme
    lp_add = 0.4 * a + 0.4 * b + 0.2 * age
    t_add = rng.exponential(1.0 / np.exp(lp_add))
    df_add = pd.DataFrame({"a": a, "b": b, "age": age, "time": np.minimum(t_add, cens), "event": (t_add <= cens).astype(int)})
    res_add = analyses.interaction_and_synergy_test(df_add, "a", "b", "event", time_col="time", confounders=["age"])
    assert res_add["interaction_axb"]["p"] > 0.01

    # AoU small-cell masking on 2x2 quadrants
    monkeypatch.setenv("CODAS_AOU_MODE", "1")
    tiny_df = df.iloc[:60].copy()
    tiny_df["event"] = 0
    tiny_df.loc[tiny_df.index[:5], "event"] = 1
    # Masking runs inside tool wrapper & sanitize_shared_state; direct min_cell=21 masks events in quadrants
    res_q = analyses.interaction_and_synergy_test(tiny_df, "a", "b", "event", time_col=None, min_cell=21)
    assert "quadrants_2x2" in res_q and isinstance(res_q["quadrants_2x2"], dict)
    for q in res_q["quadrants_2x2"].values():
        if isinstance(q.get("n"), str):
            assert q["n"] == "<21"
        if isinstance(q.get("events"), str):
            assert q["events"] == "<21"


def test_synthesize_phenotype_sleep_panel_and_icc(tmp_path):
    rng = np.random.default_rng(3)
    n_people = 80
    rows = []
    cohort_rows = []
    for r in range(n_people):
        trait = rng.normal(0.0, 1.0)
        cohort_rows.append({"row": r, "person_id": f"P{r}", "event": int(rng.random() < 0.2), "time": float(rng.uniform(1, 5))})
        for night in range(16):
            rows.append({
                "row": r,
                "sleep_date": f"2023-01-{night+1:02d}",
                "rem_to_wake": float(np.clip(0.2 + 0.08 * trait + rng.normal(0, 0.03), 0.01, 0.99)),
                "sws_stay": float(np.clip(0.7 - 0.1 * trait + rng.normal(0, 0.03), 0.01, 0.99)),
            })
    cohort_path = tmp_path / "cohort.csv"
    sleep_path = tmp_path / "sleep.parquet"
    pd.DataFrame(cohort_rows).to_csv(cohort_path, index=False)
    pd.DataFrame(rows).to_parquet(sleep_path, index=False)

    ctx = _Ctx({
        "csv_path": str(cohort_path),
        "sleep_signals_path": str(sleep_path),
        "target_column": "event",
        "time_column": "time",
        "participant_id_column": "person_id",
        "confounder_columns": [],
    })
    code = """
def compute(df):
    return df.groupby("row").apply(
        lambda g: float(np.nanmean(g["rem_to_wake"] / np.maximum(g["sws_stay"], 0.05)))
    )
"""
    out = tools.synthesize_phenotype(
        name="rem_sws_fragility",
        code=code,
        rationale="Sleep-stage exit fragility normalized by SWS persistence.",
        tool_context=ctx,
        panel="sleep",
    )
    assert "error" not in out, out
    assert out["panel"] == "sleep"
    assert out["reliability_icc"] is not None and out["reliability_icc"] > 0.7


def test_read_csv_dataset_repairs_collapsed_gz_header_and_trajectory_resolves_raw_col(tmp_path):
    gz_path = tmp_path / "months.csv.gz"
    lines = ['"row,block,days,act_steps"']
    for r in range(60):
        for b in range(6):
            lines.append(f'"{r},{b},30,{5000 + r * 30 + b * 100}"')
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    parsed = data_mod.read_csv_dataset(gz_path)
    assert list(parsed.columns) == ["row", "block", "days", "act_steps"]
    assert len(parsed) == 360

    rng = np.random.default_rng(9)
    cohort_path = tmp_path / "cohort.csv"
    cohort = pd.DataFrame({
        "row": np.arange(60),
        "person_id": [f"P{i}" for i in range(60)],
        "act_steps_mean": 5000 + np.arange(60) * 30.0,
        "time": rng.uniform(200, 900, 60),
        "event": (np.arange(60) < 20).astype(int),
    })
    cohort.to_csv(cohort_path, index=False)

    ctx = _Ctx({
        "csv_path": str(cohort_path),
        "months_csv_path": str(gz_path),
        "target_column": "event",
        "time_column": "time",
        "participant_id_column": "person_id",
        "confounder_columns": [],
    })
    out = tools.run_trajectory_analysis("act_steps", ctx)
    assert "error" not in out, out


def test_run_method_batch_concurrent_deterministic(tmp_path):
    rng = np.random.default_rng(1)
    n = 150
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 0.8 * x1 - 0.5 * x2 + rng.normal(scale=0.5, size=n)
    csv_path = tmp_path / "batch.csv"
    pd.DataFrame({"x1": x1, "x2": x2, "y": y}).to_csv(csv_path, index=False)
    state = {
        "csv_path": str(csv_path),
        "target_column": "y",
        "confounder_columns": [],
        "rounds": [{"round": 1, "passing_candidates": [{"feature": "x1"}, {"feature": "x2"}], "methods_run": []}],
        "next_methods": [{"method": "multivariable"}, {"method": "dose_response"}],
        "analyses": [],
        "methods_explored": [],
    }
    res = tools.run_method_batch(state, per_pool=1)
    assert isinstance(res, dict)
    assert len(res.get("analyses") or []) >= 2


# ---------------------------------------------------------------------------
# 4. ParallelStateMerger, Gates, Adaptive Convergence, Memory, Checkpointing, Resilience
# ---------------------------------------------------------------------------

class _MockBranchAgent(BaseAgent):
    branch_tag: str

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        await asyncio.sleep(0.01)
        st = ctx.session.state
        eda = list(st.get("deep_eda_ledger") or [])
        eda.append({"id": "EDA1", "agent": self.branch_tag, "name": f"check_{self.branch_tag}",
                    "question": "q", "sha256": f"sha_{self.branch_tag}", "status": "ok", "metrics": {"val": 1}})
        lit = dict(st.get("literature_store") or {})
        lit[f"PMID:{self.branch_tag}"] = {"key": f"PMID:{self.branch_tag}", "title": f"Paper {self.branch_tag}"}
        confs = list(st.get("open_conflicts") or [])
        confs.append({"id": "C1", "feature": f"f_{self.branch_tag}", "deciding_test": "cox",
                      "position_a": "pos", "position_b": "alt", "evidence_ref": "ANL-1",
                      "severity": "high", "status": "open", "round": 1, "opened_by": self.branch_tag})
        board = list(st.get("agent_board") or [])
        board.append({"id": "M1", "from": self.branch_tag, "to": "all", "type": "finding",
                      "feature": f"f_{self.branch_tag}", "summary": "hi", "evidence_ref": "ANL-1"})
        hyps = list(st.get("working_hypotheses") or [])
        hyps.append({"feature": f"f_{self.branch_tag}", "status": "SUPPORTED"})
        syn = list(st.get("synthesized_phenotypes") or [])
        syn.append({"column": f"syn_{self.branch_tag}", "generation": 1})
        evts = list(st.get("tool_event_ledger") or [])
        evts.append({"event_id": f"evt_{self.branch_tag}", "status": "ok"})
        yield Event(
            author=self.name,
            invocation_id=ctx.invocation_id,
            branch=ctx.branch,
            actions=EventActions(state_delta={
                "deep_eda_ledger": eda,
                "literature_store": lit,
                "open_conflicts": confs,
                "agent_board": [{"id": "M1", "round": 1, "from": self.branch_tag, "to": "all", "type": "finding",
                         "feature": f"f_{self.branch_tag}", "summary": "hi", "evidence_ref": "ANL-1"}],
                "working_hypotheses": hyps,
                "synthesized_phenotypes": syn,
                "tool_event_ledger": evts,
                f"memo_{self.branch_tag}": f"notes from {self.branch_tag}",
            }),
        )


def test_parallel_state_merger_lossless_merge():
    merger = runners.ParallelStateMerger(
        name="test_squad",
        sub_agents=[
            _MockBranchAgent(name="b_geom", branch_tag="geom"),
            _MockBranchAgent(name="b_valid", branch_tag="valid"),
        ],
    )
    ctx = _FakeInvocationCtx({})

    async def _run():
        evts = []
        async for ev in merger.run_async(ctx):
            if ev.actions and ev.actions.state_delta:
                ctx.session.state.update(ev.actions.state_delta)
            evts.append(ev)
        return evts

    asyncio.run(_run())
    st = ctx.session.state
    assert len(st["deep_eda_ledger"]) == 2
    assert {e["id"] for e in st["deep_eda_ledger"]} == {"EDA1", "EDA2"}
    assert set(st["literature_store"].keys()) == {"PMID:geom", "PMID:valid"}
    assert len(st["open_conflicts"]) == 2
    assert {c["id"] for c in st["open_conflicts"]} == {"C1", "C2"}
    assert len(st["agent_board"]) == 2
    assert {h["feature"] for h in st["working_hypotheses"]} == {"f_geom", "f_valid"}
    assert {s["column"] for s in st["synthesized_phenotypes"]} == {"syn_geom", "syn_valid"}
    assert len(st["tool_event_ledger"]) == 2
    assert st["memo_geom"] == "notes from geom" and st["memo_valid"] == "notes from valid"
    assert "EDA1" in st["deep_eda_summary"] and "EDA2" in st["deep_eda_summary"]
    assert st["memory_stats"]["n_eda_ok"] == 2 and st["memory_stats"]["n_papers"] == 2


class _CountingChild(BaseAgent):
    calls: int = 0

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        self.calls += 1
        yield Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch)


def test_evolution_gate_and_specialist_router_triggers():
    for panel_key in ("sleep_signals_path", "day_signals_path", "hour_signals_path", "minute_signals_path", "panel_csv_path"):
        child = _CountingChild(name="evolver_stub")
        gate = runners.EvolutionGate(name="evo_gate", sub_agents=[child])
        ctx = _FakeInvocationCtx({"rounds": [{"round": 1}], panel_key: "/tmp/dummy"})
        asyncio.run(_drain(gate.run_async(ctx)))
        assert child.calls == 1, f"EvolutionGate failed to trigger for {panel_key}"

    # SpecialistRouter triggers on routing_hints["invoke_specialist"] = True
    # SupervisorMonitor sets invoke_specialist for open high conflict, medium conflict >=2 rounds, or firewall warnings
    for st in [
        {"rounds": [{"round": 1}], "open_conflicts": [{"id": "C1", "feature": "f1", "deciding_test": "cox",
                                                       "position_a": "a", "position_b": "b", "evidence_ref": "ANL-1",
                                                       "severity": "high", "status": "open", "round": 1}]},
        {"rounds": [{"round": 1}, {"round": 2}, {"round": 3}],
         "open_conflicts": [{"id": "C1", "feature": "f1", "deciding_test": "cox",
                             "position_a": "a", "position_b": "b", "evidence_ref": "ANL-1",
                             "severity": "medium", "status": "open", "round": 1}]},
        {"rounds": [{"round": 1}], "analyses": [], "literature_store": {},
         "statistical_interpretation": "Elevated HR = 4.77 (p = 0.0001) per [PMID:99999999]."},
    ]:
        mon = runners.SupervisorMonitor(name="sup")
        ctx = _FakeInvocationCtx(st)
        asyncio.run(_drain(mon.run_async(ctx), ctx.session.state))
        assert ctx.session.state["routing_hints"]["invoke_specialist"] is True


async def _drain(agen, state: dict[str, Any] | None = None):
    out = []
    async for item in agen:
        if state is not None and item.actions and item.actions.state_delta:
            state.update(item.actions.state_delta)
        out.append(item)
    return out


def test_adaptive_check_convergence_marginal_gain_and_guards(monkeypatch):
    monkeypatch.setenv("CODAS_CONVERGENCE_PATIENCE", "2")
    state: dict[str, Any] = {
        "rounds": [{"validated_count": 2, "ml_metric_name": "auc", "ml_metric_value": 0.65, "ml_above_chance": True, "methods_run": ["screen"]}],
        "synthesized_phenotypes": [],
        "working_hypotheses": [],
        "open_conflicts": [],
        "evidence_ledger": {},
    }
    ctx = _Ctx(state)
    assert tools.check_convergence(ctx)["converged"] is False

    # Round 2 improves metric -> still running
    state["rounds"].append({"validated_count": 2, "ml_metric_name": "auc", "ml_metric_value": 0.70, "ml_above_chance": True, "methods_run": ["ml"]})
    assert tools.check_convergence(ctx)["converged"] is False

    # Round 3 evolves a Gen>=1 construct -> still running
    state["rounds"].append({"validated_count": 2, "ml_metric_name": "auc", "ml_metric_value": 0.70, "ml_above_chance": True, "methods_run": ["evo"]})
    state["synthesized_phenotypes"].append({"column": "g1", "generation": 1})
    assert tools.check_convergence(ctx)["converged"] is False

    # Round 4 plateau #1 -> still running
    state["rounds"].append({"validated_count": 2, "ml_metric_name": "auc", "ml_metric_value": 0.70, "ml_above_chance": True, "methods_run": ["m4"]})
    r4 = tools.check_convergence(ctx)
    assert r4["converged"] is False and r4["plateau_streak"] == 1

    # Round 5 plateau #2 WITH open high conflict -> MUST refuse to stop
    state["rounds"].append({"validated_count": 2, "ml_metric_name": "auc", "ml_metric_value": 0.70, "ml_above_chance": True, "methods_run": ["m5"]})
    state["open_conflicts"] = [{"id": "C1", "status": "open", "severity": "high"}]
    assert tools.check_convergence(ctx)["converged"] is False

    # Resolve conflict -> next two plateau rounds stop cleanly
    state["open_conflicts"] = [{"id": "C1", "status": "resolved", "severity": "high"}]
    state["rounds"].append({"validated_count": 2, "ml_metric_name": "auc", "ml_metric_value": 0.70, "ml_above_chance": True, "methods_run": ["m6"]})
    assert tools.check_convergence(ctx)["converged"] is False
    state["rounds"].append({"validated_count": 2, "ml_metric_name": "auc", "ml_metric_value": 0.70, "ml_above_chance": True, "methods_run": ["m7"]})
    r7 = tools.check_convergence(ctx)
    assert r7["converged"] is True and r7["plateau_streak"] == 2
    assert len(state["convergence_trajectory"]) == 7


def test_memory_compaction_and_blackboard_never_drop_open_conflicts_or_eda1():
    conflicts = [
        {"id": "C_OPEN", "status": "open", "severity": "high", "feature": "cardiac_cost",
         "round": 1, "opened_by": "critic", "position_a": "real", "position_b": "device",
         "deciding_test": "shift", "evidence_ref": "ANL-1"},
        *[
            {"id": f"C_RES_{i}", "status": "resolved", "severity": "low", "feature": f"f{i}",
             "round": 1, "opened_by": "critic", "position_a": "a", "position_b": "b",
             "evidence_ref": f"ANL-{i+2}", "resolution": "done"}
            for i in range(15)
        ],
    ]
    msgs = [
        {"id": f"M{i}", "round": 1, "from": "a", "to": "b", "type": "note", "feature": f"f{i}",
         "summary": f"msg {i}", "evidence_ref": f"ANL-{i+1}"}
        for i in range(20)
    ]
    board_txt = blackboard.format_board(msgs, conflicts)
    assert "C_OPEN" in board_txt and "cardiac_cost" in board_txt

    eda_ledger = [
        {"id": "EDA1", "agent": "geom", "name": "pca", "question": "dims", "status": "ok", "metrics": {"eff_dim": 6}},
        *[{"id": f"EDA{i+2}", "agent": "valid", "name": f"c{i}", "question": "q", "status": "ok", "metrics": {"v": i}} for i in range(12)],
    ]
    comp = memory_mod.compact_session_memory({"deep_eda_ledger": eda_ledger, "open_conflicts": conflicts})
    assert "EDA1" in comp["deep_eda_summary"] and "eff_dim" in comp["deep_eda_summary"]
    assert comp["memory_stats"]["n_eda_ok"] == 13
    assert comp["memory_stats"]["n_open_conflicts"] == 1


class _NudgeCommitChild(BaseAgent):
    attempts: int = 0

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        self.attempts += 1
        delta = {"target_column": "event"} if self.attempts >= 2 else {}
        yield Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                    actions=EventActions(state_delta=delta))


def test_contract_guarded_agent_nudges_and_saves_checkpoint(tmp_path):
    ckpt = tmp_path / "ckpt.json"
    child = _NudgeCommitChild(name="scout_stub")
    guarded = runners.ContractGuardedAgent(
        name="scout_guarded",
        required_key="target_column",
        nudge_message="Call set_target!",
        max_nudges=2,
        save_checkpoint_after=True,
        sub_agents=[child],
    )
    ctx = _FakeInvocationCtx({"checkpoint_path": str(ckpt)})

    async def _run():
        async for ev in guarded.run_async(ctx):
            if ev.actions and ev.actions.state_delta:
                ctx.session.state.update(ev.actions.state_delta)

    asyncio.run(_run())
    assert child.attempts == 2
    assert ctx.session.state["target_column"] == "event"
    assert ckpt.exists()
    loaded = runtime.load_checkpoint(ckpt)
    assert loaded["target_column"] == "event"


def test_save_checkpoint_aou_masking(monkeypatch, tmp_path):
    monkeypatch.setenv("CODAS_AOU_MODE", "1")
    ckpt = tmp_path / "aou_ckpt.json"
    runtime.save_checkpoint({"summary": "n=7 events", "counts": {"events": 5}}, ckpt)
    loaded = runtime.load_checkpoint(ckpt)
    assert loaded["counts"]["events"] == "<=20"


class _FailingLlm(BaseLlm):
    model: str = "fail-model"
    error_kind: str = "503"

    async def generate_content_async(self, llm_request: LlmRequest, stream: bool = False):
        if self.error_kind == "conn":
            raise ConnectionError("reset by peer")
        exc = RuntimeError(f"HTTP {self.error_kind}")
        setattr(exc, "code", int(self.error_kind))
        raise exc
        yield  # pragma: no cover


class _OkLlm(BaseLlm):
    model: str = "ok-model"

    async def generate_content_async(self, llm_request: LlmRequest, stream: bool = False):
        yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text="recovered")]))


def test_fallback_llm_and_flex_default_false(monkeypatch):
    monkeypatch.delenv("CODAS_VERTEX_FLEX", raising=False)
    assert model_tiers.flex_enabled() is False

    for kind in ("503", "500", "429", "conn"):
        fb = agent_mod.FallbackLlm(model="fb", models=[_FailingLlm(error_kind=kind), _OkLlm()])

        async def _call():
            texts = []
            async for r in fb.generate_content_async(LlmRequest(contents=[])):
                if r.content and r.content.parts:
                    texts.append(r.content.parts[0].text)
            return texts

        assert asyncio.run(_call()) == ["recovered"], f"failed fallback for {kind}"


def test_callbacks_refund_turn_budget_recovery_hint_and_circuit_breaker():
    # Recovery hint includes difflib column suggestion + cox_ph signature
    state = {"column_names": ["act_steps_mean", "rhr_mean", "bmi"], "tool_event_ledger": []}
    hint = callbacks._build_recovery_hint("run_subgroup_analysis", "Unknown column 'act_step_mean'", state)
    assert hint is not None and "act_steps_mean" in hint
    hint_cox = callbacks._build_recovery_hint("run_codeact_analysis", "cox_ph() takes 3 positional arguments", state)
    assert hint_cox is not None and "cox_ph" in hint_cox

    # Turn cap refunds on failed call
    tc = _Ctx({"tool_event_ledger": [], "column_names": ["act_steps_mean"]})
    tc.invocation_id = "inv-cb-1"
    tc.agent_name = "test_agent"
    tool_obj = SimpleNamespace(name="run_subgroup_analysis")
    before = callbacks.before_tool_guardrail(tool_obj, {"feature": "act_step_mean"}, tc)
    assert before is None
    key = callbacks._turn_budget_key(tc)
    used_before = callbacks._TURN_TOOL_COUNTS.get(key, 0)
    out = callbacks.after_tool_logger(tool_obj, {"feature": "act_step_mean"}, tc, {"error": "Unknown column 'act_step_mean'"})
    assert isinstance(out, dict) and "recovery_hint" in out
    used_after = callbacks._TURN_TOOL_COUNTS.get(key, 0)
    assert used_after == max(0, used_before - 1)

    # Circuit breaker trips on 3rd identical failing call in after_tool_logger
    tc_cb = _Ctx({"tool_event_ledger": []})
    tc_cb.invocation_id = "inv-cb-2"
    tc_cb.agent_name = "test_agent"
    cb_tool = SimpleNamespace(name="run_codeact_analysis")
    last_out = None
    for _ in range(3):
        last_out = callbacks.after_tool_logger(cb_tool, {"code": "bad"}, tc_cb, {"error": "boom"})
    assert isinstance(last_out, dict) and last_out.get("do_not_retry") is True and "circuit_breaker" in last_out


# ---------------------------------------------------------------------------
# 5. P0 Integrity Guards (Codex Audit): time-role blinding, no silent timeless
#    fallback, pre-exclusion memo quarantine, no post-index specimen / mixed manifest
# ---------------------------------------------------------------------------

def test_p0_time_column_and_survival_time_blocked_in_eda_and_missing_design_errors(tmp_path):
    rng = np.random.default_rng(101)
    n = 120
    df = pd.DataFrame({
        "row": np.arange(n),
        "person_id": [f"P{i}" for i in range(n)],
        "x": rng.normal(size=n),
        "age": rng.normal(55, 10, size=n),
        "followup_days": rng.uniform(50, 1000, size=n),
        "event": rng.integers(0, 2, size=n),
    })
    csv_path = tmp_path / "surv.csv"
    df.to_csv(csv_path, index=False)

    # 1. Both time_column AND survival_time_column MUST be physically stripped from run_outcome_blind_eda
    ctx_eda = _Ctx({
        "csv_path": str(csv_path),
        "target_column": "event",
        "time_column": "followup_days",
        "survival_time_column": "",
    })
    out_leak = tools.run_outcome_blind_eda(
        name="check_time_leak",
        question="Try reading followup_days",
        code="def explore(df, tables):\n    return {'has_fu': int('followup_days' in df.columns), 'n': int(len(df))}",
        tool_context=ctx_eda,
    )
    assert out_leak.get("outcome_blind_verified") is True
    assert out_leak.get("stripped_columns_count") == 2
    assert ctx_eda.state["deep_eda_ledger"][-1]["metrics"]["has_fu"] == 0

    # 2. Missing survival_time_column MUST hard-error in set_target, _analysis_setup, AND run_discovery_round
    ctx_missing = _Ctx({"csv_path": str(csv_path), "survival_time_column": "nonexistent_survival_time"})
    res_set = tools.set_target("event", ctx_missing, participant_id_column="person_id", confounder_columns_csv="age")
    assert "error" in res_set and "missing" in res_set["error"].lower()

    ctx_bad_anl = _Ctx({
        "csv_path": str(csv_path),
        "target_column": "event",
        "survival_time_column": "nonexistent_survival_time",
        "confounder_columns": ["age"],
    })
    with pytest.raises(tools._Refused):
        tools._analysis_setup(ctx_bad_anl)

    res_disc = tools.run_discovery_round(ctx_bad_anl)
    assert "error" in res_disc and "refusing timeless fallback" in res_disc["error"].lower()

    # 3. exclude_features MUST quarantine pre-exclusion data_memo / deep_eda_summary lines mentioning excluded col
    ctx_ex = _Ctx({
        "csv_path": str(csv_path),
        "target_column": "event",
        "data_memo": "Summary:\n- x has mean 0.1\n- followup_days correlates with events",
        "deep_eda_summary": "- [EDA1] followup_days min=50\n- [EDA2] x std=1.0",
    })
    ex_out = tools.exclude_features("followup_days", "post-index follow-up duration", ctx_ex)
    assert "followup_days" in ex_out["newly_excluded"]
    assert ctx_ex.state["pre_exclusion_memo_quarantined"] is True
    assert "QUARANTINED PRE-EXCLUSION MEMO" in ctx_ex.state["data_memo"]
    assert "correlates with events" not in ctx_ex.state["data_memo"]
    assert "followup_days min=50" not in ctx_ex.state["deep_eda_summary"]


def test_p0_aou_scripts_block_specimen_leak_and_mixed_omics_manifest():
    repo = Path(__file__).resolve().parents[1]
    phase_a_src = (repo / "scripts" / "aou" / "run_live_phase_a_pi_benchmark.py").read_text(encoding="utf-8")
    pilot_src = (repo / "scripts" / "aou" / "run_live_e2e_share_a_pilot.py").read_text(encoding="utf-8")
    assert "proteomics/manifest.tsv" not in phase_a_src
    assert 'base["has_specimen_active_day"]' not in phase_a_src
    assert '"adjusted_screen": True' in phase_a_src
    assert '"adjusted_screen": True' in pilot_src
    assert '--time-col", default="followup_days"' in pilot_src
    # Sleep auxiliary parquet MUST preserve relative integer day & sort order before dropping sleep_date
    assert 'sleep_aux["day"] =' in phase_a_src
    assert 'sort_values(["row", "day"]' in phase_a_src


def test_p0_sleep_aux_real_schema_relative_day_and_gaps_succeeds(tmp_path):
    """Exact production sleep-aux parquet schema: ONLY (row, day, <markov cols>), NO sleep_date/person_id,
    with negative baseline-relative days and irregular inter-night gaps."""
    rng = np.random.default_rng(77)
    n_people = 70
    cohort_rows = [
        {"row": r, "person_id": f"P{r}", "event": int(rng.random() < 0.25), "followup_days": float(rng.uniform(100, 900))}
        for r in range(n_people)
    ]
    # Irregular negative relative days (-112..-1) with multi-day gaps
    rel_days = [-110, -108, -101, -95, -88, -80, -72, -65, -50, -42, -31, -24, -15, -8, -3, -1]
    sleep_rows = []
    for r in range(n_people):
        trait = rng.normal()
        for d in rel_days:
            sleep_rows.append({
                "row": r,
                "day": d,
                "rem_to_wake": float(np.clip(0.25 + 0.08 * trait + rng.normal(0, 0.02), 0.01, 0.99)),
                "sws_stay": float(np.clip(0.65 - 0.09 * trait + rng.normal(0, 0.02), 0.01, 0.99)),
            })
    cohort_path = tmp_path / "cohort.csv"
    sleep_path = tmp_path / "share_a_sleep_markov_aux.parquet"
    pd.DataFrame(cohort_rows).to_csv(cohort_path, index=False)
    sleep_df = pd.DataFrame(sleep_rows).sort_values(["row", "day"]).reset_index(drop=True)
    assert set(sleep_df.columns) == {"row", "day", "rem_to_wake", "sws_stay"}
    sleep_df.to_parquet(sleep_path, index=False)

    ctx = _Ctx({
        "csv_path": str(cohort_path),
        "sleep_signals_path": str(sleep_path),
        "target_column": "event",
        "survival_time_column": "followup_days",
        "participant_id_column": "person_id",
        "confounder_columns": [],
    })
    code = (
        "def compute(df):\n"
        "    return df.groupby('row').apply(\n"
        "        lambda g: float(np.nanmean(g['rem_to_wake'] / np.maximum(g['sws_stay'], 0.05)))\n"
        "    )\n"
    )
    out = tools.synthesize_phenotype("sleep_gap_fragility", code, "Gap-preserving sleep fragility", ctx, panel="sleep")
    assert "error" not in out, out
    assert out["panel"] == "sleep"
    assert out["reliability_icc"] is not None and out["reliability_icc"] > 0.7


def test_p0_review_scores_rank_uniqueness_and_hypothesis_gate_strict_audit():
    from codas.core import hypotheses as hyp_mod

    registered = ["feat_a", "feat_b"]
    base_a = {"feature": "feat_a", "specificity": 5, "falsifiability": 5, "plausibility": 5,
              "novelty": 5, "testability": 5, "artefact_risk": 4, "comment": "ok"}
    base_b = {"feature": "feat_b", "specificity": 5, "falsifiability": 5, "plausibility": 5,
              "novelty": 4, "testability": 5, "artefact_risk": 4, "comment": "ok"}

    # Reject duplicate ranks [1, 1], out-of-range [1, 20], and partial missing rank [1, None]
    _, prob_dup = hyp_mod.review_scores([{**base_a, "tournament_rank": 1}, {**base_b, "tournament_rank": 1}], registered)
    assert prob_dup, "duplicate ranks [1, 1] must be rejected"
    _, prob_oor = hyp_mod.review_scores([{**base_a, "tournament_rank": 1}, {**base_b, "tournament_rank": 20}], registered)
    assert prob_oor, "out-of-range rank [1, 20] for N=2 must be rejected"
    _, prob_miss = hyp_mod.review_scores([{**base_a, "tournament_rank": 1}, dict(base_b)], registered)
    assert prob_miss, "partial tournament_rank [1, None] must be rejected"

    # Accept exact permutation [1, 2]
    ok_rev, prob_ok = hyp_mod.review_scores([{**base_a, "tournament_rank": 1}, {**base_b, "tournament_rank": 2}], registered)
    assert prob_ok == [] and len(ok_rev) == 2

    # HypothesisGate MUST NOT declare cleared when 0 reviews exist
    gate_no_sub = runners.HypothesisGate(name="hgate", sub_agents=[])
    ctx0 = _FakeInvocationCtx({"a_priori_hypotheses": [{"feature": "feat_a"}, {"feature": "feat_b"}], "hypothesis_review": []})
    ev0 = asyncio.run(_drain(gate_no_sub.run_async(ctx0), ctx0.session.state))
    assert ctx0.session.state["hypothesis_gate_status"] == "BLOCKED_UNRESOLVED"
    assert any("missing_reviews" in x for x in ctx0.session.state["unresolved_hypothesis_flaws"])
    assert "BLOCKED" in ev0[-1].content.parts[0].text

    # HypothesisGate blocks post-revision if unresolved flaws/missing reviews remain
    class _NoopChild(BaseAgent):
        async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
            yield Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch)

    gate_with_sub = runners.HypothesisGate(name="hgate2", sub_agents=[_NoopChild(name="noop_reviser")])
    ctx_post = _FakeInvocationCtx({
        "a_priori_hypotheses": [{"feature": "feat_a"}, {"feature": "feat_b"}],
        "hypothesis_review": [{"feature": "feat_a", "scores": {"specificity": 1, "falsifiability": 5, "plausibility": 5,
                                                               "novelty": 5, "testability": 5, "artefact_risk": 5}}],
    })
    asyncio.run(_drain(gate_with_sub.run_async(ctx_post), ctx_post.session.state))
    assert ctx_post.session.state["hypothesis_gate_status"] == "BLOCKED_UNRESOLVED"

    # HypothesisGate clears cleanly when every final registered hypothesis has valid scores and unique 1..N ranks
    ctx_ok = _FakeInvocationCtx({
        "a_priori_hypotheses": [{"feature": "feat_a"}, {"feature": "feat_b"}],
        "hypothesis_review": ok_rev,
    })
    asyncio.run(_drain(gate_no_sub.run_async(ctx_ok), ctx_ok.session.state))
    assert ctx_ok.session.state["hypothesis_gate_status"] == "CLEARED"
    assert ctx_ok.session.state["unresolved_hypothesis_flaws"] == []

    # Reject ALL-missing tournament_rank and empty post-revision slate
    _, prob_all_miss = hyp_mod.review_scores([dict(base_a), dict(base_b)], registered)
    assert prob_all_miss, "all-missing tournament_rank must be rejected"
    fl_empty, iss_empty = runners.HypothesisGate._audit_slate({}, [])
    assert fl_empty and "empty_hypothesis_slate" in iss_empty
    fl_norank, iss_norank = runners.HypothesisGate._audit_slate(
        {"feat_a": {"feature": "feat_a"}, "feat_b": {"feature": "feat_b"}},
        [{"feature": "feat_a", "scores": {k: 5 for k in hyp_mod.RUBRIC}},
         {"feature": "feat_b", "scores": {k: 5 for k in hyp_mod.RUBRIC}}],
    )
    assert fl_norank and any("invalid_tournament_ranks" in x for x in iss_norank)


def test_p0_sequential_phase_b_entry_gate_zero_downstream_calls_and_confounder_memo_preserved(tmp_path):
    from google.adk.agents import SequentialAgent
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from codas.core import hypotheses as hyp_mod
    from codas.agents import agent as agent_mod

    # 1. root_agent preserves exact phase names and ADK types while guarding discovery_loop & reporting
    from google.adk.agents import LoopAgent
    assert [a.name for a in agent_mod.root_agent.sub_agents] == ["data_understanding", "discovery_loop", "reporting"]
    assert isinstance(agent_mod.discovery_loop, (runners.GuardedLoopAgent, LoopAgent))
    assert isinstance(agent_mod.reporting, (runners.GuardedSequentialAgent, SequentialAgent))

    # 2. ADK SequentialAgent: HypothesisGate -> PhaseBEntryGate(Sentinel) yields 0 downstream calls when BLOCKED
    downstream_calls: list[str] = []

    class _Sentinel(BaseAgent):
        async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
            downstream_calls.append(str(ctx.session.state.get("hypothesis_gate_status")))
            yield Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                        content=types.Content(role="model", parts=[types.Part(text="downstream")]))

    async def _run_seq(init_state: dict[str, Any]) -> dict[str, Any]:
        svc = InMemorySessionService()
        seq = SequentialAgent(
            name="probe_seq",
            sub_agents=[
                runners.HypothesisGate(name="hypothesis_gate", sub_agents=[]),
                runners.PhaseBEntryGate(name="phase_b_gate", sub_agents=[_Sentinel(name="downstream")]),
            ],
        )
        r = Runner(app_name="probe", agent=seq, session_service=svc)
        sess = await svc.create_session(app_name="probe", user_id="u", state=init_state)
        async for _ in r.run_async(user_id="u", session_id=sess.id,
                                   new_message=types.Content(role="user", parts=[types.Part(text="go")])):
            pass
        final = await svc.get_session(app_name="probe", user_id="u", session_id=sess.id)
        return dict(final.state)

    # BLOCKED_UNRESOLVED (0 reviews) -> 0 downstream calls
    st1 = asyncio.run(_run_seq({"a_priori_hypotheses": [{"feature": "x"}], "hypothesis_review": []}))
    assert st1["hypothesis_gate_status"] == "BLOCKED_UNRESOLVED"
    assert st1["phase_b_blocked"] is True
    assert downstream_calls == []

    # BLOCKED_NO_HYPOTHESES (empty slate) -> 0 downstream calls
    st2 = asyncio.run(_run_seq({"a_priori_hypotheses": [], "hypothesis_review": []}))
    assert st2["hypothesis_gate_status"] == "BLOCKED_NO_HYPOTHESES"
    assert st2["phase_b_blocked"] is True
    assert downstream_calls == []

    # Outcome-accessing tool also refuses when gate is not CLEARED
    refused = tools.run_discovery_round(SimpleNamespace(state={
        "csv_path": str(tmp_path / "dummy.csv"),
        "target_column": "incident_cvd_hf",
        "hypothesis_gate_status": "BLOCKED_UNRESOLVED",
    }))
    assert "error" in refused and "blocked" in refused["error"].lower()

    # CLEARED with complete 1..N ranks -> 1 downstream call
    valid_rev = [{"feature": "x", "scores": {k: 5 for k in hyp_mod.RUBRIC}, "tournament_rank": 1}]
    st3 = asyncio.run(_run_seq({"a_priori_hypotheses": [{"feature": "x"}], "hypothesis_review": valid_rev}))
    assert st3["hypothesis_gate_status"] == "CLEARED"
    assert downstream_calls == ["CLEARED"]

    # 3. declare_confounders MUST NOT quarantine/wipe data_memo; only exclude_features may quarantine
    ctx_conf = SimpleNamespace(state={
        "target_column": "incident_cvd_hf",
        "data_memo": "baseline_htn prevalence 40%\nwear_valid_days median 90",
        "deep_eda_summary": "baseline_htn summary",
    })
    tools.declare_confounders("baseline_htn", ctx_conf)
    assert "baseline_htn prevalence 40%" in ctx_conf.state["data_memo"]
    assert "baseline_htn summary" in ctx_conf.state["deep_eda_summary"]
    assert not ctx_conf.state.get("pre_exclusion_memo_quarantined")

    # 4. synthesize_phenotype(panel='period') allows non-_mean/_sd baseline columns while blocking outcome/time
    rng = np.random.default_rng(7)
    n = 120
    df = pd.DataFrame({
        "sleep_sleep_asleep_min_std": rng.normal(40, 8, n),
        "sleep_valid_nights": rng.integers(30, 100, n).astype(float),
        "wear_valid_days": rng.integers(40, 112, n).astype(float),
        "min_gain_mean": rng.normal(1.0, 0.2, n),
        "followup_days": rng.uniform(30, 500, n),
        "incident_cvd_hf": rng.binomial(1, 0.1, n),
    })
    csv_p = tmp_path / "period_cols.csv"
    df.to_csv(csv_p, index=False)
    ctx_syn = SimpleNamespace(state={
        "csv_path": str(csv_p),
        "target_column": "incident_cvd_hf",
        "survival_time_column": "followup_days",
        "time_column": "followup_days",
        "confounder_columns": ["wear_valid_days"],
    })
    res_ok = tools.synthesize_phenotype(
        name="sleep_var_per_wear",
        rationale="Normalize sleep std by valid wear days.",
        code="def compute(df):\n    return df['sleep_sleep_asleep_min_std'] / (df['wear_valid_days'] + 1.0)\n",
        panel="period",
        tool_context=ctx_syn,
    )
    assert "error" not in res_ok, f"Unexpected period synthesis error: {res_ok}"
    res_leak = tools.synthesize_phenotype(
        name="bad_time_leak",
        rationale="Must be blocked.",
        code="def compute(df):\n    return df['followup_days']\n",
        panel="period",
        tool_context=ctx_syn,
    )
    assert "error" in res_leak, "followup_days must remain blocked in panel='period'"


def test_p0_clinical_eval_fixed_horizon_tau_and_ipcw_weighted_metrics():
    from codas.core import clinical_eval as ce

    rng = np.random.default_rng(991)
    n = 650
    x, z, a = rng.normal(size=(3, n))
    event = rng.exponential(950 * np.exp(-0.7 * x - 0.4 * z))
    censor = rng.uniform(10, 1050, n)
    data = pd.DataFrame(dict(event=(event <= censor).astype(int), days=np.minimum(event, censor), x=x, z=z, a=a))

    original = ce.ipcw_horizon

    def _run(perturb_weights: bool, horizon_days: float | None = None):
        taus: list[float] = []

        def _audit(time, ev, **kwargs):
            res = original(time, ev, **kwargs)
            if res is None:
                return None
            m, y_t, w_t, tau = res
            taus.append(round(float(tau), 4))
            if perturb_weights and len(time) == n:
                w_t = np.where(y_t > 0.5, 10.0, 1.0)
            return m, y_t, w_t, tau

        ce.ipcw_horizon = _audit
        try:
            out = ce.incumbent_benchmark(data, "x", "event", ["a"], ["z"], time="days", resamples=3, horizon_days=horizon_days)
        finally:
            ce.ipcw_horizon = original
        return out, taus

    o1, taus1 = _run(False)
    o2, taus2 = _run(True)
    # 1. Every CV fold and final evaluation MUST share the exact same single horizon tau
    assert len(set(taus1)) == 1, f"Fold/eval horizon tau drifted: {taus1}"
    assert o1.get("ipcw_weighted") is True
    # 2. IPCW weights MUST actually affect calibration, decision_curve, and reclassification
    assert o1["calibration"] != o2["calibration"]
    assert o1["decision_curve"] != o2["decision_curve"]
    assert o1["reclassification"] != o2["reclassification"]

    # 3. Explicit pre-specified horizon_days is enforced across all folds & evaluation
    o_fixed, taus_fixed = _run(False, horizon_days=400.0)
    assert set(taus_fixed) == {400.0} and o_fixed["horizon_days"] == 400.0
    assert o_fixed["probability_metrics_status"] == "OK"

    # 4. When ANY training fold OR full cohort fails IPCW at tau, probability metrics MUST be BLOCKED
    #    (never silently falling back to timeless binary event indicators), while C-index remains intact.
    early_tau = float(sorted(data.days[data.event == 1])[14])
    o_fold_fail, _ = _run(False, horizon_days=early_tau)
    assert o_fold_fail["ipcw_weighted"] is False
    assert o_fold_fail["probability_metrics_status"] == "BLOCKED"
    assert "calibration" not in o_fold_fail and "decision_curve" not in o_fold_fail and "reclassification" not in o_fold_fail
    assert o_fold_fail["discrimination"]["m2_with_candidate"] is not None

    o_full_fail, _ = _run(False, horizon_days=2000.0)
    assert o_full_fail["ipcw_weighted"] is False
    assert o_full_fail["probability_metrics_status"] == "BLOCKED"
    assert "calibration" not in o_full_fail and "decision_curve" not in o_full_fail and "reclassification" not in o_full_fail
    assert o_full_fail["discrimination"]["m2_with_candidate"] is not None


def test_p0_parallel_evidence_id_uniqueness_and_ambiguous_ref_block():
    class _RecorderAgent(BaseAgent):
        tool_label: str = "tool_a"
        feat_label: str = "feat_a"

        async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
            tctx = SimpleNamespace(state=ctx.session.state)
            tools._record(tctx, self.tool_label, {"feature": self.feat_label}, {"effect": 1.25, "p": 0.01})
            yield Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch)

    merger = runners.ParallelStateMerger(
        name="par_anl",
        sub_agents=[
            _RecorderAgent(name="b1", tool_label="sensitivity_battery", feat_label="f1"),
            _RecorderAgent(name="b2", tool_label="equity_audit", feat_label="f2"),
        ],
    )
    init_state: dict[str, Any] = {
        "analyses": [{"analysis_id": "ANL-0001", "result_sha256": "aaaa1111", "tool": "survival_screen", "args": {"feature": "f0"}, "result": {"analysis_id": "ANL-0001"}}],
    }
    ctx = _FakeInvocationCtx(init_state)
    asyncio.run(_drain(merger.run_async(ctx), ctx.session.state))
    integrity = ctx.session.state["evidence_id_integrity"]
    assert integrity["ok"] is True and integrity["collision_count"] == 0
    assert integrity["unique_ids"] == integrity["total_with_id"] == 3

    # Ambiguous collided evidence_ref MUST be blocked from promoting working hypotheses
    corrupted_ctx = SimpleNamespace(
        agent_name="statistical_interpreter",
        state={
            "analyses": [
                {"analysis_id": "ANL-0003", "result_sha256": "hash_a", "tool": "sensitivity_battery", "args": {"feature": "f1"}, "result": {"analysis_id": "ANL-0003"}},
                {"analysis_id": "ANL-0003", "result_sha256": "hash_b", "tool": "equity_audit", "args": {"feature": "f1"}, "result": {"analysis_id": "ANL-0003"}},
            ],
            "working_hypotheses": [{"feature": "f1", "status": "UNDER_TEST"}],
        },
    )
    blocked = tools.update_working_hypothesis("f1", "SUPPORTED", "promotes", "ANL-0003", corrupted_ctx)
    assert "error" in blocked and "ANL-0003" in blocked["error"]


def test_p0_cohort_admin_censoring_no_365_imputation_and_rem_binomial_noise_controls(tmp_path):
    """Verify cohort assembly jointly censors >2500d events (event=0, time=2500d), drops unobserved non-events
    (zero 365d fabrication), and computes REM denominator/excess-SD binomial noise controls."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_live_phase_a_pi_benchmark",
        Path(__file__).resolve().parents[1] / "scripts" / "aou" / "run_live_phase_a_pi_benchmark.py",
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    opt_dir = tmp_path / "option_b1"
    opt_dir.mkdir()
    (opt_dir / "state_chunks").mkdir()
    (opt_dir / "state_chunks" / "chunk_0.json").write_text(
        json.dumps([[{"gain": {"e_val": 1.0, "l_val": 1.1, "e_se": 0.1, "l_se": 0.1}}, [0.0, 0.0]] for _ in range(4)]),
        encoding="utf-8",
    )
    # Pick 4 synthetic IDs guaranteed to pass Share-A bucket check
    valid_pids: list[int] = []
    cand = 100001
    while len(valid_pids) < 4:
        try:
            mod.verify_share_a(np.array([cand], dtype=np.int64))
            valid_pids.append(cand)
        except Exception:
            pass
        cand += 1
    pids = np.array(valid_pids, dtype=np.int64)
    p1, p2, p3, p4 = [int(x) for x in pids]
    idx_dt = pd.Timestamp("2020-06-01")
    # p1: event at 400d (kept as event=1, followup=400)
    # p2: event at 2700d > 2500d (MUST be administratively censored: event=0, followup=2500)
    # p3: non-event with missing last_visit & missing death_dt (MUST be dropped, NOT imputed 365d!)
    # p4: non-event with observed last_visit at 600d (kept as event=0, followup=600)
    np.savez(
        opt_dir / "sensor_keys.npz",
        ids=pids,
        mask=np.ones((4, 112), dtype=bool),
        totals=np.full((4, 112), 5000.0, dtype=float),
    )
    pd.DataFrame({
        "person_id": pids,
        "idx": [idx_dt] * 4,
        "last_visit": [idx_dt + pd.Timedelta(days=1000), idx_dt + pd.Timedelta(days=2900), pd.NaT, idx_dt + pd.Timedelta(days=600)],
        "death_dt": [pd.NaT] * 4,
        "prior_n": [2, 2, 2, 2],
    }).to_parquet(opt_dir / "anchor.parquet", index=False)
    pd.DataFrame({
        "person_id": pids,
        "has_ehr_data": [1, 1, 1, 1],
    }).to_parquet(opt_dir / "flags.parquet", index=False)
    pd.DataFrame({
        "person_id": [p1, p2],
        "concept_code": ["84114007", "84114007"],
        "first_dx": [idx_dt + pd.Timedelta(days=400), idx_dt + pd.Timedelta(days=2700)],
        "second_dx": [pd.NaT, pd.NaT],
    }).to_parquet(opt_dir / "dx.parquet", index=False)

    # Sleep Markov nights: p1 has 2 nights with REM=100 epochs (small noise), p4 has 2 nights with REM=0 & REM=2 epochs
    rows = []
    for pid, rem_list in [(p1, [100, 100]), (p2, [50, 50]), (p3, [50, 50]), (p4, [0, 2])]:
        for j, rem_ep in enumerate(rem_list):
            rem_l = min(1, rem_ep)
            rows.append({
                "person_id": pid, "sleep_date": idx_dt - pd.Timedelta(days=10 - j), "bad": 0,
                "n_epoch": 600, "asleep": 540, "awake": 60, "awakenings": 2,
                "wake_wake": 50, "wake_light": 10, "wake_deep": 0, "wake_rem": 0,
                "light_wake": 10, "light_light": 380, "light_deep": 10, "light_rem": 0,
                "deep_wake": 0, "deep_light": 10, "deep_deep": 130 - rem_ep, "deep_rem": 0,
                "rem_wake": 0, "rem_light": rem_l, "rem_deep": 0, "rem_rem": rem_ep - rem_l,
            })
    pd.DataFrame(rows).to_parquet(opt_dir / "sleep.parquet", index=False)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    meta = mod._build_option_b1_multimodal_cohort(opt_dir, out_dir)
    assert meta["n_rows"] == 3, f"Unobserved non-event p3 must be dropped (not imputed 365d), got {meta}"
    assert meta["n_dropped_unobserved_followup"] == 1
    assert meta["n_admin_censored_events"] == 1
    assert meta["n_events"] == 1, "Event >2500d must be administratively censored (event=0, time=2500d)"

    df_out = pd.read_csv(meta["csv_path"])
    assert (df_out["followup_days"] <= 2500.0).all()
    assert 2500.0 in df_out["followup_days"].values
    assert int(df_out.loc[df_out["followup_days"] == 2500.0, "incident_cvd_hf"].iloc[0]) == 0
    # Verify REM denominator & unbiased signed excess_var / dispersion_ratio controls are present
    for col in ("sleep_rem_denom_nights", "sleep_rem_denom_mean", "sleep_rem_inv_denom_mean",
                "sleep_rate_rem_light_excess_var", "sleep_rate_rem_light_dispersion_ratio"):
        assert col in df_out.columns, f"Missing {col}"
    assert Path(meta["manifest_path"]).exists()
    man = json.loads(Path(meta["manifest_path"]).read_text(encoding="utf-8"))
    assert man["n_rows"] == 3 and man["sleep_aux_max_row"] < 3
    assert man.get("build_version") and len(man.get("csv_sha256", "")) == 64 and len(man.get("sleep_aux_sha256", "")) == 64
    assert man.get("row_alignment_verified") is True
    # Closed B1 minute columns MUST NOT appear in clinical cohort CSV
    assert not any(c.startswith(("min_gain", "min_minus15", "min_plus15", "min_spell", "min_interior")) for c in df_out.columns)
    # p4 (row with followup=600) had 2 valid nights but only 1 night with REM denom > 0
    r_p4 = df_out.loc[df_out["followup_days"] == 600.0].iloc[0]
    assert r_p4["sleep_valid_nights"] == 2.0 and r_p4["sleep_rem_denom_nights"] == 1.0


def test_p0_aux_table_participant_complete_sampling_preserves_consecutive_days_and_unbiased_excess_var(tmp_path):
    # 1. Participant-complete bounded sampling MUST preserve consecutive day pairs (never iloc[::k]!)
    rows = []
    for p in range(60):
        for d in range(-30, 0):  # 30 consecutive nights per participant = 1800 rows total
            rows.append({"row": p, "day": d, "asleep": 420.0})
    pq = tmp_path / "sleep_aux.parquet"
    pd.DataFrame(rows).to_parquet(pq, index=False)

    sampled, meta = tools._load_bounded_aux_table_with_meta(str(pq), max_rows=600)
    assert sampled is not None and meta is not None
    assert meta["sampling_mode"] == "participant_complete"
    assert meta["full_rows"] == 1800 and meta["full_participants"] == 60 and meta["full_consecutive_pairs"] == 60 * 29
    assert meta["sampled_rows"] <= 600 and meta["sampled_participants"] == 20
    assert meta["sampled_consecutive_pairs"] == 20 * 29, "Every sampled participant must retain 100% of consecutive nights"

    # 2. Signed unclipped excess_var has ~0 expectation under constant p=0.04 at both denom=20 and denom=400
    rng = np.random.default_rng(155)
    for n_opp in (20, 400):
        a = rng.binomial(n_opp, 0.04, (20000, 56)) / n_opp
        pooled_p = a.mean(axis=1)
        excess_var = a.var(axis=1, ddof=1) - pooled_p * (1.0 - pooled_p) / n_opp
        assert abs(float(excess_var.mean())) < 5e-5, f"Signed excess_var biased at N={n_opp}: {excess_var.mean()}"


def test_p0_gate_m_blocks_raw_and_synthesized_candidates_before_outcome_computation():
    # Raw feature (sleep_rate_rem_light_std) MUST NOT return None or bypass Gate M
    st_strict = {
        "enforce_gate_m_allowlist": True,
        "allowed_clinical_features": ["verified_feat"],
        "measurement_receipts": {
            "verified_feat": {"status": "PASS_STATIC_RELIABILITY", "static_reliability_icc": 0.72},
        },
        "working_hypotheses": [{"feature": "sleep_rate_rem_light_std", "status": "UNDER_TEST"}],
    }
    ctx_strict = SimpleNamespace(agent_name="critic_agent", state=st_strict)
    body_called = False

    def _body(frame, design):
        nonlocal body_called
        body_called = True
        return {"effect": 1.45}

    out = tools._run_analysis(ctx_strict, "incumbent_benchmark", {"feature": "sleep_rate_rem_light_std"}, _body)
    assert out.get("status") == "BLOCKED_GATE_M" and "error" in out
    assert body_called is False, "Clinical outcome computation MUST NOT execute when Gate M blocks raw candidate"

    # Multi-feature clinical tools (interaction_and_synergy_test, multivariable_model) MUST also be blocked
    # before outcome computation if ANY constituent candidate fails/lacks Gate M!
    body_called = False
    out_inter = tools._run_analysis(
        ctx_strict, "interaction_and_synergy_test",
        {"feature_a": "verified_feat", "feature_b": "sleep_rate_rem_light_std"}, _body,
    )
    assert out_inter.get("status") == "BLOCKED_GATE_M" and out_inter.get("blocked_feature") == "sleep_rate_rem_light_std"
    assert body_called is False

    out_multi = tools._run_analysis(
        ctx_strict, "multivariable_model",
        {"features": "verified_feat, sleep_rate_rem_light_std"}, _body,
    )
    assert out_multi.get("status") == "BLOCKED_GATE_M" and out_multi.get("blocked_feature") == "sleep_rate_rem_light_std"
    assert body_called is False

    # Promotion to SUPPORTED is also blocked for raw features without a passing Gate M receipt
    promo = tools.update_working_hypothesis("sleep_rate_rem_light_std", "SUPPORTED", "raw sd", "ANL-0001", ctx_strict)
    assert "error" in promo and promo.get("gate_m_status") == "MISSING_RECEIPT"


def test_p0_default_arg_clinical_tools_and_codeact_physically_exclude_disallowed_candidates(tmp_path):
    """Real default-argument integration test: run_survival_screen(features_csv=''), run_codeact_analysis(),
    and run_discovery_round() MUST NEVER expose disallowed candidates alongside outcome columns."""
    rng = np.random.default_rng(42)
    n = 160
    df = pd.DataFrame({
        "verified_feat": rng.normal(0, 1, n),
        "sleep_rate_rem_light_std": rng.normal(0, 1, n),
        "baseline_htn": rng.binomial(1, 0.3, n),
        "followup_days": rng.uniform(60, 1200, n),
        "incident_cvd_hf": rng.binomial(1, 0.25, n),
    })
    csv_p = tmp_path / "gate_m_int.csv"
    df.to_csv(csv_p, index=False)

    st: dict[str, Any] = {
        "csv_path": str(csv_p),
        "target_column": "incident_cvd_hf",
        "survival_time_column": "followup_days",
        "time_column": "followup_days",
        "confounder_columns": ["baseline_htn"],
        "adjusted_screen": True,
        "enforce_gate_m_allowlist": True,
        "allowed_clinical_features": ["verified_feat"],
        "measurement_receipts": {
            "verified_feat": {"status": "PASS_STATIC_RELIABILITY", "static_reliability_icc": 0.90},
            "sleep_rate_rem_light_std": {"status": "FAIL_MEASUREMENT_VALIDITY", "static_reliability_icc": 0.50},
        },
        "rounds": [{"round": 0}],
        "latest_report": {
            "candidates": [
                {"feature": "verified_feat", "verdict": "validated"},
                {"feature": "sleep_rate_rem_light_std", "verdict": "validated"},
            ],
        },
    }
    ctx = SimpleNamespace(agent_name="critic_agent", state=st)

    # 1. Default-arg run_survival_screen(features_csv='') MUST screen ONLY verified_feat
    scr = tools.run_survival_screen(ctx)
    screened_feats = [r.get("feature") for r in (scr.get("results") or [])]
    assert "sleep_rate_rem_light_std" not in screened_feats
    assert "verified_feat" in screened_feats

    # 2. run_codeact_analysis MUST physically strip sleep_rate_rem_light_std from df before execution
    ca = tools.run_codeact_analysis(
        "probe_cols",
        "Verify disallowed column is physically absent alongside outcome.",
        "def analyze(df):\n    return {'has_bad': 'sleep_rate_rem_light_std' in df.columns, 'has_good': 'verified_feat' in df.columns}\n",
        ctx,
    )
    assert ca.get("metrics", {}).get("has_bad") is False
    assert ca.get("metrics", {}).get("has_good") is True

    # 3. run_discovery_round MUST automatically exclude sleep_rate_rem_light_std from screening
    st["rounds"] = []
    dr = tools.run_discovery_round(ctx)
    assert "error" not in dr
    assert "sleep_rate_rem_light_std" in (dr.get("excluded_features") or [])
    passing_feats = [c.get("feature") for c in (dr.get("passing_candidates") or []) if isinstance(c, dict)]
    assert "sleep_rate_rem_light_std" not in passing_feats

    # 4. Pilot preflight source MUST block unmaterialized allowed_clinical_features, missing formula/eligible_n/input_sha256,
    #    and SB-stored-as-ICC mislabeling
    pilot_src = (Path(__file__).resolve().parents[1] / "scripts" / "aou" / "run_live_e2e_share_a_pilot.py").read_text(encoding="utf-8")
    assert "missing_from_csv = [c for c in gm_allowed if c not in all_cols]" in pilot_src
    assert "must bind formula, eligible_n, and input_sha256" in pilot_src
    assert "use split_half_sb_min instead" in pilot_src


def test_syn_gate_m_autoreg_and_htn_cohort_builder(tmp_path: Path) -> None:
    """Gate-M-passing synthesized sleep constructs auto-register into allowed_clinical_features;
    unverified period constructs are blocked from outcome fitness; _build_share_a_htn_cohort_with_gate_m
    builds a verified incident_htn cohort with fail-closed gate_m_receipts_v2."""
    rng = np.random.default_rng(123)
    n = 120
    # Build synthetic night-by-night sleep parquet with high split-half reliability per person
    rows_list = []
    person_base = rng.normal(380.0, 50.0, n)
    for r_idx in range(n):
        for d in range(20):
            rows_list.append({
                "row": r_idx,
                "day": d,
                "sleep_asleep_min": float(person_base[r_idx] + rng.normal(0, 8.0)),
                "sleep_efficiency": float(np.clip(0.85 + rng.normal(0, 0.03), 0.5, 0.99)),
                "sleep_awakenings": float(rng.poisson(3)),
            })
    sleep_p = tmp_path / "syn_sleep.parquet"
    pd.DataFrame(rows_list).to_parquet(sleep_p, index=False)

    df = pd.DataFrame({
        "sleep_asleep_mean": person_base,
        "wear_valid_days": rng.integers(50, 112, n).astype(float),
        "baseline_cvd": rng.binomial(1, 0.1, n),
        "followup_days": rng.uniform(60, 1500, n),
        "incident_htn": rng.binomial(1, 0.15, n),
    })
    csv_p = tmp_path / "syn_htn.csv"
    df.to_csv(csv_p, index=False)

    st: dict[str, Any] = {
        "csv_path": str(csv_p),
        "sleep_signals_path": str(sleep_p),
        "target_column": "incident_htn",
        "survival_time_column": "followup_days",
        "time_column": "followup_days",
        "confounder_columns": ["baseline_cvd", "wear_valid_days"],
        "availability_columns": ["wear_valid_days"],
        "rounds": [{"round": 0}],
        "enforce_gate_m_allowlist": True,
        "allowed_clinical_features": ["sleep_asleep_mean"],
        "measurement_receipts": {
            "sleep_asleep_mean": {"status": "PASS_STATIC_RELIABILITY", "split_half_sb_min": 0.90, "static_reliability_icc": None},
        },
    }
    ctx = SimpleNamespace(agent_name="phenotype_evolver", state=st)

    # 1. Reliable panel='sleep' construct -> PASS_STATIC_RELIABILITY -> auto-registered in allowed_clinical_features
    res_sleep = tools.synthesize_phenotype(
        name="stable_asleep_p50",
        rationale="Median nightly asleep duration.",
        code="def compute(df):\n    return df.groupby('row')['sleep_asleep_min'].median()\n",
        panel="sleep",
        tool_context=ctx,
    )
    assert "error" not in res_sleep, res_sleep
    col_sleep = res_sleep["column"]
    assert res_sleep["measurement_validity_gate"]["status"] in {"PASS", "PASS_STATIC_RELIABILITY"}
    assert col_sleep in st["allowed_clinical_features"]
    assert st["measurement_receipts"][col_sleep]["static_reliability_icc"] is None
    assert st["measurement_receipts"][col_sleep]["split_half_sb_min"] >= 0.55

    # 2. Unverified panel='period' construct -> WARN_CHECK_RELIABILITY_OR_AUDIT -> NOT allowed & outcome fitness BLOCKED
    res_period = tools.synthesize_phenotype(
        name="unverified_sq",
        rationale="Nonlinear transform without longitudinal reliability.",
        code="def compute(df):\n    return (df['sleep_asleep_mean'] - 380.0) ** 2\n",
        panel="period",
        tool_context=ctx,
    )
    assert "error" not in res_period, res_period
    col_period = res_period["column"]
    assert col_period not in st["allowed_clinical_features"]
    assert "evolution" not in res_period
    assert "BLOCKED" in str(res_period.get("note", ""))

    # 2b. backscore_synthesized_phenotypes MUST ALSO block WARN syn_* when enforce_gate_m_allowlist=True
    scored_back = tools.backscore_synthesized_phenotypes(st)
    assert all(r.get("column") != col_period for r in scored_back)
    rec_period = next(s for s in st["synthesized_phenotypes"] if s.get("column") == col_period)
    assert "evolution" not in rec_period
    assert str(rec_period.get("fitness_reason", "")).startswith("blocked_gate_m_not_passed:")

    # 2c. runners.py scan_surprises MUST filter by allowed_clinical_features when enforce_gate_m_allowlist=True
    runners_src = (Path(__file__).resolve().parents[1] / "codas" / "agents" / "runners.py").read_text(encoding="utf-8")
    assert 'if bool(working.get("enforce_gate_m_allowlist")):' in runners_src
    assert 'allowed_set = set(working.get("allowed_clinical_features") or [])' in runners_src

    # 3. _build_share_a_htn_cohort_with_gate_m end-to-end synthetic verification (600 Share-A participants)
    import importlib.util

    bench_path = Path(__file__).resolve().parents[1] / "scripts" / "aou" / "run_live_phase_a_pi_benchmark.py"
    spec = importlib.util.spec_from_file_location("run_live_phase_a_pi_benchmark", bench_path)
    assert spec and spec.loader
    bench_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench_mod)

    # Pick 600 person_ids that pass verify_share_a (bucket >= 500)
    share_a_pids: list[int] = []
    cand_pid = 100000
    while len(share_a_pids) < 600:
        try:
            bench_mod.verify_share_a(np.array([cand_pid], dtype=np.int64))
            share_a_pids.append(cand_pid)
        except Exception:
            pass
        cand_pid += 1
    pids = np.array(share_a_pids, dtype=np.int64)
    n_tot = len(pids)

    b1 = tmp_path / "option_b1"
    b1.mkdir()
    anchor_dates = pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.integers(0, 60, n_tot), unit="D")
    last_visits = [
        (anchor_dates[i] + pd.Timedelta(days=2000)) if 20 <= i < 60
        else ((anchor_dates[i] + pd.Timedelta(days=2800)) if 60 <= i < 65
              else ((anchor_dates[i] + pd.Timedelta(days=int(rng.integers(200, 1600)))) if i < n_tot - 5 else pd.NaT))
        for i in range(n_tot)
    ]
    pd.DataFrame({
        "person_id": pids,
        "idx": anchor_dates,
        "last_visit": last_visits,
        "death_dt": [pd.NaT] * n_tot,
        "prior_n": rng.integers(1, 15, n_tot),
    }).to_parquet(b1 / "anchor.parquet", index=False)
    pd.DataFrame({"person_id": pids, "has_ehr_data": np.ones(n_tot, dtype=int)}).to_parquet(b1 / "flags.parquet", index=False)

    # sensor_keys.npz: (n_tot, 112) daily steps with stable person-level mean & realistic varying wear_valid_days
    step_base = rng.normal(7500.0, 2200.0, n_tot).clip(1200, 18000)
    steps_mat = np.vstack([step_base[i] + rng.normal(0, 800.0, 112) for i in range(n_tot)]).clip(0, None).astype(np.float32)
    mask_mat = rng.random((n_tot, 112)) > 0.08  # realistic ~92% daily wear rate
    np.savez(b1 / "sensor_keys.npz", ids=pids, mask=mask_mat, totals=steps_mat)

    # dx.parquet: baseline HTN (20), incident HTN <=2500d (40), incident HTN >2500d admin-censored (5)
    dx_rows = []
    for i, pid in enumerate(pids):
        a_dt = anchor_dates[i]
        dx_rows.append({"person_id": int(pid), "first_dx": a_dt - pd.Timedelta(days=60), "concept_code": "111111"})
        if i < 20:
            dx_rows.append({"person_id": int(pid), "first_dx": a_dt - pd.Timedelta(days=10), "concept_code": "59621000"})
        elif i < 60:
            dx_rows.append({"person_id": int(pid), "first_dx": a_dt + pd.Timedelta(days=int(rng.integers(100, 1800))), "concept_code": "59621000"})
        elif i < 65:
            dx_rows.append({"person_id": int(pid), "first_dx": a_dt + pd.Timedelta(days=2700), "concept_code": "59621000"})
    pd.DataFrame(dx_rows).to_parquet(b1 / "dx.parquet", index=False)

    # sleep.parquet with real option_b1 schema (30-sec epoch transition counts)
    sl_rows = []
    days_rel = np.concatenate([np.arange(-80, -60), np.arange(-25, -5)])  # 40 nights spanning both halves & multiple weeks
    for i, pid in enumerate(pids):
        a_dt = anchor_dates[i]
        base_asleep_ep = int(np.clip(rng.normal(800, 90), 420, 1200))
        for d_off in days_rel:
            asleep_ep = int(np.clip(base_asleep_ep + rng.integers(-25, 26), 360, 1400))
            awake_ep = 60
            n_ep = asleep_ep + awake_ep
            deep_ep = int(asleep_ep * 0.2)
            rem_ep = int(asleep_ep * 0.25)
            light_ep = asleep_ep - deep_ep - rem_ep
            sl_rows.append({
                "person_id": int(pid),
                "sleep_date": a_dt + pd.Timedelta(days=int(d_off)),
                "bad": 0,
                "n_epoch": n_ep,
                "asleep": asleep_ep,
                "awake": awake_ep,
                "awakenings": int(rng.poisson(3)),
                "wake_wake": awake_ep, "wake_light": 0, "wake_deep": 0, "wake_rem": 0,
                "light_wake": 0, "light_light": light_ep, "light_deep": 0, "light_rem": 0,
                "deep_wake": 0, "deep_light": 0, "deep_deep": deep_ep, "deep_rem": 0,
                "rem_wake": 0, "rem_light": 0, "rem_deep": 0, "rem_rem": rem_ep,
            })
    pd.DataFrame(sl_rows).to_parquet(b1 / "sleep.parquet", index=False)

    out_dir = tmp_path / "out_htn"
    built = bench_mod._build_share_a_htn_cohort_with_gate_m(b1, out_dir)
    manifest = built["manifest"]
    out_csv = out_dir / manifest["csv_name"]
    out_sleep = out_dir / manifest["sleep_aux_name"]
    assert out_csv.exists() and out_sleep.exists()
    assert (out_dir / "cohort_manifest.json").exists()
    assert (out_dir / "gate_m_baseline_receipts.json").exists()
    assert manifest["n_admin_censored_events"] == 5
    assert manifest["n_dropped_unobserved_followup"] == 5
    htn_df = pd.read_csv(out_csv)
    assert "incident_htn" in htn_df.columns
    assert int(htn_df["incident_htn"].sum()) == 40
    assert float(htn_df["followup_days"].max()) <= 2500.0
    assert not any(c.startswith("min_") for c in htn_df.columns)

    gm = json.loads((out_dir / "gate_m_baseline_receipts.json").read_text(encoding="utf-8"))
    assert gm["schema_version"] == "gate_m_receipts_v2"
    assert gm["csv_sha256"] == manifest["csv_sha256"]
    assert len(gm["allowed_clinical_features"]) >= 4
    for col in gm["allowed_clinical_features"]:
        assert col in htn_df.columns
        rec = gm["measurement_receipts"][col]
        assert rec["static_reliability_icc"] is None
        assert rec["reliability_metric"] == "spearman_brown"
        assert rec["formula"] and rec["eligible_n"] >= 500 and rec["input_sha256"]
    for pair_col in (
        "act_steps_consec_absdiff_mean",
        "act_steps_autocorr_lag1",
        "sleep_consec_asleep_absdiff_mean",
        "sleep_consec_eff_absdiff_mean",
    ):
        assert gm["measurement_receipts"][pair_col]["split_method"] == "non_overlapping_odd_even_weeks_within_block_dt1_and_early_late_halves"


def test_v105_master_upgrade_suite(tmp_path: Path) -> None:
    """Comprehensive verification of all 10 master upgrades:
    1. Share-A clinical full BigQuery extractor predicates & paid-exec safety guard
    2. Dual Gate M (TRAIT vs STATE_CHANGE + null_tested metadata)
    3. ParallelStateMerger lossless union of synthesized_phenotypes/allowed_clinical_features/measurement_receipts
    4. CandidateDebate auto-concede on BLOCKED_GATE_M candidates
    5. Callbacks EXPECTED_REJECTION classification & recovery hint for Gate M blocks
    6. EDAQualityGate rubric + eda_visual_plot_digest compilation
    7. MacroPivotGate Phase B->A pivot on 0 validated candidates (real ADK runner)
    8. Biomarker specialist tools (run_negative_control_audit, run_counterfactual_falsification, mixed-omics guard)
    9. Failure-aware self-improving execution_repair_playbook in record_lessons
    10. Wide->Deep cryptographic prospective batch bridge (lock_sha256 check + tamper block)
    """
    import asyncio
    import hashlib
    import importlib.util
    from typing import AsyncGenerator

    from google.adk.agents import BaseAgent
    from google.adk.events import Event, EventActions
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types

    from codas.agents import callbacks, runners

    # 1. Share-A clinical extractor SQL isolation & execute safety guard
    ext_path = Path(__file__).resolve().parents[1] / "scripts" / "aou" / "extract_share_a_clinical_full.py"
    spec_e = importlib.util.spec_from_file_location("extract_share_a_clinical_full", ext_path)
    assert spec_e and spec_e.loader
    ext_mod = importlib.util.module_from_spec(spec_e)
    spec_e.loader.exec_module(ext_mod)
    qs = ext_mod.build_share_a_queries("proj.cdr")
    assert len(qs) == 6
    for qname, qspec in qs.items():
        assert "1000) >= 500" in qspec["sql"], f"{qname} missing Share-A predicate"

    # 2. Dual Gate M: PASS_STATE_CHANGE allowed in _check_gate_m_before_clinical_tool
    st_dual: dict[str, Any] = {
        "enforce_gate_m_allowlist": True,
        "allowed_clinical_features": ["state_feat"],
        "measurement_receipts": {
            "state_feat": {"status": "PASS_STATE_CHANGE", "gate_m_mode": "STATE_CHANGE", "null_tested": True},
        },
    }
    assert tools._check_gate_m_before_clinical_tool(st_dual, "state_feat") is None
    assert tools._check_gate_m_before_clinical_tool(st_dual, "blocked_feat") is not None

    # 3. Callbacks: Gate M block classified as EXPECTED_REJECTION + actionable recovery hint
    cls_gm = callbacks.classify_tool_error("run_incumbent_benchmark", "Gate M BLOCKED before outcome computation: foo")
    assert cls_gm == callbacks.ToolFailureType.EXPECTED_REJECTION
    hint_gm = callbacks._build_recovery_hint(
        "run_incumbent_benchmark", "Gate M BLOCKED before outcome computation",
        {"allowed_clinical_features": ["feat_a", "feat_b"]},
    )
    assert hint_gm and "feat_a" in hint_gm and "Do NOT retry" in hint_gm

    # 4. ParallelStateMerger lossless union of synthesized_phenotypes + allowed_clinical_features + measurement_receipts
    class _SynBranch(BaseAgent):
        col_name: str
        async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
            syn = list(ctx.session.state.get("synthesized_phenotypes") or []) + [{"column": self.col_name, "panel": "sleep"}]
            alw = list(ctx.session.state.get("allowed_clinical_features") or []) + [self.col_name]
            rec = dict(ctx.session.state.get("measurement_receipts") or {})
            rec[self.col_name] = {"status": "PASS_STATIC_RELIABILITY", "null_tested": False}
            yield Event(
                author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                content=types.Content(role="model", parts=[types.Part(text="ok")]),
                actions=EventActions(state_delta={
                    "synthesized_phenotypes": syn,
                    "allowed_clinical_features": alw,
                    "measurement_receipts": rec,
                    "dataset_columns": list(ctx.session.state.get("dataset_columns") or []) + [self.col_name],
                }),
            )

    async def _run_merger() -> dict[str, Any]:
        svc = InMemorySessionService()
        m = runners.ParallelStateMerger(
            name="m",
            sub_agents=[_SynBranch(name="b1", col_name="syn_one"), _SynBranch(name="b2", col_name="syn_two")],
        )
        r = Runner(app_name="t", agent=m, session_service=svc)
        sess = await svc.create_session(app_name="t", user_id="u", state={
            "synthesized_phenotypes": [], "allowed_clinical_features": ["base_f"],
            "measurement_receipts": {}, "dataset_columns": ["base_f"],
        })
        async for _ in r.run_async(user_id="u", session_id=sess.id, new_message=types.Content(role="user", parts=[types.Part(text="go")])):
            pass
        return dict((await svc.get_session(app_name="t", user_id="u", session_id=sess.id)).state)

    merged_st = asyncio.run(_run_merger())
    assert {s["column"] for s in merged_st["synthesized_phenotypes"]} == {"syn_one", "syn_two"}
    assert set(merged_st["allowed_clinical_features"]) == {"base_f", "syn_one", "syn_two"}
    assert set(merged_st["measurement_receipts"].keys()) == {"syn_one", "syn_two"}

    # 5. CandidateDebate auto-concedes BLOCKED_GATE_M candidates with 0 LLM calls
    debate_calls: list[str] = []

    class _NoCall(BaseAgent):
        async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
            debate_calls.append(self.name)
            yield Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                        content=types.Content(role="model", parts=[types.Part(text="should_not_run")]))

    async def _run_debate_block() -> dict[str, Any]:
        svc = InMemorySessionService()
        cd = runners.CandidateDebate(name="cd", sub_agents=[_NoCall(name="critic")])
        r = Runner(app_name="t", agent=cd, session_service=svc)
        sess = await svc.create_session(app_name="t", user_id="u", state={
            "enforce_gate_m_allowlist": True,
            "allowed_clinical_features": ["good_feat"],
            "latest_report": {"candidates": [{"feature": "bad_ratio_feat", "verdict": "validated", "p": 0.001}]},
        })
        async for _ in r.run_async(user_id="u", session_id=sess.id, new_message=types.Content(role="user", parts=[types.Part(text="go")])):
            pass
        return dict((await svc.get_session(app_name="t", user_id="u", session_id=sess.id)).state)

    db_st = asyncio.run(_run_debate_block())
    assert debate_calls == []
    assert db_st["candidate_debates"][0]["verdict"] == "concede"
    assert db_st["candidate_debates"][0]["evidence"] == "BLOCKED_GATE_M"

    # 6. EDAQualityGate + MacroPivotGate (real ADK runner)
    pivot_runs = {"phase_a": 0}

    class _FakePhaseA(BaseAgent):
        async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
            pivot_runs["phase_a"] += 1
            feat = "f_cycle1" if pivot_runs["phase_a"] == 1 else "f_cycle2"
            yield Event(
                author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                content=types.Content(role="model", parts=[types.Part(text="phase_a")]),
                actions=EventActions(state_delta={
                    "a_priori_hypotheses": [{"feature": feat}],
                    "hypothesis_gate_status": "CLEARED",
                }),
            )

    class _FakePhaseB(BaseAgent):
        async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
            val_cnt = 0 if pivot_runs["phase_a"] == 1 else 1
            yield Event(
                author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                content=types.Content(role="model", parts=[types.Part(text="phase_b")]),
                actions=EventActions(state_delta={"rounds": [{"round": 1, "validated_count": val_cnt}]}),
            )

    async def _run_gates() -> tuple[dict[str, Any], dict[str, Any]]:
        svc = InMemorySessionService()
        eg = runners.EDAQualityGate(name="eg", min_ok_eda=2, min_plots=1)
        r1 = Runner(app_name="t1", agent=eg, session_service=svc)
        s1 = await svc.create_session(app_name="t1", user_id="u", state={
            "deep_eda_ledger": [
                {"id": "EDA1", "name": "pca", "status": "ok", "plots": ["p1.png"], "metrics": {"pc1": 0.4}},
                {"id": "EDA2", "name": "wear", "status": "ok", "plots": [], "metrics": {"r": 0.1}},
            ]
        })
        async for _ in r1.run_async(user_id="u", session_id=s1.id, new_message=types.Content(role="user", parts=[types.Part(text="go")])):
            pass
        st_eg = dict((await svc.get_session(app_name="t1", user_id="u", session_id=s1.id)).state)

        mp = runners.MacroPivotGate(name="mp", max_pivots=1, sub_agents=[_FakePhaseA(name="pa"), _FakePhaseB(name="pb")])
        r2 = Runner(app_name="t2", agent=mp, session_service=svc)
        s2 = await svc.create_session(app_name="t2", user_id="u", state={})
        async for _ in r2.run_async(user_id="u", session_id=s2.id, new_message=types.Content(role="user", parts=[types.Part(text="go")])):
            pass
        st_mp = dict((await svc.get_session(app_name="t2", user_id="u", session_id=s2.id)).state)
        return st_eg, st_mp

    st_eg, st_mp = asyncio.run(_run_gates())
    assert st_eg["eda_quality_rubric"]["status"] == "PASS"
    assert "p1.png" in st_eg["eda_visual_plot_digest"]
    assert pivot_runs["phase_a"] == 2
    assert st_mp["macro_pivot_triggered"] is True
    assert st_mp["negative_result_memory"][0]["falsified_features"] == ["f_cycle1"]

    # 7. Biomarker Specialist Tools (Negative Control, Counterfactual Falsification, Mixed-Omics Guard, Playbook)
    rng = np.random.default_rng(99)
    n_b = 200
    conf_v = rng.normal(0, 1, n_b)
    clean_x = rng.normal(0, 1, n_b)
    neg_ctrl_indep = rng.binomial(1, 0.2, n_b).astype(float)
    neg_ctrl_spurious = (clean_x + rng.normal(0, 0.5, n_b) > 0).astype(float)
    df_b = pd.DataFrame({
        "clean_x": clean_x,
        "wear_valid_days": rng.integers(50, 112, n_b).astype(float),
        "conf": conf_v,
        "neg_indep": neg_ctrl_indep,
        "neg_spurious": neg_ctrl_spurious,
        "followup_days": rng.uniform(60, 1000, n_b),
        "incident_htn": rng.binomial(1, 0.2, n_b),
    })
    csv_b = tmp_path / "bio.csv"
    df_b.to_csv(csv_b, index=False)
    fake_manifest = tmp_path / "vwb-aou-datasets-controlled" / "manifest.tsv"
    fake_manifest.parent.mkdir(parents=True)
    fake_manifest.write_text("research_id\tval\n1\t0.1\n", encoding="utf-8")

    st_b: dict[str, Any] = {
        "csv_path": str(csv_b),
        "target_column": "incident_htn",
        "survival_time_column": "followup_days",
        "confounder_columns": ["conf"],
        "availability_columns": ["wear_valid_days"],
        "omics_store_path": str(fake_manifest),
        "tool_error_telemetry": {"by_type": {"INVALID_ARGUMENT": 3, "MISSING_COLUMN": 2}},
        "dataset_columns": list(df_b.columns),
    }
    ctx_b = SimpleNamespace(agent_name="critic_agent", state=st_b)
    nc_pass = tools.run_negative_control_audit("clean_x", "neg_indep", ctx_b)
    assert nc_pass["specificity_verdict"] == "SPECIFICITY_PASS"
    nc_fail = tools.run_negative_control_audit("clean_x", "neg_spurious", ctx_b)
    assert nc_fail["specificity_verdict"] == "SPECIFICITY_FAIL_CONFOUNDED"
    cf_res = tools.run_counterfactual_falsification("clean_x", ctx_b)
    assert cf_res["counterfactual_verdict"] == "PASS_COUNTERFACTUAL"
    om_blk = tools.run_multiomics_triangulation("clean_x", ctx_b)
    assert om_blk["status"] == "BLOCKED" and "BLOCKED_MIXED_SHARE_OMICS" in om_blk["reason"]
    les_res = tools.record_lessons(json.dumps([{"lesson": "wear_valid_days is adherence", "about": ["wear_valid_days"], "evidence": "ANL-1"}]), ctx_b)
    assert les_res["execution_repair_playbook_count"] >= 3
    assert any("allowed_clinical_features" in x for x in st_b["execution_repair_playbook"])

    # 8. Wide -> Deep Cryptographic Bridge (valid pass + tampered SHA block)
    pilot_path = Path(__file__).resolve().parents[1] / "scripts" / "aou" / "run_live_e2e_share_a_pilot.py"
    spec_p = importlib.util.spec_from_file_location("run_live_e2e_share_a_pilot", pilot_path)
    assert spec_p and spec_p.loader
    pilot_mod = importlib.util.module_from_spec(spec_p)
    spec_p.loader.exec_module(pilot_mod)

    bdir = tmp_path / "prosp_batch"
    bdir.mkdir()
    lock_base = {"schema_version": "codas_prospective_locked_hypotheses_v1", "locked_before_data_access": True, "hypotheses": [{"id": "prosp_x"}]}
    sha_lock = hashlib.sha256(json.dumps(lock_base, indent=2, sort_keys=True).encode("utf-8")).hexdigest()
    (bdir / "prospective_locked_hypotheses.json").write_text(json.dumps({**lock_base, "lock_sha256": sha_lock}, indent=2), encoding="utf-8")
    (bdir / "prospective_falsification_results.json").write_text(json.dumps({
        "lock_sha256": sha_lock, "outcome_blind": True, "dx_parquet_read": False,
        "results": {
            "prosp_x": {"status": "PASS_PROSPECTIVE_MEASUREMENT", "split_type": "day_point", "split_half_sb_min": 0.91, "null_tested": False, "null_test_status": "NOT_APPLICABLE_STATIC_POINT_SUMMARY", "max_observation_bias_rho": 0.1, "n_el": 1500},
            "prosp_fail": {"status": "FAIL_NULL_ARTIFACT", "null_tested": True},
        },
    }, indent=2), encoding="utf-8")
    br = pilot_mod.load_prospective_wide_bridge(bdir, {"prosp_x", "other_col"})
    assert br["passing_materialized"] == ["prosp_x"]
    assert br["receipts"]["prosp_x"]["null_tested"] is False
    # Tamper test: mutating lock_sha256 MUST fail closed
    (bdir / "prospective_falsification_results.json").write_text(json.dumps({"lock_sha256": "deadbeef", "outcome_blind": True, "dx_parquet_read": False, "results": {}}), encoding="utf-8")
    try:
        pilot_mod.load_prospective_wide_bridge(bdir, {"prosp_x"})
        raise AssertionError("Tampered prospective batch should have raised RuntimeError")
    except RuntimeError as exc:
        assert "lock_sha256 mismatch" in str(exc)


def test_v105_pre_e2e_foundation_proof(tmp_path: Path) -> None:
    """Strict adversarial proof of all 5 pre-E2E foundation upgrades:
    1. Prompt state-key wiring (PHASE_A_CONTEXT, PHASE_BC_CONTEXT, PHASE_DEF_CONTEXT)
    2. Hard memory context budget ceiling under 15-round / 120k-char stress + priority preservation
    3. Live SupervisorMonitor bottleneck detection + immediate in-round execution_repair_playbook
    4. Vision Plot Inspector PNG integrity (real vs corrupt) + vision findings injection into EDAQualityGate
    5. Biomarker pharmacology sensitivity (DRUG_NAIVE_CONFIRMED vs CONFOUNDED_BY_MEDICATION) + pathway guard
    """
    import asyncio
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types

    from codas.agents import memory as mem_mod, prompts, runners
    from codas.core import vision_inspector

    # 1. Prompt state-key wiring verification
    for key_tok in (
        "{allowed_clinical_features?}",
        "{eda_visual_plot_digest?}",
        "{macro_pivot_directive?}",
        "{negative_result_memory?}",
        "{execution_repair_playbook?}",
        "{prospective_wide_handoff?}",
    ):
        assert key_tok in prompts.PHASE_A_CONTEXT, f"Missing {key_tok} in PHASE_A_CONTEXT"
    for key_tok in (
        "{allowed_clinical_features?}",
        "{execution_repair_playbook?}",
        "{negative_result_memory?}",
    ):
        assert key_tok in prompts.PHASE_BC_CONTEXT, f"Missing {key_tok} in PHASE_BC_CONTEXT"
    assert "{allowed_clinical_features?}" in prompts.PHASE_DEF_CONTEXT
    assert "{execution_repair_playbook?}" in prompts.PHASE_DEF_CONTEXT

    # 2. Hard memory context budget stress test (>120k raw chars -> pruned <=60,000 while keeping OPEN high conflict)
    bloated_state: dict[str, Any] = {
        "rounds": [{"round": r, "validated_count": 2, "ml_metric_name": "auc", "ml_metric_value": 0.61, "methods_run": ["cox"]} for r in range(1, 16)],
        "deep_eda_ledger": [
            {"id": f"EDA{k}", "agent": "eda_geom", "name": f"check_{k}", "status": "ok", "question": "q", "metrics": {"blob": "x" * 1200}}
            for k in range(1, 45)
        ],
        "collaboration_board": "HEADER\n" + "\n".join(f"M{k}: routine filler note " + ("z" * 400) for k in range(1, 120)) + "\nOPEN HIGH CONFLICT C99: must survive pruning!",
        "evidence_board": "EVIDENCE_HEADER\n" + "\n".join(f"ANL-{k:04d}: " + ("y" * 400) for k in range(1, 120)),
        "hypothesis_board": "HYP_HEADER\n" + "\n".join(f"H{k}: " + ("w" * 200) for k in range(1, 60)),
        "literature_synthesis": "LIT_HEADER\n" + ("L" * 15000),
    }
    comp = mem_mod.compact_session_memory(bloated_state)
    stats = comp["memory_stats"]
    assert stats["raw_context_chars"] > 100000
    assert stats["budget_enforced"] is True
    assert stats["approx_context_chars"] <= stats["max_context_chars"]
    assert "OPEN HIGH CONFLICT C99" in comp["collaboration_board"]

    # 3. Live SupervisorMonitor bottleneck & in-round execution_repair_playbook
    async def _run_sup_bottleneck() -> dict[str, Any]:
        svc = InMemorySessionService()
        mon = runners.SupervisorMonitor(name="sup")
        r = Runner(app_name="t_sup", agent=mon, session_service=svc)
        sess = await svc.create_session(app_name="t_sup", user_id="u", state={
            "rounds": [{"round": 1}],
            "tool_event_ledger": [
                {"event_id": "e1", "agent": "critic_agent", "tool": "run_codeact_analysis", "disposition": "GENUINE_FAILURE"},
                {"event_id": "e2", "agent": "critic_agent", "tool": "run_codeact_analysis", "disposition": "GENUINE_FAILURE"},
                {"event_id": "e3", "agent": "critic_agent", "tool": "run_codeact_analysis", "disposition": "GENUINE_FAILURE"},
                {"event_id": "e4", "agent": "critic_agent", "tool": "run_subgroup_analysis", "disposition": "OK"},
            ],
            "tool_error_telemetry": {
                "by_tool": {"run_codeact_analysis": 3},
                "by_type": {"INVALID_ARGUMENT": 2, "MISSING_COLUMN": 2},
            },
        })
        async for _ in r.run_async(user_id="u", session_id=sess.id, new_message=types.Content(role="user", parts=[types.Part(text="go")])):
            pass
        return dict((await svc.get_session(app_name="t_sup", user_id="u", session_id=sess.id)).state)

    sup_st = asyncio.run(_run_sup_bottleneck())
    assert any("agent=critic_agent" in a for a in sup_st["bottleneck_alerts"])
    assert any("tool=run_codeact_analysis" in a for a in sup_st["bottleneck_alerts"])
    assert "[BOTTLENECK / REPEATED-ERROR ALERT]" in sup_st["supervisor_directive"]
    assert len(sup_st["execution_repair_playbook"]) >= 2

    # 4. Vision Plot Inspector: real PNG vs corrupt PNG + injected vision analysis
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    good_png = tmp_path / "good_plot.png"
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.scatter([1, 2, 3, 4, 5], [2, 4, 1, 5, 3])
    ax.set_title("Test Bimodality Plot")
    fig.savefig(good_png, dpi=100)
    plt.close(fig)
    bad_png = tmp_path / "bad_plot.png"
    bad_png.write_bytes(b"not_a_png")

    assert vision_inspector.check_png_integrity(good_png)["ok"] is True
    assert vision_inspector.check_png_integrity(bad_png)["ok"] is False
    v_out = vision_inspector.inspect_plot_with_vision(
        good_png,
        context_note="test",
        vision_fn=lambda b, nm, ctx: {"summary": "Clear bimodal cluster observed.", "visual_patterns": ["bimodal"]},
    )
    assert v_out["vision_used"] is True
    assert "bimodal" in v_out["visual_summary"].lower()

    # 5. Biomarker Pharmacology Sensitivity (DRUG_NAIVE_CONFIRMED vs CONFOUNDED_BY_MEDICATION) + pathway guard
    rng = np.random.default_rng(2026)
    n_p = 400
    med = rng.binomial(1, 0.45, n_p)
    conf = rng.normal(0, 1, n_p)
    feat_true = rng.normal(0, 1, n_p)
    feat_conf = rng.normal(0, 1, n_p)
    # Continuous outcome: feat_true drives y everywhere; feat_conf ONLY drives y when med==1!
    y_cont = 0.65 * feat_true + np.where(med == 1, 0.80 * feat_conf, 0.0) + 0.3 * conf + rng.normal(0, 0.6, n_p)
    df_med = pd.DataFrame({
        "feat_true": feat_true,
        "feat_conf": feat_conf,
        "med_beta_blocker": med.astype(float),
        "age": conf,
        "delta_hba1c": y_cont,
    })
    csv_med = tmp_path / "med_sens.csv"
    df_med.to_csv(csv_med, index=False)
    ctx_m = SimpleNamespace(agent_name="critic_agent", state={
        "csv_path": str(csv_med),
        "target_column": "delta_hba1c",
        "confounder_columns": ["age"],
        "allow_literature": False,
    })
    r_true = tools.run_drug_naive_sensitivity("feat_true", "med_beta_blocker", ctx_m)
    assert r_true["medication_verdict"] == "DRUG_NAIVE_CONFIRMED", r_true
    r_conf = tools.run_drug_naive_sensitivity("feat_conf", "med_beta_blocker", ctx_m)
    assert r_conf["medication_verdict"] == "CONFOUNDED_BY_MEDICATION", r_conf
    r_pw = tools.query_pathway_knowledge("autonomic nervous system", ctx_m)
    assert r_pw["status"] == "BLOCKED"













