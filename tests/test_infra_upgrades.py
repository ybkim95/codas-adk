"""Comprehensive tests for the infrastructure v4 upgrades:

1. Vectorised phenotype DSL exactness across all 12 summaries + scale speed benchmark.
2. Parquet daystore round-trip and fallback compatibility.
3. Survival-native ML (cox_ridge, IPCW gradient_boosting/random_forest, survival nonlinear_model) on a
   follow-up-confounded survival cohort where binary event correlation has the wrong sign.
4. LORD++ alpha protection: debate ``concede`` drops exploratory candidates into ``debated_out``, Cox
   ranking replaces binary |rho| ranking on survival outcomes, and concurrent ledger locking stays exact.
5. Phase A ``HypothesisGate`` + ``withdraw_hypothesis`` (zero LLM cost when clean, triggers on critical
   flaws, never triggers on low novelty alone, and refuses withdrawal after discovery opens).
6. Parallel ``CandidateDebate`` isolation and deterministic merging.
7. ``GroundingGuardedReviser`` automated numeric & citation verification-repair loop.
8. Vertex AI Flex auto-fallback (400 unsupported cached in NO_FLEX_MODELS, 429 standard fallback) +
   cached/Flex/search cost accounting + ``BudgetExceededError`` spending circuit breaker.
9. ``propose_feature`` non-physiological ratio guardrails + modular AoU wearable domain skill.
"""

from __future__ import annotations

import asyncio
import json
import math
import threading
import time
from types import SimpleNamespace
from typing import Any, AsyncGenerator

import numpy as np
import pandas as pd
import pytest
from google.adk.agents import LlmAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.adk.sessions import InMemorySessionService, Session
from google.genai import types
from google.genai.errors import ClientError

from codas.agents import agent as agent_module
from codas.agents import runners, tools
from codas.aou import confirm as confirm_mod
from codas.aou import daystore, execution, ledger, skills
from codas.aou.cohort import CohortSpec
from codas.core import analyses, methods, model_tiers, phenotype_dsl as dsl


def _inv_ctx(agent: Any, session: Session) -> InvocationContext:
    return InvocationContext(
        session_service=InMemorySessionService(),
        invocation_id="inv",
        agent=agent,
        session=session,
    )


# --- 1. Vectorised phenotype DSL exactness + speed ----------------------------------------------

def test_vectorised_phenotype_dsl_new_summaries_and_speed():
    rng = np.random.default_rng(42)
    n_people, n_days = 2000, 60
    rows = np.repeat(np.arange(n_people), n_days)
    days = np.tile(np.arange(-n_days, 0), n_people)
    weekdays = ((days + n_days) % 7) + 1
    sig = rng.normal(70.0, 5.0, size=n_people * n_days)
    other = rng.normal(400.0, 40.0, size=n_people * n_days)
    df = pd.DataFrame({"row": rows, "day": days, "weekday": weekdays, "rhr": sig, "sleep": other})

    started = time.monotonic()
    for spec in (
        {"name": "mean_rhr", "signal": "rhr", "summary": "mean", "min_days": 14},
        {"name": "iq", "signal": "rhr", "summary": "iqr", "min_days": 14},
        {"name": "lo", "signal": "rhr", "summary": "p10", "min_days": 14},
        {"name": "hi", "signal": "rhr", "summary": "p90", "min_days": 14},
        {"name": "rm", "signal": "rhr", "summary": "rmssd", "min_days": 14},
        {"name": "tr", "signal": "rhr", "summary": "slope_per_30d", "min_days": 14},
        {"name": "cp", "signal": "rhr", "summary": "coupling", "couple": {"with": "sleep", "lag": 1}, "min_days": 14},
    ):
        res = dsl.compute(df, spec)
        assert len(res) == n_people and res.notna().all()
    elapsed = time.monotonic() - started
    assert elapsed < 10.0, f"7 summaries on 120k rows took {elapsed:.2f}s"

    # Hand-check iqr, p10, p90, rmssd on person 0.
    p0 = df[df["row"] == 0]["rhr"].to_numpy()
    assert dsl.compute(df, {"name": "iq", "signal": "rhr", "summary": "iqr", "min_days": 10}).loc[0] == pytest.approx(
        np.quantile(p0, 0.75) - np.quantile(p0, 0.25)
    )
    assert dsl.compute(df, {"name": "lo", "signal": "rhr", "summary": "p10", "min_days": 10}).loc[0] == pytest.approx(
        np.quantile(p0, 0.10)
    )
    assert dsl.compute(df, {"name": "hi", "signal": "rhr", "summary": "p90", "min_days": 10}).loc[0] == pytest.approx(
        np.quantile(p0, 0.90)
    )
    assert dsl.compute(df, {"name": "rm", "signal": "rhr", "summary": "rmssd", "min_days": 10}).loc[0] == pytest.approx(
        math.sqrt(float(np.mean(np.diff(p0) ** 2)))
    )


# --- 2. Parquet daystore round-trip -------------------------------------------------------------

def test_daystore_parquet_round_trip(tmp_path):
    days = pd.DataFrame({
        "person_id": [10] * 10 + [20] * 10,
        "day": list(range(-10, 0)) * 2,
        "weekday": [(d % 7) + 1 for d in range(10)] * 2,
        "act_steps": np.linspace(4000, 9000, 20),
    })
    csv = tmp_path / "cohort.csv"
    pd.DataFrame({"y": [1.0]}).to_csv(csv, index=False)
    daystore.split(days, pd.Series([10]), pd.Series([20]), csv)
    disc_path = daystore.days_path(csv)
    assert daystore.parquet_path(disc_path).exists()
    loaded = daystore.read_days(disc_path)
    assert list(loaded.columns) == ["row", "day", "weekday", "act_steps"]
    assert len(loaded) == 10 and np.allclose(loaded["act_steps"], np.linspace(4000, 9000, 20)[:10])


# --- 3. Survival-native ML (cox_ridge, IPCW boosting/RF, survival nonlinear_model) --------------

def _followup_confounded_survival(n: int = 2500, seed: int = 13) -> pd.DataFrame:
    """``x`` strongly reduces hazard (HR ~ 0.55) while lengthening censoring time so naive binary
    event-flag correlation is distorted; ``age`` raises hazard; ``noise`` is independent."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    age = rng.normal(size=n)
    noise = rng.normal(size=n)
    t_event = rng.exponential(1.0 / (0.35 * np.exp(-0.6 * x + 0.35 * age)))
    t_censor = np.minimum(rng.uniform(0.3, 1.4, n) * np.exp(0.9 * x), 5.0)
    return pd.DataFrame({
        "x": x, "age": age, "noise": noise,
        "followup_days": np.ceil(np.minimum(t_event, t_censor) * 365.0),
        "event": (t_event <= t_censor).astype(float),
    })


def test_survival_ml_methods_use_c_index_and_recover_true_signal():
    df = _followup_confounded_survival()
    assert "cox_ridge" in methods.available(survival=True)["ml"]
    assert "cox_ridge" not in methods.available(survival=False)["ml"]
    assert methods.next_methods([], [], survival=True)[1]["method"] == "cox_ridge"

    for name, floor in (("cox_ridge", 0.62), ("gradient_boosting", 0.59)):
        out = methods.run(name, df, ["x", "noise"], "event", confounders=["age"], time="followup_days", resamples=30)
        assert "error" not in out, out
        assert out["metric"] == "c_index"
        assert out["value"] > floor, (name, out["value"])
        assert out["null_p"] <= 0.10, (name, out["null_p"])
        assert out["importance"][0]["feature"] in ("x", "age")

    nl = analyses.nonlinear_model(df, ["x", "noise"], "event", confounders=["age"], time="followup_days")
    assert nl["metric"] == "c_index" and nl["linear"] > 0.62 and nl["nonlinear"] > 0.60 and nl["ipcw"] is True


# --- 4. LORD++ alpha protection, Cox ranking, and concurrent ledger lock ------------------------

def test_preregister_excludes_conceded_exploratory_and_ranks_by_cox(tmp_path):
    state = {
        "target_column": "y", "confounder_columns": ["age"], "excluded_columns": [],
        "latest_report": {"candidates": [
            # Higher binary |rho|, tiny Cox HR -> should rank below strong Cox feature.
            {"feature": "weak_cox", "rho": 0.40, "q_value": 0.001, "verdict": "validated", "components": ["weak_cox"],
             "screen": {"measure": "hazard ratio per SD (Cox)", "effect": 1.05}},
            {"feature": "strong_cox", "rho": 0.12, "q_value": 0.001, "verdict": "validated", "components": ["strong_cox"],
             "screen": {"measure": "hazard ratio per SD (Cox)", "effect": 1.65}},
            {"feature": "spurious_one", "rho": 0.50, "q_value": 0.001, "verdict": "validated", "components": ["spurious_one"],
             "screen": {"measure": "hazard ratio per SD (Cox)", "effect": 1.90}},
        ]},
        "candidate_debates": [
            {"feature": "spurious_one", "verdict": "concede", "reason": "confounded by wear", "evidence": "subgroup"},
            {"feature": "strong_cox", "verdict": "keep", "reason": "holds", "evidence": "survival_screen"},
        ],
        "a_priori_hypotheses": [
            {"feature": "apriori_x", "direction": 1, "knownness": "unexplored", "construct": "c", "citation": ""},
        ],
    }
    prereg = confirm_mod.preregister(state, tmp_path, "surv", survival_time="followup_days", max_exploratory=5)
    feats = [h["feature"] for h in prereg["hypotheses"]]
    assert feats == ["apriori_x", "strong_cox", "weak_cox"]
    assert [d["feature"] for d in prereg["debated_out"]] == ["spurious_one"]


def test_ledger_lock_serializes_concurrent_confirmations(tmp_path):
    rng = np.random.default_rng(9)
    n = 600
    holdout = pd.DataFrame({f"f{i}": rng.normal(size=n) for i in range(6)})
    holdout["y"] = 0.4 * holdout["f0"] + rng.normal(size=n)
    hcsv = tmp_path / "h.holdout.csv"
    holdout.to_csv(hcsv, index=False)

    errors: list[Exception] = []

    def worker(idx: int) -> None:
        try:
            st = {"target_column": "y", "confounder_columns": [], "excluded_columns": [],
                  "latest_report": {"candidates": [{"feature": f"f{idx}", "rho": 0.2, "q_value": 0.01,
                                                    "verdict": "validated", "components": [f"f{idx}"]}]}}
            pr = confirm_mod.preregister(st, tmp_path, f"run_{idx}",
                                         outcome={"kind": "measurement", "concept_ids": [100 + idx]})
            confirm_mod.confirm(pr, hcsv, tmp_path, ledger_key="shared_key")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    entries = ledger.load(tmp_path, "shared_key")
    assert len(entries) == 6
    assert sorted(e["order"] for e in entries) == [1, 2, 3, 4, 5, 6]


# --- 5. HypothesisGate + withdraw_hypothesis ----------------------------------------------------

def test_hypothesis_gate_skips_clean_and_triggers_on_critical_flaw():
    calls: list[str] = []

    class _DummyReviser(runners.BaseAgent):
        async def _run_async_impl(self, ctx):
            calls.append("revised")
            yield runners.Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                                content=types.Content(role="model", parts=[types.Part(text="done")]))

    gate = runners.HypothesisGate(name="hypothesis_gate", sub_agents=[_DummyReviser(name="rev")])

    def _run(reviews):
        hyps = [{"feature": r["feature"], "declared_knownness": "established"} for r in reviews]
        session = Session(id="s", app_name="a", user_id="u", state={"a_priori_hypotheses": hyps, "hypothesis_review": reviews})
        ctx = _inv_ctx(gate, session)

        async def drain():
            return [e async for e in gate._run_async_impl(ctx)]

        return asyncio.run(drain())

    # Low novelty alone (established reference control) MUST NOT trigger revision.
    _run([{"feature": "steps", "tournament_rank": 1, "scores": {"specificity": 4, "falsifiability": 4, "plausibility": 5,
                                          "novelty": 1, "testability": 5, "artefact_risk": 4}}])
    assert calls == []

    # Critical artefact_risk <= 2 triggers revision (up to CODAS_HYP_MAX_REVISIONS=2 passes when dummy doesn't clear).
    _run([{"feature": "bad", "tournament_rank": 1, "scores": {"specificity": 4, "falsifiability": 4, "plausibility": 4,
                                        "novelty": 4, "testability": 4, "artefact_risk": 2}}])
    assert len(calls) >= 1 and set(calls) == {"revised"}


def test_withdraw_hypothesis_respects_registration_barrier():
    ctx = SimpleNamespace(state={"a_priori_hypotheses": [{"feature": "a"}, {"feature": "b"}]})
    out = tools.withdraw_hypothesis("a", "severe wear artefact", ctx)
    assert out["remaining"] == ["b"] and ctx.state["withdrawn_hypotheses"][0]["feature"] == "a"
    ctx.state["rounds"] = [{"round": 0}]
    refused = tools.withdraw_hypothesis("b", "late change", ctx)
    assert "error" in refused and [h["feature"] for h in ctx.state["a_priori_hypotheses"]] == ["b"]


# --- 6. Parallel CandidateDebate isolation ------------------------------------------------------

def test_parallel_candidate_debate_isolates_state_and_merges_cleanly():
    active = 0
    max_concurrent = 0

    class _MockCritic(runners.BaseAgent):
        async def _run_async_impl(self, ctx):
            nonlocal active, max_concurrent
            active += 1
            max_concurrent = max(max_concurrent, active)
            await asyncio.sleep(0.05)
            feat = ctx.session.state["debate_candidate"]["feature"]
            active -= 1
            yield runners.Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                                content=types.Content(role="model", parts=[types.Part(text=f"critique:{feat}")]),
                                actions=runners.EventActions(state_delta={"candidate_critique": f"critique:{feat}"}))

    class _MockDefender(runners.BaseAgent):
        async def _run_async_impl(self, ctx):
            feat = ctx.session.state["debate_candidate"]["feature"]
            seen_critique = ctx.session.state.get("candidate_critique")
            assert seen_critique == f"critique:{feat}", (feat, seen_critique)
            verdict = "concede" if feat == "f2" else "keep"
            yield runners.Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                                content=types.Content(role="model", parts=[types.Part(text=f"defense:{feat}")]),
                                actions=runners.EventActions(state_delta={
                                    "candidate_defense": f"defense:{feat}",
                                    "debate_verdict": {"feature": feat, "verdict": verdict,
                                                       "reason": f"r:{feat}", "evidence": "e"},
                                }))

    debate = runners.CandidateDebate(name="candidate_debate",
                                     sub_agents=[_MockCritic(name="c"), _MockDefender(name="d")])
    state = {
        "rounds": [{"round": 0, "passing_candidates": []}],
        "latest_report": {"candidates": [
            {"feature": f"f{i}", "rho": 0.4 - 0.05 * i, "q_value": 0.001, "verdict": "validated"} for i in range(3)
        ]},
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
    assert max_concurrent >= 2, "debates should execute concurrently"
    by_feat = {d["feature"]: d for d in deltas["candidate_debates"]}
    assert [d["feature"] for d in deltas["candidate_debates"]] == ["f0", "f1", "f2"]
    assert by_feat["f2"]["verdict"] == "concede" and by_feat["f0"]["critique"] == "critique:f0"


# --- 7. GroundingGuardedReviser repair loop -----------------------------------------------------

def test_grounding_guarded_reviser_repairs_ungrounded_numbers_and_citations():
    pass_no = 0

    class _MockReviser(runners.BaseAgent):
        async def _run_async_impl(self, ctx):
            nonlocal pass_no
            pass_no += 1
            if pass_no == 1:
                text = "We found AUC = 0.99 and cite [PMID:99999999]."
            else:
                fb = ctx.session.state.get("grounding_repair_feedback", "")
                assert "0.99" in fb and "PMID:99999999" in fb
                text = "We found Spearman rho = 0.42 in the cohort [PMID:12345678]."
            yield runners.Event(author=self.name, invocation_id=ctx.invocation_id, branch=ctx.branch,
                                content=types.Content(role="model", parts=[types.Part(text=text)]),
                                actions=runners.EventActions(state_delta={"report": text}))

    guarded = runners.GroundingGuardedReviser(name="report_reviser", sub_agents=[_MockReviser(name="rev")],
                                              max_repairs=2)
    session = Session(id="s", app_name="a", user_id="u", state={
        "fact_sheet": {"rows": 400, "ml_metric_value": 0.55},
        "latest_report": {"candidates": [{"rho": 0.42, "q_value": 0.001, "n": 400}]},
        "literature_store": {"PMID:12345678": {"key": "PMID:12345678", "title": "Real"}},
        "report": "draft",
    })
    ctx = _inv_ctx(guarded, session)

    async def run():
        async for _ in guarded._run_async_impl(ctx):
            pass

    asyncio.run(run())
    assert pass_no == 2
    assert "0.99" not in session.state["report"] and "Numeric verification" not in session.state["report"]
    assert session.state["grounding_issues"]["ungrounded"] == []
    assert session.state["grounding_issues"]["unverified_citations"] == []


# --- 8. Vertex AI Flex auto-fallback, cached/Flex pricing & BudgetExceededError -----------------

def test_flex_auto_fallback_caches_unsupported_models_and_falls_back_on_429(monkeypatch):
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "TRUE")
    monkeypatch.setenv("CODAS_VERTEX_FLEX", "1")
    model_tiers.NO_FLEX_MODELS.clear()
    seen_headers: list[tuple[str, dict]] = []

    class _FlexFake(BaseLlm):
        mode: str = "no_flex"  # "no_flex" | "flex_429" | "flex_ok"

        async def generate_content_async(self, llm_request: LlmRequest, stream: bool = False
                                         ) -> AsyncGenerator[LlmResponse, None]:
            hdrs = dict(getattr(getattr(llm_request.config, "http_options", None), "headers", None) or {})
            seen_headers.append((self.model, hdrs))
            is_flex = hdrs.get("X-Vertex-AI-LLM-Shared-Request-Type") == "flex"
            if is_flex and self.mode == "no_flex":
                raise ClientError(400, {"error": {"code": 400, "message": f"Flex API is not supported for model: {self.model}."}})
            if is_flex and self.mode == "flex_429":
                raise ClientError(429, {"error": {"code": 429, "message": "Resource exhausted."}})
            yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text="ok")]))

    async def ask(llm):
        req = LlmRequest(model=llm.model, contents=[types.Content(role="user", parts=[types.Part(text="hi")])])
        return [r.content.parts[0].text async for r in llm.generate_content_async(req)]

    # 1. Model rejecting Flex with 400 is remembered and immediately retried on standard tier.
    llm1 = agent_module.FallbackLlm(model="gemini-4-neon", models=[_FlexFake(model="gemini-4-neon", mode="no_flex")])
    assert asyncio.run(ask(llm1)) == ["ok"]
    assert "gemini-4-neon" in model_tiers.NO_FLEX_MODELS
    assert asyncio.run(ask(llm1)) == ["ok"]
    # First call tried flex then standard (2); second call went straight to standard (1) -> total 3.
    assert len(seen_headers) == 3 and "X-Vertex-AI-LLM-Shared-Request-Type" not in seen_headers[-1][1]

    # 2. Model shedding Flex capacity (429) falls back to standard on the SAME model.
    seen_headers.clear()
    llm2 = agent_module.FallbackLlm(model="gemini-helium",
                                    models=[_FlexFake(model="gemini-helium", mode="flex_429")])
    assert asyncio.run(ask(llm2)) == ["ok"]
    assert len(seen_headers) == 2 and seen_headers[0][1].get("X-Vertex-AI-LLM-Shared-Request-Type") == "flex"
    assert "X-Vertex-AI-LLM-Shared-Request-Type" not in seen_headers[1][1]
    model_tiers.NO_FLEX_MODELS.clear()


def test_cached_and_flex_pricing_and_budget_circuit_breaker():
    # Cached input tokens bill at 5%; Flex bills at 50%.
    std = model_tiers.cost("gemini-4-neon", 1_000_000, 100_000)
    assert std == pytest.approx(3.0 + 1.5)
    cached = model_tiers.cost("gemini-4-neon", 1_000_000, 100_000, cached_tokens=800_000)
    assert cached == pytest.approx(0.2 * 3.0 + 0.8 * 3.0 * 0.05 + 1.5)
    flex = model_tiers.cost("gemini-4-neon", 1_000_000, 100_000, flex=True)
    assert flex == pytest.approx(0.5 * std)

    # BudgetExceededError propagates out of ExecutionPlugin.before_model_callback.
    plugin = execution.ExecutionPlugin(max_cost_usd=0.05)
    plugin.spent_usd = 0.06
    ctx = SimpleNamespace(invocation_id="i", agent_name="a", branch=None)
    with pytest.raises(execution.BudgetExceededError):
        asyncio.run(plugin.before_model_callback(callback_context=ctx, llm_request=None))

    # Execution tables recognise ON_DEMAND_FLEX and discount cost by 50%.
    snap = {"calls": [{"kind": "model", "agent": "a", "start": 0, "end": 1, "model": "gemini-4-neon",
                       "prompt": 1_000_000, "cached": 0, "output": 100_000, "thoughts": 0,
                       "total": 1_100_000, "traffic_type": "ON_DEMAND_FLEX"}], "reads": {}, "started": 0}
    tables = execution.execution_tables(snap)
    assert tables["totals"]["flex_calls"] == 1
    assert tables["totals"]["cost_usd"] == pytest.approx(2.25, abs=0.01)


# --- 9. propose_feature guardrails & modular AoU domain skill -----------------------------------

def test_propose_feature_blocks_self_availability_and_binary_denominator(tmp_path):
    csv = tmp_path / "d.csv"
    pd.DataFrame({"steps": np.linspace(1000, 9000, 40), "flag": [0, 1] * 20, "act_days": [150] * 40,
                  "y": np.linspace(0, 1, 40)}).to_csv(csv, index=False)
    ctx = SimpleNamespace(state={"csv_path": str(csv), "target_column": "y", "availability_columns": ["act_days"]})
    assert "identical" in tools.propose_feature("ratio", "steps", "steps", ctx)["error"]
    assert "act_days" in tools.propose_feature("ratio", "steps", "act_days", ctx)["error"]
    assert "binary indicator" in tools.propose_feature("ratio", "steps", "flag", ctx)["error"]


def test_aou_wearable_skill_adapts_to_spec():
    spec_path = tools.Path(__file__).resolve().parents[1] / "scripts" / "aou" / "hba1c_fitbit.example.json"
    spec = CohortSpec.from_json(spec_path)
    text = skills.aou_wearable_skill(spec, "HbA1c")
    assert "Beta-blockers" in text and "PPG" in text and "Quantitative lab-outcome" in text


# --- 10. OpenAlex fallback, concurrent define_phenotype lock & grounding thinking budget --------

def test_literature_openalex_fallback_when_europe_pmc_resets(monkeypatch):
    from codas.core import literature

    oa_work = {
        "id": "https://openalex.org/W1",
        "title": "Sleep reactivity and heart rate in prospective cohorts",
        "doi": "https://doi.org/10.1093/eurheartj/ehab368",
        "ids": {"pmid": "https://pubmed.ncbi.nlm.nih.gov/34447992", "doi": "https://doi.org/10.1093/eurheartj/ehab368"},
        "publication_year": 2021,
        "type": "article",
        "cited_by_count": 120,
        "primary_location": {"source": {"display_name": "European Heart Journal"}},
        "abstract_inverted_index": {
            "Short": [0], "sleep": [1], "raised": [2], "hazard": [3], "ratio": [4],
            "1.24": [5], "(95%": [6], "CI": [7], "1.10-1.40)": [8], "for": [9], "cardiovascular": [10], "events.": [11],
        },
    }

    def fake_urlopen(url: str, timeout: float):
        if "ebi.ac.uk" in url:
            raise ConnectionResetError("[Errno 104] Connection reset by peer")
        if "api.openalex.org/works/pmid:" in url:
            return 200, json.dumps(oa_work).encode()
        if "api.openalex.org/works" in url:
            count = 3 if "type%3Areview" in url or "type:review" in url else 42
            return 200, json.dumps({"meta": {"count": count}, "results": [oa_work]}).encode()
        raise AssertionError(f"unexpected url: {url}")

    monkeypatch.setattr(literature, "_urlopen", fake_urlopen)
    hits, papers = literature.search("sleep heart rate", page_size=5)
    assert hits == 42 and papers[0].key == "PMID:34447992" and papers[0].source == "OpenAlex"
    assert "hazard ratio 1.24" in (papers[0].abstract or "")
    ev = literature.evidence("sleep reactivity", [], ["cardiovascular"])
    assert ev["novelty"] == "established" and ev["papers"] == 42 and ev["reviews"] == 3 and ev["earliest_year"] == 2021
    looked = literature.lookup("PMID:34447992")
    assert looked is not None and looked.doi == "10.1093/eurheartj/ehab368"
    effects = literature.published_effects("sleep heart rate", ["sleep", "cardiovascular"])
    assert effects and "1.24" in effects[0]["statement"]


def test_concurrent_define_phenotype_calls_do_not_lose_columns(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    n = 30
    csv = tmp_path / "cohort.csv"
    pd.DataFrame({"age": np.linspace(30, 70, n), "y": np.linspace(0, 1, n)}).to_csv(csv, index=False)
    days_path = tmp_path / "cohort.days.csv.gz"
    rows = []
    for r in range(n):
        for d in range(25):
            rows.append({"row": r, "day": d, "weekday": d % 7, "hr_rest": 60.0 + 0.1 * d + 0.05 * r,
                         "sleep_asleep": 400.0 + (d % 5) * 10.0})
    pd.DataFrame(rows).to_csv(days_path, index=False, compression="gzip")

    state = {"csv_path": str(csv), "days_path": str(days_path), "target_column": "y", "eda": {"features": {}}}
    ctx = SimpleNamespace(state=state)
    d1 = json.dumps({"name": "lag1_cpl", "signal": "hr_rest", "summary": "coupling",
                     "couple": {"with": "sleep_asleep", "lag": 1}, "min_days": 14})
    d2 = json.dumps({"name": "lag0_cpl", "signal": "hr_rest", "summary": "coupling",
                     "couple": {"with": "sleep_asleep", "lag": 0}, "min_days": 14})

    with ThreadPoolExecutor(max_workers=2) as pool:
        r1, r2 = list(pool.map(lambda d: tools.define_phenotype(d, "test", ctx), [d1, d2]))
    assert "column" in r1 and "column" in r2
    df = pd.read_csv(csv)
    assert r1["column"] in df.columns and r2["column"] in df.columns
    assert {p["column"] for p in state["defined_phenotypes"]} == {r1["column"], r2["column"]}


def test_grounded_reply_uses_low_thinking_and_ample_token_budget(monkeypatch):
    from codas.core import gemini

    seen = []

    class _FakeModels:
        def generate_content(self, *, model, contents, config):
            seen.append((model, config))
            chunk = SimpleNamespace(web=SimpleNamespace(title="Study", uri="https://example.org/study"))
            cand = SimpleNamespace(grounding_metadata=SimpleNamespace(grounding_chunks=[chunk], web_search_queries=["q"]))
            meta = SimpleNamespace(prompt_token_count=10, cached_content_token_count=0, tool_use_prompt_token_count=0,
                                   candidates_token_count=50, thoughts_token_count=0, total_token_count=60, traffic_type="ON_DEMAND")
            return SimpleNamespace(text="Grounded summary.", candidates=[cand], usage_metadata=meta, model_version=model)

    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "TRUE")
    monkeypatch.delenv("CODAS_GEMINI_MODELS", raising=False)
    monkeypatch.delenv("CODAS_GEMINI_MODEL", raising=False)
    monkeypatch.setattr(gemini, "_client", lambda: SimpleNamespace(models=_FakeModels()))
    reply = gemini.generate_grounded_reply("sleep and cardiovascular disease")
    assert reply.text == "Grounded summary." and reply.sources
    model_used, cfg = seen[0]
    assert model_used == "gemini-helium"
    assert cfg.max_output_tokens >= 4096
    assert str(cfg.thinking_config.thinking_level).upper().endswith("LOW")
