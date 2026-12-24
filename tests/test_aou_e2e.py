"""End-to-end audit of the All of Us privacy guard with a scripted (offline) model.

The full CoDaS agent graph runs in AoU mode on a synthetic, extractor-shaped cohort. Every agent's
model is replaced by a scripted stand-in that calls the real deterministic tools, and every request
the graph sends to a model is recorded. The test then checks what a real Vertex model would have
received: no participant rows, no participant counts of 1-20, and a masked final report.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any, AsyncGenerator

import numpy as np
import pandas as pd
import pytest
from google.adk.agents import LlmAgent
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.genai import types

from codas.agents import agent as agent_module
from codas.agents import tools
from codas.aou import runner, scorecard
from codas.aou.cohort import CohortSpec, output_columns
from codas.aou.privacy import MASK, SMALL_CELL_MAX, _is_count_key

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "scripts" / "aou" / "hba1c_fitbit.example.json"

def _window_spec() -> CohortSpec:
    """The example spec with the outcome-anchored design these tests characterise (no split, no lag)."""
    from dataclasses import replace

    return replace(CohortSpec.from_json(SPEC), design="window", lag_days=0, horizon_days=None, valid_day=None,
                   holdout_fraction=0.0, min_wear_days=30, negative_controls=[])

CATALOG = ROOT / "scripts" / "aou" / "outcomes_catalog.json"
RUN_DIR = ROOT / ".codas_runs" / "aou_e2e_test"


def _call(name: str, **args: Any) -> types.Part:
    return types.Part(function_call=types.FunctionCall(name=name, args=args))


def _steps_hypothesis(citation: str = "", knownness: str = "established") -> dict[str, Any]:
    """A complete registered hypothesis (codas.core.hypotheses): fewer daily steps, higher outcome, beyond BMI;
    the magnitude is given as rho and turned into a hazard ratio for a time to event. (The very-active minutes
    would not do as the incumbent: in the synthetic data they are the step count measured again.)"""
    return {"feature": "act_steps_mean", "direction": "negative", "construct": "activity volume",
            "incumbent": "bmi_cov", "shape": "monotone",
            "magnitude": {"measure": "rho", "low": -0.3, "high": -0.02, "source": "analogy"},
            "mechanism": ["more daily steps raise insulin sensitivity", "insulin sensitivity lowers glycaemia"],
            "alternatives": ["incumbent", "wear"], "predictions": [], "citation": citation, "knownness": knownness,
            "relevance": "a modifiable target"}


# What each agent does: a sequence of tool calls, then a text answer.
SCRIPTS: dict[str, list[types.Part]] = {
    "scout_agent": [_call("profile_dataset"), _call("preview_columns"),
                    _call("set_target", target_column="hba1c", confounder_columns_csv="age,female")],
    # One claim the data summary confirms, one whose number it does not hold.
    "data_analyst_agent": [_call("record_data_memo", memo_json=json.dumps({
        "summary": "Wearable summaries over the baseline window, and the outcome on its own.",
        "claims": [{"statement": "act_steps_mean is summarised for the cohort", "fields": ["features.act_steps_mean"],
                    "implication": "usable as the activity-volume feature"},
                   {"statement": "act_steps_mean has skew 999.5", "fields": ["features.act_steps_mean.skew"]}]}))],
    "hypotheses_agent": [_call("search_literature", query="daily steps and HbA1c in n = 12 participants"),
                         _call("register_hypotheses", hypotheses_json=json.dumps([_steps_hypothesis()]))],
    "hypothesis_reviewer": [_call("record_hypothesis_review", reviews_json=json.dumps(
        [{"feature": "act_steps_mean", "specificity": 4, "falsifiability": 4, "plausibility": 4, "novelty": 2,
          "testability": 4, "artefact_risk": 3, "comment": "an established association, kept as a reference"}]))],
    "search_agent": [_call("run_discovery_round")],
    "statistical_interpreter": [_call("propose_feature", operation="ratio", feature_a="act_steps_mean",
                                      feature_b="sleep_rare_mean"),
                                _call("run_subgroup_analysis", feature="act_steps_mean", by="female"),
                                _call("run_dose_response", feature="act_steps_mean")],
    "ml_interpreter": [_call("run_multivariable_model", features_csv="act_steps_mean,act_steps_sd"),
                       _call("run_nonlinear_model", features_csv="act_steps_mean,act_steps_sd")],
    "gapcheck_agent": [_call("check_convergence")],
    "candidate_critic": [_call("run_method", method="robust_regression")],
    "lessons_agent": [_call("record_lessons", lessons_json=json.dumps(
        [{"lesson": "act_days counts days with data: wear adherence, not physiology", "about": ["act_days"],
          "evidence": "critique and debates"}]))],
    "candidate_judge": [_call("record_debate", feature="(the candidate)", verdict="caveat",
                              reason="holds with a smaller adjusted effect", evidence="robust_regression",
                              confidence="high")],
    # The critic judges one input to be target leakage; the next round must run without it.
    "critic_agent": [_call("exclude_features", columns_csv="act_calories_out_mean,act_calories_out_sd",
                           reason="treated as derived from the outcome in this test")],
}
REPORT_TEXT = ("Mean daily steps were inversely associated with HbA1c. A subgroup of n = 7 participants "
               "and 15 cases lacked sleep data.")


# Every (agent name, request) the graph sends to a model. Module-level because pydantic copies
# list-valued fields, so a list passed to each model instance would not be shared.
RECORDS: list[tuple[str, LlmRequest]] = []
# The token counts every scripted response reports, as a served Gemini response does, so the execution
# report can be checked exactly.
SCRIPTED_USAGE = {"prompt": 1200, "output": 80, "thoughts": 40, "total": 1320}


class ScriptedLlm(BaseLlm):
    """Replays SCRIPTS[agent_name], one step per model call within a turn, records requests, and reports
    SCRIPTED_USAGE tokens and its model name like a served response."""

    agent_name: str = ""

    async def generate_content_async(self, llm_request: LlmRequest, stream: bool = False
                                     ) -> AsyncGenerator[LlmResponse, None]:
        RECORDS.append((self.agent_name, llm_request))
        step = 0  # tool responses this agent has already received in the current turn
        for content in reversed(llm_request.contents or []):
            parts = content.parts or []
            if any(p.function_response for p in parts):
                step += 1
            elif any(p.function_call for p in parts):
                continue
            else:
                break
        script = SCRIPTS.get(self.agent_name, [])
        if step < len(script):
            part = script[step]
            if part.function_call.name == "record_debate":  # the candidate named in the instruction
                instruction = str(getattr(llm_request.config, "system_instruction", "") or "")
                found = re.search(r"'feature': '([^']+)'", instruction)
                part = _call("record_debate", **{**dict(part.function_call.args),
                                                 "feature": found.group(1) if found else ""})
            if part.function_call.name == "register_hypotheses":  # in the measure this outcome is tested with
                instruction = str(getattr(llm_request.config, "system_instruction", "") or "")
                items = json.loads(part.function_call.args["hypotheses_json"])
                if "survives_lag" in instruction:  # a time to event: the scorable predictions include the lag
                    for item in items:
                        if isinstance(item.get("magnitude"), dict) and item["magnitude"].get("measure") == "rho":
                            low, high = (1.03, 1.6) if item["magnitude"]["low"] > 0 else (0.6, 0.97)  # same side
                            item["magnitude"] = {**item["magnitude"], "measure": "hr_per_sd", "low": low, "high": high}
                part = _call("register_hypotheses", hypotheses_json=json.dumps(items))
            if part.function_call.name == "set_target":  # target named in the goal ("The target column is x")
                goal = " ".join(p.text or "" for c in llm_request.contents or [] for p in c.parts or [])
                found = re.search(r"target column is (\w+)", goal)
                part = _call("set_target", target_column=found.group(1) if found else "hba1c",
                             confounder_columns_csv="age,female")
        else:
            text = (REPORT_TEXT if self.agent_name in {"report_agent", "report_reviser", "report_reviser_pass"}
                    else f"{self.agent_name}: done.")
            part = types.Part(text=text)
        usage = types.GenerateContentResponseUsageMetadata(
            prompt_token_count=SCRIPTED_USAGE["prompt"], candidates_token_count=SCRIPTED_USAGE["output"],
            thoughts_token_count=SCRIPTED_USAGE["thoughts"], total_token_count=SCRIPTED_USAGE["total"])
        yield LlmResponse(content=types.Content(role="model", parts=[part]), usage_metadata=usage,
                          model_version=self.model)


def _llm_agents(node: Any, *, include_conditional: bool = True):
    if isinstance(node, LlmAgent):
        yield node
    if not include_conditional and getattr(node, "conditional_children", False):
        return
    for child in getattr(node, "sub_agents", []) or []:
        yield from _llm_agents(child, include_conditional=include_conditional)


def _cohort_table(n: int = 400) -> pd.DataFrame:
    spec = _window_spec()
    rng = np.random.default_rng(11)
    df = pd.DataFrame({c: rng.normal(0, 1, n) for c in output_columns(spec)})
    df["age"] = rng.integers(20, 80, n)
    df["female"] = rng.integers(0, 2, n)
    df["act_days"] = rng.integers(30, 180, n)
    df["act_steps_mean"] = rng.normal(7000, 2400, n)
    df["hba1c"] = 5.7 - 0.00012 * (df["act_steps_mean"] - 7000) + 0.004 * df["age"] + rng.normal(0, 0.35, n)
    rare = np.full(n, np.nan)
    rare[:15] = rng.normal(400, 30, 15)  # a column only 15 participants have: its counts must be masked
    df["sleep_rare_mean"] = rare
    return df


def _serialize(request: LlmRequest) -> str:
    chunks = [str(getattr(request.config, "system_instruction", "") or "")]
    for content in request.contents or []:
        for part in content.parts or []:
            if part.text:
                chunks.append(part.text)
            if part.function_call:
                chunks.append(json.dumps(part.function_call.args or {}, default=str))
            if part.function_response:
                chunks.append(json.dumps(part.function_response.response or {}, default=str))
    return "\n".join(chunks)


def _small_counts(obj: Any, path: str = "") -> list[str]:
    found = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            if (_is_count_key(str(key)) and isinstance(value, (int, float)) and not isinstance(value, bool)
                    and float(value).is_integer() and 1 <= value <= SMALL_CELL_MAX):
                found.append(f"{path}.{key}={value}")
            found += _small_counts(value, f"{path}.{key}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            found += _small_counts(item, f"{path}[{i}]")
    return found


@pytest.fixture
def aou_env(monkeypatch):
    for key in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CODAS_AOU_MODE", "1")
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "TRUE")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "aou-workspace-test")
    monkeypatch.setenv("CODAS_AOU_LITERATURE_SEARCH", "0")
    monkeypatch.setattr(tools, "_ROUND_RESAMPLES", 60)

    RECORDS.clear()
    originals = {}
    for a in _llm_agents(agent_module.root_agent):
        originals[a.name] = a.model
        a.model = ScriptedLlm(model="scripted", agent_name=a.name)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    try:
        yield RECORDS
    finally:
        for a in _llm_agents(agent_module.root_agent):
            a.model = originals[a.name]
        shutil.rmtree(RUN_DIR, ignore_errors=True)


def test_full_graph_sends_only_masked_aggregates(aou_env):
    recorder = aou_env
    table = _cohort_table()
    csv = RUN_DIR / "cohort.csv"
    table.to_csv(csv, index=False)

    state = runner.run_agents(csv, runner.goal_for(_window_spec(), "HbA1c"))
    summary = runner.save_outputs(state, "cohort", RUN_DIR)

    agents_called = {name for name, _ in recorder}
    assert {"scout_agent", "hypotheses_agent", "critic_agent", "report_agent"} <= agents_called
    # Deterministic nodes (search_agent, gapcheck_agent, artifact_agent) execute with zero LLM calls.
    assert not ({"search_agent", "gapcheck_agent", "artifact_agent"} & agents_called)
    assert state.get("rounds"), "the discovery loop must have run"

    sent = [_serialize(req) for _, req in recorder]
    everything = "\n".join(sent)

    # 1. No participant rows: no preview payload, and no raw cell value at full precision.
    assert "preview_rows" not in everything
    raw = pd.read_csv(csv).head(5)
    for value in raw.select_dtypes("float").to_numpy().ravel():
        if np.isfinite(value):
            assert repr(float(value)) not in everything, f"raw cell {value!r} reached the model"

    # 2. No participant count of 1-20 in any tool response the model received.
    for _, req in recorder:
        for content in req.contents or []:
            for part in content.parts or []:
                if part.function_response:
                    leaks = _small_counts(part.function_response.response or {})
                    assert not leaks, f"small counts reached the model: {leaks}"
    # ...the exploratory association on the 15-participant column was masked, not dropped.
    assert f'"n": "{MASK}"' in everything

    # 3. The literature tool was off, and its query never left.
    assert "Literature search is turned off" in everything

    # 4. The critic's exclusion reached the engine: a later round ran without the column or anything
    #    built from it, and the round summary the report reads records it.
    last = state["rounds"][-1]
    assert len(state["rounds"]) >= 2 and "act_calories_out_mean" in last["excluded_features"]
    assert not any("act_calories_out" in c["feature"] for c in state["latest_report"]["candidates"])

    # 5. The interpreters ran the deeper analyses, which reached the model as aggregates and were kept.
    done = {a["tool"] for a in state.get("analyses") or [] if "error" not in a["result"]}
    assert {"subgroup_analysis", "dose_response", "multivariable_model", "nonlinear_model"} <= done, done
    assert '"heterogeneity_p"' in everything and '"incremental"' in everything
    # ...and the deterministic runner applied methods from both pools each round, chosen by the gap finder.
    methods_run = [a["tool"] for a in state["analyses"] if a["tool"].startswith("method:")]
    assert "method:partial_correlation" in methods_run and "method:gradient_boosting" in methods_run
    assert "gap_finder" in agents_called and all(r.get("methods_run") for r in state["rounds"])
    # ...each final candidate was debated on its own and closed with a recorded verdict.
    assert state["lessons"][0]["about"] == ["act_days"]  # cross-outcome memory recorded at the end
    debates = state["candidate_debates"]
    assert debates and all(d["verdict"] == "caveat" and d["evidence"] == "robust_regression" for d in debates)
    # Context management: after the Scout, every agent reads the task from memory and receives only the
    # message that started its turn plus its own tool exchanges, never the whole conversation.
    for name, req in recorder:
        if name == "scout_agent":
            continue
        assert "Discover and validate" in str(req.config.system_instruction), name
        others = [p.text for c in req.contents or [] for p in c.parts or []
                  if p.text and p.text.startswith("[") and "] said:" in p.text]
        assert len(others) <= 1, (name, others)

    # 6. The saved report is masked.
    report = Path(summary["report_path"]).read_text(encoding="utf-8")
    assert "n = 7" not in report and "15 cases" not in report and MASK in report
    assert "n = 7" not in str(state.get("report"))


def test_explore_end_to_end_on_synthetic_cdr(aou_env, monkeypatch):
    """Catalog check -> feasibility -> extraction -> agents -> summary, on the synthetic DuckDB CDR."""
    duckdb = pytest.importorskip("duckdb")
    pytest.importorskip("sqlglot")
    from codas.aou import cohort
    from codas.aou.synthetic import SYNTHETIC_CDR, build_synthetic_cdr, duckdb_query

    con = duckdb.connect()
    build_synthetic_cdr(con)
    monkeypatch.setattr(cohort, "_query", duckdb_query(con))
    # top 1 of each outcome kind: one measurement and one condition run end to end
    result = runner.explore(CATALOG, _window_spec(), SYNTHETIC_CDR, client=object(), top_k=1,
                            min_measurement_n=100, min_cases=30, out_dir=RUN_DIR, log=lambda *_: None)

    assert [r["cohort"] for r in result["runs"]] == ["explore_hdl", "explore_depression"]
    for run in result["runs"]:
        assert run["rounds"] >= 1 and Path(run["report_path"]).exists()
    hdl = result["runs"][0]
    # The planted signal is one latent activity factor behind steps, active minutes and calories (rank
    # correlation ~0.99 between them). The scripted critic excludes calories as leakage, and the engine
    # then also rejects features that are near-copies of an excluded column, so the signal surfaces
    # through whatever survives: an active-minutes or steps feature, or a ratio built on one.
    planted = ("act_steps_mean", "act_very_active_minutes_mean")
    assert any(p in c for c in hdl["top_candidates"] for p in planted), hdl["top_candidates"]
    # The base spec's covariate was extracted, and stayed out of the candidates.
    table = pd.read_csv(RUN_DIR / "explore_hdl.csv")
    assert table["bmi_cov"].notna().any() and not any("bmi_cov" in c for c in hdl["top_candidates"])
    # Each run leaves its full agent trace and every phase's output next to the report.
    for kind in ("trace_jsonl", "trace_md", "state", "pdf", "report_md"):
        assert Path(hdl["files"][kind]).exists(), kind
    # Links point at the mirror outside the hidden run directory (Jupyter will not serve hidden files),
    # and no participant-level table is mirrored.
    mirror = runner.reports_dir(RUN_DIR)
    assert all(Path(hdl["files"][k]).parent == mirror for k in ("pdf", "trace_md", "state"))
    assert (mirror / "explore_summary.md").exists() and not list(mirror.glob("*.csv"))
    assert "preview_rows" not in "\n".join(_serialize(req) for _, req in aou_env)
    summary = Path(result["summary_path"]).read_text(encoding="utf-8")
    assert "explore_hdl" in summary and "explore_depression" in summary and "adjusted for:" in summary


def test_run_agents_refuses_consumer_api_key(aou_env, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "consumer-key")
    with pytest.raises(Exception, match="Vertex"):
        runner.run_agents(RUN_DIR / "missing.csv", "goal")


def test_raw_values_would_be_caught_without_the_guard():
    """Sanity check on the audit itself: an unguarded preview carries full-precision cells."""
    table = _cohort_table()
    preview = json.dumps(table.head(3).to_dict(orient="records"))
    assert re.search(r"\d\.\d{8,}", preview)


def test_run_agents_inside_a_running_event_loop(aou_env):
    """Jupyter kernels already run an event loop; run_agents must work from inside one."""
    import asyncio

    csv = RUN_DIR / "cohort.csv"
    _cohort_table().to_csv(csv, index=False)

    async def notebook_cell():
        return runner.run_agents(csv, runner.goal_for(_window_spec(), "HbA1c"))

    state = asyncio.run(notebook_cell())
    assert state.get("rounds")


def _confounded_table(n: int = 600) -> pd.DataFrame:
    """Body size drives calories, the covariate and the outcome; steps act on the outcome on their own."""
    spec = _window_spec()
    rng = np.random.default_rng(5)
    df = pd.DataFrame({c: rng.normal(0, 1, n) for c in output_columns(spec)})
    body, steps = rng.normal(0, 1, n), rng.normal(0, 1, n)
    df["age"] = rng.integers(20, 80, n)
    df["female"] = rng.integers(0, 2, n)
    df["act_steps_mean"] = 7000 + 2400 * steps
    df["act_calories_out_mean"] = 2200 + 300 * body + rng.normal(0, 40, n)
    df["bmi_cov"] = 28 + 4.5 * body + rng.normal(0, 0.6, n)
    df["hba1c"] = 5.7 + 0.30 * body - 0.25 * steps + rng.normal(0, 0.35, n)
    return df


def test_declared_covariate_confounder_is_adjusted_for_and_never_a_candidate(aou_env, monkeypatch):
    # The critic judges that calories track body size and declares the covariate; no leakage exclusion.
    monkeypatch.setitem(SCRIPTS, "critic_agent", [_call(
        "declare_confounders", confounder_columns_csv="bmi_cov",
        reason="body size drives both energy expenditure and the outcome")])
    csv = RUN_DIR / "confounded.csv"
    _confounded_table().to_csv(csv, index=False)
    spec = _window_spec()
    goal = runner.goal_for(spec, "HbA1c")
    assert "bmi_cov" in goal and "not candidate biomarkers" in goal

    state = runner.run_agents(csv, goal, context_columns=[c.name for c in spec.covariates])
    rounds = state["rounds"]
    first, last = rounds[0], rounds[-1]

    def passing(r):
        return {c["feature"] for c in r["passing_candidates"]}

    # The covariate is adjustment-only: never screened, alone or inside an engineered feature.
    for r in rounds:
        assert not any("bmi_cov" in f for f in passing(r)), passing(r)
    assert not any("bmi_cov" in c["feature"] for c in state["latest_report"]["candidates"])
    # Before adjustment the body-size proxy validates; once the covariate is declared, the loop runs
    # again on the adjusted design and the proxy no longer passes, while the independent signal does.
    assert "act_calories_out_mean" in passing(first)
    assert len(rounds) >= 2 and last["confounders"][-1] == "bmi_cov"
    assert last["confounder_log"][0]["reason"].startswith("body size")
    assert "act_calories_out_mean" not in passing(last)
    assert "act_steps_mean" in passing(last)
    assert 0 < last["adjustment_covariates"]["bmi_cov"]["non_missing_fraction"] <= 1


def test_full_trace_and_phase_outputs_are_saved_and_masked(aou_env):
    from codas.aou.trace import TraceRecorder

    csv = RUN_DIR / "cohort.csv"
    table = _cohort_table()
    table.to_csv(csv, index=False)
    recorder = TraceRecorder()
    state = runner.run_agents(csv, runner.goal_for(_window_spec(), "HbA1c"), recorder=recorder)
    summary = runner.save_outputs(state, "cohort", RUN_DIR, recorder)

    events = [json.loads(line) for line in Path(summary["files"]["trace_jsonl"]).read_text().splitlines()]
    authors = {e["author"] for e in events}
    every_agent = {a.name for a in _llm_agents(agent_module.root_agent, include_conditional=False)}
    assert every_agent <= authors, every_agent - authors  # including the agents that call no tool
    kinds = {e["kind"] for e in events}
    assert kinds == {"text", "tool_call", "tool_response"}
    # Phases are the root's children; rounds number the discovery-loop iterations.
    assert {e["phase"] for e in events} == {p.name for p in agent_module.root_agent.sub_agents}
    loop_rounds = {e["round"] for e in events if e["phase"] == "discovery_loop"}
    assert loop_rounds == set(range(1, len(state["rounds"]) + 1))
    assert all(e["round"] is None for e in events if e["phase"] != "discovery_loop")

    # Every phase's output is on disk.
    phases = json.loads(Path(summary["files"]["state"]).read_text())
    for key in ("hypotheses", "statistical_interpretation", "ml_interpretation", "critique", "defense",
                "mechanisms", "novelty", "strategy", "artifacts", "report", "rounds", "fact_sheet"):
        assert key in phases, key

    # The same privacy audit as for model requests: no rows, no counts of 1-20, masked text.
    for path in (summary["files"]["trace_jsonl"], summary["files"]["trace_md"], summary["files"]["state"]):
        text = Path(path).read_text(encoding="utf-8")
        assert "preview_rows" not in text and "n = 7" not in text and "15 cases" not in text
        for value in table.head(5).select_dtypes("float").to_numpy().ravel():
            if np.isfinite(value):
                assert repr(float(value)) not in text
    for e in events:
        assert not _small_counts(e.get("response") or {}), e
    # ...and the 15-participant column and the report's small counts are there, masked rather than dropped.
    assert MASK in Path(summary["files"]["trace_jsonl"]).read_text(encoding="utf-8")
    cov = recorder.coverage()
    assert cov["missing"] == [] and summary["coverage_missing"] == []
    # The compiled PDF: a valid file with one page per section at least.
    assert "pdf_error" not in summary["files"], summary["files"].get("pdf_error")
    pdf = Path(summary["files"]["pdf"]).read_bytes()
    assert pdf.startswith(b"%PDF") and pdf.count(b"/Type /Page\n") + pdf.count(b"/Type /Page ") >= 6
    assert "Phase coverage" in Path(summary["files"]["trace_md"]).read_text()


STEPS_PAPER = {"pmid": "30000001", "doi": "10.1000/steps.1", "title": "Daily step count and glycaemic control",
               "journalTitle": "A Journal", "pubYear": "2019", "citedByCount": 210, "pubType": "research-article"}


def test_prospective_design_with_sealed_holdout_end_to_end(aou_env, monkeypatch, europe_pmc):
    """Incident cohorts, a sealed holdout, pre-registration and confirmation, through explore(); the
    literature evidence (recorded answers) decides that the registered step-count hypothesis is established,
    and the registration cites the paper it retrieved by its key."""
    from dataclasses import replace

    pytest.importorskip("duckdb")
    pytest.importorskip("sqlglot")
    import duckdb

    from codas.aou import cohort
    from codas.aou.synthetic import SYNTHETIC_CDR, build_synthetic_cdr, duckdb_query
    from codas.core import gemini

    monkeypatch.setenv("CODAS_AOU_LITERATURE_SEARCH", "1")  # the paper search; web grounding is stubbed out
    monkeypatch.setattr(gemini, "generate_grounded_reply", lambda *a, **k: gemini.GroundedResponse(
        text=None, model="none", configured=False, sources=[], queries=[]))
    asked = europe_pmc({"step count": (120, 4, [STEPS_PAPER])})
    from codas.core import phenotype_dsl as dsl

    # A phenotype defined on the day-by-day baseline, then registered beside the step-count hypothesis.
    weekend = {"name": "weekend_steps", "signal": "act_steps", "summary": "weekend_minus_weekday", "min_days": 7}
    defined = {**_steps_hypothesis("[PMID:30000001]", "unexplored"), "feature": dsl.column_name(weekend),
               "direction": "positive", "construct": "weekend activity", "incumbent": "none",
               "magnitude": {"measure": "rho", "low": 0.02, "high": 0.3, "source": "analogy"},
               "alternatives": ["wear"], "predictions": ["negative_controls_null"]}
    monkeypatch.setitem(SCRIPTS, "hypotheses_agent", [
        _call("define_phenotype", definition_json=json.dumps(weekend), rationale="weekend activity concentration"),
        _call("register_hypotheses", hypotheses_json=json.dumps(
            [_steps_hypothesis("[PMID:30000001]", "unexplored"), defined]))])
    monkeypatch.setitem(SCRIPTS, "hypothesis_reviewer", [_call("record_hypothesis_review", reviews_json=json.dumps(
        [{"feature": f, "specificity": 4, "falsifiability": 4, "plausibility": 4, "novelty": 2, "testability": 4,
          "artefact_risk": 3, "comment": "scripted"} for f in ("act_steps_mean", dsl.column_name(weekend))]))])

    con = duckdb.connect()
    build_synthetic_cdr(con)
    monkeypatch.setattr(cohort, "_query", duckdb_query(con))
    base = replace(CohortSpec.from_json(SPEC), design="incident", window_days=60, lag_days=7, min_wear_days=20,
                   holdout_fraction=0.5)
    result = runner.explore(CATALOG, base, SYNTHETIC_CDR, client=object(), top_k=1, min_measurement_n=30,
                            min_cases=10, out_dir=RUN_DIR, log=lambda *_: None)
    kinds = {}
    for run in result["runs"]:
        assert not run.get("failed"), run
        stem = run["cohort"]
        prereg = json.loads((RUN_DIR / f"{stem}_prereg.json").read_text())
        confirmation = json.loads((RUN_DIR / f"{stem}_confirmation.json").read_text())
        assert confirmation["prereg_sha256"] == prereg["sha256"]
        assert run["replication"] == f"{confirmation['replicated']}/{confirmation['tested']}"
        report = Path(run["report_path"]).read_text()
        assert "Holdout replication (pre-registered" in report
        # The holdout check of the conclusions sits above the narrative written before the holdout opened.
        assert -1 < report.find("Conclusions checked against the sealed holdout") < report.find("Holdout replication")
        if prereg["survival_time"]:  # a time-to-event direction comes from the discovery Cox model
            assert all(h.get("direction_from") for h in prereg["hypotheses"] if h["family"] == "exploratory")
        # The agents analysed only the discovery share; the sealed share never reached a model request.
        from codas.aou.cohort import holdout_path

        discovery, sealed = pd.read_csv(RUN_DIR / f"{stem}.csv"), pd.read_csv(holdout_path(RUN_DIR / f"{stem}.csv"))
        assert holdout_path(RUN_DIR / f"{stem}.csv").parent.name == "sealed"
        assert len(discovery) and len(sealed)
        # Negative controls reach the sealed table only, and every candidate is tested against them.
        assert "nc_impacted_cerumen" in sealed.columns and not any(c.startswith("nc_") for c in discovery.columns)
        assert prereg["negative_controls"] == ["impacted_cerumen", "regular_astigmatism", "verruca_vulgaris"]
        assert prereg["positive_controls"] == ["age", "bmi_cov"]
        for h in confirmation["hypotheses"]:
            if "replicated" in h:
                statuses = {nc["control"]: nc["status"] for nc in h["negative_controls"]}
                assert statuses["regular_astigmatism"] == "too few events to test"  # no diagnoses planted
                assert statuses["impacted_cerumen"] in {"no association", "associated"}
        assert [pc["control"] for pc in confirmation["positive_controls"]] == ["age", "bmi_cov"]
        first = confirmation["hypotheses"][0]  # registered before any statistic: tested in its own family
        assert first["feature"] == "act_steps_mean" and first["family"] == "a_priori"
        # Established by the counted evidence although the agent declared it unexplored: a reference.
        assert first["knownness"] == "established" and first["role"] in {"reference", "non_confirmatory"}
        state = json.loads((RUN_DIR / f"{stem}_state.json").read_text())
        assert state["literature_evidence"]["daily step count"]["papers"] == 120
        assert state["a_priori_hypotheses"][0]["declared_knownness"] == "unexplored"
        assert state["citations"]["verified"] == ["PMID:30000001"] and "## References" in report
        # Its own predictions are scored on the holdout: magnitude, shape, and the incumbent's attenuation.
        scored = {i["prediction"]: i["result"] for i in first["scorecard"]["items"]}
        assert set(scored) == {"magnitude", "shape: monotone", "attenuation_below_half_after_incumbent",
                               "adherence_robust"}
        assert first["incumbent_adjusted"]["incumbent"] == "bmi_cov"
        assert "Registered predictions on the holdout" in report
        # The defined phenotype: a column of the discovery table, pre-registered by its definition, and computed
        # by that definition on the sealed share's days before the holdout test.
        column = dsl.column_name(weekend)
        assert column in discovery.columns and prereg["defined_phenotypes"][0]["summary"] == "weekend_minus_weekday"
        assert column in sealed.columns and sealed[column].notna().any()
        tested = next(h for h in confirmation["hypotheses"] if h["feature"] == column)
        assert tested["family"] == "a_priori" and "same_direction" in tested
        assert state["defined_phenotypes"][0]["column"] == column
        # Effect sizes in units a reader can weigh, on the scales frozen at registration.
        assert first["effect_sizes"] and first.get("magnitude") and "Effect sizes on the holdout" in report
        assert prereg["hypotheses"][0]["effect_scale"]["cutpoints"] and "frozen_model" in prereg["hypotheses"][0]
        # The design's quality is measured: the memo's claims checked, the review, the holdout's verdict.
        assert state["data_memo_audit"]["checked"] == {"cited": 1, "wrong value": 1}
        assert "skew 999.5" not in state["data_memo"] and "activity-volume feature" in state["data_memo"]
        quality = state["hypothesis_quality"]
        assert quality["design"]["registered"] == 2 and quality["review"]["novelty"] == 2
        assert quality["design"]["on_a_constructed_feature"] == 0.5          # the defined phenotype
        assert quality["holdout"]["a_priori_tested"] == 2 and "## Hypothesis quality" in report
        from codas.aou import notebook_views as views

        for table in (views.data_memo_table, views.hypothesis_review_table, views.hypothesis_quality_table,
                      views.scorecard_table, views.hypotheses_table, views.effect_sizes_table):
            assert table(result, stem) is not None, table.__name__
        assert views.hypotheses_table(result, stem)["incumbent"].tolist() == ["bmi_cov", "-"]
        assert views.defined_phenotypes_table(result, stem)["column"].tolist() == [column]
        assert confirmation["ledger"]["registrations"] >= 1
        # How far the evidence reaches: every tested hypothesis's recipe coverage and rung, from the records.
        card = state["scorecard"]
        assert card["summary"] and {r["feature"] for r in card["hypotheses"]} <= {h["feature"] for h in confirmation["hypotheses"]}
        assert all(0 <= r["rung"] <= 3 and len(r["cells"]) == len(scorecard.STEPS) for r in card["hypotheses"])
        assert "## What the analysis covered, and how far the evidence reaches" in report
        assert views.outcome_scorecard_table(result, stem) is not None and views.recipe_coverage_table(result, stem) is not None
        # Each registered effect was checked across strata (sex, age, era, sub-study) without stratum counts.
        tested_rows = [h for h in confirmation["hypotheses"] if "same_direction" in h]
        # (the synthetic participants all start in one year, so the era cannot be split here)
        assert all({"female", "age", "wear_study"} <= {e["by"] for e in h["heterogeneity"]} for h in tested_rows)
        assert not any("n" in s or "events" in s for h in tested_rows for e in h["heterogeneity"] for s in e["strata"])
        assert "_index_year" in sealed.columns and "_index_year" not in discovery.columns
        # A replication package another cohort can run: definitions, plan, protocol; no participant data.
        protocol = Path(run["files"]["replication_protocol"]).read_text()
        assert "## Success criteria" in protocol and "act_steps_mean" in protocol
        package = Path(run["files"]["replication_protocol"]).parent
        assert {"extraction.sql", "pre_registration.json", "MANIFEST.json"} <= {p.name for p in package.iterdir()}
        assert not re.search(r"(?<![\d.])2\d{11}(?![\d.])", "".join(p.read_text() for p in package.iterdir()))  # no person id
        kinds[stem] = prereg["survival_time"]
    # One measurement (value outcome) and one condition (time to event, tested with Cox).
    assert sorted(kinds.values(), key=str) == [None, "followup_days"]
    sent = "\n".join(_serialize(req) for _, req in aou_env)
    assert "prospective design" in sent and "sealed share" in sent
    assert "Holdout replication" not in sent  # confirmation results are never shown to an agent
    assert "cerumen" not in sent  # nor are the negative controls
    # Only catalog terms went out to the literature service: no number from the data.
    assert asked and not any(re.search(r"\d{5,}", url) for url in asked)
    # Every outcome's hypotheses share one ledger, since the same participants are sealed for all of them.
    ledger = [json.loads(line) for line in (RUN_DIR / "holdout_ledger.jsonl").read_text().splitlines()]
    assert {e["stem"] for e in ledger} <= set(kinds) and len({e["key"] for e in ledger}) == 1
    assert "Sealed holdout ledger" in Path(result["summary_path"]).read_text()
    _check_views(result)


def _check_views(result):
    """The notebook's tables and figures build from a real exploration's outputs, and show nothing
    participant-level. CODAS_VIEW_SNAPSHOTS=<dir> also saves each figure as a PNG to look at."""
    import os

    from codas.aou import notebook_views as views

    snapshots = os.getenv("CODAS_VIEW_SNAPSHOTS")
    figures = {"feasibility": views.feasibility_figure(result["rows"], result["chosen"]),
               "timing": views.timing_figure(result), "forest": views.forest_figure(result)}
    runs = views.runs_table(result)
    assert list(runs["outcome"]) == [r["cohort"] for r in result["runs"]] and (runs["status"] == "finished").all()
    assert (views.timing_table(result).to_numpy() >= 0).all()
    for r in result["runs"]:
        figures[f"candidates_{r['cohort']}"] = views.candidates_figure(result, r["cohort"])
        table1, conf = views.cohort_table(result, r["cohort"]), views.confirmation_table(result, r["cohort"])
        assert table1 is not None and list(table1.columns) == ["characteristic", "discovery", "holdout"]
        assert conf is not None and {"feature", "status", "failed checks"} <= set(conf.columns)
    assert figures["feasibility"] is not None and figures["timing"] is not None
    assert all(f._repr_png_().startswith(b"\x89PNG") for f in figures.values() if f is not None)  # renders in Jupyter
    _run_result_cells(result)
    for name, fig in figures.items():
        if fig is not None and snapshots:
            os.makedirs(snapshots, exist_ok=True)
            fig.savefig(f"{snapshots}/{name}.png", dpi=110)


def _run_result_cells(result):
    """Execute the notebook's own cells that run after the exploration (results, holdout forest, output
    links, status) against a real result, so an error in notebook code fails a test, not a Workbench run."""
    import os

    import nbformat

    from codas.aou import job, notebook_views as views

    def Markdown(text):  # noqa: N802 - stands in for IPython.display.Markdown
        assert isinstance(text, str)
        return ("markdown", text)

    def FileLink(path, result_html_prefix=""):  # noqa: N802
        assert Path(path).exists(), path
        return ("link", path)

    nb = nbformat.read(ROOT / "notebooks" / "aou_codas_quickstart.ipynb", as_version=4)
    shown = []
    from codas.aou import runner as aou_runner

    first = result["runs"][0]
    Path(first["files"].pop("pdf")).unlink()  # the outputs cell compiles a missing PDF from the saved files
    first["files"]["pdf_error"] = "FPDFException: an older attempt"  # ...and drops the old error
    ns = {"result": result, "views": views, "job": job, "Markdown": Markdown, "display": shown.append,
          "Path": Path, "os": os, "FileLink": FileLink, "runner": aou_runner}
    code = [c.source for c in nb.cells if c.cell_type == "code"]
    after = code[code.index(next(c for c in code if "job.run_or_attach" in c)) + 1:]
    cell = next(c for c in code if "job.run_or_attach" in c)
    import ast

    # Skip the run itself, however many lines its call takes.
    run = next(n for n in ast.parse(cell).body if "job.run_or_attach" in (ast.get_source_segment(cell, n) or ""))
    exploration = "\n".join(cell.splitlines()[run.end_lineno:])
    import sys
    import types

    fake = types.ModuleType("IPython.display")  # the notebook imports these; Jupyter is not needed here
    fake.Markdown, fake.FileLink, fake.display = Markdown, FileLink, shown.append
    saved = {k: sys.modules.get(k) for k in ("IPython", "IPython.display")}
    sys.modules["IPython"], sys.modules["IPython.display"] = types.ModuleType("IPython"), fake
    sys.modules["IPython"].display = fake
    try:
        for source in [exploration, *after]:
            exec(compile(source, "notebook-cell", "exec"), ns)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    assert any(getattr(x, "savefig", None) for x in shown)  # figures were displayed
    assert Path(first["files"]["pdf"]).read_bytes().startswith(b"%PDF")  # rebuilt without rerunning agents
    assert "pdf_error" not in first["files"]
    tables = [x for x in shown if isinstance(x, views.Fitted)]
    assert tables and all("<table" in t._repr_html_() for t in tables)  # every table is shown fitted to the page
    assert not any(isinstance(x, views.pd.DataFrame) for x in shown)


def test_the_rehearsal_finds_the_planted_reactivity_on_synthetic_data(aou_env, monkeypatch):
    """The dress rehearsal end to end with scripted models: the hypotheses agent defines the within-person
    coupling of resting heart rate on the previous night's sleep and registers it; the holdout computes it on the
    sealed share's days by the registered definition, and it replicates, though no mean shows the signal."""
    from codas.aou import rehearsal, scenarios
    from codas.core import phenotype_dsl as dsl

    column = dsl.column_name(scenarios.S1_COUPLING)
    hypothesis = {"feature": column, "direction": "negative", "construct": "heart-rate reactivity to a short night",
                  "incumbent": "hr_rest_mean", "shape": "monotone",
                  "magnitude": {"measure": "hr_per_sd", "low": 0.5, "high": 0.95, "source": "analogy"},
                  "mechanism": ["a short night raises the next day's sympathetic tone",
                                "a strong response marks autonomic strain that precedes disease"],
                  "alternatives": ["wear", "reverse_causation"], "predictions": ["adherence_robust", "survives_lag"],
                  "citation": "", "knownness": "unexplored", "relevance": "a sleep-responsive marker"}
    monkeypatch.setitem(SCRIPTS, "scout_agent", [
        _call("profile_dataset"), _call("set_target", target_column="condition", confounder_columns_csv="age,female")])
    monkeypatch.setitem(SCRIPTS, "hypotheses_agent", [
        _call("define_phenotype", definition_json=json.dumps(scenarios.S1_COUPLING), rationale="reactivity to lost sleep"),
        _call("register_hypotheses", hypotheses_json=json.dumps([hypothesis]))])
    monkeypatch.setitem(SCRIPTS, "hypothesis_reviewer", [_call("record_hypothesis_review", reviews_json=json.dumps(
        [{"feature": column, "specificity": 4, "falsifiability": 4, "plausibility": 4, "novelty": 4,
          "testability": 4, "artefact_risk": 2, "comment": "scripted"}]))])
    monkeypatch.setitem(SCRIPTS, "critic_agent", [])
    monkeypatch.setitem(SCRIPTS, "statistical_interpreter", [_call("run_dose_response", feature="act_steps_mean")])
    monkeypatch.setitem(SCRIPTS, "ml_interpreter", [])
    result = rehearsal.rehearse(RUN_DIR, n=2000, log=lambda *_: None)
    assert not result["critical_failures"], result
    assert result["found"] == [column] and result["defined"][0]["column"] == column
    passed = {c["check"]: c["passed"] for c in result["checks"]}
    assert passed["a dynamic phenotype was defined (how days vary, drift or respond)"]
    assert not passed["the literature could be searched"]  # off in tests: a warning, never a failure
    state = json.loads((RUN_DIR / "rehearsal" / f"{scenarios.S1_STEM}_state.json").read_text())
    row = next(h for h in state["confirmation"]["hypotheses"] if h["feature"] == column)
    assert row["hr_per_sd"] < 0.85 and row["replicated"]
    assert len(state["rounds"]) == 1  # the rehearsal's round limit
    # The rehearsal ran on synthetic rows only: no request carried a person id or a count of 1-20.
    sent = "\n".join(_serialize(req) for _, req in aou_env)
    assert not re.search(r"\b2\d{11}\b", sent)
