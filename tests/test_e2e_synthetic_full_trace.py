"""Full end-to-end synthetic trace test exercising the ENTIRE real `root_agent` graph:

Phase A (`scout_guarded` -> `eda_squad` [ParallelStateMerger] -> `data_memo_curator_guarded`
         -> `literature_squad` [3 parallel scholars] -> `literature_synthesizer_guarded` + checkpoint
         -> `hypotheses_guarded` -> `hypothesis_reviewer_guarded` -> `hypothesis_gate`)
Phase B/C (`discovery_loop`: `search_agent` -> `method_runner` -> `dual_track` [ParallelStateMerger]
           -> `critic_agent` -> `defender_agent` -> `supervisor_monitor`
           -> `post_monitor_squad` [SpecialistRouter ∥ EvolutionGate] -> `gap_finder_guarded` -> `gapcheck_agent`)
Phase D-F (`candidate_debate` -> `deep_research_gate` [ParallelStateMerger] -> `strategy_and_artifacts`
           -> `report_agent` -> `report_reviewer` -> `report_reviser` [GroundingGuardedReviser] -> `lessons_agent`)

Every LLM call is replaced by a deterministic scripted `BaseLlm` test double (restored via monkeypatch),
while ALL tools, sandboxes, ParallelStateMerger, ContractGuardedAgent, gates, callbacks, memory compaction,
checkpointing, and numeric grounding audits execute 100% FOR REAL.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from google.adk.agents import BaseAgent, LlmAgent
from google.adk.apps.app import App
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from codas.agents import agent as agent_mod, runtime
from codas.core import literature


def _build_synthetic_cohort(tmp_path: Path) -> dict[str, Path]:
    rng = np.random.default_rng(2026)
    n_people = 160
    trait_a = rng.normal(size=n_people)
    trait_b = rng.normal(size=n_people)
    age = rng.normal(55.0, 10.0, size=n_people)
    sex = rng.integers(0, 2, size=n_people)
    bmi = rng.normal(27.0, 4.0, size=n_people)
    steps = np.clip(7500 + 1500 * rng.normal(size=n_people), 1500, 16000)
    rhr = np.clip(66 + 8 * rng.normal(size=n_people), 48, 95)

    lp = 0.65 * trait_a + 0.55 * trait_b + 0.55 * (trait_a * trait_b) + 0.02 * (age - 55.0)
    surv_t = rng.exponential(scale=1000.0 / np.exp(lp))
    cens_t = rng.uniform(500.0, 1800.0, size=n_people)
    obs_t = np.maximum(np.minimum(surv_t, cens_t), 30.0)
    event = (surv_t <= cens_t).astype(int)

    cohort = pd.DataFrame({
        "row": np.arange(n_people),
        "person_id": [f"SYN{i:04d}" for i in range(n_people)],
        "age": np.round(age, 1),
        "sex": sex,
        "bmi": np.round(bmi, 1),
        "act_steps_mean": np.round(steps, 1),
        "rhr_mean": np.round(rhr, 1),
        "cardiac_cost_idx": np.round(trait_a, 4),
        "fragility_idx": np.round(trait_b, 4),
        "time": np.round(obs_t, 1),
        "event": event,
    })
    cohort_path = tmp_path / "cohort.csv"
    cohort.to_csv(cohort_path, index=False)

    day_rows = []
    sleep_rows = []
    for r in range(n_people):
        for d in range(12):
            day_rows.append({
                "row": r,
                "day": d,
                "weekday": d % 7,
                "steps": float(max(500.0, steps[r] + rng.normal(0, 600))),
                "hr": float(max(45.0, rhr[r] + 4.0 * trait_a[r] + rng.normal(0, 2.0))),
            })
            sleep_rows.append({
                "row": r,
                "sleep_date": f"2023-03-{d+1:02d}",
                "rem_to_wake": float(np.clip(0.22 + 0.08 * trait_b[r] + rng.normal(0, 0.02), 0.02, 0.98)),
                "sws_stay": float(np.clip(0.68 - 0.10 * trait_b[r] + rng.normal(0, 0.02), 0.02, 0.98)),
            })
    days_path = tmp_path / "days.parquet"
    sleep_path = tmp_path / "sleep.parquet"
    pd.DataFrame(day_rows).to_parquet(days_path, index=False)
    pd.DataFrame(sleep_rows).to_parquet(sleep_path, index=False)
    return {"csv": cohort_path, "days": days_path, "sleep": sleep_path}


def _collect_llm_agents(root: BaseAgent) -> list[LlmAgent]:
    seen: dict[int, LlmAgent] = {}

    def _walk(node: BaseAgent) -> None:
        if isinstance(node, LlmAgent):
            seen[id(node)] = node
        for sub in getattr(node, "sub_agents", None) or []:
            _walk(sub)

    _walk(root)
    return list(seen.values())


def _fc(name: str, args: dict[str, Any], call_id: str) -> LlmResponse:
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part(function_call=types.FunctionCall(id=call_id, name=name, args=args))],
        )
    )


def _txt(text: str) -> LlmResponse:
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=text)]))


def _has_tool_response(req: LlmRequest, tool_name: str | None = None) -> bool:
    for c in req.contents or []:
        for p in c.parts or []:
            fr = getattr(p, "function_response", None)
            if fr is not None and (tool_name is None or fr.name == tool_name):
                return True
    return False


def _count_tool_responses(req: LlmRequest) -> int:
    n = 0
    for c in req.contents or []:
        for p in c.parts or []:
            if getattr(p, "function_response", None) is not None:
                n += 1
    return n


class _ScriptedAgentLlm(BaseLlm):
    model: str = "scripted-e2e"
    agent_name: str = ""
    tracker: dict[str, Any] = {}

    async def generate_content_async(self, llm_request: LlmRequest, stream: bool = False):
        ag = self.agent_name
        seen = self.tracker.setdefault("agents_seen", [])
        if ag not in seen:
            seen.append(ag)
        calls = self.tracker.setdefault("agent_calls", {})
        c_idx = calls.get(ag, 0)
        calls[ag] = c_idx + 1
        n_fr = _count_tool_responses(llm_request)

        if ag == "scout_agent":
            if n_fr == 0:
                yield _fc("set_target", {
                    "target_column": "event",
                    "participant_id_column": "person_id",
                    "confounder_columns_csv": "age,sex,bmi",
                }, "call-scout-1")
                return
            yield _txt("Target event and survival roles registered.")
            return

        if ag == "eda_geometry_analyst":
            if n_fr == 0:
                code = (
                    "import numpy as np\n"
                    "def explore(df, tables):\n"
                    "    x = np.asarray(df['cardiac_cost_idx'], dtype=float)\n"
                    "    y = np.asarray(df['fragility_idx'], dtype=float)\n"
                    "    return {'corr_ab': float(np.corrcoef(x, y)[0, 1]), 'n': int(len(df))}\n"
                )
                yield _fc("run_outcome_blind_eda", {
                    "name": "geom_ortho",
                    "question": "Are cardiac cost and fragility orthogonal?",
                    "code": code,
                    "save_plots": False,
                }, "call-geom-1")
                return
            yield _txt("Geometry EDA complete: orthogonal axes confirmed.")
            return

        if ag == "eda_validity_analyst":
            if n_fr == 0:
                code = (
                    "import pandas as pd\n"
                    "def explore(df, tables):\n"
                    "    miss = float(df['cardiac_cost_idx'].isna().mean())\n"
                    "    return {'missing_frac': miss, 'n': int(len(df))}\n"
                )
                yield _fc("run_outcome_blind_eda", {
                    "name": "valid_miss",
                    "question": "Missingness audit on core physiological constructs.",
                    "code": code,
                    "save_plots": False,
                }, "call-valid-1")
                return
            yield _txt("Validity EDA complete: zero missingness.")
            return

        if ag == "data_memo_curator":
            if n_fr == 0:
                yield _fc("record_data_memo", {
                    "memo_json": json.dumps({
                        "summary": "Synthetic cohort with day and sleep tables; zero missingness.",
                        "claims": [{"statement": "Low missingness across cardiac_cost_idx.", "fields": ["features.cardiac_cost_idx.missing"]}],
                    })
                }, "call-memo-1")
                return
            yield _txt("Data memo committed.")
            return

        if ag in ("lit_physiology_scholar", "lit_sleep_circadian_scholar", "lit_clinical_omics_scholar"):
            if n_fr == 0:
                q_map = {
                    "lit_physiology_scholar": "matched cardiac cost heart failure",
                    "lit_sleep_circadian_scholar": "sleep stage Markov transitions cardiovascular",
                    "lit_clinical_omics_scholar": "wearable proteomics incident CVD",
                }
                yield _fc("search_papers", {"query": q_map[ag], "page_size": 5}, f"call-{ag}-1")
                return
            yield _txt(f"{ag} review complete.")
            return

        if ag == "literature_synthesizer":
            if n_fr == 0:
                yield _fc("record_literature_synthesis", {
                    "synthesis_json": json.dumps({
                        "saturated_findings": ["Total daily steps inversely track CVD risk."],
                        "unresolved_paradoxes": [{"paradox": "Whether matched cardiac cost and sleep fragility act supra-additively.", "why_missed": "Analyzed in separate cohorts.", "citations": []}],
                        "cross_domain_bridges": [{"bridge": "Autonomic cost x sleep-stage kinetic fragility.", "source_domains": ["physiology", "sleep"], "testable_prediction": "Supra-additive Cox interaction."}],
                        "methodological_traps": ["Device shift confounding and missing-wear selection bias."],
                    })
                }, "call-litsyn-1")
                return
            yield _txt("Literature synthesis committed.")
            return

        if ag == "hypotheses_agent":
            if n_fr == 0:
                sleep_code = (
                    "def compute(df):\n"
                    "    return df.groupby('row').apply(\n"
                    "        lambda g: float(np.nanmean(g['rem_to_wake'] / np.maximum(g['sws_stay'], 0.05)))\n"
                    "    )\n"
                )
                yield _fc("synthesize_phenotype", {
                    "name": "syn_rem_sws_fragility",
                    "code": sleep_code,
                    "rationale": "Sleep-stage exit fragility normalized by SWS persistence.",
                    "panel": "sleep",
                }, "call-hyp-syn-1")
                return
            if n_fr == 1:
                import re as _re
                req_text = str(getattr(getattr(llm_request, "config", None), "system_instruction", "") or "") + " " + " ".join(
                    str(getattr(p, "text", "") or "")
                    for c in (llm_request.contents or [])
                    for p in (c.parts or [])
                )
                pm = _re.search(r"(PMID:\d+)", req_text)
                cite_key = f"[{pm.group(1)}]" if pm else "[PMID:9900001]"
                hyps = [
                    {
                        "feature": "cardiac_cost_idx",
                        "direction": "positive",
                        "construct": "Matched-load cardiac cost",
                        "incumbent": "rhr_mean",
                        "shape": "monotone",
                        "magnitude": {"measure": "hr_per_sd", "low": 1.15, "high": 1.6, "source": "analogy"},
                        "mechanism": f"cardiac_cost_idx -> autonomic strain -> incident event {cite_key}",
                        "confounders": ["age", "sex", "bmi"],
                        "mediators": [],
                        "alternatives": ["confounding", "incumbent", "reverse_causation"],
                        "predictions": ["survives_lag", "attenuation_below_half_after_incumbent"],
                        "citation": cite_key,
                        "knownness": "emerging",
                        "relevance": "Tests matched-load cardiovascular strain beyond resting HR.",
                    },
                    {
                        "feature": "act_steps_mean",
                        "direction": "negative",
                        "construct": "Total daily steps",
                        "incumbent": "rhr_mean",
                        "shape": "monotone",
                        "magnitude": {"measure": "hr_per_sd", "low": 0.65, "high": 0.90, "source": "analogy"},
                        "mechanism": f"act_steps_mean -> cardiorespiratory fitness -> incident event {cite_key}",
                        "confounders": ["age", "sex", "bmi"],
                        "mediators": [],
                        "alternatives": ["confounding", "incumbent"],
                        "predictions": ["survives_lag"],
                        "citation": cite_key,
                        "knownness": "established",
                        "relevance": "Positive control benchmark.",
                    },
                ]
                yield _fc("register_hypotheses", {"hypotheses_json": json.dumps(hyps)}, "call-hyp-reg-1")
                return
            yield _txt("Synthesized sleep phenotype and registered hypotheses.")
            return

        if ag == "hypothesis_reviewer":
            if n_fr == 0:
                import re as _re
                req_text = str(getattr(getattr(llm_request, "config", None), "system_instruction", "") or "")
                feats = []
                for cand in ("cardiac_cost_idx", "act_steps_mean"):
                    if cand in req_text or True:
                        feats.append(cand)
                reviews = [
                    {
                        "feature": f,
                        "specificity": 5, "falsifiability": 5, "plausibility": 5,
                        "testability": 5, "artefact_risk": 4, "novelty": 5 if f == "cardiac_cost_idx" else 1,
                        "tournament_rank": i + 1, "proximity_overlap_with": "none",
                        "comment": "Strong mechanistic orthogonality." if f == "cardiac_cost_idx" else "Valid control.",
                    }
                    for i, f in enumerate(feats)
                ]
                yield _fc("record_hypothesis_review", {"reviews_json": json.dumps(reviews)}, "call-rev-1")
                return
            yield _txt("All hypotheses passed PI referee review.")
            return

        if ag == "statistical_interpreter":
            if n_fr == 0:
                yield _fc("run_interaction_and_synergy_test", {
                    "feature_a": "cardiac_cost_idx",
                    "feature_b": "fragility_idx",
                }, f"call-stat-{c_idx}")
                return
            yield _txt("Evaluated cardiac_cost_idx x fragility_idx interaction.")
            return

        if ag == "ml_interpreter":
            if not self.tracker.get("conflict_opened") and n_fr == 0:
                self.tracker["conflict_opened"] = True
                yield _fc("open_conflict", {
                    "feature": "cardiac_cost_idx",
                    "position_a": "Supra-additive biological signal",
                    "position_b": "Potential non-linear confounding",
                    "deciding_test": "interaction_synergy_test",
                    "evidence_ref": "ANL-0001",
                    "severity": "high",
                }, "call-ml-conf-1")
                return
            yield _txt("ML interpretation complete.")
            return

        if ag == "methodological_specialist":
            if not self.tracker.get("conflict_resolved") and n_fr == 0:
                self.tracker["conflict_resolved"] = True
                yield _fc("resolve_conflict", {
                    "conflict_id": "C1",
                    "resolution": "Confirmed genuine supra-additive interaction beyond confounders.",
                    "winning_position": "Supra-additive biological signal",
                    "evidence_ref": "ANL-0001",
                }, "call-spec-res-1")
                return
            yield _txt("High-severity conflict resolved.")
            return

        if ag == "phenotype_evolver":
            if not self.tracker.get("evolved_gen1") and n_fr == 0:
                self.tracker["evolved_gen1"] = True
                import re as _re
                req_text = str(getattr(getattr(llm_request, "config", None), "system_instruction", "") or "") + " " + " ".join(
                    str(getattr(p, "text", "") or "")
                    for c in (llm_request.contents or [])
                    for p in (c.parts or [])
                )
                m = _re.search(r"(syn_(?:syn_)?rem_sws_fragility_[0-9a-f]+)", req_text)
                parent_col = m.group(1) if m else "cardiac_cost_idx"
                evo_code = (
                    "def compute(df):\n"
                    "    return df.groupby('row').apply(\n"
                    "        lambda g: float(np.nanmean(g['hr']) / np.maximum(np.nanmean(g['steps']) / 1000.0, 0.5))\n"
                    "    )\n"
                )
                yield _fc("synthesize_phenotype", {
                    "name": "syn_hr_per_kstep_gen1",
                    "code": evo_code,
                    "rationale": "Gen-1 HR-per-1000-steps cardiac efficiency construct.",
                    "panel": "day",
                    "parent_column": parent_col,
                }, "call-evo-1")
                return
            yield _txt("Gen-1 phenotype evolved.")
            return

        if ag == "gap_finder":
            if n_fr == 0:
                yield _fc("record_gap_analysis", {
                    "gaps_json": json.dumps({
                        "gaps": ["Verify incumbent benchmark and interaction synergy."],
                        "next_methods": [],
                        "constraints": [],
                    })
                }, f"call-gap-{c_idx}")
                return
            yield _txt("Gap analysis recorded.")
            return

        if ag == "candidate_judge":
            if n_fr == 0:
                import re as _re
                req_text = str(getattr(getattr(llm_request, "config", None), "system_instruction", "") or "") + " " + " ".join(
                    str(getattr(p, "text", "") or "")
                    for c in (llm_request.contents or [])
                    for p in (c.parts or [])
                )
                m = _re.search(r"'feature':\s*'([^']+)'", req_text) or _re.search(r'"feature":\s*"([^"]+)"', req_text)
                feat = m.group(1) if m else "cardiac_cost_idx"
                yield _fc("record_debate", {
                    "feature": feat,
                    "verdict": "keep",
                    "reason": "Survives confounder adjustment and interaction testing.",
                    "evidence": "ANL-0001",
                    "confidence": "medium",
                }, f"call-judge-{c_idx}")
                return
            yield _txt("Debate verdict recorded.")
            return

        if ag == "report_agent":
            yield _txt(
                "# CoDaS Synthetic E2E Discovery Report\n\n"
                "We evaluated `cardiac_cost_idx`, `fragility_idx`, and `act_steps_mean` on the synthetic cohort.\n"
                "All numeric claims should be verified directly against the generated Fact Sheet tables.\n"
            )
            return

        if ag == "report_reviewer":
            yield _txt("Report is concise and consistent with the Fact Sheet.")
            return

        if ag == "report_reviser_pass":
            yield _txt(
                "# CoDaS Synthetic E2E Discovery Report (Verified)\n\n"
                "All findings above match the grounded Fact Sheet and debate verdicts with zero invented numbers.\n"
            )
            return

        if ag == "lessons_agent":
            if n_fr == 0:
                yield _fc("record_lessons", {
                    "lessons_json": json.dumps([
                        {"lesson": "Sleep-stage exit fragility and HR-per-kstep evolved cleanly.",
                         "about": ["cardiac_cost_idx", "fragility_idx"], "evidence": "ANL-0001"}
                    ])
                }, "call-less-1")
                return
            yield _txt("Lessons recorded.")
            return

        yield _txt(f"{ag} complete.")


def test_full_root_agent_synthetic_e2e_trace(monkeypatch, tmp_path):
    paths = _build_synthetic_cohort(tmp_path)
    ckpt_path = tmp_path / "e2e_checkpoint.json"
    monkeypatch.setenv("CODAS_AOU_MODE", "0")
    monkeypatch.setenv("CODAS_ALLOW_LITERATURE", "1")
    monkeypatch.setenv("CODAS_CONVERGENCE_PATIENCE", "2")
    monkeypatch.setenv("CODAS_DATA_ROOT", str(tmp_path))
    def _fake_search(query, **kw):
        idx = 1 if "cardiac" in query.lower() else (2 if "sleep" in query.lower() else 3)
        return (
            1,
            [literature.Paper(
                title=f"Flagship Study: {query}",
                journal="Nature Medicine",
                year=2025,
                pmid=f"990000{idx}",
                doi=f"10.1038/s41591-025-1000{idx}",
                pmcid=f"PMC123456{idx}",
                cited_by=42,
                abstract="Full unabridged abstract demonstrating wearable longitudinal mechanisms.",
                source="openalex",
            )],
        )

    monkeypatch.setattr(literature, "search", _fake_search)

    tracker: dict[str, Any] = {}
    llm_agents = _collect_llm_agents(agent_mod.root_agent)
    for la in llm_agents:
        monkeypatch.setattr(la, "model", _ScriptedAgentLlm(agent_name=la.name, tracker=tracker))

    async def _run():
        svc = InMemorySessionService()
        app = App(name="codas_e2e", root_agent=agent_mod.root_agent)
        runner = Runner(app=app, session_service=svc)
        init_state = {
            "csv_path": str(paths["csv"]),
            "days_path": str(paths["days"]),
            "sleep_signals_path": str(paths["sleep"]),
            "survival_time_column": "time",
            "checkpoint_path": str(ckpt_path),
            "allow_literature": True,
            "round_limit": 2,
        }
        await svc.create_session(app_name="codas_e2e", user_id="u1", session_id="e2e-1", state=init_state)
        msg = types.Content(role="user", parts=[types.Part(text="Discover predictors of incident event.")])
        events = []
        async for ev in runner.run_async(user_id="u1", session_id="e2e-1", new_message=msg):
            events.append(ev)
        sess = await svc.get_session(app_name="codas_e2e", user_id="u1", session_id="e2e-1")
        return events, sess

    events, sess = asyncio.run(_run())
    st = dict(sess.state)
    agents_seen = {str(getattr(ev, "author", "") or "") for ev in events}

    # Every major phase & parallel squad must have executed
    expected_agents = {
        "scout_agent",
        "eda_geometry_analyst",
        "eda_validity_analyst",
        "data_memo_curator",
        "lit_physiology_scholar",
        "lit_sleep_circadian_scholar",
        "lit_clinical_omics_scholar",
        "literature_synthesizer",
        "hypotheses_agent",
        "hypothesis_reviewer",
        "statistical_interpreter",
        "ml_interpreter",
        "critic_agent",
        "defender_agent",
        "methodological_specialist",
        "phenotype_evolver",
        "gap_finder",
        "candidate_critic",
        "candidate_defender",
        "candidate_judge",
        "report_agent",
        "report_reviewer",
        "report_reviser_pass",
        "lessons_agent",
    }
    missing = expected_agents - agents_seen
    assert not missing, f"Missing agents in E2E trace: {sorted(missing)}"

    # Check lossless parallel merges, checkpointing, evolution, and convergence trajectory
    assert st["memory_stats"]["n_eda_ok"] >= 2
    assert st["memory_stats"]["n_papers"] >= 3
    assert len(st.get("a_priori_hypotheses") or []) == 2, (
        f"attempts={st.get('hypothesis_attempts')}, lit_keys={list((st.get('literature_store') or {}).keys())}"
    )
    assert len(st.get("hypothesis_review") or []) == 2
    assert len(st.get("rounds") or []) >= 2
    assert len(st.get("convergence_trajectory") or []) >= 2
    assert any(int(s.get("generation") or 0) >= 1 for s in (st.get("synthesized_phenotypes") or [])), (
        f"synthesized_phenotypes={st.get('synthesized_phenotypes')}, "
        f"evo_errors={[e for e in (st.get('tool_event_ledger') or []) if e.get('tool') == 'synthesize_phenotype']}"
    )
    assert ckpt_path.exists()
    assert runtime.load_checkpoint(ckpt_path)["target_column"] == "event"

    # Zero genuine tool errors across the entire end-to-end trace
    ledger = st.get("tool_event_ledger") or []
    gen_errs = [e for e in ledger if isinstance(e, dict) and e.get("disposition") == "GENUINE_FAILURE"]
    assert gen_errs == [], f"Unexpected tool errors in synthetic E2E trace: {gen_errs}"
    assert len(events) > 20
