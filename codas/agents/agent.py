"""Google ADK agent graph for CoDaS.

The Orchestrator coordinates state transitions across six phases, with all agents sharing one memory
(``session.state``), one Fact Sheet, and one deterministic tool set:

    root_agent  (SequentialAgent, the Orchestrator)
    ├─ Phase A  data_understanding  (SequentialAgent)
    │    ├─ scout_agent ............ profiles, chooses target/roles, set_target -> memory (lite)
    │    ├─ data_analyst_agent ..... data-understanding memo, each claim checked against the data summary
    │    ├─ hypotheses_agent ....... literature anchoring; registers a-priori hypotheses (frontier/HIGH)
    │    ├─ hypothesis_reviewer .... independent referee rubric scores (frontier/HIGH)
    │    └─ hypothesis_gate ........ conditional pre-discovery revision/pruning for flawed hypotheses
    ├─ Phase B&C  discovery_loop  (LoopAgent, up to CODAS_MAX_DISCOVERY_ROUNDS)
    │    ├─ search_agent ........... deterministic SearchRunner off the event loop -> appends round
    │    ├─ method_runner .......... deterministic MethodRunner off the event loop -> stat + ML pools
    │    ├─ dual_track  (ParallelAgent)        # statistical ∥ ML interpretation (fast tier, off-loop tools)
    │    │    ├─ statistical_interpreter
    │    │    └─ ml_interpreter
    │    ├─ critic_agent ........... adversarial validation (frontier, attack with tools)
    │    ├─ defender_agent ......... adversarial validation (reasoning, defend from evidence)
    │    ├─ gap_finder ............. open questions -> next methods and constraints (reasoning)
    │    └─ gapcheck_agent ......... deterministic GapCheckRunner -> escalate ends the loop
    └─ Phase D/E/F  reporting  (SequentialAgent)
         ├─ candidate_debate ....... parallel per-candidate critic (frontier) -> defender (reasoning)
         ├─ deep_research (ParallelAgent)      # mechanism_agent ∥ novelty_agent
         ├─ strategy_agent ......... operational recommendations (reasoning)
         ├─ artifact_agent ......... deterministic ArtifactRunner (tables & fact-sheet view)
         ├─ report_agent -> report_reviewer (frontier) -> report_reviser (GroundingGuardedReviser loop)
         └─ lessons_agent .......... cross-outcome methodological lessons (lite)

Every agent after the Scout sees only its own turn plus the memory keys its instruction names
(``include_contents="none"``), so prompts stay bounded however long the run.

Numbers come only from the deterministic tools in ``tools.py`` (engine = ``codas.core``). Every heavy
synchronous tool is wrapped off the asyncio event loop so parallel branches and outcome timeouts remain
responsive. Prompts live in ``prompts.py``; guardrails/logging in ``callbacks.py``; session execution in
``runtime.py``.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import os
from typing import Any, AsyncGenerator

# ADK 2.4 marks SequentialAgent / LoopAgent / ParallelAgent as deprecated in favour of Workflow, but
# — per ADK's own deprecation notice — "Workflow cannot yet be used as an LlmAgent sub-agent". CoDaS
# nests these as sub-agents (the loop and the phase pipelines sit inside the root SequentialAgent), so
# the Workflow replacement cannot express this graph yet. We therefore pin google-adk (see
# pyproject.toml / requirements-lock.txt) and keep the current, correct API until Workflow supports
# nested sub-agents.
from google.adk.agents import LlmAgent, LoopAgent, ParallelAgent, SequentialAgent
from google.adk.models import BaseLlm, Gemini, LlmRequest, LlmResponse
from google.genai import types
from google.genai.types import HttpRetryOptions

from codas.aou.privacy import check_llm_backend
from codas.agents import prompts
from codas.agents.callbacks import (
    after_tool_logger,
    before_model_logger,
    before_tool_guardrail,
    make_after_model_tool_guard,
    remember_goal,
    report_grounding_audit,
)
from codas.agents.tools import (
    ANALYSIS_TOOLS,
    check_convergence,
    consult_advisor,
    data_detail,
    declare_confounders,
    define_phenotype,
    exclude_features,
    open_conflict,
    post_agent_message,
    preview_columns,
    profile_dataset,
    propose_feature,
    query_pathway_knowledge,
    read_paper_fulltext,
    record_literature_synthesis,
    register_hypotheses,
    resolve_conflict,
    run_codeact_analysis,
    run_competing_risk_analysis,
    run_counterfactual_falsification,
    run_discovery,
    run_discovery_round,
    run_discovery_stability_audit,
    run_dose_response,
    run_drug_naive_sensitivity,
    run_equity_audit,
    run_incumbent_benchmark,
    run_interaction_and_synergy_test,
    run_missingness_audit,
    run_mixed_model,
    run_multiomics_triangulation,
    run_multivariable_model,
    run_negative_control_audit,
    run_nonlinear_model,
    run_outcome_blind_eda,
    run_ph_diagnostics,
    run_sensitivity_battery,
    run_subgroup_analysis,
    run_survival_screen,
    run_trajectory_analysis,
    run_within_between_decomposition,
    record_data_memo,
    record_debate,
    record_gap_analysis,
    record_hypothesis_review,
    record_lessons,
    run_method,
    search_literature,
    search_papers,
    set_target,
    synthesize_phenotype,
    update_working_hypothesis,
    withdraw_hypothesis,
)
from codas.agents.runners import (
    ArtifactRunner,
    CandidateDebate,
    ContractGuardedAgent,
    DeepResearchGate,
    EDAQualityGate,
    EvolutionGate,
    GapCheckRunner,
    GroundingGuardedReviser,
    GuardedLoopAgent,
    GuardedSequentialAgent,
    HypothesisGate,
    MacroPivotGate,
    MethodRunner,
    ParallelStateMerger,
    PhaseBEntryGate,
    SearchRunner,
    SpecialistRouter,
    SupervisorMonitor,
)
from codas.core import methods, model_tiers
from codas.core.settings import load_local_env

load_local_env()

_MODEL_RETRY = HttpRetryOptions(
    attempts=int(os.getenv("CODAS_MODEL_RETRY_ATTEMPTS", "8")),
    initial_delay=float(os.getenv("CODAS_MODEL_RETRY_INITIAL_DELAY", "2")),
    max_delay=float(os.getenv("CODAS_MODEL_RETRY_MAX_DELAY", "60")),
    exp_base=2.0,
    http_status_codes=[408, 429, 500, 502, 503, 504],
)
_FALLBACK_CODES = {404, 408, 429, 500, 502, 503, 504}
MODEL_TIMEOUT_S = float(os.getenv("CODAS_MODEL_TIMEOUT_S", "240"))
MODEL_TIMEOUT_RETRIES = int(os.getenv("CODAS_MODEL_TIMEOUT_RETRIES", "2"))
LOGGER = logging.getLogger("codas.agents")


class ModelTimeout(TimeoutError):
    code = 408


async def _within(agen: AsyncGenerator[LlmResponse, None], seconds: float) -> AsyncGenerator[LlmResponse, None]:
    """Yield from ``agen``, raising ModelTimeout when the next chunk takes longer than ``seconds``."""
    it = agen.__aiter__()
    try:
        while True:
            try:
                yield await asyncio.wait_for(it.__anext__(), timeout=seconds)
            except StopAsyncIteration:
                return
            except asyncio.TimeoutError as exc:
                raise ModelTimeout(f"no response within {seconds:.0f} s") from exc
    finally:
        await agen.aclose()


def _without_thinking(request: LlmRequest, exc: Exception) -> LlmRequest | None:
    """The request without its thinking level, when ``exc`` says the model does not accept that level;
    None otherwise (or when the request has no thinking level to drop)."""
    config = getattr(request, "config", None)
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code != 400 or "thinking" not in str(exc).lower() or getattr(config, "thinking_config", None) is None:
        return None
    return request.model_copy(update={"config": config.model_copy(update={"thinking_config": None})})


def _with_flex_headers(request: LlmRequest, enabled: bool) -> LlmRequest:
    """Return a copy of ``request`` with Vertex AI Flex PayGo HTTP headers added (or removed)."""
    config = getattr(request, "config", None) or types.GenerateContentConfig()
    http_opts = getattr(config, "http_options", None) or types.HttpOptions()
    headers = dict(getattr(http_opts, "headers", None) or {})
    if enabled:
        headers.update(model_tiers.FLEX_HEADERS)
    else:
        for k in model_tiers.FLEX_HEADERS:
            headers.pop(k, None)
    new_opts = http_opts.model_copy(update={"headers": headers or None})
    return request.model_copy(update={"config": config.model_copy(update={"http_options": new_opts})})


def _can_try_flex(model_name: str) -> bool:
    return (model_tiers.flex_enabled()
            and os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").strip().upper() == "TRUE"
            and not model_name.strip().lower().startswith("claude")
            and model_name not in model_tiers.NO_FLEX_MODELS)


class FallbackLlm(BaseLlm):
    """Tries ``models`` in order with smart Vertex AI Flex PayGo support:

    * When ``CODAS_VERTEX_FLEX`` is active on Vertex AI, attaches Flex PayGo headers (50% cost discount) for
      any model not yet known to reject Flex.
    * If Vertex AI returns HTTP 400 ("Flex API is not supported"), remembers that model in
      ``model_tiers.NO_FLEX_MODELS`` and immediately retries on standard PayGo (zero repeated 400 overhead).
    * If Flex hits 429 (capacity shed), falls back to standard PayGo on the SAME model before moving on.
    * When a model fails with 404/429 or stalls past ``MODEL_TIMEOUT_S``, moves to the next configured model.
    * A model refusing the thinking level is retried once without ``thinking_config``.
    """

    models: list[BaseLlm]
    tier: str = "fast"
    timeout_s: float = MODEL_TIMEOUT_S
    timeout_retries: int = MODEL_TIMEOUT_RETRIES

    async def generate_content_async(self, llm_request: LlmRequest, stream: bool = False
                                     ) -> AsyncGenerator[LlmResponse, None]:
        for i, llm in enumerate(self.models):
            if isinstance(llm, Gemini) or str(getattr(llm, "model", "") or "").strip().lower().startswith("gemini"):
                model_tiers.assert_gemini_4_only(llm.model)
            use_flex = _can_try_flex(llm.model)
            request = llm_request.model_copy(update={"model": llm.model})
            if use_flex:
                request = _with_flex_headers(request, True)
            attempt = 0
            while attempt <= self.timeout_retries:
                produced = False
                try:
                    async for response in _within(llm.generate_content_async(request, stream=stream), self.timeout_s):
                        produced = True
                        yield response
                    return
                except ModelTimeout:
                    if produced:
                        raise
                    if use_flex:
                        LOGGER.info("model %s Flex timed out; retrying on standard tier", llm.model)
                        use_flex = False
                        request = _with_flex_headers(request, False)
                        continue
                    attempt += 1
                    LOGGER.warning("model %s: %s (try %d of %d)", llm.model, "no response within "
                                   f"{self.timeout_s:.0f} s", attempt, self.timeout_retries + 1)
                    if attempt <= self.timeout_retries:
                        continue
                    if i == len(self.models) - 1:
                        raise
                    break
                except Exception as exc:  # noqa: BLE001 - re-raised unless another tier/model can serve the call
                    if not produced and use_flex and model_tiers.is_flex_unsupported_error(exc):
                        LOGGER.info("model %s does not yet support Vertex Flex PayGo; using standard tier", llm.model)
                        model_tiers.NO_FLEX_MODELS.add(llm.model)
                        use_flex = False
                        request = _with_flex_headers(request, False)
                        continue
                    plain = None if produced else _without_thinking(request, exc)
                    if plain is not None:
                        # Never silently strip thinking on frontier/reasoning agents when another reasoning-capable
                        # fallback candidate exists; only strip thinking as a last-model fallback (and log explicitly).
                        if self.tier in ("frontier", "reasoning") and i < len(self.models) - 1:
                            LOGGER.warning(
                                "[THINKING_GUARD] model %s rejected thinking_config on %s tier; "
                                "switching to next reasoning fallback %s rather than stripping thinking",
                                llm.model, self.tier, self.models[i + 1].model,
                            )
                            break
                        LOGGER.warning(
                            "[THINKING_DOWNGRADE] model %s does not accept thinking_config (tier=%s, final fallback); "
                            "retrying without thinking_config",
                            llm.model, self.tier,
                        )
                        request = plain
                        continue
                    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
                    if not produced and use_flex and code in (429, 503):
                        LOGGER.info("model %s Flex capacity shed (%s); falling back to standard tier", llm.model, code)
                        use_flex = False
                        request = _with_flex_headers(request, False)
                        continue
                    if produced or (code not in _FALLBACK_CODES and not isinstance(exc, (ConnectionError, TimeoutError, OSError))) or i == len(self.models) - 1:
                        raise
                    break
            LOGGER.warning("model %s unavailable; retrying the call on %s", llm.model, self.models[i + 1].model)


def _single_model(name: str) -> BaseLlm:
    """Gemini by default; a ``claude-*`` name is served as Claude on Vertex AI (Model Garden), using
    GOOGLE_CLOUD_PROJECT / GOOGLE_CLOUD_LOCATION and requiring the ``anthropic[vertex]`` package."""
    if name.strip().lower().startswith("claude"):
        from google.adk.models.anthropic_llm import Claude

        return Claude(model=name.strip())
    return Gemini(model=name.strip(), retry_options=_MODEL_RETRY)


def _make_model(name: str, *fallbacks: str, tier: str = "fast") -> BaseLlm:
    """``name``, falling back to ``fallbacks`` and then to CODAS_GEMINI_FALLBACK_MODELS (comma-separated)
    when it is out of capacity or not served."""
    extra = [m.strip() for m in os.getenv("CODAS_GEMINI_FALLBACK_MODELS", "").split(",") if m.strip()]
    names = list(dict.fromkeys(n.strip() for n in (name, *fallbacks, *extra) if n and n.strip()))
    # Even a single model is wrapped, so every call has the response timeout and Flex handling.
    return FallbackLlm(model=names[0], models=[_single_model(n) for n in names], tier=tier)


check_llm_backend()  # AoU mode: refuse to build the graph on a backend outside the workspace project
MODELS = {tier: _make_model(*model_tiers.fallback_order(tier), tier=tier) for tier in model_tiers.TIERS}
FRONTIER_MODEL = MODELS["frontier"]
REASONING_MODEL = MODELS["reasoning"]
FAST_MODEL = MODELS["fast"]
LITE_MODEL = MODELS["lite"]
MAX_DISCOVERY_ROUNDS = int(os.getenv("CODAS_MAX_DISCOVERY_ROUNDS", "8"))


def _off_the_loop(fn):
    """An async twin of a synchronous tool with identical name, signature and docstring: ADK runs sync
    tools on the asyncio event loop, freezing parallel branches and outcome timeouts; wrapping in
    ``asyncio.to_thread`` keeps every analysis, DSL and I/O tool non-blocking."""
    @functools.wraps(fn)
    async def run(*args, **kwargs):
        return await asyncio.to_thread(fn, *args, **kwargs)

    return run


# Off-loop async twins for all potentially slow computation / I/O tools.
_ASYNC_PROFILE = _off_the_loop(profile_dataset)
_ASYNC_DEFINE_PHENOTYPE = _off_the_loop(define_phenotype)
_ASYNC_SYNTHESIZE_PHENOTYPE = _off_the_loop(synthesize_phenotype)
_ASYNC_PROPOSE_FEATURE = _off_the_loop(propose_feature)
_ASYNC_REGISTER_HYPOTHESES = _off_the_loop(register_hypotheses)
_ASYNC_SEARCH_PAPERS = _off_the_loop(search_papers)
_ASYNC_READ_PAPER_FULLTEXT = _off_the_loop(read_paper_fulltext)
_ASYNC_SEARCH_LITERATURE = _off_the_loop(search_literature)
_ASYNC_OUTCOME_BLIND_EDA = _off_the_loop(run_outcome_blind_eda)
_ASYNC_SURVIVAL_SCREEN = _off_the_loop(run_survival_screen)
_ASYNC_SUBGROUP = _off_the_loop(run_subgroup_analysis)
_ASYNC_MULTIVARIABLE = _off_the_loop(run_multivariable_model)
_ASYNC_NONLINEAR = _off_the_loop(run_nonlinear_model)
_ASYNC_DOSE_RESPONSE = _off_the_loop(run_dose_response)
_ASYNC_MIXED = _off_the_loop(run_mixed_model)
_ASYNC_WITHIN_BETWEEN = _off_the_loop(run_within_between_decomposition)
_ASYNC_INCUMBENT_BENCHMARK = _off_the_loop(run_incumbent_benchmark)
_ASYNC_INTERACTION_SYNERGY = _off_the_loop(run_interaction_and_synergy_test)
_ASYNC_SENSITIVITY_BATTERY = _off_the_loop(run_sensitivity_battery)
_ASYNC_TRAJECTORY = _off_the_loop(run_trajectory_analysis)
_ASYNC_PH_DIAGNOSTICS = _off_the_loop(run_ph_diagnostics)
_ASYNC_MISSINGNESS_AUDIT = _off_the_loop(run_missingness_audit)
_ASYNC_EQUITY_AUDIT = _off_the_loop(run_equity_audit)
_ASYNC_COMPETING_RISK = _off_the_loop(run_competing_risk_analysis)
_ASYNC_NEGATIVE_CONTROL_AUDIT = _off_the_loop(run_negative_control_audit)
_ASYNC_COUNTERFACTUAL_FALSIFICATION = _off_the_loop(run_counterfactual_falsification)
_ASYNC_DRUG_NAIVE_SENSITIVITY = _off_the_loop(run_drug_naive_sensitivity)
_ASYNC_QUERY_PATHWAY = _off_the_loop(query_pathway_knowledge)
_ASYNC_MULTIOMICS_TRIANGULATION = _off_the_loop(run_multiomics_triangulation)
_ASYNC_CODEACT_ANALYSIS = _off_the_loop(run_codeact_analysis)
_ASYNC_STABILITY_AUDIT = _off_the_loop(run_discovery_stability_audit)
_ASYNC_CONSULT_ADVISOR = _off_the_loop(consult_advisor)
_ASYNC_RUN_METHOD = _off_the_loop(run_method)
_ASYNC_ANALYSIS_TOOLS = [
    _ASYNC_SURVIVAL_SCREEN, _ASYNC_SUBGROUP, _ASYNC_MULTIVARIABLE,
    _ASYNC_NONLINEAR, _ASYNC_DOSE_RESPONSE, _ASYNC_MIXED, _ASYNC_WITHIN_BETWEEN,
    _ASYNC_INCUMBENT_BENCHMARK, _ASYNC_SENSITIVITY_BATTERY, _ASYNC_TRAJECTORY,
    _ASYNC_PH_DIAGNOSTICS, _ASYNC_MISSINGNESS_AUDIT, _ASYNC_EQUITY_AUDIT,
    _ASYNC_COMPETING_RISK, _ASYNC_CODEACT_ANALYSIS,
]


def _agent(
    name: str,
    description: str,
    instruction: str,
    *,
    tier: str = "fast",
    thinking: str | None = None,
    temperature: float | None = None,
    tools: list | None = None,
    output_key: str | None = None,
    after_agent: Any = None,
    before_agent: Any = None,
    include_contents: str = "none",
    context_phase: str = "BC",
) -> LlmAgent:
    """Construct an LlmAgent with role-calibrated tier, thinking, temperature, phase-scoped context, and guardrails."""
    if include_contents == "none":
        header = (
            prompts.PHASE_A_CONTEXT if context_phase == "A"
            else prompts.PHASE_DEF_CONTEXT if context_phase == "DEF"
            else prompts.PHASE_BC_CONTEXT
        )
        instruction = header + instruction
    cfg_kwargs: dict[str, Any] = {
        "thinking_config": types.ThinkingConfig(
            thinking_level=thinking or model_tiers.THINKING[tier],
            include_thoughts=True,
        ),
    }
    if temperature is not None:
        cfg_kwargs["temperature"] = float(temperature)
    kwargs: dict[str, Any] = dict(
        name=name,
        model=MODELS[tier],
        description=description,
        instruction=instruction,
        before_model_callback=before_model_logger,
        include_contents=include_contents,
        generate_content_config=types.GenerateContentConfig(**cfg_kwargs),
    )
    if tools:
        tool_names = {str(getattr(t, "__name__", getattr(t, "name", "")) or "").strip() for t in tools}
        tool_names.discard("")
        kwargs.update(
            tools=tools,
            after_model_callback=make_after_model_tool_guard(tool_names),
            before_tool_callback=before_tool_guardrail,
            after_tool_callback=after_tool_logger,
        )
    if output_key:
        kwargs["output_key"] = output_key
    if after_agent:
        kwargs["after_agent_callback"] = after_agent
    if before_agent:
        kwargs["before_agent_callback"] = before_agent
    return LlmAgent(**kwargs)


# --- Phase A: Parallel Deep EDA + Parallel Unabridged Literature + Combinatorial PI + Gate ------

scout_agent = _agent(
    "scout_agent",
    "Profiles the dataset and records the target and participant/time/confounder roles in memory.",
    prompts.SCOUT,
    tier="lite",
    thinking="LOW",
    temperature=0.1,
    tools=[_ASYNC_PROFILE, preview_columns, set_target],
    before_agent=remember_goal,
    include_contents="default",  # the first agent reads the user's task directly
)
scout_guarded = ContractGuardedAgent(
    name="scout_guarded",
    description="Guarantees scout_agent commits target_column via set_target.",
    required_key="target_column",
    nudge_message="You must call set_target once with the selected target and roles to proceed.",
    sub_agents=[scout_agent],
)
eda_geometry_analyst = _agent(
    "eda_geometry_analyst",
    "Parallel EDA specialist: PCA effective dimensionality, cross-modal orthogonality, bimodality & plots.",
    prompts.EDA_GEOMETRY_ANALYST,
    tier="reasoning",
    thinking="MEDIUM",
    temperature=0.15,
    tools=[data_detail, _ASYNC_OUTCOME_BLIND_EDA],
    output_key="eda_geometry_memo",
    context_phase="A",
)
eda_validity_analyst = _agent(
    "eda_validity_analyst",
    "Parallel EDA specialist: granularity, split-half reliability, wear/missingness & artefact traps.",
    prompts.EDA_VALIDITY_ANALYST,
    tier="reasoning",
    thinking="MEDIUM",
    temperature=0.15,
    tools=[data_detail, _ASYNC_OUTCOME_BLIND_EDA],
    output_key="eda_validity_memo",
    context_phase="A",
)
eda_squad = ParallelStateMerger(
    name="eda_squad",
    description="Parallel outcome-blind Python EDA squad (geometry ∥ validity) with lossless state merge.",
    sub_agents=[eda_geometry_analyst, eda_validity_analyst],
)
data_memo_curator = _agent(
    "data_memo_curator",
    "Reconciles parallel EDA squad findings against eda_digest into one verified data memo.",
    prompts.DATA_MEMO_CURATOR,
    tier="reasoning",
    thinking="MEDIUM",
    temperature=0.1,
    tools=[data_detail, record_data_memo],
    context_phase="A",
)
data_memo_curator_guarded = ContractGuardedAgent(
    name="data_memo_curator_guarded",
    description="Guarantees record_data_memo commits a verified data memo.",
    required_key="data_memo",
    nudge_message="Call record_data_memo once with exact eda_digest dotted field paths to commit the verified memo.",
    sub_agents=[data_memo_curator],
)
lit_physiology_scholar = _agent(
    "lit_physiology_scholar",
    "Parallel literature scholar: exercise physiology, autonomic gain, HR recovery hysteresis & CPET paradoxes.",
    prompts.LIT_PHYSIOLOGY_SCHOLAR,
    tier="frontier",
    thinking="MEDIUM",
    temperature=0.25,
    tools=[_ASYNC_SEARCH_PAPERS, _ASYNC_READ_PAPER_FULLTEXT, _ASYNC_SEARCH_LITERATURE],
    output_key="lit_physiology_notes",
    context_phase="A",
)
lit_sleep_circadian_scholar = _agent(
    "lit_sleep_circadian_scholar",
    "Parallel literature scholar: 30s sleep-stage Markov kinetics, PSG validation & circadian decoupling.",
    prompts.LIT_SLEEP_CIRCADIAN_SCHOLAR,
    tier="frontier",
    thinking="MEDIUM",
    temperature=0.25,
    tools=[_ASYNC_SEARCH_PAPERS, _ASYNC_READ_PAPER_FULLTEXT, _ASYNC_SEARCH_LITERATURE],
    output_key="lit_sleep_circadian_notes",
    context_phase="A",
)
lit_clinical_omics_scholar = _agent(
    "lit_clinical_omics_scholar",
    "Parallel literature scholar: plasma proteomics, cis-pQTL MR, clinical subtypes & cohort bias traps.",
    prompts.LIT_CLINICAL_OMICS_SCHOLAR,
    tier="frontier",
    thinking="MEDIUM",
    temperature=0.25,
    tools=[_ASYNC_SEARCH_PAPERS, _ASYNC_READ_PAPER_FULLTEXT, _ASYNC_SEARCH_LITERATURE],
    output_key="lit_clinical_omics_notes",
    context_phase="A",
)
literature_squad = ParallelStateMerger(
    name="literature_squad",
    description="Parallel 3-scholar unabridged literature review squad (physiology ∥ sleep ∥ clinical-omics).",
    sub_agents=[lit_physiology_scholar, lit_sleep_circadian_scholar, lit_clinical_omics_scholar],
)
literature_synthesizer = _agent(
    "literature_synthesizer",
    "Senior Nature/Nature Medicine synthesizer merging all 3 scholars' unabridged reviews into literature_synthesis.",
    prompts.LITERATURE_SYNTHESIZER,
    tier="frontier",
    thinking="MEDIUM",
    temperature=0.2,
    tools=[record_literature_synthesis],
    output_key="literature_review",
    context_phase="A",
)
literature_synthesizer_guarded = ContractGuardedAgent(
    name="literature_synthesizer_guarded",
    description="Guarantees record_literature_synthesis commits verified literature_synthesis.",
    required_key="literature_synthesis",
    nudge_message="Call record_literature_synthesis once with valid JSON covering saturated_findings, unresolved_paradoxes, cross_domain_bridges, and methodological_traps.",
    sub_agents=[literature_synthesizer],
    save_checkpoint_after=True,
)
hypotheses_agent = _agent(
    "hypotheses_agent",
    "Frontier PI combinatorial synthesizer recombining deep EDA geometry, unresolved literature paradoxes, and multimodal constructs.",
    prompts.HYPOTHESES,
    tier="frontier",
    thinking="MEDIUM",
    temperature=0.65,  # creative combinatorial ideation across orthogonal mechanisms
    tools=[_ASYNC_SEARCH_LITERATURE, _ASYNC_SEARCH_PAPERS, _ASYNC_READ_PAPER_FULLTEXT, _ASYNC_OUTCOME_BLIND_EDA,
           data_detail, declare_confounders, exclude_features,
           _ASYNC_PROPOSE_FEATURE, _ASYNC_DEFINE_PHENOTYPE, _ASYNC_SYNTHESIZE_PHENOTYPE, _ASYNC_REGISTER_HYPOTHESES],
    output_key="hypotheses",
    context_phase="A",
)
hypotheses_guarded = ContractGuardedAgent(
    name="hypotheses_guarded",
    description="Guarantees hypotheses_agent commits a_priori_hypotheses.",
    required_key="a_priori_hypotheses",
    nudge_message="Call register_hypotheses now to register your complete portfolio of hypotheses (1-2 controls + 4-7 novel mechanistic constructs).",
    sub_agents=[hypotheses_agent],
)
hypothesis_reviewer = _agent(
    "hypothesis_reviewer",
    "Nature/Nature Medicine Editor-in-Chief referee scoring validity, niche novelty, tournament rank & proximity.",
    prompts.HYPOTHESIS_REVIEWER,
    tier="frontier",
    thinking="MEDIUM",
    temperature=0.1,  # calibrated, reproducible scoring
    tools=[record_hypothesis_review],
    context_phase="A",
)
hypothesis_reviewer_guarded = ContractGuardedAgent(
    name="hypothesis_reviewer_guarded",
    description="Guarantees record_hypothesis_review scores every registered hypothesis.",
    required_key="hypothesis_review",
    nudge_message="Call record_hypothesis_review once covering every registered hypothesis with tournament_rank and proximity_overlap_with.",
    sub_agents=[hypothesis_reviewer],
)
hypothesis_reviser = _agent(
    "hypothesis_reviser",
    "Revises, withdraws, or synthesizes sharper niche replacements for referee-flagged hypotheses (outcome-blind).",
    prompts.HYPOTHESIS_REVISER,
    tier="reasoning",
    thinking="MEDIUM",
    temperature=0.3,
    tools=[withdraw_hypothesis, declare_confounders, _ASYNC_OUTCOME_BLIND_EDA, _ASYNC_SEARCH_PAPERS,
           _ASYNC_SYNTHESIZE_PHENOTYPE, _ASYNC_REGISTER_HYPOTHESES],
    context_phase="A",
)
hypothesis_post_reviewer = _agent(
    "hypothesis_post_reviewer",
    "Post-revision tournament re-scorer ensuring every revised/evolved hypothesis has verified referee scores and tournament rank.",
    prompts.HYPOTHESIS_REVIEWER,
    tier="frontier",
    thinking="MEDIUM",
    temperature=0.1,
    tools=[record_hypothesis_review],
    context_phase="A",
)
hypothesis_gate = HypothesisGate(
    name="hypothesis_gate",
    description="Outcome-blind quality, proximity & novelty gate: runs hypothesis_reviser + post-revision tournament scoring when flagged.",
    sub_agents=[hypothesis_reviser, hypothesis_post_reviewer],
)
eda_quality_gate = EDAQualityGate(
    name="eda_quality_gate",
    description="Phase A EDA & visual-plot rubric gate compiling eda_visual_plot_digest for hypothesis synthesis.",
)
data_understanding = SequentialAgent(
    name="data_understanding",
    description="Phase A: profile dataset, run parallel outcome-blind EDA squad + visual rubric gate, run parallel 3-scholar unabridged literature squad, synthesize paradoxes, invent combinatorial hypotheses, and enforce PI tournament/proximity referee gate.",
    sub_agents=[
        scout_guarded,
        eda_squad,
        eda_quality_gate,
        data_memo_curator_guarded,
        literature_squad,
        literature_synthesizer_guarded,
        hypotheses_guarded,
        hypothesis_reviewer_guarded,
        hypothesis_gate,
    ],
)

# --- Phase B&C: Parallel Agentic Search + Adversarial Validation (iterative loop) ---------------

search_agent = SearchRunner(
    name="search_agent",
    description="Deterministic runner: executes the next discovery round off the event loop and records it in memory.",
)
method_runner = MethodRunner(
    name="method_runner",
    description="Deterministic runner: applies the next statistical and ML methods to the round's candidates.",
)
statistical_interpreter = _agent(
    "statistical_interpreter",
    "Interprets association evidence, evolves physiological constructs, and updates working hypothesis beliefs.",
    prompts.STATISTICAL_INTERPRETER,
    tier="reasoning",
    thinking="MEDIUM",
    temperature=0.45,  # constructive feature synthesis + disciplined statistical testing
    tools=[_ASYNC_PROPOSE_FEATURE, _ASYNC_DEFINE_PHENOTYPE, _ASYNC_SYNTHESIZE_PHENOTYPE,
           _ASYNC_SURVIVAL_SCREEN, _ASYNC_SUBGROUP, _ASYNC_DOSE_RESPONSE, _ASYNC_MIXED, _ASYNC_WITHIN_BETWEEN,
           _ASYNC_INTERACTION_SYNERGY, _ASYNC_SENSITIVITY_BATTERY, _ASYNC_PH_DIAGNOSTICS, _ASYNC_COMPETING_RISK,
           _ASYNC_MULTIOMICS_TRIANGULATION, _ASYNC_CODEACT_ANALYSIS,
           _ASYNC_STABILITY_AUDIT, _ASYNC_TRAJECTORY, _ASYNC_RUN_METHOD, _ASYNC_CONSULT_ADVISOR,
           update_working_hypothesis, post_agent_message],
    output_key="statistical_interpretation",
)
ml_interpreter = _agent(
    "ml_interpreter",
    "Benchmarks out-of-fold prediction, calibration, DCA clinical utility, and demographic equity beyond incumbents.",
    prompts.ML_INTERPRETER,
    tier="fast",
    thinking="MEDIUM",
    temperature=0.2,
    tools=[_ASYNC_MULTIVARIABLE, _ASYNC_NONLINEAR, _ASYNC_INCUMBENT_BENCHMARK, _ASYNC_EQUITY_AUDIT,
           _ASYNC_CODEACT_ANALYSIS, _ASYNC_RUN_METHOD, _ASYNC_CONSULT_ADVISOR, open_conflict, post_agent_message],
    output_key="ml_interpretation",
)
dual_track = ParallelStateMerger(
    name="dual_track",
    description="Parallel statistical ∥ machine-learning iterations over the same round with lossless state merge.",
    sub_agents=[statistical_interpreter, ml_interpreter],
)
critic_agent = _agent(
    "critic_agent",
    "Adversarial falsification specialist: attacks leakage, confounding, PH violations, missingness, equity & wear bias.",
    prompts.CRITIC,
    tier="frontier",
    thinking="MEDIUM",
    temperature=0.2,
    tools=[declare_confounders, exclude_features, _ASYNC_SUBGROUP, _ASYNC_MULTIVARIABLE,
           _ASYNC_INCUMBENT_BENCHMARK, _ASYNC_INTERACTION_SYNERGY, _ASYNC_SENSITIVITY_BATTERY, _ASYNC_PH_DIAGNOSTICS,
           _ASYNC_MISSINGNESS_AUDIT, _ASYNC_EQUITY_AUDIT, _ASYNC_COMPETING_RISK,
           _ASYNC_NEGATIVE_CONTROL_AUDIT, _ASYNC_COUNTERFACTUAL_FALSIFICATION, _ASYNC_DRUG_NAIVE_SENSITIVITY,
           _ASYNC_MULTIOMICS_TRIANGULATION, _ASYNC_CODEACT_ANALYSIS,
           _ASYNC_STABILITY_AUDIT, _ASYNC_TRAJECTORY, _ASYNC_RUN_METHOD, open_conflict, post_agent_message],
    output_key="critique",
)
defender_agent = _agent(
    "defender_agent",
    "Evidence-backed defender & hypothesis rescuer: tests non-linearity/within-person signals and updates beliefs.",
    prompts.DEFENDER,
    tier="reasoning",
    thinking="MEDIUM",
    temperature=0.35,
    tools=[_ASYNC_SURVIVAL_SCREEN, _ASYNC_DOSE_RESPONSE, _ASYNC_MIXED, _ASYNC_WITHIN_BETWEEN, _ASYNC_MULTIVARIABLE,
           _ASYNC_NONLINEAR, _ASYNC_INCUMBENT_BENCHMARK, _ASYNC_INTERACTION_SYNERGY, _ASYNC_SENSITIVITY_BATTERY,
           _ASYNC_DRUG_NAIVE_SENSITIVITY, _ASYNC_MULTIOMICS_TRIANGULATION, _ASYNC_CODEACT_ANALYSIS,
           _ASYNC_RUN_METHOD, _ASYNC_CONSULT_ADVISOR, update_working_hypothesis, resolve_conflict, post_agent_message],
    output_key="defense",
)
gap_finder = _agent(
    "gap_finder",
    "Identifies what the analysis leaves open and chooses the next methods from the statistical and ML pools.",
    prompts.GAP_FINDER + "\n".join(f"- {m}: {methods.describe(m)}" for pool in methods.available(True).values()
                                    for m in pool),
    tier="reasoning",
    thinking="MEDIUM",
    temperature=0.2,
    tools=[record_gap_analysis],
    output_key="gap_analysis_text",
)
supervisor_monitor = SupervisorMonitor(
    name="supervisor_monitor",
    description="Deterministic Orchestrator Monitor: compliance check, error-propagation firewall, and conflict steering.",
)
methodological_specialist = _agent(
    "methodological_specialist",
    "Frontier CodeAct specialist dynamically dispatched only for high-severity methodological conflicts or anomalies.",
    "You were dynamically routed by SpecialistRouter because high-severity conflict(s) remain open on the "
    "Collaboration Board ({supervisor_directive?}). Run targeted decisive diagnostics (including "
    "run_codeact_analysis for custom interaction/mediation/piecewise models, run_competing_risk_analysis, "
    "run_ph_diagnostics, or synthesize_phenotype to engineer an orthogonal construct), then call "
    "resolve_conflict and/or update_working_hypothesis with exact evidence_ref. Be concise and decisive.",
    tier="frontier",
    thinking="MEDIUM",
    temperature=0.15,
    tools=[_ASYNC_CODEACT_ANALYSIS, _ASYNC_SYNTHESIZE_PHENOTYPE, _ASYNC_PH_DIAGNOSTICS,
           _ASYNC_COMPETING_RISK, _ASYNC_INTERACTION_SYNERGY, _ASYNC_MULTIOMICS_TRIANGULATION,
           _ASYNC_MISSINGNESS_AUDIT, _ASYNC_EQUITY_AUDIT, _ASYNC_SENSITIVITY_BATTERY,
           resolve_conflict, update_working_hypothesis, post_agent_message],
    output_key="specialist_resolution",
)
specialist_router = SpecialistRouter(
    name="specialist_router",
    description="Dynamic Specialist Router: dispatches methodological_specialist only when high-severity conflicts exist.",
    sub_agents=[methodological_specialist],
)
gapcheck_agent = GapCheckRunner(
    name="gapcheck_agent",
    description="Deterministic GapChecker: compares rounds and escalates to end the loop once search saturates.",
)
phenotype_evolver = _agent(
    "phenotype_evolver",
    "Dedicated Gen-1/Gen-2 phenotype evolution specialist inventing high-reliability, volume-orthogonal dynamical biomarkers.",
    "You are the Autonomous Phenotype Evolver dispatched by EvolutionGate.\n"
    "Review the current round's supervisor directive ({supervisor_directive?}), evolution brief ({evolution_brief?}), "
    "prior cross-outcome registry ({prior_cross_outcome_memory?}), and surprise anomalies ({surprise_board?}).\n"
    "Your goal is to evolve 1 to 2 distinct Gen-1/Gen-2 descendant phenotypes via `synthesize_phenotype(..., parent_column=...)` "
    "across the highest-resolution temporal store available (`panel='minute'`, `'hour'`, `'sleep'`, `'day'`, or `'period'` per {optional_tables_note?}) "
    "that satisfy ALL four scientific validity gates:\n"
    "1. Mechanistic & mathematical fidelity: zero comment-to-code mismatch, invariance to arbitrary observation-count extremes and calendar shifts.\n"
    "2. Measurement validity (`Gate M`): strong static and longitudinal within-person change reliability (`change_reliability_sb >= 0.55` where estimable) and low wear-time correlation (`max_wear_rho < 0.35`).\n"
    "3. Non-redundancy: genuine independence from standard baseline volume/resting summaries (`max_incumbent_rho < 0.70`) and positive incremental clinical utility (`run_incumbent_benchmark`).\n"
    "4. Longitudinal & subsample stability: verify with `run_discovery_stability_audit` and, when a repeated-measures panel exists, `run_within_between_decomposition`.",
    tier="reasoning",
    thinking="MEDIUM",
    temperature=0.4,
    tools=[_ASYNC_SYNTHESIZE_PHENOTYPE, _ASYNC_STABILITY_AUDIT, _ASYNC_INCUMBENT_BENCHMARK,
           _ASYNC_WITHIN_BETWEEN, post_agent_message],
    output_key="evolution_summary",
)
evolution_gate = EvolutionGate(
    name="evolution_gate",
    description="Mandatory Gen-1/Gen-2 evolution gate: dispatches phenotype_evolver when Gen-0 constructs need evolution.",
    sub_agents=[phenotype_evolver],
)
gap_finder_guarded = ContractGuardedAgent(
    name="gap_finder_guarded",
    description="Guarantees gap_finder records structured gap_analysis each round.",
    required_key="gap_analysis",
    nudge_message="Call record_gap_analysis once with JSON keys gaps, next_methods, and constraints.",
    sub_agents=[gap_finder],
    max_nudges=1,
)
post_monitor_squad = ParallelStateMerger(
    name="post_monitor_squad",
    description="Runs conflict resolution specialist ∥ Gen-1/Gen-2 phenotype evolution concurrently with lossless merge.",
    sub_agents=[specialist_router, evolution_gate],
)
discovery_loop = GuardedLoopAgent(
    name="discovery_loop",
    description="Phases B&C: guarded adaptive marginal-gain loop (blocked unless HypothesisGate CLEARED) with parallel search/methods, dual-track interpreters, adversarial critic/defender, lossless monitor, parallel specialist∥evolution squad, and gap planning.",
    max_iterations=MAX_DISCOVERY_ROUNDS,
    sub_agents=[search_agent, method_runner, dual_track, critic_agent, defender_agent,
                supervisor_monitor, post_monitor_squad, gap_finder_guarded, gapcheck_agent],
)

# --- Phase D/E/F: Parallel Debate + Deep Research + Strategy + Artifacts + Verified Report ------

candidate_critic = _agent(
    "candidate_critic",
    "Falsification specialist attacking one final candidate on confounding, PH, missingness, equity & incumbents.",
    prompts.CANDIDATE_CRITIC,
    tier="frontier",
    thinking="MEDIUM",
    temperature=0.2,
    tools=[_ASYNC_SUBGROUP, _ASYNC_MULTIVARIABLE, _ASYNC_INCUMBENT_BENCHMARK, _ASYNC_INTERACTION_SYNERGY,
           _ASYNC_SENSITIVITY_BATTERY, _ASYNC_PH_DIAGNOSTICS, _ASYNC_MISSINGNESS_AUDIT, _ASYNC_EQUITY_AUDIT,
           _ASYNC_COMPETING_RISK, _ASYNC_NEGATIVE_CONTROL_AUDIT, _ASYNC_COUNTERFACTUAL_FALSIFICATION,
           _ASYNC_DRUG_NAIVE_SENSITIVITY, _ASYNC_TRAJECTORY, _ASYNC_RUN_METHOD, open_conflict],
    output_key="candidate_critique",
    context_phase="DEF",
)
candidate_defender = _agent(
    "candidate_defender",
    "Rescue & defense specialist answering critique with nonlinear, within-person, and adjusted evidence.",
    prompts.CANDIDATE_DEFENDER,
    tier="reasoning",
    thinking="MEDIUM",
    temperature=0.35,
    tools=[_ASYNC_SURVIVAL_SCREEN, _ASYNC_DOSE_RESPONSE, _ASYNC_MIXED, _ASYNC_WITHIN_BETWEEN, _ASYNC_MULTIVARIABLE,
           _ASYNC_NONLINEAR, _ASYNC_INCUMBENT_BENCHMARK, _ASYNC_INTERACTION_SYNERGY, _ASYNC_SENSITIVITY_BATTERY,
           _ASYNC_RUN_METHOD, update_working_hypothesis, post_agent_message],
    output_key="candidate_defense",
    context_phase="DEF",
)
candidate_judge = _agent(
    "candidate_judge",
    "Neutral adjudicator (zero fishing tools) weighing Critic vs Defender evidence to record verdicts & resolve conflicts.",
    prompts.CANDIDATE_JUDGE,
    tier="frontier",
    thinking="MEDIUM",
    temperature=0.1,
    tools=[record_debate, resolve_conflict],
    output_key="candidate_judgment",
    context_phase="DEF",
)
candidate_debate = CandidateDebate(
    name="candidate_debate",
    description="Phase D: parallel per-candidate critic -> defender -> neutral judge debate over final candidates.",
    sub_agents=[candidate_critic, candidate_defender, candidate_judge],
)
mechanism_agent = _agent(
    "mechanism_agent",
    "Links surviving candidates to literature-grounded mechanisms and interpretation boundaries.",
    prompts.MECHANISM,
    tier="reasoning",
    thinking="MEDIUM",
    temperature=0.25,
    tools=[_ASYNC_SEARCH_LITERATURE, _ASYNC_SEARCH_PAPERS, _ASYNC_QUERY_PATHWAY, _ASYNC_MULTIOMICS_TRIANGULATION],
    output_key="mechanisms",
    context_phase="DEF",
)
novelty_agent = _agent(
    "novelty_agent",
    "Classifies candidates as established, supported, emerging, or unverified against the literature.",
    prompts.NOVELTY,
    tier="reasoning",
    thinking="MEDIUM",
    temperature=0.25,
    tools=[_ASYNC_SEARCH_LITERATURE, _ASYNC_SEARCH_PAPERS],
    output_key="novelty",
    context_phase="DEF",
)
deep_research_parallel = ParallelStateMerger(
    name="deep_research",
    description="Phase D: parallel literature-grounded mechanism ∥ novelty analysis with lossless state merge.",
    sub_agents=[mechanism_agent, novelty_agent],
)
deep_research_gate = DeepResearchGate(
    name="deep_research_gate",
    description="Cost-aware gate: runs mechanism ∥ novelty on positive runs; skips on fast-fail null outcomes.",
    sub_agents=[deep_research_parallel],
)
strategy_agent = _agent(
    "strategy_agent",
    "Recommends accept / reinvestigate / deeper-analysis / human-feedback from the run evidence.",
    prompts.STRATEGY,
    tier="reasoning",
    thinking="MEDIUM",
    temperature=0.2,
    output_key="strategy",
    context_phase="DEF",
)
artifact_agent = ArtifactRunner(
    name="artifact_agent",
    description="Deterministic packager: assembles grounded Fact Sheet and candidate tables without LLM risk.",
)
report_agent = _agent(
    "report_agent",
    "Drafts a publication-style summary from the Fact Sheet and invites human feedback.",
    prompts.REPORT,
    tier="reasoning",
    thinking="MEDIUM",
    temperature=0.2,
    output_key="report",
    after_agent=report_grounding_audit,
    context_phase="DEF",
)
report_reviewer = _agent(
    "report_reviewer",
    "Checks the draft report against the fact sheet, rounds, analyses and debates; lists every issue.",
    prompts.REPORT_REVIEWER,
    tier="frontier",
    thinking="MEDIUM",
    temperature=0.1,
    output_key="report_review",
    context_phase="DEF",
)
report_reviser_llm = _agent(
    "report_reviser_pass",
    "Revises the report to fix reviewer and verification issues, able to run missing read-only verification checks.",
    prompts.REPORT_REVISER,
    tier="reasoning",
    thinking="MEDIUM",
    temperature=0.15,
    tools=[_ASYNC_INCUMBENT_BENCHMARK, _ASYNC_SENSITIVITY_BATTERY, _ASYNC_PH_DIAGNOSTICS,
           _ASYNC_MISSINGNESS_AUDIT, _ASYNC_EQUITY_AUDIT, _ASYNC_SUBGROUP, _ASYNC_DOSE_RESPONSE],
    output_key="report",
    context_phase="DEF",
)
report_reviser = GroundingGuardedReviser(
    name="report_reviser",
    description="Revises the report with an automated numeric and citation grounding verification-repair loop.",
    sub_agents=[report_reviser_llm],
)
lessons_agent = _agent(
    "lessons_agent",
    "Records methodological lessons about this cohort's features for later outcomes (cross-outcome memory).",
    prompts.LESSONS,
    tier="lite",
    thinking="LOW",
    temperature=0.1,
    tools=[record_lessons],
    context_phase="DEF",
)
strategy_and_artifacts = ParallelAgent(
    name="strategy_and_artifacts",
    description="Phase E: parallel strategy recommendation ∥ deterministic grounded artifact packaging.",
    sub_agents=[strategy_agent, artifact_agent],
)
reporting = GuardedSequentialAgent(
    name="reporting",
    description="Phases D-F: guarded parallel debate, parallel mechanism ∥ novelty, parallel strategy ∥ artifacts, and verified report (blocked unless HypothesisGate CLEARED).",
    sub_agents=[candidate_debate, deep_research_gate, strategy_and_artifacts, report_agent,
                report_reviewer, report_reviser, lessons_agent],
)

# --- The Orchestrator ---------------------------------------------------------------------------

_MAX_MACRO_PIVOTS = int(os.getenv("CODAS_MAX_MACRO_PIVOTS", "0"))
if _MAX_MACRO_PIVOTS > 0:
    discovery_with_pivot = MacroPivotGate(
        name="discovery_with_pivot",
        description="Phase B -> Phase A macro pivot controller (triggers new domain pivot when 0 validated candidates survive).",
        max_pivots=_MAX_MACRO_PIVOTS,
        sub_agents=[data_understanding, discovery_loop],
    )
    root_agent = SequentialAgent(
        name="codas_orchestrator",
        description="CoDaS orchestrator: six-phase, memory-shared, leakage-guarded association discovery "
        "with an iterative deepening search loop, macro pivot, and human feedback.",
        sub_agents=[discovery_with_pivot, reporting],
    )
else:
    root_agent = SequentialAgent(
        name="codas_orchestrator",
        description="CoDaS orchestrator: six-phase, memory-shared, leakage-guarded association discovery "
        "with an iterative deepening search loop and optional human feedback.",
        sub_agents=[data_understanding, discovery_loop, reporting],
    )

__all__ = [
    "root_agent",
    "data_understanding",
    "discovery_loop",
    "reporting",
    "FRONTIER_MODEL",
    "REASONING_MODEL",
    "FAST_MODEL",
    "LITE_MODEL",
    # Re-exported deterministic tools (used by the offline harness tests and the simple service path).
    "profile_dataset",
    "preview_columns",
    "run_discovery",
    "set_target",
    "declare_confounders",
    "exclude_features",
    "propose_feature",
    "define_phenotype",
    "synthesize_phenotype",
    "run_incumbent_benchmark",
    "run_interaction_and_synergy_test",
    "run_sensitivity_battery",
    "run_trajectory_analysis",
    "run_ph_diagnostics",
    "run_missingness_audit",
    "run_equity_audit",
    "run_competing_risk_analysis",
    "run_multiomics_triangulation",
    "run_codeact_analysis",
    "consult_advisor",
    "update_working_hypothesis",
    "post_agent_message",
    "open_conflict",
    "resolve_conflict",
    "register_hypotheses",
    "withdraw_hypothesis",
    "run_discovery_round",
    "check_convergence",
    "search_literature",
    "search_papers",
]
