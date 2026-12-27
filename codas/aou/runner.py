"""Run CoDaS on All of Us cohorts: one table, or a free exploration over a catalog of outcomes.

Shared by ``scripts/aou/run_codas_aou.py`` and the Workbench notebook. ``run_agents`` turns on
``CODAS_AOU_MODE`` and re-checks the model backend before every run, so the privacy guard is on
whichever entry point is used. Everything written goes under ``.codas_runs/aou/`` and is masked for
counts of 1-20.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import shutil
import subprocess
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

# The paper's loop runs up to five rounds; here three, because the hypothesis design (codas.core.hypotheses)
# now carries much of the search and the time goes to it. Set before the agent graph is imported, which reads
# it. Main keeps its own default.
os.environ.setdefault("CODAS_MAX_DISCOVERY_ROUNDS", "3")
os.environ.setdefault("CODAS_STAGED_RESAMPLES", "1")  # Fast Round-0 screen (300) + full 1,000 resamples on later rounds
# The rounds, the per-candidate debate and the report review take 1-2 h per outcome on a cohort of this size.
os.environ.setdefault("CODAS_OUTCOME_TIMEOUT_MIN", "180")
os.environ.setdefault("CODAS_METHOD_BUDGET_S", "600")  # one method of the pools: at most 10 minutes
os.environ.setdefault("CODAS_MAX_LLM_USD_PER_OUTCOME", "30")  # Vertex AI spend circuit breaker per outcome
MAX_EXPLORATORY_HYPOTHESES = int(os.getenv("CODAS_MAX_EXPLORATORY_HYPOTHESES", "5"))
EXCLUDE_CONCEDED = os.getenv("CODAS_EXCLUDE_CONCEDED", "1").strip().lower() not in ("0", "false", "no", "off")

import pandas as pd  # noqa: E402

from codas.aou import cohort  # noqa: E402
from codas.aou import daystore  # noqa: E402
from codas.aou import feasibility as feas
from codas.aou import ledger as ledger_book
from codas.aou import carryover, crossfit, data_atlas, figures, memory, monthstore, phenome, skills
from codas.aou.cohort import (COMPETING_EVENT_COLUMN, DEFAULT_OUT_DIR, FOLLOWUP_COLUMN, CohortSpec,
                              extract_cohort, holdout_path,
                              is_survival, resolve_cdr)
from codas.aou.phenotypes import describe as describe_phenotypes
from codas.aou.confirm import (confirm, confirmation_markdown, ledger_summary, preregister,
                              reconciliation_markdown)
from codas.aou.privacy import (check_llm_backend, literature_search_enabled, mask_identifiers, mask_small_counts,
                                mask_small_counts_in_text)
from codas.aou.table1 import cohort_table
from codas.core import model_tiers
from codas.aou.execution import totals_text
from codas.aou.trace import TraceRecorder

GOAL_TEMPLATE = (
    "Discover and validate wearable biomarkers of {label} in this All of Us cohort to top-tier medical-journal "
    "standards. The target column is {name} ({kind}: {target_note}). age and female are baseline confounders. "
    "The features summarise Fitbit data over the {window}-day window before each participant's index date. "
    "{index_note}{covariates} Distinguish established reference controls from genuinely novel, dynamic or "
    "temporal constructs (using define_phenotype or synthesize_phenotype when day-level signals are available); "
    "verify that top candidates retain independent signal and add incremental clinical utility (discrimination, "
    "calibration, Decision Curve Analysis) beyond clinical covariates and standard incumbent summaries; "
    "stress-test for reverse causation, wear adherence, and unmeasured confounding (E-value, landmark lags, "
    "trajectories where available); iterate until converged and write a publication-grade report."
)
# How the extractor fixes the index date (codas/aou/cohort.py), so the analysis reads the design correctly.
INDEX_NOTES = {
    "measurement": "The index date is the participant's first qualifying measurement that has wearable data "
                   "in the window before it.",
    "condition": "The index date is the first recorded diagnosis for cases and the last wearable day for "
                 "everyone else, so a case's window ends before the first recorded diagnosis (which can "
                 "postdate onset); cases and non-cases get index dates by different rules.",
}
INCIDENT_NOTE = (
    "This is a prospective design: everyone's index date is {window} days after their first valid wear day, "
    "the features summarise those baseline days, and the outcome is observed from {lag} days after the index "
    "date{outcome_rule}. Cases and non-cases share this index rule."
)
HOLDOUT_NOTE = (" A sealed share of participants is held out: your candidates are pre-registered and tested once "
                "on it after you finish, so report what this discovery share supports.")
COVARIATE_NOTE = (
    " These columns are clinical covariates recorded up to the index date, available for confounder "
    "adjustment and not candidate biomarkers: {columns}. Declare as confounders the ones you judge to "
    "be common causes of a candidate feature and the outcome."
)


QUALITY_NOTE = " Quality rules applied before any analysis: {rules}."
PHENOTYPE_NOTE = (
    " Intraday phenotypes, computed from minute-level data over the same window (each a published "
    "definition; see codas/aou/phenotypes.py): {columns}."
)
ADHERENCE_NOTE = (
    " These columns count the days each wearable recorded data in the window, i.e. how much a participant "
    "wore and synced the device: {columns}. They measure wear adherence, not physiology, so they are not "
    "candidate biomarkers; adherence tracks health engagement and access to care, which also drive "
    "diagnosis and lab testing. Declare them as confounders when a candidate could reflect how much a "
    "participant wears the device rather than what the device measures."
)
IMPUTATION_NOTE = (
    " Missing values of a declared confounder are multiply imputed ({m} draws, pooled), so adjusting for a "
    "covariate keeps every participant instead of dropping those without it."
)
# Missing confounder values: imputed this many times in the adjusted tests (0 = drop incomplete rows).
COVARIATE_IMPUTATIONS = int(os.getenv("CODAS_COVARIATE_IMPUTATIONS", "5"))
CONFIRM_IMPUTATIONS = int(os.getenv("CODAS_CONFIRM_IMPUTATIONS", "10"))  # the one-shot holdout test affords more
ATLAS_SHOWN = 30  # replication-atlas rows in the summary (the rest stay in phenome_scan.json)


PANEL_NOTE = (" A repeated-measures panel is also available for a within-person analysis: every later measurement "
              "of the outcome paired with the wearable summary of the {period} days before it (run_mixed_model). A "
              "within-person effect compares a person with themselves, so stable differences between people "
              "(adherence, body size, socioeconomic position) cannot produce it.")
MEMORY_NAME = "codas_memory.jsonl"


def goal_for(spec: CohortSpec, label: str | None = None) -> str:
    kind = spec.outcome.kind
    note = "first qualifying lab value" if kind == "measurement" else "1 = diagnosed, 0 = not"
    index_note = INDEX_NOTES[kind]
    if spec.design == "incident":
        if is_survival(spec):
            note = "1 = new diagnosis during follow-up, 0 = none"
            rule = (f"; anyone diagnosed before then is excluded, and {FOLLOWUP_COLUMN} is each participant's "
                    "follow-up time (longer follow-up means more opportunity for a diagnosis)")
        else:
            note = "first value measured after the baseline and lag"
            rule = "; the target is the first value measured from then on"
        index_note = INCIDENT_NOTE.format(window=spec.window_days, lag=spec.lag_days, outcome_rule=rule)
    if spec.holdout_fraction > 0:
        index_note += HOLDOUT_NOTE
    covariates = ""
    if spec.covariates:
        columns = ", ".join(f"{c.name} ({_describe(c)})" for c in spec.covariates)
        covariates = COVARIATE_NOTE.format(columns=columns)
    if spec.phenotypes:
        covariates += PHENOTYPE_NOTE.format(columns="; ".join(
            f"{column} ({text})" for source in spec.phenotypes for column, text in describe_phenotypes(source)))
    if cohort.availability_columns(spec):
        covariates += ADHERENCE_NOTE.format(columns=", ".join(cohort.availability_columns(spec)))
    if COVARIATE_IMPUTATIONS > 0:
        covariates += IMPUTATION_NOTE.format(m=COVARIATE_IMPUTATIONS)
    rules = cohort.quality_rules(spec)
    if rules:
        covariates += QUALITY_NOTE.format(rules="; ".join(rules))
    if cohort.has_panel(spec):
        covariates += PANEL_NOTE.format(period=spec.panel["period_days"])
    return GOAL_TEMPLATE.format(label=label or spec.outcome.name, name=spec.outcome.name, kind=kind,
                                target_note=note, window=spec.window_days, index_note=index_note,
                                covariates=covariates)


def _describe(covariate: Any) -> str:
    span = f"in the {covariate.lookback_days} days" if covariate.lookback_days is not None else "at any time"
    if covariate.kind == "measurement":
        return f"most recent value {span} up to the index date"
    if covariate.kind == "visits":
        return f"distinct EHR visit dates {span} before the index date (how much health care is used)"
    if covariate.kind == "in_table":
        return f"1 if listed in {covariate.table}, else 0"
    return f"1 if a {covariate.kind} record starts {span} before the index date"


# Wall-clock budget for one outcome's agent run; a run past it is stopped and reported as failed.
OUTCOME_TIMEOUT_MIN = float(os.getenv("CODAS_OUTCOME_TIMEOUT_MIN", "120"))


def unwrap_exception_group(exc: BaseException) -> list[dict[str, str]]:
    """Recursively unwrap Python 3.11+ BaseExceptionGroup / ExceptionGroup into concrete leaf errors."""
    import traceback as _tb

    leaves: list[dict[str, str]] = []
    if hasattr(exc, "exceptions") and isinstance(getattr(exc, "exceptions"), tuple):
        for sub in exc.exceptions:
            leaves.extend(unwrap_exception_group(sub))
    else:
        tb_lines = _tb.format_exception(type(exc), exc, exc.__traceback__)
        leaves.append({
            "type": type(exc).__name__,
            "message": str(exc)[:400],
            "traceback_tail": "".join(tb_lines[-6:])[:1200],
        })
    return leaves


def _write_checkpoint(csv: Path, state: dict[str, Any], *, last_agent: str, status: str = "in_progress",
                      error_leaves: list[dict[str, str]] | None = None) -> None:
    """Atomically write a strictly masked aggregate checkpoint so long runs never lose progress on failure."""
    try:
        ck_path = csv.with_name(f"{csv.stem}_checkpoint.json")
        snap: dict[str, Any] = {
            "status": status,
            "last_agent": last_agent,
            "rounds": len(state.get("rounds") or []),
            "target_column": state.get("target_column"),
            "confounder_columns": state.get("confounder_columns"),
            "a_priori_hypotheses": state.get("a_priori_hypotheses"),
            "working_hypotheses": state.get("working_hypotheses"),
            "synthesized_phenotypes": state.get("synthesized_phenotypes"),
            "analyses_counts": state.get("analyses_counts"),
            "tool_error_telemetry": state.get("tool_error_telemetry"),
            "codeact_ledger": state.get("codeact_ledger"),
            "open_conflicts": state.get("open_conflicts"),
            "consistency_flags": state.get("consistency_flags"),
        }
        if error_leaves:
            snap["failure_context"] = error_leaves
        safe = mask_small_counts(snap)
        tmp = ck_path.with_name(ck_path.name + ".tmp")
        tmp.write_text(json.dumps(safe, indent=2, default=str), encoding="utf-8")
        tmp.replace(ck_path)
    except Exception:  # noqa: BLE001 - checkpointing must never break execution
        pass


async def _run_agents_async(csv: Path, goal: str, on_tool_call: Any = None,
                            context_columns: list[str] | None = None,
                            recorder: TraceRecorder | None = None, on_agent: Any = None,
                            state: dict[str, Any] | None = None) -> dict[str, Any]:
    from google.adk.apps import App
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types

    from codas.agents.agent import root_agent  # AoU mode checks the model backend on import
    from codas.aou.execution import ExecutionPlugin

    plugin = ExecutionPlugin()  # every agent turn, model call and tool call, for the execution report
    if recorder is not None:
        recorder.bind(root_agent)
        recorder.attach(plugin)

    sessions = InMemorySessionService()
    sid = uuid.uuid4().hex[:12]
    await sessions.create_session(app_name="codas_aou", user_id="aou", session_id=sid,
                                  state={**(state or {}), "csv_path": str(csv),
                                         "context_columns": list(context_columns or [])})
    runner = Runner(app=App(name="codas_aou", root_agent=root_agent, plugins=[plugin]), session_service=sessions)
    message = types.Content(role="user", parts=[types.Part(text=goal)])
    speaking = None
    try:
        async for event in runner.run_async(user_id="aou", session_id=sid, new_message=message):
            if recorder is not None:
                recorder.record(event)
            if event.author != speaking:
                if speaking is not None:
                    cur = await sessions.get_session(app_name="codas_aou", user_id="aou", session_id=sid)
                    if cur is not None:
                        _write_checkpoint(csv, dict(cur.state), last_agent=str(speaking))
                speaking = event.author
                if on_agent:
                    on_agent(speaking)
            for part in getattr(getattr(event, "content", None), "parts", None) or []:
                call = getattr(part, "function_call", None)
                if call and on_tool_call:
                    on_tool_call(event.author, call.name)
    except BaseException as exc:
        leaves = unwrap_exception_group(exc)
        cur = await sessions.get_session(app_name="codas_aou", user_id="aou", session_id=sid)
        if cur is not None:
            _write_checkpoint(csv, dict(cur.state), last_agent=str(speaking or "unknown"),
                              status="failed", error_leaves=leaves)
        if hasattr(exc, "exceptions"):
            summary = "; ".join(f"{l['type']}: {l['message']}" for l in leaves)
            raise RuntimeError(f"Unwrapped TaskGroup failure at agent={speaking}: {summary}") from exc
        raise
    session = await sessions.get_session(app_name="codas_aou", user_id="aou", session_id=sid)
    final_state = dict(session.state)
    _write_checkpoint(csv, final_state, last_agent=str(speaking or "done"), status="completed")
    return final_state


def run_agents(csv: str | Path, goal: str, on_tool_call: Any = None,
               context_columns: list[str] | None = None, recorder: TraceRecorder | None = None,
               on_agent: Any = None, timeout_min: float | None = None,
               state: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run the CoDaS agent graph on ``csv`` with the AoU guard on, and return the final session state.

    ``context_columns`` are adjustment-only columns (the spec's covariates): never screened as
    candidates, available to be declared as confounders. ``state`` seeds further session settings (e.g.
    ``covariate_imputations``). ``recorder`` collects the full agent trace;
    ``on_agent`` is called with each agent's name when it starts its turn. A run longer than
    ``timeout_min`` (default OUTCOME_TIMEOUT_MIN) raises TimeoutError."""
    os.environ["CODAS_AOU_MODE"] = "1"
    check_llm_backend()  # the graph may have been imported before AoU mode was switched on
    minutes = OUTCOME_TIMEOUT_MIN if timeout_min is None else timeout_min
    coro = _run_agents_async(Path(csv).expanduser().resolve(), goal, on_tool_call, context_columns, recorder,
                             on_agent, state)
    try:
        return _run_sync(asyncio.wait_for(coro, timeout=minutes * 60))
    except asyncio.TimeoutError as exc:
        raise TimeoutError(f"the agents did not finish within {minutes:g} minutes") from exc


def _run_sync(coro: Any) -> Any:
    """Run a coroutine to completion from sync code, including from a Jupyter cell.

    A notebook kernel already runs an event loop, where ``asyncio.run`` refuses to start; there the
    coroutine runs on its own loop in a worker thread, and this call blocks until it finishes.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def reports_dir(out: Path) -> Path:
    """Where a run's aggregate outputs are mirrored for viewing: ``codas_reports/<run folder>`` in the
    checkout (or CODAS_REPORTS_DIR). Jupyter does not serve files inside hidden directories such as
    ``.codas_runs``, so links point here. Participant-level tables are never copied."""
    base = Path(os.getenv("CODAS_REPORTS_DIR") or cohort.ROOT / "codas_reports")
    return base.expanduser().resolve() / out.name


def _publish(paths: dict[str, str], out: Path) -> dict[str, str]:
    target = reports_dir(out)
    target.mkdir(parents=True, exist_ok=True)
    published = {}
    for kind, path in paths.items():
        src = Path(path)
        if src.suffix.lower() == ".csv" or not src.exists():
            continue
        published[kind] = str(shutil.copy2(src, target / src.name))
    return published


# Session-state keys each phase publishes (the agents' output_key values plus the engine's records).
STATE_KEYS = ("research_brief", "target_column", "confounder_columns", "excluded_columns", "context_columns", "exclusion_log",
              "confounder_log", "hypotheses", "statistical_interpretation", "ml_interpretation", "critique",
              "defense", "mechanisms", "novelty", "strategy", "artifacts", "report", "rounds", "fact_sheet",
              "confirmation", "cohort_table", "analyses", "analyses_counts", "a_priori_hypotheses",
              "withdrawn_hypotheses", "gap_analysis", "methods_explored", "constraints", "candidate_debates",
              "lessons", "report_review", "grounding_issues", "verification_audit", "evidence_ledger",
              "consistency_flags", "preflight", "working_hypotheses", "agent_board", "open_conflicts",
              "tool_error_telemetry", "codeact_ledger", "advisor_consultations", "surprise_board",
              "stability_audits", "power_assessments", "world_model_summary", "evolution_history",
              "supervisor_log", "handoff_firewall_warnings", "fast_fail_null", "advisor_consultations",
              "routing_hints", "eda", "signal_map", "quality_rules", "extraction_qc",
              "literature_evidence", "literature_status", "literature_store", "construct_of", "citations",
              "data_memo", "data_memo_audit", "hypothesis_attempts", "hypothesis_review", "hypothesis_quality",
              "defined_phenotypes", "synthesized_phenotypes", "feature_evolution", "scorecard")


def save_outputs(state: dict[str, Any], stem: str, out_dir: str | Path = DEFAULT_OUT_DIR,
                 recorder: TraceRecorder | None = None) -> dict[str, Any]:
    """Write the masked report, round summary, every phase's output and (with ``recorder``) the full
    agent trace; return a masked one-line summary of the run."""
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = mask_small_counts_in_text(str(state.get("report") or ""))
    rounds = state.get("rounds") or []
    fact_sheet = state.get("fact_sheet") or {}
    (out / f"{stem}_report.md").write_text(report, encoding="utf-8")
    (out / f"{stem}_rounds.json").write_text(
        json.dumps(mask_small_counts({"rounds": rounds, "fact_sheet": fact_sheet}), indent=2, default=str),
        encoding="utf-8")
    phases = {k: (mask_small_counts_in_text(v) if isinstance(v, str) else mask_small_counts(v))
              for k, v in state.items() if k in STATE_KEYS}
    (out / f"{stem}_state.json").write_text(json.dumps(phases, indent=2, default=str), encoding="utf-8")
    files = {"state": str(out / f"{stem}_state.json")}
    if state.get("verification_audit"):
        va_path = out / f"{stem}_verification_audit.json"
        va_path.write_text(json.dumps(mask_small_counts(state["verification_audit"]), indent=2, default=str),
                           encoding="utf-8")
        files["verification_audit"] = str(va_path)
    files.update(figures.generate_figures(phases, out, stem))
    files["tripod_strobe_checklist"] = figures.write_tripod_strobe_checklist(phases, out, stem)
    coverage_missing, execution = None, None
    if recorder is not None:
        files.update(recorder.write(out, stem))
        coverage_missing = recorder.coverage()["missing"]
        execution = recorder.execution_tables()
    files.update(_compile_pdf(out, stem, phases, recorder.events if recorder else [],
                              recorder.coverage_markdown() if recorder else "", fact_sheet.get("rows"), execution))
    files["report_md"] = str(out / f"{stem}_report.md")
    files.update(_publish({k: v for k, v in files.items() if not k.endswith("_error")}, out))
    last = rounds[-1] if rounds else {}
    return mask_small_counts({
        "cohort": stem,
        "rows": fact_sheet.get("rows"),
        "rounds": len(rounds),
        "validated_count": last.get("validated_count"),
        "ml_metric": f"{last.get('ml_metric_name')}={last.get('ml_metric_value')}" if last else None,
        "confounders": list(state.get("confounder_columns") or []),
        "covariate_coverage": {name: info.get("non_missing_fraction")
                               for name, info in (last.get("adjustment_covariates") or {}).items()},
        "excluded": list(state.get("excluded_columns") or []),
        "top_candidates": [f"{c.get('feature')} (rho={c.get('rho')}, {c.get('verdict')})"
                           for c in (last.get("passing_candidates") or [])[:5]],
        "report_path": str(out / f"{stem}_report.md"),
        "files": files,
        "coverage_missing": coverage_missing,
        "replication": (f"{state['confirmation']['replicated']}/{state['confirmation']['tested']}"
                        if state.get("confirmation") else None),
        "robust": state["confirmation"].get("robust") if state.get("confirmation") else None,
        "execution": execution["totals"] if execution and execution.get("agents") else None,
    })


def _compile_pdf(out: Path, stem: str, phases: dict[str, Any], events: list[dict[str, Any]], coverage_md: str,
                 rows: Any, execution: dict[str, Any] | None = None) -> dict[str, str]:
    """Build ``<stem>_report.pdf``; a failure, or a section that could not be rendered, leaves its full
    traceback in ``<stem>_pdf_error.txt``. Returns the file entries for the run summary."""
    import traceback

    error_file = out / f"{stem}_pdf_error.txt"
    try:
        from codas.aou.pdf_report import build_pdf

        served = ((execution or {}).get("totals") or {}).get("models") or {}
        meta = {"rows": rows, "code_version": _code_version()[:12],
                "models": (", ".join(f"{m} x{n} calls" for m, n in served.items()) if served else
                           ", ".join(dict.fromkeys(model_tiers.model(t) for t in model_tiers.TIERS)))}
        files = {"pdf": str(build_pdf(out, stem, phases, events, coverage_md, meta, execution))}
        if error_file.exists():
            files["pdf_warnings"] = str(error_file)
        return files
    except Exception as exc:  # noqa: BLE001 - the PDF is a convenience; the run's files are already written
        error_file.write_text(mask_identifiers(traceback.format_exc()), encoding="utf-8")
        return {"pdf_error": f"{type(exc).__name__}: {str(exc)[:200]}", "pdf_warnings": str(error_file)}


def rebuild_pdf(out_dir: str | Path, stem: str) -> dict[str, str]:
    """Compile an outcome's PDF again from what its run saved (``<stem>_state.json`` and the trace), without
    running the agents. Returns the file entries (``pdf``, or ``pdf_error`` and ``pdf_warnings``), mirrored."""
    out = Path(out_dir).expanduser().resolve()
    state_file = out / f"{stem}_state.json"
    if not state_file.exists():
        state_file = reports_dir(out) / f"{stem}_state.json"
    phases = json.loads(state_file.read_text(encoding="utf-8"))
    trace = next((p for p in (out / f"{stem}_trace.jsonl", reports_dir(out) / f"{stem}_trace.jsonl") if p.exists()), None)
    events = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines() if line.strip()] if trace else []
    coverage = "Rebuilt from the saved outputs; the trace file shows which agents ran in each phase and round."
    execution_file = next((p for p in (out / f"{stem}_execution.json", reports_dir(out) / f"{stem}_execution.json")
                           if p.exists()), None)
    execution = json.loads(execution_file.read_text(encoding="utf-8")) if execution_file else None
    files = _compile_pdf(out, stem, phases, events, coverage, (phases.get("fact_sheet") or {}).get("rows"), execution)
    files.update(_publish({k: v for k, v in files.items() if not k.endswith("_error")}, out))
    return files


def _refresh_pdf(out: Path, summary: dict[str, Any], key: str) -> dict[str, Any]:
    """A reused run whose PDF is missing (an older run's PDF step failed) gets it compiled from its saved
    outputs; the old error goes, and the run's saved summary is updated so later summaries agree."""
    files = dict(summary.get("files") or {})
    if files.get("pdf") and Path(files["pdf"]).exists():
        return summary
    for stale in ("pdf", "pdf_error", "pdf_warnings"):
        files.pop(stale, None)
    try:
        files.update(rebuild_pdf(out, summary["cohort"]))
    except (OSError, ValueError) as exc:  # the saved state is gone or unreadable: say so, keep the rest
        files["pdf_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    summary = {**summary, "files": files}
    (out / f"{summary['cohort']}_run.json").write_text(json.dumps({"key": key, "summary": summary}),
                                                       encoding="utf-8")
    return summary


def _with_coverage(confounders: list[str] | None, coverage: dict[str, Any] | None) -> str:
    """Confounder names, each adjustment covariate with the share of participants who have a value
    (adjusting for it drops the rest)."""
    parts = []
    for name in confounders or []:
        share = (coverage or {}).get(name)
        if isinstance(share, (int, float)):
            parts.append(f"{name} ({share:.0%} have a value)")
        elif share is not None:
            parts.append(f"{name} ({share})")
        else:
            parts.append(name)
    return ", ".join(parts) or "none"


def _code_version() -> str:
    """The checkout's commit, so results produced by older code are not reused."""
    try:
        head = subprocess.run(["git", "-C", str(cohort.ROOT), "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=10)
        return head.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001 - no git: fall back to a constant
        return "unknown"


# The code that decides what an outcome's results are. Changes elsewhere (the notebook, the background
# job, report rendering, views) leave finished outcomes reusable; a change here reruns them.
ANALYSIS_CODE = ("codas/core", "codas/agents", "codas/aou/cohort.py", "codas/aou/phenotypes.py",
                 "codas/aou/daystore.py", "codas/aou/monthstore.py", "codas/aou/genomics.py", "codas/aou/feasibility.py",
                 "codas/aou/confirm.py", "codas/aou/ledger.py", "codas/aou/memory.py", "codas/aou/skills.py",
                 "codas/aou/privacy.py", "codas/aou/table1.py")


def _analysis_version(root: Path | None = None) -> str:
    """A hash of the analysis code's source files."""
    base = Path(root or cohort.ROOT)
    digest = hashlib.sha256()
    for entry in ANALYSIS_CODE:
        path = base / entry
        for f in sorted(path.rglob("*.py")) if path.is_dir() else [path]:
            if f.exists():
                digest.update(f.relative_to(base).as_posix().encode() + b"\0" + f.read_bytes())
    return digest.hexdigest()


def _run_key(spec: CohortSpec, goal: str, test_holdout: bool = True) -> str:
    payload = json.dumps({"spec": asdict(spec), "goal": goal, "code": _analysis_version(),
                          "holdout_test": test_holdout}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def _plain(value: Any) -> Any:
    """JSON fallback for numpy scalars and arrays in the agents' state."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _agents_checkpoint(out: Path, name: str) -> Path:
    return out / f"{name}_agents.json"


def _save_agents(out: Path, name: str, key: str, state: dict[str, Any], recorder: TraceRecorder) -> None:
    """Keep the agents' finished work (aggregate state and trace) until the run is saved, so a failure in a
    later step (pre-registration, the holdout test, writing the outputs) does not cost the agent run."""
    _agents_checkpoint(out, name).write_text(json.dumps({"key": key, "state": state, "trace": recorder.snapshot()},
                                                        default=_plain), encoding="utf-8")


def _saved_agents(out: Path, name: str, key: str) -> tuple[dict[str, Any], TraceRecorder] | None:
    try:
        saved = json.loads(_agents_checkpoint(out, name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if saved.get("key") != key:
        return None
    return saved["state"], TraceRecorder.restore(saved.get("trace") or {})


def _finished_run(out: Path, name: str, key: str) -> dict[str, Any] | None:
    """The saved summary of a run of ``name`` with this exact ``key`` whose report is still on disk."""
    try:
        saved = json.loads((out / f"{name}_run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    summary = saved.get("summary") or {}
    if saved.get("key") != key or not Path(str(summary.get("report_path", ""))).exists():
        return None
    return summary


_MAX_RECALLED = int(os.getenv("CODAS_MAX_RECALLED_LESSONS", "12"))


def _remember(out: Path, key: str, stem: str) -> None:
    """Append the lessons a finished run recorded (from its saved, masked state) to the cohort memory."""
    try:
        lessons = json.loads((out / f"{stem}_state.json").read_text(encoding="utf-8")).get("lessons") or []
    except (OSError, ValueError):
        return
    if lessons:
        with (out / MEMORY_NAME).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"key": key, "stem": stem, "lessons": lessons}) + "\n")


def _recalled_lessons(out: Path, key: str, stem: str) -> list[str]:
    """Lessons other outcomes recorded on the same participants, newest last, without repeats. The goal
    carries them; the resume key does not, so remembering more never invalidates a finished outcome."""
    path = out / MEMORY_NAME
    if not path.exists():
        return []
    seen: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if entry.get("key") != key or entry.get("stem") == stem:
            continue
        for lesson in entry.get("lessons") or []:
            text = str(lesson.get("lesson") if isinstance(lesson, dict) else lesson).strip()
            if text and text not in seen:
                seen.append(text)
    return [mask_small_counts_in_text(t) for t in seen[-_MAX_RECALLED:]]


def _opened_outcomes(out: Path, keys: list[str], outcomes: dict[str, Any], base: CohortSpec,
                     test_holdout: bool = True) -> set[str]:
    """Catalog outcomes already tested on this holdout, by run name or by outcome definition. An outcome whose
    run with the current code already finished here, or whose agents finished before a later step failed, is
    not counted: running the exploration again resumes it rather than moving on to another outcome."""
    if not keys:
        return set()
    stems, outcome_keys = ledger_book.opened(out, keys[0])
    opened = set()
    for name, outcome in outcomes.items():
        spec = feas.spec_for(outcome, base)
        if spec.name not in stems and ledger_book.outcome_key(outcome_identity(spec), spec.name) not in outcome_keys:
            continue
        key = _run_key(spec, goal_for(spec, outcome.label), test_holdout)
        if _finished_run(out, spec.name, key) is None and _saved_agents(out, spec.name, key) is None:
            opened.add(name)
    return opened


def _full_cohort_scan(verified: list[Any], base: CohortSpec, cdr: str, client: Any, out: Path, *, min_cases: int,
                      min_n: int, log: Any) -> dict[str, Any]:
    """The full-cohort scan (``phenome.scan(everyone=True)``), then every screened outcome recorded as opened
    on both halves' ledgers; its tables go to ``full_cohort_scan.md``."""
    from dataclasses import replace

    out.mkdir(parents=True, exist_ok=True)
    result = phenome.scan(verified, base, cdr, client, out, min_events=min_cases, min_n=min_n, log=log, everyone=True)
    screened = {r["name"] for r in result["outcomes"] if r.get("tested")}
    opened = [(o.name, outcome_identity(feas.spec_for(o, base))) for o in verified if o.name in screened]
    for share in ("A", "B"):
        folder = crossfit.run_folder(out, share)
        folder.mkdir(parents=True, exist_ok=True)
        ledger_book.mark_opened(folder, holdout_key(replace(base, discovery_share=share), cdr), opened,
                                "the full-cohort scan read this outcome on every participant")
    text = ("## Full-cohort scan (every participant; pre-registered in "
            f"{phenome.FULL_PREREG}; every screened outcome is now opened on both halves)\n\n"
            + phenome.scan_table(result) + "\n\n### Strongest hits\n\n" + phenome.hits_table(result)
            + "\n\n### Replication atlas\n\n" + phenome.atlas_table(result, limit=ATLAS_SHOWN) + "\n")
    path = out / "full_cohort_scan.md"
    path.write_text(text, encoding="utf-8")
    log(f"full-cohort scan: {result['tested_pairs']:,} pairs, {sum(p['hit'] for p in result['pairs'])} hits; "
        f"{len(opened)} outcomes opened on both halves")
    return {"table": text, "chosen": [], "runs": [], "summary_path": str(path), "rows": [], "selection": "full cohort",
            "scan": {"path": str(out / phenome.FULL_SCAN_FILE), "pairs": result["tested_pairs"],
                     "hits": sum(1 for p in result["pairs"] if p["hit"]), "features": result["features"],
                     "literature": result.get("literature")}, "data_atlas": None}


def holdout_key(spec: CohortSpec, cdr: str | None) -> str:
    """Which participants a spec's holdout holds: the split depends only on the person id, the salt and
    the share, so every spec with the same three seals the same people."""
    key = f"{resolve_cdr(cdr)}|salt={spec.split_salt}|permille={int(round(spec.holdout_fraction * 1000))}"
    return key if spec.discovery_share == "A" else f"{key}|share=B"  # share B seals the other half


def _ledger_lines(out: Path, keys: list[str]) -> list[str]:
    lines = []
    for key in dict.fromkeys(keys):
        led = ledger_summary(out, key)
        if not led["hypotheses"]:
            continue
        lines += ["## Sealed holdout ledger", "",
                  f"{led['hypotheses']} hypotheses from {led['registrations']} registrations have been tested on "
                  f"this holdout. Novel tests under online false-discovery-rate control: {led['novel_tested']}, of "
                  f"which {len(led['novel_replicated'])} replicated"
                  + (": " + "; ".join(led["novel_replicated"]) if led["novel_replicated"] else "")
                  + f". Reference (established) associations: {len(led['reference_reproduced'])} of "
                  f"{led['reference_tested']} reproduced. Not confirmatory: {led['non_confirmatory']} (repeats or "
                  f"outcomes already tested here). The next novel test will be judged at level "
                  f"{led['next_level']:.3g}.", ""]
        if led["legacy"]:
            lines += [f"{led['legacy']} earlier hypotheses were tested before verdicts were frozen; their outcomes "
                      f"({', '.join(led['legacy_outcomes'])}) count as already tested, so new registrations about "
                      "them are not confirmatory.", ""]
    return lines


def _write_summary(out: Path, table: str, runs: list[dict[str, Any]], ledger_keys: list[str] | None = None,
                   billed: list[dict[str, Any]] | None = None, screen: str = "Feasibility screen") -> Path:
    lines = ["# CoDaS free exploration on All of Us", "",
             "Counts of 1-20 are masked. Review before anything leaves the Workbench.", ""]
    if billed:
        lines += [f"BigQuery in this run: {cohort.billed_text(sum(b['bytes_billed'] for b in billed))} over "
                  f"{len(billed)} jobs.", ""]
    ran = [r["execution"] for r in runs if r.get("execution")]
    if ran:
        costs = [t.get("cost_usd") for t in ran]
        cost = ("" if any(c is None for c in costs) else
                f"; model cost about ${sum(costs):,.2f} at list prices")
        lines += [f"Agents in this run: {sum(t['model_calls'] for t in ran):,} model calls, "
                  f"{sum(t['tool_calls'] for t in ran):,} tool calls, {sum(t['tokens'] for t in ran):,} tokens "
                  f"({sum(t.get('thoughts', 0) for t in ran):,} thinking), "
                  f"{sum(t['wall_s'] for t in ran) / 60:.0f} agent minutes{cost}.", ""]
    lines += [f"## {screen}", "", table, "", "## Runs", ""]
    for r in runs:
        if r.get("failed"):
            lines += [f"### {r['cohort']}", f"- failed: {r['failed']}",
                      "- run the exploration again to retry; finished outcomes are reused", ""]
            continue
        coverage = r.get("covariate_coverage") or {}
        confounders, excluded = r.get("confounders") or [], r.get("excluded") or []
        unused = [c for c in coverage if c not in confounders and c not in excluded]
        lines += [f"### {r['cohort']}", f"- participants: {r['rows']}, rounds: {r['rounds']}, "
                  f"validated: {r['validated_count']}, {r['ml_metric']}"
                  + (f", replicated on the sealed holdout: {r['replication']}" if r.get("replication") else "")
                  + (f" ({r['robust']} also passed the falsification tests)" if r.get("robust") is not None else ""),
                  f"- adjusted for: {_with_coverage(confounders, coverage)}; "
                  f"excluded as leakage: {', '.join(excluded) or 'none'}"]
        if unused:
            lines.append(f"- covariates not adjusted for: {_with_coverage(unused, coverage)}")
        if r.get("coverage_missing"):
            lines.append(f"- steps without output: {'; '.join(r['coverage_missing'])}")
        if r.get("execution"):
            lines.append(f"- agents: {totals_text(r['execution'])}")
        if r.get("holdout_tested") is False:
            lines.append("- sealed holdout: not tested in this run; the outcome stays fresh for a confirmatory run")
        lines += [*[f"- {c}" for c in r["top_candidates"]], f"- report: {r['report_path']}"]
        lines += [f"- {kind}: {path}" for kind, path in (r.get("files") or {}).items()] + [""]
    lines += _ledger_lines(out, ledger_keys or [])
    llm_costs = [float(r["execution"]["cost_usd"]) for r in runs
                 if isinstance((r.get("execution") or {}).get("cost_usd"), (int, float))]
    if llm_costs:
        lines += [f"- **Total estimated LLM cost (this summary)**: about `${sum(llm_costs):,.2f}` "
                  "(list prices; workspace billing is the authority)", ""]
    path = out / "explore_summary.md"
    path.write_text(mask_small_counts_in_text("\n".join(lines)), encoding="utf-8")
    _publish({"summary": str(path)}, out)
    return path


PREFLIGHT = os.getenv("CODAS_PREFLIGHT", "1").strip().lower() not in ("0", "false", "no", "off")
PREFLIGHT_IMPUTATIONS = 2  # enough to exercise the imputation path in minutes


class PreflightError(RuntimeError):
    """The deterministic pipeline could not compute something on this cohort's discovery share."""


def _duplicate_columns(frame: Any) -> list[list[str]]:
    """Groups of columns with identical values (missing values included), in column order."""
    import pandas as pd

    groups: dict[int, list[str]] = {}
    for column in frame.columns:
        groups.setdefault(int(pd.util.hash_pandas_object(frame[column], index=False).sum()), []).append(column)
    out = []
    for names in groups.values():
        while len(names) > 1:
            same = [n for n in names[1:] if frame[n].equals(frame[names[0]])]
            if same:
                out.append([names[0], *same])
            names = [n for n in names[1:] if n not in same]
    return out


def preflight(csv: str | Path, out_dir: str | Path, *, stem: str, target: str, survival_time: str | None,
              confounders: list[str], stand_ins: list[str], negative_controls: list[str] | tuple[str, ...] = (),
              positive_controls: list[str] | tuple[str, ...] = (), availability: list[str] | tuple[str, ...] = (),
              panel_csv: str | Path | None = None, heterogeneity: list[str] | tuple[str, ...] = ()) -> dict[str, Any]:
    """Run the holdout pipeline end to end on the DISCOVERY share with stand-in hypotheses (one wearable
    column per source), adjusting for every covariate the agents could choose, before any agent runs. It
    never touches the sealed share and writes no ledger entry. ``fatal`` lists what could not be computed:
    code or data the real holdout test would also fail on, found in minutes instead of after hours."""
    import pandas as pd

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(csv)
    candidates = [{"feature": c, "rho": 0.1, "q_value": 0.001, "verdict": "validated", "components": [c]}
                  for c in stand_ins if c in frame.columns]
    state = {"target_column": target, "confounder_columns": [c for c in confounders if c in frame.columns],
             "excluded_columns": [], "latest_report": {"candidates": candidates}, "proposed_features": []}
    prereg = preregister(state, out, stem, survival_time=survival_time, negative_controls=list(negative_controls),
                         positive_controls=list(positive_controls), availability=list(availability),
                         covariate_imputations=PREFLIGHT_IMPUTATIONS, discovery_csv=csv,
                         heterogeneity=list(heterogeneity))
    result = confirm(prereg, Path(csv), out, ledger_key=None,
                     panel_csv=Path(panel_csv) if panel_csv and Path(panel_csv).exists() else None)
    # The stand-ins carry a placeholder screen correlation, so a direction disagreement means nothing here.
    flags = [f for f in result.get("audit") or [] if "binary screen disagreed" not in f]
    if not candidates:
        flags.append("no stand-in hypothesis could be built from this cohort's columns")
    target_values = pd.to_numeric(frame[target], errors="coerce") if target in frame.columns else pd.Series(dtype=float)
    if survival_time and target_values.sum() < 10:  # say why nothing could be estimated
        flags.append(f"the discovery share has {int(target_values.sum())} events among {len(frame)} participants: "
                     "too few to estimate anything (could not be computed)")
    fatal = [f for f in flags if "could not be computed" in f or "raised an error" in f or "no stand-in" in f]
    numeric = frame.drop(columns=[c for c in (target, survival_time) if c and c in frame.columns])
    return {"flags": flags, "fatal": fatal, "duplicates": _duplicate_columns(numeric)}


LITERATURE_TERMS = cohort.ROOT / "scripts" / "aou" / "literature_terms.json"


def _candidate_columns(spec: CohortSpec) -> list[str]:
    """The table's wearable features: not the outcome, demographics, covariates or wear-adherence counts."""
    skip = {spec.outcome.name, FOLLOWUP_COLUMN, COMPETING_EVENT_COLUMN, "age", "female",
            *cohort.availability_columns(spec),
            *(c.name for c in spec.covariates)}
    return [c for c in cohort.output_columns(spec) if c not in skip]


def literature_evidence(spec: CohortSpec, label: str | None, out: Path) -> dict[str, Any]:
    """Before the agents: how established each construct the features measure is for this outcome, counted
    in Europe PMC (``codas.core.literature.evidence``), and the papers that may be cited. Only query text
    leaves the Workbench: the catalog's construct and outcome names. Novelty is "not assessed" when the
    service does not answer."""
    from codas.core import literature

    state: dict[str, Any] = {"literature_cache_path": str(out / "literature_cache.jsonl"), "literature_evidence": {},
                             "literature_store": {}, "construct_of": {}, "literature_digest": "",
                             "literature_status": "off"}
    if not literature_search_enabled() or not LITERATURE_TERMS.exists():
        return state
    terms = literature.load_terms(LITERATURE_TERMS)
    construct_of = literature.constructs_of(_candidate_columns(spec), terms,
                                            {p.prefix: p.kind for p in spec.phenotypes})
    columns_of: dict[str, list[str]] = {}
    for column, construct in construct_of.items():
        columns_of.setdefault(construct, []).append(column)
    outcome_terms = (terms.get("outcomes") or {}).get(spec.outcome.name) or [label or spec.outcome.name]
    matrix = literature.evidence_matrix(list(columns_of), outcome_terms, terms,
                                        cache=literature.Cache(state["literature_cache_path"]))
    assessed = [e for e in matrix.values() if e.get("novelty") != literature.NOT_ASSESSED]
    first_error = next(iter(matrix.values()), {}).get("error") or "no construct to search"
    state.update(construct_of=construct_of, literature_evidence=matrix,
                 literature_store={p["key"]: p for e in assessed for p in e.get("top_cited") or []},
                 literature_digest=literature.evidence_digest(matrix, columns_of),
                 literature_status="available" if assessed else f"unavailable: {first_error}")
    return state


def citation_audit(state: dict[str, Any]) -> dict[str, Any]:
    """Every citation key the agents wrote (registered hypotheses, mechanisms, novelty, report): which were
    retrieved in this run, and which were not and so are not citations."""
    from codas.core import literature

    store = state.get("literature_store") or {}
    # The report first, so the reference list is numbered in the order the report cites.
    texts = [str(state.get("report") or "")] + [str(h.get("citation") or "") for h in state.get("a_priori_hypotheses") or []]
    texts += [str(state.get(k) or "") for k in ("mechanisms", "novelty")]
    used = list(dict.fromkeys(k for text in texts for k in literature.tokens(text)))
    return {"used": used, "verified": [k for k in used if k in store],
            "unverified": [k for k in used if k not in store], "retrieved": len(store)}


def _with_references(state: dict[str, Any]) -> None:
    """Append the reference list (the retrieved papers the text cites) and a note on unretrieved keys."""
    from codas.core import literature

    audit = state["citations"] = citation_audit(state)
    if not audit["used"]:
        return
    block = "\n\n## References\n\n" + (literature.references_markdown(audit["verified"], state.get("literature_store") or {})
                                       or "_None of the cited keys was among the papers retrieved in this run._")
    if audit["unverified"]:
        block += (f"\n\n_Not citations: {', '.join(audit['unverified'])} were not among the {audit['retrieved']} "
                  "papers retrieved in this run._")
    state["report"] = f"{state.get('report') or ''}{block}"


def _with_quality(state: dict[str, Any]) -> None:
    """How good the hypothesis design was (``codas.core.hypotheses.quality``), measured from what the run
    recorded, and with the holdout's verdict on the registered predictions once it was tested; appended to the
    report."""
    from codas.core import hypotheses as design

    if not (state.get("hypothesis_attempts") or state.get("a_priori_hypotheses")):
        return
    quality = state["hypothesis_quality"] = design.quality(
        state.get("hypothesis_attempts") or [], state.get("a_priori_hypotheses") or [],
        review=state.get("hypothesis_review"), memo=state.get("data_memo_audit"),
        confirmation=state.get("confirmation"),
        proposed={p.get("name") for p in state.get("proposed_features") or []}
        | {d["column"] for d in state.get("defined_phenotypes") or []})
    state["report"] = f"{state.get('report') or ''}\n\n{design.quality_markdown(quality)}"


def _with_scorecard(state: dict[str, Any], time_to_event: bool) -> None:
    """What the analysis covered and how far each hypothesis's evidence reaches (``codas.aou.scorecard``),
    computed from the run's records; appended to the report."""
    from codas.aou import scorecard

    card = state["scorecard"] = scorecard.scorecard(state, time_to_event)
    text = scorecard.markdown(card)
    if text:
        state["report"] = f"{state.get('report') or ''}\n\n{text}"


def _day_state(csv: Path) -> dict[str, Any]:
    """Where the discovery share's day-by-day baseline is, and its day-level signals for the agents (none
    without a day store)."""
    path = daystore.days_path(csv)
    if not daystore.has_days(path):
        return {}
    signals = [c for c in daystore.read_days(path, nrows=0).columns if c not in ("row", "day", "weekday")]
    return {"days_path": str(path), "day_signals": ", ".join(signals)}


def _hour_state(csv: Path) -> dict[str, Any]:
    """Discovery share's 48-bin hour-of-day x weekday/weekend profile store (split by half) if present."""
    from codas.aou import hourstore

    path = hourstore.hours_path(csv)
    if not hourstore.has_hours(path):
        return {}
    signals = [c for c in hourstore.read_hours(path, nrows=0).columns if c not in ("row", "half", "is_weekend", "hour")]
    return {"hours_path": str(path), "hour_signals": ", ".join(signals)}


def testable_predictions(spec: CohortSpec) -> list[str]:
    """The predictions of a hypothesis (``codas.core.hypotheses.PREDICTIONS``) the sealed-holdout confirmation
    of this spec can score: an incumbent's attenuation always, negative controls when the spec has them, a lag
    for a time to event, wear adherence when there are days-worn columns, within-person changes with a panel."""
    out = ["attenuation_below_half_after_incumbent"]
    if spec.negative_controls:
        out.append("negative_controls_null")
    if is_survival(spec):
        out.append("survives_lag")
    if cohort.availability_columns(spec):
        out.append("adherence_robust")
    if cohort.has_panel(spec):
        out.append("within_person_same_sign")
    return out


def _extraction_qc(csv: Path) -> dict[str, Any] | None:
    """The extraction's quality summary (a lab outcome's units, split-half reliability; discovery share,
    masked), when there is one."""
    path = cohort.qc_path(csv)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _genetics_inputs(spec: CohortSpec, csv: Path, prereg: dict[str, Any]) -> dict[str, Any] | None:
    """The sealed genetic table, its instrument manifest, and each registered feature's construct (from the
    literature catalog), when the extraction wrote them."""
    from codas.aou import genomics
    from codas.core import literature

    table = genomics.genetics_path(csv)
    manifest_path = table.with_name(Path(csv).stem + ".instruments.json")
    if spec.genetics is None or not table.exists() or not manifest_path.exists():
        return None
    terms = literature.load_terms(LITERATURE_TERMS) if LITERATURE_TERMS.exists() else {}
    features = [h["feature"] for h in prereg.get("hypotheses") or []]
    constructs = literature.constructs_of(features, terms, {p.prefix: p.kind for p in spec.phenotypes})
    return {"table": table, "manifest": json.loads(manifest_path.read_text(encoding="utf-8")),
            "constructs": constructs}


def outcome_identity(spec: CohortSpec) -> dict[str, Any]:
    """What the outcome is, independent of what the run is called: the holdout ledger's outcome key."""
    o = spec.outcome
    return {"kind": o.kind, "concept_ids": sorted(int(c) for c in o.concept_ids), "codes": sorted(o.codes),
            "value_min": o.value_min, "value_max": o.value_max}


def _preflight_args(spec: CohortSpec, csv: Path) -> dict[str, Any]:
    """What the holdout test of this spec would use: every covariate the agents could adjust for and one
    stand-in hypothesis per wearable source and phenotype source."""
    demographics = ["age", "female"] if spec.include_demographics else []
    stand_ins = ([f"{s.prefix}_{s.columns[0]}_mean" for s in spec.wearables if s.columns]
                 + [p.output_columns()[1] for p in spec.phenotypes if len(p.output_columns()) > 1])
    return {"stem": spec.name, "target": spec.outcome.name, "survival_time": FOLLOWUP_COLUMN if is_survival(spec) else None,
            "confounders": demographics + [c.name for c in spec.covariates] + cohort.availability_columns(spec),
            "stand_ins": stand_ins, "negative_controls": [c.name for c in spec.negative_controls],
            "positive_controls": list(spec.positive_controls), "availability": cohort.availability_columns(spec),
            "panel_csv": cohort.panel_path(csv), "heterogeneity": cohort.heterogeneity_columns(spec)}


def _guard_historical_partition(cdr, spec, *, test_holdout, fresh_extract):
    """C2025Q4R6 informed V10 design. No generic mixed-table or share-B reruns."""
    name = (cdr or os.getenv("CODAS_AOU_CDR") or os.getenv("WORKSPACE_CDR") or "").strip().strip("`")
    if name.upper().split(".")[-1] == "C2025Q4R6" and (
            test_holdout or fresh_extract or spec.discovery_share != "A"
            or spec.holdout_fraction != 0.5 or spec.split_salt != 0):
        raise PermissionError("V10 historical CDR: use existing isolated discovery inputs only. "
                              "No re-extraction, share swap, or automatic confirmation.")


def run_spec(spec: CohortSpec, cdr: str | None = None, *, label: str | None = None, client: Any = None,
             out_dir: str | Path = DEFAULT_OUT_DIR, check_schema: bool = True, on_tool_call: Any = None,
             on_agent: Any = None, lessons: list[str] | None = None, test_holdout: bool = True,
             csv: str | Path | None = None, extra_state: dict[str, Any] | None = None,
             scan_profile: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Extract one cohort, run the agents on it, save the masked outputs and the agent trace. ``lessons``
    are earlier outcomes' lessons about this cohort. They come from other outcomes' discovery statistics on
    the same people, so the agents see them only once registration has closed (state ``cohort_lessons``),
    never in the goal. With ``test_holdout`` off the agents run on the discovery share as usual but nothing
    is registered or tested: the sealed holdout stays unopened and the outcome stays fresh for a
    confirmatory run. ``csv`` names tables already in the extraction's layout (a synthetic scenario,
    ``codas.aou.scenarios``) to use instead of extracting; ``extra_state`` goes to the agents' state (e.g. a
    ``round_limit``). ``scan_profile`` is the phenome scan's specificity of each feature it screened
    (``codas.aou.phenome.outcome_profile``); it joins the state after the agents, for the scorecard."""
    _guard_historical_partition(cdr, spec, test_holdout=test_holdout, fresh_extract=csv is None)
    if csv is not None:
        return _run_tables(spec, Path(csv), cdr, label=label, out_dir=out_dir, on_tool_call=on_tool_call,
                           on_agent=on_agent, lessons=lessons, test_holdout=test_holdout, extra_state=extra_state,
                           scan_profile=scan_profile)
    if check_schema:  # fit optional sources to this CDR first, so the goal and context match the table
        if client is None:
            from google.cloud import bigquery

            client = bigquery.Client(project=os.getenv("GOOGLE_CLOUD_PROJECT") or None)
        present = cohort._query(client, *cohort.schema_check_sql(spec, resolve_cdr(cdr)))
        spec, _skipped = cohort.resolve_sources(spec, list(zip(present["table_name"], present["column_name"])))
    csv = extract_cohort(spec, cdr, out_dir, client=client, check_schema=check_schema)
    return _run_tables(spec, csv, cdr, label=label, out_dir=out_dir, on_tool_call=on_tool_call, on_agent=on_agent,
                       lessons=lessons, test_holdout=test_holdout, extra_state=extra_state, scan_profile=scan_profile)


def _run_tables(spec: CohortSpec, csv: Path, cdr: str | None, *, label: str | None, out_dir: str | Path,
                on_tool_call: Any, on_agent: Any, lessons: list[str] | None, test_holdout: bool,
                extra_state: dict[str, Any] | None, scan_profile: dict[str, dict[str, Any]] | None = None
                ) -> dict[str, Any]:
    """run_spec once the cohort's tables are written: the agents, the pre-registration, the holdout test and
    the outputs."""
    out = Path(out_dir).expanduser().resolve()
    key = _run_key(spec, goal_for(spec, label), test_holdout)  # as explore keys finished runs (lessons excluded)
    saved = _saved_agents(out, spec.name, key)
    if saved is not None:  # the agents finished earlier and a later step failed: redo only the later steps
        state, recorder = saved
    else:
        checked = None
        goal = goal_for(spec, label)
        if PREFLIGHT:  # minutes on the discovery share, before hours of agents
            checked = preflight(csv, out / "preflight", **_preflight_args(spec, csv))
            if checked["fatal"]:
                raise PreflightError("; ".join(checked["fatal"])[:400])
            if checked["duplicates"]:
                goal += ("\nThese columns hold identical values in this cohort; adjust for at most one of each "
                         "group: " + "; ".join(" = ".join(g) for g in checked["duplicates"]) + ".")
        recorder = TraceRecorder(stream_path=out / f"{spec.name}_trace.jsonl")
        evidence = literature_evidence(spec, label, out)  # counted from the literature, before any statistic
        has_competing = bool(spec.competing_death and is_survival(spec))
        context = ([c.name for c in spec.covariates] + cohort.availability_columns(spec)
                   + ([FOLLOWUP_COLUMN] if is_survival(spec) else [])
                   + ([COMPETING_EVENT_COLUMN] if has_competing else []))
        disc_months = monthstore.months_path(csv)
        disc_panel = cohort.panel_path(csv)
        has_months = disc_months.exists()
        has_panel = disc_panel.exists()
        hour_st = _hour_state(csv)
        has_hours = bool(hour_st)
        month_cols_str = ""
        if has_months:
            try:
                import pandas as _pd
                mcols = [c for c in _pd.read_csv(disc_months, nrows=0).columns if c not in ("row", "block")]
                month_cols_str = f" — raw columns ONLY (NEVER pass syn_* synthesized features): {', '.join(mcols[:12])}"
            except Exception:
                month_cols_str = " — raw daily columns ONLY (NEVER pass syn_* synthesized features)"
        from codas.aou import capabilities as cap_mod

        min_sig_path = str((extra_state or {}).get("minute_signals_path") or "").strip()
        omics_st_path = str((extra_state or {}).get("omics_store_path") or "").strip()
        has_min_sig = bool(min_sig_path and Path(min_sig_path).exists())
        has_omics_st = bool(omics_st_path and Path(omics_st_path).exists())
        opt_note = (
            "Optional longitudinal & multi-modal stores in this run: "
            f"repeated-measures panel = {'available (may call run_mixed_model / run_within_between_decomposition)' if has_panel else 'UNAVAILABLE (do NOT call run_mixed_model or run_within_between_decomposition)'}; "
            f"monthly trajectory store = {'available (may call run_trajectory_analysis' + month_cols_str + ')' if has_months else 'UNAVAILABLE (do NOT call run_trajectory_analysis)'}; "
            f"competing-risk death column = {'available (may call run_competing_risk_analysis)' if has_competing else 'UNAVAILABLE (do NOT call run_competing_risk_analysis)'}; "
            f"intraday 48-bin hour-profile store = {'available (may call synthesize_phenotype(..., panel=\"hour\") with columns: ' + hour_st['hour_signals'] + ')' if has_hours else 'UNAVAILABLE'}; "
            f"continuous minute-level state-space store = {'available (may call synthesize_phenotype(..., panel=\"minute\"))' if has_min_sig else 'UNAVAILABLE'}; "
            f"multi-omics & cis-QTL triangulation store = {'available (may call run_multiomics_triangulation)' if has_omics_st else 'UNAVAILABLE (do NOT call run_multiomics_triangulation)'}. "
            + cap_mod.capability_prompt_note(cdr)
        )
        from codas.aou.scientific_memory import research_brief
        from codas.core import world_model

        cross_mem = "\n\n".join(
            part for part in (
                memory.summarize_for_prompt(out, exclude_stem=spec.name),
                world_model.summarize_for_prompt(out, exclude_stem=spec.name),
            ) if part
        )
        state = run_agents(csv, goal, on_tool_call, context, recorder=recorder,
                           on_agent=on_agent,
                           state={"covariate_imputations": COVARIATE_IMPUTATIONS,
                                  "adjusted_screen": True,  # rank as the holdout tests (codas.core.discovery)
                                  "availability_columns": cohort.availability_columns(spec),
                                  "survival_time_column": FOLLOWUP_COLUMN if is_survival(spec) else "",
                                  "competing_event_column": COMPETING_EVENT_COLUMN if has_competing else "",
                                  "prior_lessons": list(lessons or []),
                                  "prior_cross_outcome_memory": cross_mem,
                                  "world_model_dir": str(out),
                                  "outcome_stem": spec.name,
                                  "optional_tables_note": opt_note,
                                  # for the report; the goal states the rules without the sealed controls'
                                  "quality_rules": cohort.quality_rules(spec, negative_controls=True),
                                  "testable_predictions": testable_predictions(spec),
                                  "research_brief": research_brief(spec.outcome.name),
                                  "domain_skill": skills.aou_wearable_skill(spec, label),
                                  **_day_state(csv), **hour_st,
                                  "months_csv_path": str(disc_months) if has_months else "",
                                  "month_block_days": monthstore.block_days(spec) if spec.month_store is not None else 30,
                                  "cohort_lag_days": int(spec.lag_days),
                                  "extraction_qc": _extraction_qc(csv), **evidence,
                                  "panel_csv_path": str(disc_panel) if has_panel else "", **(extra_state or {})})
        if checked is not None:
            state["preflight"] = checked
        _save_agents(out, spec.name, key, state, recorder)
    state["cohort_table"] = cohort_table(spec, csv)  # deterministic, masked; written after the agents finish
    if scan_profile:
        state["phenome_specificity"] = scan_profile
    sealed = holdout_path(csv)
    tested = test_holdout and spec.holdout_fraction > 0 and sealed.exists()
    if spec.holdout_fraction > 0 and not test_holdout:
        state["report"] = ("_The sealed holdout was left unopened in this run: nothing was registered or tested on "
                           f"it, so nothing here is confirmed._\n\n{state.get('report') or ''}")
    if tested:
        next_alpha = ledger_book.summary(out, holdout_key(spec, cdr)).get("next_level")
        # Apply discovery-split stability/power gating on powered cohorts (n >= 200);
        # small synthetic E2E fixtures (<200 rows) test full holdout replay of every registered phenotype.
        n_disc = int((state.get("fact_sheet") or {}).get("rows") or 0)
        gate_flag = os.getenv("CODAS_GATE_DISCOVERY_NULL", "auto").strip().lower()
        use_gate = (n_disc >= 200) if gate_flag == "auto" else (gate_flag not in ("0", "false", "no", "off"))
        prereg = preregister(state, out, spec.name, survival_time=FOLLOWUP_COLUMN if is_survival(spec) else None,
                             max_exploratory=MAX_EXPLORATORY_HYPOTHESES,
                             exclude_conceded=EXCLUDE_CONCEDED,
                             gate_discovery_null=use_gate,
                             allocated_alpha=next_alpha,
                             negative_controls=[c.name for c in spec.negative_controls],
                             positive_controls=list(spec.positive_controls),
                             availability=cohort.availability_columns(spec),
                             covariate_imputations=CONFIRM_IMPUTATIONS, discovery_csv=csv,
                             outcome=outcome_identity(spec), heterogeneity=cohort.heterogeneity_columns(spec),
                             followed=({"block_days": monthstore.block_days(spec), "origin_days": spec.lag_days}
                                       if spec.month_store is not None and spec.design == "incident" else None))
        # The pre-registration is on disk before the holdout is read. Phenotypes defined or synthesized on
        # the discovery share's days are replayed deterministically on the sealed share's days.
        sealed_days = daystore.holdout_days_path(csv)
        if daystore.has_days(sealed_days) and (prereg.get("defined_phenotypes") or prereg.get("synthesized_phenotypes")):
            sealed_days_df = daystore.read_days(sealed_days)
            if prereg.get("defined_phenotypes"):
                from codas.core import phenotype_dsl

                phenotype_dsl.add_columns(prereg["defined_phenotypes"], sealed_days_df, sealed)
            if prereg.get("synthesized_phenotypes"):
                from codas.core import feature_sandbox

                feature_sandbox.add_columns(prereg["synthesized_phenotypes"], sealed_days_df, sealed, panel="day")
        from codas.aou import hourstore

        sealed_hours = hourstore.holdout_hours_path(csv)
        if hourstore.has_hours(sealed_hours) and prereg.get("synthesized_phenotypes"):
            from codas.core import feature_sandbox

            sealed_hours_df = hourstore.read_hours(sealed_hours)
            feature_sandbox.add_columns(prereg["synthesized_phenotypes"], sealed_hours_df, sealed, panel="hour")
        sealed_panel = holdout_path(cohort.panel_path(csv))
        sealed_months = monthstore.holdout_months_path(csv)
        lkey = holdout_key(spec, cdr)
        ledger_before = ledger_book.summary(out, lkey).get("hypotheses")
        result = confirm(prereg, sealed, out, ledger_key=lkey,
                         panel_csv=sealed_panel if sealed_panel.exists() else None,
                         months_csv=sealed_months if sealed_months.exists() else None,
                         genetics=_genetics_inputs(spec, csv, prereg))
        ledger_after = ledger_book.summary(out, lkey).get("hypotheses")
        # The per-candidate debate next to the holdout result, so a candidate the debate conceded but the
        # holdout replicated (or the reverse) is visible rather than buried in two sections.
        debates_map = {d["feature"]: d for d in state.get("candidate_debates") or [] if d.get("feature")}
        syn_map = {s["column"]: s for s in state.get("synthesized_phenotypes") or [] if s.get("column")}
        if debates_map:
            from codas.core import claim_adjudicator

            tier_counts: dict[str, int] = {}
            for row in result["hypotheses"]:
                feat = row["feature"]
                if feat in debates_map:
                    row["debate"] = debates_map[feat].get("verdict")
                if "same_direction" in row:
                    adj = claim_adjudicator.adjudicate_claim(
                        row, synthesized_record=syn_map.get(feat), debate_record=debates_map.get(feat),
                    )
                    row["claim_adjudication"] = adj
                    t = adj["permitted_claim_tier"]
                    tier_counts[t] = tier_counts.get(t, 0) + 1
            result["claim_tiers"] = tier_counts
            (out / f"{spec.name}_confirmation.json").write_text(json.dumps(result, indent=2, default=str),
                                                                encoding="utf-8")
        state["confirmation"] = result
        engine = {c.get("feature"): c.get("verdict") for c in (state.get("latest_report") or {}).get("candidates") or []}
        state["report"] = (f"{reconciliation_markdown(result, engine)}\n{state.get('report') or ''}\n\n"
                           f"{confirmation_markdown(result)}")
    else:
        prereg = None
        ledger_before = ledger_after = None
    _with_quality(state)
    _with_scorecard(state, is_survival(spec))
    _with_references(state)
    summary = {**save_outputs(state, spec.name, out_dir, recorder), "holdout_tested": tested}
    try:
        from codas.aou import manifest as manifest_mod

        man = manifest_mod.build_run_manifest(
            spec.name, spec.outcome.name, out, state,
            cdr=resolve_cdr(cdr), code_version=_code_version(), analysis_hash=_analysis_version(),
            prereg=prereg, ledger_before=ledger_before, ledger_after=ledger_after,
        )
        summary.setdefault("files", {})["manifest"] = str(out / f"{spec.name}_manifest.json")
        summary["harness_version"] = man["harness_version"]
    except Exception:  # noqa: BLE001
        pass
    try:
        from codas.core import world_model

        memory.record_outcome(out, spec.name, label or spec.outcome.name, state, state.get("confirmation"))
        world_model.ingest_outcome(out, spec.name, mask_small_counts(state))
    except Exception:  # noqa: BLE001 - cross-outcome memory persistence must never abort a finished run
        pass
    if tested:  # what an independent cohort needs to test the same hypotheses the same way
        from codas.aou import replication

        package = replication.write_package(out, spec, label or spec.outcome.name, prereg, state["confirmation"], state,
                                            code_version=_analysis_version()[:12], cdr=resolve_cdr(cdr))
        summary.setdefault("files", {})["replication_protocol"] = str(package / "protocol.md")
    _agents_checkpoint(out, spec.name).unlink(missing_ok=True)
    return summary


def explore(
    catalog_path: str | Path,
    base: CohortSpec,
    cdr: str | None = None,
    *,
    client: Any = None,
    top_k: int = 3,
    per_kind: bool = True,
    min_measurement_n: int = feas.MIN_MEASUREMENT_N,
    min_cases: int = feas.MIN_CASES,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    screen_only: bool = False,
    outcome_names: list[str] | None = None,
    max_outcomes: int | None = None,
    test_holdout: bool = True,
    on_tool_call: Any = None,
    log: Any = print,
    rerun: bool = False,
    on_agent: Any = None,
    selection: str | None = None,
    full_cohort: bool = False,
    max_workers: int | None = None,
    max_llm_usd: float | None = None,
) -> dict[str, Any]:
    """Verify the catalog, screen the outcomes, then run CoDaS on the top-K outcomes.

    Under the incident design the outcomes are chosen by the phenome scan (``codas.aou.phenome``, the default
    ``selection="scan"``): every feature against every verified outcome on the discovery share, keeping
    outcomes with a hit, ranked by hits the literature has not established. ``min_cases`` and
    ``min_measurement_n`` then apply to the discovery share in proportion to its size. ``selection="size"``
    (and any window design) ranks by the number of participants or cases instead.

    With ``per_kind`` (the default) the top K is taken for each outcome kind in the catalog, so one
    run covers measurements and conditions alike. ``outcome_names`` names catalog entries to run instead of the ranked top K; they still have to pass the
    concept check and have at least one qualifying participant. A ranked selection skips outcomes already
    tested on this holdout (their holdout results are known, so a new test of them would not be
    confirmatory); a named one still runs, and the ledger reports its registrations as non-confirmatory.
    ``max_outcomes`` caps how many run in all. With ``test_holdout`` off nothing is registered or tested on the
    sealed holdout (an instrumentation run that keeps the outcomes fresh).

    An outcome whose run fails (a model that stays out of capacity, a query error) is recorded as
    failed and the exploration moves on; ``explore_summary.md`` is rewritten after every outcome. Calling
    again with the same arguments resumes: an outcome already finished with the same spec, goal and code
    version is reused rather than run again, so only failed or missing outcomes run. ``rerun`` forces
    every outcome to run.

    Returns the masked screen table, the chosen outcomes and one summary per run (with ``failed`` set
    for a failed one), and writes ``explore_summary.md`` next to the per-outcome reports.

    With ``base.discovery_share = "B"`` the halves swap roles (``codas.aou.crossfit``) and the run lives in its
    own folder beside ``out_dir``; once both directions have tested an outcome, the two-way summary is written.
    ``full_cohort`` runs the full-cohort scan instead (``phenome.scan(everyone=True)``): the last step, since it
    opens every screened outcome on both halves.
    """
    if client is None:
        from google.cloud import bigquery

        client = bigquery.Client(project=os.getenv("GOOGLE_CLOUD_PROJECT") or None)
    cdr = resolve_cdr(cdr)
    _guard_historical_partition(cdr, base, test_holdout=test_holdout, fresh_extract=True)
    first_job = len(cohort.QUERY_LOG)  # this run's BigQuery jobs, for the bytes-billed line
    base, failed_covariates = feas.verify_covariates(base, cdr, client, log)
    for name, reason in failed_covariates.items():
        log(f"covariate {name} skipped: {reason}")
    if base.covariates:
        log(f"covariates: {', '.join(c.name for c in base.covariates)} (adjustment only, not candidates)")
    present = cohort._query(client, *cohort.schema_check_sql(base, cdr))
    pairs = list(zip(present["table_name"], present["column_name"]))
    base, skipped = cohort.resolve_sources(base, pairs)
    for note in skipped:
        log(note)
    if base.phenotypes:
        log("intraday phenotypes: " + ", ".join(f"{p.prefix} from {p.table}" for p in base.phenotypes))
    missing = cohort.missing_columns(base, pairs)
    if missing:
        raise ValueError("The CDR lacks columns the wearable spec needs: " + ", ".join(missing)
                         + ". Edit the spec's wearables to match the CDR schema.")
    outcomes = feas.resolve_codes(feas.load_catalog(catalog_path), cdr, client, log)
    problems = feas.verify_catalog(outcomes, cdr, client)
    verified = [o for o in outcomes if problems.get(o.name) is None]
    log(f"catalog: {len(verified)}/{len(outcomes)} outcomes verified against the concept table")

    out = Path(out_dir).expanduser().resolve()
    if base.discovery_share == "B":  # its own folder: scan, lessons, ledger and reports of this direction
        out = crossfit.run_folder(out, "B")
    if full_cohort:
        return _full_cohort_scan(verified, base, cdr, client, crossfit.run_folder(out, "A"), min_cases=min_cases,
                                 min_n=min_measurement_n, log=log)
    selection = (selection or os.getenv("CODAS_OUTCOME_SELECTION", "scan")).strip().lower()
    scan = atlas = None
    if selection == "scan" and base.design == "incident":
        share = 1.0 - base.holdout_fraction
        out.mkdir(parents=True, exist_ok=True)
        scan = phenome.scan(verified, base, cdr, client, out, min_events=max(1, math.ceil(min_cases * share)),
                            min_n=max(1, math.ceil(min_measurement_n * share)), log=log)
        rows = phenome.feasibility_rows(scan)
        if os.getenv("CODAS_DATA_ATLAS", "1") != "0":  # what the data hold, before any hypothesis
            atlas = data_atlas.build(base, [o for o in verified if o.kind == "measurement"], cdr, client, out,
                                     phenome.person_table(base, resolve_cdr(cdr), client, out), log=log)
    else:
        rows = feas.feasibility(verified, base, cdr, client)
    keys = [holdout_key(base, cdr)] if base.holdout_fraction > 0 else []
    if keys:  # a ledger carried over from another workspace counts here before anything is selected
        carryover.adopt(out, keys[0], base, cdr, client, reports_dir(out).parent, log=log)
    by_name = {o.name: o for o in verified}
    opened = _opened_outcomes(out, keys, by_name, base, test_holdout)
    if outcome_names:
        unknown = sorted(set(outcome_names) - {o.name for o in outcomes})
        if unknown:
            raise ValueError(f"Not in the catalog: {', '.join(unknown)}.")
        chosen = [r for r in rows if r["name"] in set(outcome_names) and r["n_participants"] > 0]
        skipped = sorted(set(outcome_names) - {r["name"] for r in chosen})
        if skipped:
            log(f"skipped (failed the concept check or no qualifying participants): {', '.join(skipped)}")
    elif scan is not None:
        chosen = phenome.select(scan, opened, top_k=top_k, per_kind=per_kind)
        if opened:
            log(f"already tested on this holdout, not selected again: {', '.join(sorted(opened))}")
        if not chosen:
            log("no outcome had a hit in the phenome scan, so none is selected; name outcomes to run them anyway")
    else:
        chosen = feas.rank_outcomes([r for r in rows if r["name"] not in opened], top_k=top_k,
                                    min_measurement_n=min_measurement_n, min_cases=min_cases, per_kind=per_kind)
        if opened:
            log(f"already tested on this holdout, not selected again: {', '.join(sorted(opened))}")
    if max_outcomes:
        chosen = chosen[:max_outcomes]
    if scan is not None:
        table = (phenome.scan_table(scan, problems, chosen, opened) + "\n\n### Strongest hits\n\n"
                 + phenome.hits_table(scan) + "\n\n### Replication atlas\n\n" + phenome.atlas_table(scan, limit=ATLAS_SHOWN)
                 + ("\n\n" + data_atlas.markdown(atlas) if atlas else ""))
        log(phenome.scan_table(scan, problems, chosen, opened, limit=25) + "\n\n" + phenome.hits_table(scan, limit=10))
    else:
        table = feas.feasibility_table(rows, problems, chosen, opened)
        log(table)
    screen = "Phenome scan" if scan is not None else "Feasibility screen"

    out.mkdir(parents=True, exist_ok=True)
    runs: list[dict[str, Any]] = []
    memory_key = keys[0] if keys else cdr  # lessons are shared across outcomes on the same participants
    summary_path = _write_summary(out, table, runs, keys, cohort.QUERY_LOG[first_job:], screen)
    workers = max(1, int(max_workers if max_workers is not None else os.getenv("CODAS_EXPLORE_WORKERS", "1")))
    run_budget = float(max_llm_usd if max_llm_usd is not None else os.getenv("CODAS_MAX_LLM_USD_PER_RUN", "0") or 0)
    if not screen_only:
        import threading
        from concurrent.futures import ThreadPoolExecutor

        summary_lock = threading.Lock()
        spent_usd = 0.0

        def _run_one(row: dict[str, Any]) -> dict[str, Any]:
            nonlocal spent_usd, summary_path
            o = by_name[row["name"]]
            spec = feas.spec_for(o, base)
            key = _run_key(spec, goal_for(spec, o.label), test_holdout)
            done = None if rerun else _finished_run(out, spec.name, key)
            if done:
                log(f"\n=== {o.label} === finished earlier with this code; reusing its report")
                res = _refresh_pdf(out, done, key)
            else:
                with summary_lock:
                    if run_budget > 0 and spent_usd >= run_budget:
                        reason = f"BudgetExceededError: run LLM spend (${spent_usd:.2f}) reached cap (${run_budget:.2f})"
                        log(f"\n=== {o.label} === skipped ({reason})")
                        return {"cohort": spec.name, "failed": reason}
                log(f"\n=== {o.label} ===")
                try:
                    res = run_spec(spec, cdr, label=o.label, client=client, out_dir=out, check_schema=False,
                                   on_tool_call=on_tool_call, on_agent=on_agent,
                                   lessons=_recalled_lessons(out, memory_key, spec.name),
                                   test_holdout=test_holdout,
                                   scan_profile=phenome.outcome_profile(scan, o.name) if scan else None)
                except Exception as exc:  # noqa: BLE001 - one outcome's failure must not discard the others
                    reason = mask_identifiers(f"{type(exc).__name__}: {str(exc)[:300]}")
                    log(f"  failed: {reason}\n  Run again to retry; finished outcomes are reused.")
                    res = {"cohort": spec.name, "failed": reason}
                else:
                    (out / f"{spec.name}_run.json").write_text(json.dumps({"key": key, "summary": res}),
                                                               encoding="utf-8")
                    with summary_lock:
                        _remember(out, memory_key, spec.name)
                    log(f"  finished: {res.get('rounds')} rounds, {res.get('validated_count')} validated in "
                        f"the last round" + (f", replicated on the sealed holdout: {res['replication']}"
                                             if res.get("replication") else ""))
            with summary_lock:
                cost = (res.get("execution") or {}).get("cost_usd")
                if isinstance(cost, (int, float)):
                    spent_usd += float(cost)
                runs.append(res)
                summary_path = _write_summary(out, table, runs, keys, cohort.QUERY_LOG[first_job:], screen)
            return res

        if workers > 1 and len(chosen) > 1:
            log(f"running {len(chosen)} outcomes with {workers} parallel workers (holdout ledger locked)")
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_run_one, chosen))
        else:
            for row in chosen:
                _run_one(row)
    billed = cohort.QUERY_LOG[first_job:]
    if billed:
        log(f"BigQuery in this run: {cohort.billed_text(sum(b['bytes_billed'] for b in billed))}")
    if keys:  # what the sealed half has been used for, ready to carry to another workspace
        carryover.export(out, base, cdr, client, reports_dir(out))
    both = crossfit.write(out)  # once both directions have tested an outcome
    if both is not None:
        text = both.read_text(encoding="utf-8")
        log(text)
        with Path(summary_path).open("a", encoding="utf-8") as fh:
            fh.write("\n" + text)

    return {"table": table, "chosen": [r["name"] for r in chosen], "runs": runs, "summary_path": str(summary_path),
            "rows": mask_small_counts(rows), "selection": "scan" if scan is not None else "size",
            "scan": None if scan is None else {"path": str(out / phenome.SCAN_FILE), "pairs": scan["tested_pairs"],
                                               "hits": sum(1 for p in scan["pairs"] if p["hit"]),
                                               "features": scan["features"], "literature": scan.get("literature")},
            "data_atlas": None if atlas is None else str(out / data_atlas.FILE)}
