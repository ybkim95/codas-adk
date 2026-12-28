"""Deterministic tools for the CoDaS ADK agents.

Every reportable number is produced here, by the deterministic Python engine in ``codas.core``.
The agents may plan, profile, choose the target/roles, interpret, debate, and decide when to stop,
but they never invent statistics: a statistic exists only if one of these tools computed it.

The tools fall into two groups:

* **stateless** (``profile_dataset``, ``preview_columns``, ``run_discovery``) — pure functions of their
  arguments, used for one-shot profiling/discovery and unit-tested offline.
* **stateful** (``set_target``, ``run_discovery_round``, ``check_convergence``) — they read and write the
  shared session memory (``tool_context.state``) so the orchestrator's iterative loop has a single,
  auditable source of truth. ``run_discovery_round`` deepens the feature-engineering budget each round
  and appends a compact summary to ``state['rounds']``; ``check_convergence`` is the GapChecker — it
  compares the last two rounds and signals the LoopAgent to stop (``actions.escalate``) once an extra
  round of deeper search stops paying off.
"""

from __future__ import annotations

import json
import math
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
from google.adk.tools import ToolContext

from codas.agents import blackboard, evidence_ledger, hypothesis_lifecycle
from codas.aou import daystore
from codas.aou.privacy import (MASK, SMALL_CELL_MAX, aou_mode, literature_search_enabled, mask_small_counts,
                               mask_small_counts_in_text)
from codas.core import clinical_eval, eda, feature_sandbox, gemini, hypotheses as design, literature, phenotype_dsl as dsl
from codas.core.data import InsufficientDataError, profile_dataframe, read_csv_dataset
from codas.core.discovery import DiscoveryRequest, run_discovery_from_csv
from codas.core.statistics import safe_spearman

_PROPOSE_OPS = ("ratio", "product", "difference", "sum")
_LOCK = threading.RLock()
_CSV_CACHE: dict[tuple[str, int], pd.DataFrame] = {}
_CSV_CACHE_MAX = 2


def _read_csv_cached(path: Path) -> pd.DataFrame:
    """Read ``path`` with a small (path, mtime_ns) in-memory cache so repeated tool calls in one outcome
    do not re-parse a 30k-row CSV from disk every time."""
    resolved = path.expanduser().resolve()
    try:
        mtime = resolved.stat().st_mtime_ns
    except OSError:
        return read_csv_dataset(resolved)
    key = (str(resolved), mtime)
    with _LOCK:
        cached = _CSV_CACHE.get(key)
        if cached is not None:
            return cached
    frame = read_csv_dataset(resolved)
    with _LOCK:
        while len(_CSV_CACHE) >= _CSV_CACHE_MAX:
            _CSV_CACHE.pop(next(iter(_CSV_CACHE)))
        _CSV_CACHE[key] = frame
    return frame


def _invalidate_csv_cache(path: Path) -> None:
    resolved = str(path.expanduser().resolve())
    with _LOCK:
        for k in [k for k in _CSV_CACHE if k[0] == resolved]:
            _CSV_CACHE.pop(k, None)


def _json_safe(obj: Any) -> Any:
    """Make a tool result strictly JSON-serializable for the ADK -> Gemini boundary.

    Real datasets carry missing values, so profiles and previews contain NaN — and NaN/Infinity are
    not valid JSON, so the model API rejects the tool response with a 400. Recursively map non-finite
    floats to None and numpy scalars / exotic types (Timestamps, etc.) to natives or strings.
    """
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):  # includes numpy.float64 (a float subclass)
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "item"):  # numpy scalar -> python native, then re-check finiteness
        try:
            return _json_safe(obj.item())
        except Exception:
            return str(obj)
    return str(obj)

# Per-round deepening schedule for the discovery loop. The GapChecker (``check_convergence``) decides,
# it decides "whether to pursue deeper feature engineering or move to validation"; concretely each
# extra round widens the engineered-ratio-feature budget and the reported candidate count, so a later
# round can surface structure a shallower one missed. Bounded so the loop stays within the timeout.
_RATIO_FEATURES_BASE = int(os.getenv("CODAS_ROUND_RATIO_BASE", "12"))
_RATIO_FEATURES_STEP = int(os.getenv("CODAS_ROUND_RATIO_STEP", "12"))
_RATIO_FEATURES_MAX = int(os.getenv("CODAS_ROUND_RATIO_MAX", "48"))
_TOPK_BASE = int(os.getenv("CODAS_ROUND_TOPK_BASE", "10"))
_TOPK_STEP = int(os.getenv("CODAS_ROUND_TOPK_STEP", "5"))
# The battery is specified at 1,000 resamples, so a round runs at that depth by default rather than
# reporting a verdict earned at a third of it. Lower it via the env var when iterating locally.
_ROUND_RESAMPLES = int(os.getenv("CODAS_ROUND_RESAMPLES", "1000"))
_EARLY_ROUND_RESAMPLES = int(os.getenv("CODAS_EARLY_ROUND_RESAMPLES", "300"))
# GapChecker thresholds: a round "pays off" only if it validates a new candidate OR lifts the held-out
# model metric by at least this much. Below that, deeper search is judged to have saturated.
_MIN_METRIC_GAIN = float(os.getenv("CODAS_CONVERGENCE_MIN_METRIC_GAIN", "0.01"))


def registration_open(state: Any) -> bool:
    """True until the first discovery round runs: hypotheses registered now are a priori, so no tool may
    return anything computed from the outcome (its association with a feature, or with an outcome proxy).
    The information barrier is enforced here, in the tools, not left to the prompts."""
    return not (state.get("rounds") if state is not None else None)


def _resolve_csv_path(state_path: Any, arg_path: str | None) -> Path | None:
    # In All of Us mode the dataset is fixed by the runner: a path an agent supplies is ignored, so no tool
    # call can reach the sealed share or a cache that holds every participant.
    raw = "" if aou_mode() else (arg_path or "").strip()
    raw = raw or (str(state_path).strip() if state_path else "")
    if not raw:
        return None
    return Path(raw).expanduser().resolve()


def _split_csv(value: str) -> list[str]:
    return [item.strip() for item in (value or "").split(",") if item.strip()]


# --- stateless tools ---------------------------------------------------------------------------

def profile_dataset(csv_path: str = "", target_column: str = "", tool_context: ToolContext | None = None) -> dict[str, Any]:
    """Profile the dataset: schema, dtypes, missingness, row count, and the numeric columns (the
    candidate targets). The dataset path lives in shared memory, so call this with no arguments;
    pass ``csv_path`` only to profile a different file. Makes no name-based assumption about the
    outcome."""
    state_path = tool_context.state.get("csv_path") if tool_context is not None else None
    path = _resolve_csv_path(state_path, csv_path)
    if path is None:
        return {"error": "No dataset path in memory; seed state['csv_path'] or pass csv_path."}
    df = read_csv_dataset(path)
    return _json_safe(profile_dataframe(df, target_column=(target_column or None)).to_dict())


def preview_columns(csv_path: str = "", limit: int = 20, tool_context: ToolContext | None = None) -> dict[str, Any]:
    """Return a small preview of column names, dtypes, and the first few rows for orientation. The
    dataset path lives in shared memory, so call this with no path; pass ``csv_path`` only to preview
    a different file."""
    state_path = tool_context.state.get("csv_path") if tool_context is not None else None
    path = _resolve_csv_path(state_path, csv_path)
    if path is None:
        return {"error": "No dataset path in memory; seed state['csv_path'] or pass csv_path."}
    df = pd.read_csv(path, nrows=max(1, min(limit, 200)))
    preview = {
        "columns": list(df.columns),
        "dtypes": {column: str(dtype) for column, dtype in df.dtypes.items()},
    }
    if aou_mode():  # All of Us: no participant row ever reaches the model
        preview["note"] = "Row preview withheld (All of Us mode); use profile_dataset for aggregates."
    else:
        preview["preview_rows"] = df.head(3).to_dict(orient="records")
    return _json_safe(preview)


def run_discovery(
    csv_path: str,
    target_column: str,
    participant_id_column: str | None = None,
    time_column: str | None = None,
    excluded_columns_csv: str = "",
    confounder_columns_csv: str = "",
    top_k: int = 15,
) -> dict[str, Any]:
    """Run one deterministic association-discovery pass for an explicit target column.

    Roles are taken as given: the engine infers nothing from column names. Pass comma-separated
    column names for excluded/confounder columns; leave participant/time empty if not applicable.
    """
    request = DiscoveryRequest(
        target_column=target_column,
        participant_id_column=participant_id_column,
        time_column=time_column,
        excluded_columns=_split_csv(excluded_columns_csv),
        confounder_columns=_split_csv(confounder_columns_csv),
        top_k=top_k,
        validation_resamples=int(os.getenv("CODAS_VALIDATION_RESAMPLES", "1000")),
    )
    return _json_safe(run_discovery_from_csv(Path(csv_path).expanduser().resolve(), request).to_dict())


# Model calls a tool makes on its own, outside its agent's model (the literature search calls Gemini with
# Google Search), keyed by the tool call's id. The execution report takes each entry when the call ends and
# counts it for the agent that called the tool; at most _MAX_USAGE untaken entries are kept.
MODEL_USAGE: dict[str, list[dict[str, Any]]] = {}
_MAX_USAGE = 1000


def _record_model_usage(tool_context: Any, usage: dict[str, Any] | None) -> None:
    call_id = getattr(tool_context, "function_call_id", None)
    if not call_id or not usage:
        return
    MODEL_USAGE.setdefault(call_id, []).append(dict(usage))
    while len(MODEL_USAGE) > _MAX_USAGE:
        MODEL_USAGE.pop(next(iter(MODEL_USAGE)))


def take_model_usage(call_id: str | None) -> list[dict[str, Any]]:
    """The model calls the tool call ``call_id`` made on its own, removed from the record."""
    return MODEL_USAGE.pop(call_id, []) if call_id else []


def _literature_cache(state: Any) -> literature.Cache | None:
    path = str(state.get("literature_cache_path") or "") if state is not None else ""
    return literature.Cache(path) if path else None


def search_papers(
    query: str,
    tool_context: ToolContext,
    top_journals_only: bool = False,
    page_size: int = 15,
    sort: str = "",
) -> dict[str, Any]:
    """Search the published literature (Europe PMC -> OpenAlex -> PubMed E-utilities -> Crossref) for
    papers you may cite, returning **unabridged full abstracts** (zero truncation), journal, year,
    publication types, citation count, and PMCID when open access. Set ``top_journals_only=True`` to focus
    on flagship venues (Nature, Nature Medicine, NEJM, Lancet, JAMA, Circulation, EHJ, Cell, Science,
    npj Digital Medicine, Diabetes Care, Sleep, JCI). ``sort`` may be ``""`` (relevance), ``"cited"``
    (most cited), or ``"recent"`` (newest first). Only papers retrieved in this run can be cited
    ([PMID:...] or [DOI:...]). Only the query leaves the machine."""
    state = tool_context.state
    if not query or not query.strip():
        return {"papers": [], "note": "empty query"}
    if not literature_search_enabled():
        return {"papers": [], "note": "Literature search is turned off for this run; cite nothing."}
    text = literature.sanitize(query)
    n_req = max(1, min(int(page_size or 15), 50))
    sort_l = str(sort or "").strip().lower()
    epmc_sort = ("CITED desc" if sort_l in {"cited", "citations", "cited_desc"}
                 else "P_PDATE_D desc" if sort_l in {"recent", "newest", "date"} else None)
    try:
        hits, papers = literature.search(
            text,
            page_size=n_req,
            sort=epmc_sort,
            abstracts=True,
            abstract_chars=None,
            top_journals_only=bool(top_journals_only),
            cache=_literature_cache(state),
        )
    except literature.Unreachable as exc:
        return {"papers": [], "note": f"The literature service did not answer ({exc}); cite nothing you did not "
                                      "retrieve."}
    with _LOCK:
        store = dict(state.get("literature_store") or {})
        found = []
        for paper in papers:
            if not paper.key:
                continue
            record = {**paper.as_dict(), "abstract": paper.abstract or None}
            store[paper.key] = record
            found.append({k: record.get(k) for k in ("key", "title", "journal", "year", "pub_types", "cited_by",
                                                      "pmcid", "abstract")})
        state["literature_store"] = store
    return _json_safe({"query": text, "top_journals_only": bool(top_journals_only), "hits": hits, "papers": found})


def read_paper_fulltext(paper_key: str, tool_context: ToolContext, force: bool = False) -> dict[str, Any]:
    """Read the full unabridged abstract AND (when Open Access on Europe PMC, NCBI PMC XML, or NCBI BioC)
    the structured Results, Discussion/Limitations, and Methods sections (up to 24,000 chars) of a specific
    paper identified by ``PMID:<id>``, ``DOI:<doi>``, or ``PMCID:<id>``. Use this on the most pivotal papers
    to extract exact effect sizes, confounders, unresolved paradoxes, and author-acknowledged limitations."""
    state = tool_context.state
    key = str(paper_key or "").strip()
    if not key:
        return {"error": "Provide paper_key such as PMID:36216933 or DOI:10.1038/s41591-022-02012-w"}
    if not literature_search_enabled():
        return {"error": "Literature search is turned off for this run."}
    try:
        res = literature.fetch_fulltext_sections(key, cache=_literature_cache(state), max_chars=24000)
    except literature.Unreachable as exc:
        return {"error": f"Could not fetch paper full text ({exc})."}
    if "error" not in res and res.get("key"):
        with _LOCK:
            store = dict(state.get("literature_store") or {})
            prev = dict(store.get(res["key"]) or {})
            prev.update({
                "key": res["key"],
                "title": res.get("title") or prev.get("title"),
                "journal": res.get("journal") or prev.get("journal"),
                "year": res.get("year") or prev.get("year"),
                "cited_by": res.get("cited_by") if res.get("cited_by") is not None else prev.get("cited_by"),
                "pmcid": res.get("pmcid") or prev.get("pmcid"),
                "abstract": res.get("abstract") or prev.get("abstract"),
                "open_access_fulltext": bool(res.get("open_access_fulltext")),
            })
            store[res["key"]] = prev
            state["literature_store"] = store
            read_log = list(state.get("papers_read_deeply") or [])
            if res["key"] not in read_log:
                read_log.append(res["key"])
            state["papers_read_deeply"] = read_log[-40:]
    return _json_safe(res)


def record_literature_synthesis(synthesis_json: str, tool_context: ToolContext) -> dict[str, Any]:
    """Record the structured top-tier literature synthesis memo produced BEFORE hypothesis invention.
    ``synthesis_json`` must be a JSON object with keys:
    - ``saturated_findings``: list of strings (what is already textbook/established — do NOT claim novelty)
    - ``unresolved_paradoxes``: list of objects ``{"paradox", "why_missed", "citations": ["PMID:..."]}``
    - ``cross_domain_bridges``: list of objects ``{"bridge", "domains", "testable_implication", "citations": [...]}``
    - ``methodological_traps``: list of strings (known confounders, reverse-causation lags, wear/device artifacts).
    Every cited [PMID:...] or [DOI:...] is verified against retrieved papers in ``literature_store``."""
    state = tool_context.state
    try:
        obj = json.loads(synthesis_json)
    except (TypeError, ValueError) as exc:
        return {"error": f"synthesis_json is not valid JSON: {exc}"}
    if not isinstance(obj, dict):
        return {"error": "synthesis_json must be a JSON object."}
    store = state.get("literature_store") or {}
    raw_text = json.dumps(obj, ensure_ascii=False)
    cited_list = list(literature.tokens(raw_text))
    for section_key in ("unresolved_paradoxes", "cross_domain_bridges"):
        for item in obj.get(section_key) or []:
            if isinstance(item, dict):
                for raw_c in item.get("citations") or []:
                    c_str = str(raw_c or "").strip().strip("[]")
                    if c_str and c_str not in cited_list:
                        cited_list.append(c_str)
    cited = list(dict.fromkeys(cited_list))
    unknown = [k for k in cited if store and k not in store]
    if unknown:
        return {"error": f"Unretrieved citation key(s) in literature synthesis: {', '.join(unknown[:6])}. "
                         "Cite only keys returned by search_papers / read_paper_fulltext / literature_digest."}
    saturated = [str(x).strip()[:280] for x in (obj.get("saturated_findings") or []) if str(x).strip()][:12]
    paradoxes = list(obj.get("unresolved_paradoxes") or [])[:10]
    bridges = list(obj.get("cross_domain_bridges") or [])[:10]
    traps = [str(x).strip()[:280] for x in (obj.get("methodological_traps") or []) if str(x).strip()][:10]
    if not paradoxes and not bridges:
        return {"error": "Provide at least one concrete entry in unresolved_paradoxes or cross_domain_bridges."}

    lines = ["### Deep Literature Synthesis (Top-Tier Landscape & Unresolved Gaps)"]
    if saturated:
        lines.append("**Saturated / Textbook Territory (DO NOT claim novelty here):**")
        lines.extend(f"- {s}" for s in saturated)
    if paradoxes:
        lines.append("\n**Unresolved Paradoxes & Blind Spots in Published Literature:**")
        for p in paradoxes:
            if isinstance(p, dict):
                cites = " ".join(f"[{c}]" if not str(c).startswith("[") else str(c) for c in (p.get("citations") or []))
                lines.append(f"- {str(p.get('paradox') or '').strip()} | Why missed: {str(p.get('why_missed') or '').strip()} {cites}".strip())
            else:
                lines.append(f"- {str(p).strip()}")
    if bridges:
        lines.append("\n**Cross-Domain Mechanistic Bridges (Combinatorial Discovery Targets):**")
        for b in bridges:
            if isinstance(b, dict):
                cites = " ".join(f"[{c}]" if not str(c).startswith("[") else str(c) for c in (b.get("citations") or []))
                doms = ", ".join(b.get("domains") or []) if isinstance(b.get("domains"), list) else str(b.get("domains") or "")
                lines.append(f"- [{doms}] {str(b.get('bridge') or '').strip()} -> Testable: {str(b.get('testable_implication') or '').strip()} {cites}".strip())
            else:
                lines.append(f"- {str(b).strip()}")
    if traps:
        lines.append("\n**Methodological & Confounding Traps from Prior Studies:**")
        lines.extend(f"- {t}" for t in traps)

    memo_text = "\n".join(lines)
    if aou_mode():
        memo_text = mask_small_counts_in_text(memo_text)
    state["literature_synthesis_obj"] = {
        "saturated_findings": saturated,
        "unresolved_paradoxes": paradoxes,
        "cross_domain_bridges": bridges,
        "methodological_traps": traps,
        "verified_citations": cited,
    }
    state["literature_synthesis"] = memo_text
    return _json_safe({
        "recorded": True,
        "saturated_count": len(saturated),
        "paradox_count": len(paradoxes),
        "bridge_count": len(bridges),
        "trap_count": len(traps),
        "verified_citations": len(cited),
    })


_MAX_EDA_CALLS = int(os.getenv("CODAS_MAX_OUTCOME_BLIND_EDA_CALLS", "40"))


def _count_consecutive_pairs(df: pd.DataFrame, id_col: str | None, time_col: str | None) -> int | None:
    import numpy as np

    if not id_col or not time_col or id_col not in df.columns or time_col not in df.columns:
        return None
    sub = df[[id_col, time_col]].dropna()
    if len(sub) < 2:
        return 0
    t_num = pd.to_numeric(sub[time_col], errors="coerce")
    if t_num.isna().all():
        return None
    sub = pd.DataFrame({"id": sub[id_col].to_numpy(), "t": t_num.to_numpy()}).dropna()
    sub = sub.sort_values(["id", "t"], kind="mergesort")
    same_id = sub["id"].to_numpy()[1:] == sub["id"].to_numpy()[:-1]
    dt = np.diff(sub["t"].to_numpy())
    return int(np.sum(same_id & (dt == 1)))


def _load_bounded_aux_table_with_meta(
    raw_path: Any, *, max_rows: int = 120000
) -> tuple[pd.DataFrame | None, dict[str, Any] | None]:
    """Safely load an auxiliary high-resolution/omics store for outcome-blind EDA.

    When row-capped, subsamples WHOLE participants deterministically (never strided row slicing
    ``iloc[::k]``, which destroys consecutive-day pairs) and returns separate full-table vs
    sampled-table counts (rows, participants, consecutive pairs)."""
    s = str(raw_path or "").strip()
    if not s:
        return None, None
    low = s.lower()
    if any(tok in low for tok in ("holdout", "sealed", "share_b", "shareb")):
        return None, None
    p = Path(s)
    if not p.exists() or not p.is_file():
        return None, None
    try:
        df = pd.read_parquet(p) if p.suffix.lower() == ".parquet" else read_csv_dataset(p)
        id_col = next((c for c in ("row", "person_id") if c in df.columns), None)
        time_col = next((c for c in ("day", "night", "hour") if c in df.columns), None)
        full_rows = int(len(df))
        full_participants = int(df[id_col].nunique()) if id_col else None
        full_consec = _count_consecutive_pairs(df, id_col, time_col)
        sampling_mode = "full"

        if len(df) > max_rows:
            if id_col is not None:
                # Deterministic participant-complete sampling: keep EVERY observation of each selected participant
                uniq_ids = pd.Index(df[id_col].dropna().unique()).sort_values().to_numpy()
                counts = df.groupby(id_col).size().to_dict()
                avg_per_p = max(1.0, full_rows / max(len(uniq_ids), 1))
                target_n_p = max(1, int(max_rows // avg_per_p))
                stride = max(1, len(uniq_ids) // max(target_n_p, 1))
                ordered_ids = list(uniq_ids[::stride])
                if len(ordered_ids) < len(uniq_ids):
                    chosen_set = set(ordered_ids)
                    ordered_ids.extend(x for x in uniq_ids if x not in chosen_set)
                selected: list[Any] = []
                acc = 0
                for pid in ordered_ids:
                    c = int(counts.get(pid, 0))
                    if acc + c > max_rows and selected:
                        continue
                    selected.append(pid)
                    acc += c
                    if acc >= max_rows:
                        break
                df = df[df[id_col].isin(set(selected))].copy()
                if time_col is not None:
                    df = df.sort_values([id_col, time_col], kind="mergesort").reset_index(drop=True)
                sampling_mode = "participant_complete"
            else:
                df = df.head(max_rows).copy()
                sampling_mode = "row_head"

        meta = {
            "sampling_mode": sampling_mode,
            "full_rows": full_rows,
            "full_participants": full_participants,
            "full_consecutive_pairs": full_consec,
            "sampled_rows": int(len(df)),
            "sampled_participants": int(df[id_col].nunique()) if id_col else None,
            "sampled_consecutive_pairs": _count_consecutive_pairs(df, id_col, time_col),
        }
        return df, meta
    except Exception:  # noqa: BLE001
        return None, None


def _load_bounded_aux_table(raw_path: Any, *, max_rows: int = 120000) -> pd.DataFrame | None:
    df, _ = _load_bounded_aux_table_with_meta(raw_path, max_rows=max_rows)
    return df


def run_outcome_blind_eda(
    name: str,
    question: str,
    code: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Iterative outcome-blind Python EDA & diagnostic plotting sandbox for Phase A deep data understanding.

    Write ``def explore(df, tables):`` returning a compact dict of aggregate scalars/lists (NEVER participant
    rows or DataFrames). ``df`` is the cohort table with ALL target, survival-time, competing-event, and
    excluded-leakage columns PHYSICALLY REMOVED before entering the subprocess (100% outcome-blind, zero
    HARKing). ``tables`` contains any attached high-resolution/multimodal stores (keys among ``"day"``,
    ``"hour"``, ``"minute"``, ``"sleep"``, ``"omics"``, ``"panel"``), also outcome-stripped.

    Available helpers inside ``explore(df, tables)``:
    - ``np``, ``pd``, ``math``, ``scipy_stats``, ``num(df, 'col')`` (1D float64 ndarray)
    - ``safe_spearman(x, y) -> (rho, p, n)``  (3-tuple! Unpack as ``r, p, n = safe_spearman(x, y)``)
    - ``partial_spearman(x, y, cov_2d) -> (rho, p, n)``  (3-tuple!)
    - ``pca_profile(frame_or_2d, n_components=5)`` -> effective dimensionality, variance explained, top loadings
    - ``distribution_audit(series)`` -> quantiles, skew, excess kurtosis, Sarle bimodality, zero/missing/outlier %
    - ``cross_modal_redundancy(df_a, df_b=None, max_pairs=8)`` -> highest-redundancy & most-orthogonal pairs
    - ``orthogonalize_volume``, ``allometric_dispersion``, and all temporal primitives
    - ``plt`` (``plt.subplots``, ``plt.figure``, ``plt.close``) + ``save_plot(fig, tag)`` to render diagnostic PNGs
      (e.g., quantile/density/correlation/eigen-spectrum plots; aggregate summaries only, no participant IDs!)."""
    state = tool_context.state
    ledger = list(state.get("deep_eda_ledger") or [])
    if _MAX_EDA_CALLS > 0 and len(ledger) >= _MAX_EDA_CALLS:
        return {"error": f"Outcome-blind EDA budget ({_MAX_EDA_CALLS} calls) reached; synthesize your findings into record_data_memo or hypotheses."}
    path = _resolve_csv_path(state.get("csv_path"), "")
    if path is None or not path.exists():
        return {"error": "No cohort dataset loaded yet; call profile_dataset / set_target first."}
    frame = _read_csv_cached(path)

    blocked = {
        str(state.get("target_column") or "").strip(),
        str(state.get("survival_time_column") or "").strip(),
        str(state.get("time_column") or "").strip(),
        str(state.get("competing_event_column") or "").strip(),
        *(str(c).strip() for c in (state.get("excluded_columns") or [])),
        *(str(c).strip() for c in (state.get("outcome_columns") or [])),
        *(str(c).strip() for c in (state.get("negative_control_columns") or [])),
        *(c for c in frame.columns if str(c).startswith(("neg_ctrl_", "future_", "dt_"))),
    }
    blocked.discard("")

    aux_tables: dict[str, pd.DataFrame] = {}
    aux_table_meta: dict[str, dict[str, Any]] = {}
    aux_keys = (
        ("day", "day_signals_path"),
        ("hour", "hour_signals_path"),
        ("minute", "minute_signals_path"),
        ("sleep", "sleep_signals_path"),
        ("omics", "omics_store_path"),
        ("panel", "panel_csv_path"),
    )
    for key, state_key in aux_keys:
        tbl, tmeta = _load_bounded_aux_table_with_meta(state.get(state_key))
        if tbl is not None and not tbl.empty:
            aux_tables[key] = tbl
            if tmeta is not None:
                aux_table_meta[key] = mask_small_counts(tmeta) if aou_mode() else tmeta

    run_dir = str(state.get("output_dir") or state.get("run_dir") or "").strip()
    plot_dir = (Path(run_dir) / "eda_plots") if run_dir else (Path(path).parent / "eda_plots")
    clean_name = str(name or "eda_step").strip()[:80]
    sha = feature_sandbox.code_sha256(code)[:12]
    author = str(getattr(tool_context, "agent_name", "") or "agent")

    try:
        res = feature_sandbox.execute_outcome_blind_eda(
            code,
            frame,
            aux_tables,
            blocked_columns=blocked,
            plot_dir=plot_dir,
        )
    except Exception as exc:  # noqa: BLE001
        with _LOCK:
            ledger = list(state.get("deep_eda_ledger") or [])
            ledger.append({"name": clean_name, "sha256": sha, "agent": author, "status": "error",
                           "question": str(question or "")[:200], "detail": f"{type(exc).__name__}: {str(exc)[:220]}"})
            state["deep_eda_ledger"] = ledger[-40:]
        return {"error": f"{type(exc).__name__}: {exc}"}

    if aou_mode():
        res = mask_small_counts(res)
    plots_saved = [str(p) for p in (res.get("_plots_saved") or []) if str(p)] if isinstance(res, dict) else []
    compact_metrics = json.dumps(res, default=str)[:900]
    entry = {
        "id": f"EDA{len(ledger) + 1}",
        "name": clean_name,
        "sha256": sha,
        "agent": author,
        "status": "ok",
        "question": str(question or "")[:220],
        "tables_available": sorted(aux_tables.keys()),
        "aux_table_coverage": aux_table_meta,
        "plots": plots_saved,
        "metrics": res,
    }
    with _LOCK:
        ledger = list(state.get("deep_eda_ledger") or [])
        ledger.append(entry)
        state["deep_eda_ledger"] = ledger[-120:]
        prev_txt = str(state.get("deep_eda_findings") or "").strip()
        line = f"- [{entry['id']}:{clean_name}] ({author}) Q: {entry['question']} -> {compact_metrics}"
        if aou_mode():
            line = mask_small_counts_in_text(line)
        state["deep_eda_findings"] = ((prev_txt + "\n" + line).strip())[-32000:]
    return _json_safe({
        "id": entry["id"],
        "name": clean_name,
        "outcome_blind_verified": True,
        "stripped_columns_count": len(blocked),
        "tables_available": sorted(aux_tables.keys()),
        "findings": res,
        "remaining_eda_calls": (None if _MAX_EDA_CALLS <= 0 else max(0, _MAX_EDA_CALLS - len(ledger))),
    })


def search_literature(query: str, tool_context: ToolContext | None = None) -> dict[str, Any]:
    """Retrieve grounded scientific-literature context for a biomarker query (Phase A biological
    anchoring / Phase D deep research). Runs a Google-search-grounded Gemini call and returns a short
    evidence summary with its source list, so mechanism/novelty claims can be anchored in published
    work rather than the model's parametric memory.

    Returns ``{"grounded": bool, "summary": str, "sources": [...], "queries": [...]}``. When no Gemini
    key is configured the tool returns ``grounded=False`` with an empty summary — the caller must then
    reason from general principles and MUST NOT fabricate citations. Statistics are never sourced here;
    every reported number still comes only from the deterministic engine.

    Every query goes to the search again: Google's grounding terms forbid caching or reusing its results.
    """
    if not query or not query.strip():
        return {"grounded": False, "summary": "", "sources": [], "queries": [], "note": "empty query"}
    if aou_mode():
        if not literature_search_enabled():
            return {"grounded": False, "summary": "", "sources": [], "queries": [],
                    "note": "Literature search is turned off for this All of Us run. Reason from general "
                            "principles and do not fabricate citations."}
        query = mask_small_counts_in_text(query)
    reply = gemini.generate_grounded_reply(
        query.strip(),
        context=("You are grounding a wearable-biomarker discovery finding in the scientific literature. "
                 "Summarise established evidence and mechanisms with citations; do not invent numeric "
                 "statistics — those come only from the deterministic engine."),
    )
    _record_model_usage(tool_context, getattr(reply, "usage", None))
    if not reply.configured:
        return {"grounded": False, "summary": "", "sources": [], "queries": [],
                "note": "Literature grounding unavailable (no Gemini key). Reason from general principles "
                        "and do not fabricate citations."}
    if reply.error or not reply.text:
        return {"grounded": False, "summary": "", "sources": [], "queries": [],
                "note": f"Literature grounding failed: {reply.error or 'empty response'}. Do not fabricate citations."}
    # `grounded` has to mean the search actually returned something, not merely that the model
    # replied. A search-grounded call can come back fluent and confident with an empty source list,
    # which is parametric recall wearing the costume of retrieval; reporting that as grounded is how
    # an unsourced claim ends up in a report that says it was literature-anchored.
    grounded = bool(reply.sources)
    return _json_safe({
        "grounded": grounded,
        "summary": reply.text,
        "sources": reply.sources,
        "queries": reply.queries,
        "note": None if grounded else
        "The search returned no sources, so this summary is the model's own recall, not retrieved "
        "literature. Treat it as a prior to be checked, attach no citations to it, and say in the "
        "report that literature grounding was unavailable.",
    })


# --- stateful tools (shared session memory) ----------------------------------------------------

def _dossier_tail() -> int:
    """The smallest count the data dossier may show: the small-cell rule's in All of Us mode, none otherwise."""
    return SMALL_CELL_MAX if aou_mode() else 0


def _candidate_columns(frame: pd.DataFrame, state: Any) -> list[str]:
    """Numeric columns that are candidate features: not the target, follow-up time, an identifier, an
    excluded column, a confounder or an adjustment-only column."""
    reserved = {str(state.get(k) or "") for k in ("target_column", "participant_id_column", "time_column",
                                                   "survival_time_column")}
    for key in ("excluded_columns", "confounder_columns", "context_columns"):
        reserved |= set(state.get(key) or [])
    return [c for c in frame.columns if c not in reserved and pd.api.types.is_numeric_dtype(frame[c])]


def _adjustment_columns(state: Any, frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    """(data-availability columns, adjustment covariates) among the adjustment-only columns."""
    availability = [c for c in state.get("availability_columns") or [] if c in frame.columns]
    survival = str(state.get("survival_time_column") or "")
    covariates = [c for c in state.get("context_columns") or []
                  if c in frame.columns and c not in availability and c != survival]
    return availability, covariates


def _record_dossier(state: Any, path: Path | None) -> None:
    """The outcome-blind data dossier (``codas.core.eda``) for the agents that design hypotheses."""
    try:
        frame = read_csv_dataset(path)
        availability, covariates = _adjustment_columns(state, frame)
        dossier = eda.blind_dossier(
            frame, target=str(state.get("target_column")), features=_candidate_columns(frame, state),
            survival_time=str(state.get("survival_time_column") or "") or None,
            covariates=covariates + [c for c in state.get("confounder_columns") or [] if c in frame.columns],
            availability=availability, tail=_dossier_tail())
    except Exception as exc:  # noqa: BLE001 - the dossier informs the design; it must never stop it
        state["eda_digest"] = f"The data dossier could not be computed ({type(exc).__name__})."
        return
    qc = state.get("extraction_qc") or {}  # summarised at extraction, from the discovery share
    if (qc.get("units") or {}).get("units"):
        dossier["outcome_units"] = qc["units"]
    if qc.get("reliability"):
        dossier["reliability"] = qc["reliability"]
    text = eda.digest(dossier)
    state["eda"] = mask_small_counts(dossier) if aou_mode() else dossier
    state["eda_digest"] = mask_small_counts_in_text(text) if aou_mode() else text


def _record_signal_map(state: Any, path: Path) -> None:
    """Every candidate's adjusted association with the outcome, once registration has closed."""
    try:
        frame = read_csv_dataset(path)
        availability, covariates = _adjustment_columns(state, frame)
        base = [c for c in state.get("base_confounders") or [] if c in frame.columns]
        # T2 adjusts for every covariate: those kept for adjustment only and those the agents declared
        # confounders (a declared confounder leaves the adjustment-only list, never the adjustment).
        survival = str(state.get("survival_time_column") or "")
        declared = [c for c in state.get("confounder_columns") or []
                    if c in frame.columns and c not in availability and c != survival]
        covariates = list(dict.fromkeys(covariates + declared))
        signal = eda.signal_map(frame, target=str(state.get("target_column")),
                                features=_candidate_columns(frame, state),
                                survival_time=str(state.get("survival_time_column") or "") or None,
                                base=base, covariates=[c for c in covariates if c not in base])
    except Exception as exc:  # noqa: BLE001
        state["signal_digest"] = f"The signal map could not be computed ({type(exc).__name__})."
        return
    text = eda.signal_digest(signal)
    state["signal_map"] = mask_small_counts(signal) if aou_mode() else signal
    state["signal_digest"] = mask_small_counts_in_text(text) if aou_mode() else text


def data_detail(columns_csv: str, tool_context: ToolContext) -> dict[str, Any]:
    """The data dossier's full entries for the named columns: distribution, quantiles, skew, extreme values,
    natural unit, family, wear dependence and missingness pattern. It never relates a column to the outcome,
    so it can be used before hypotheses are registered."""
    dossier = tool_context.state.get("eda") or {}
    if not dossier:
        return {"error": "No data dossier yet: call set_target first."}
    out: dict[str, Any] = {}
    for c in _split_csv(columns_csv):
        entry = (dossier.get("features") or {}).get(c) or (dossier.get("covariates") or {}).get(c)
        if entry is None:
            out[c] = {"error": "not a candidate feature or adjustment covariate"}
            continue
        out[c] = {**entry, "family": next((g for g in dossier.get("families") or [] if c in g["members"]), None),
                  "wear_dependence": (dossier.get("wear_dependence") or {}).get(c),
                  "missingness": (dossier.get("missingness") or {}).get(c)}
    return out


def set_target(
    target_column: str,
    tool_context: ToolContext,
    participant_id_column: str = "",
    time_column: str = "",
    excluded_columns_csv: str = "",
    confounder_columns_csv: str = "",
) -> dict[str, Any]:
    """Record the chosen target column and participant/time/excluded/confounder roles in shared
    memory so every later round and agent uses the same analysis design. Call this once, after
    profiling, before running any discovery round. Leave a role empty if it does not apply."""
    reserved = {
        target_column.strip(),
        participant_id_column.strip(),
        time_column.strip(),
        str(tool_context.state.get("survival_time_column") or "").strip(),
        str(tool_context.state.get("competing_event_column") or "").strip(),
    }
    reserved.discard("")
    confs = [c for c in _split_csv(confounder_columns_csv) if c not in reserved]
    tool_context.state["target_column"] = target_column
    tool_context.state["participant_id_column"] = participant_id_column.strip()
    tool_context.state["time_column"] = time_column.strip()
    tool_context.state["excluded_columns"] = _split_csv(excluded_columns_csv)
    tool_context.state["confounder_columns"] = confs
    tool_context.state["base_confounders"] = list(confs)
    path = _resolve_csv_path(tool_context.state.get("csv_path"), "")
    if path is not None and path.exists():  # names only, for agents that no longer see the profile
        cols_list = list(pd.read_csv(path, nrows=0).columns)
        cols_set = set(cols_list)
        missing_roles = []
        for role_name, col_val in (
            ("target_column", target_column.strip()),
            ("participant_id_column", participant_id_column.strip()),
            ("time_column", time_column.strip()),
            ("survival_time_column", str(tool_context.state.get("survival_time_column") or "").strip()),
            ("competing_event_column", str(tool_context.state.get("competing_event_column") or "").strip()),
        ):
            if col_val and col_val not in cols_set:
                missing_roles.append(f"{role_name}={col_val!r}")
        if missing_roles:
            return {
                "error": (
                    "Refused set_target: configured design column(s) missing from dataset: "
                    + ", ".join(missing_roles)
                )
            }
        tool_context.state["dataset_columns"] = cols_list
        _record_dossier(tool_context.state, path)
    return {
        "target_column": target_column,
        "participant_id_column": participant_id_column.strip() or None,
        "time_column": time_column.strip() or None,
        "excluded_columns": _split_csv(excluded_columns_csv),
        "confounder_columns": confs,
        "note": "Analysis design recorded in shared memory. Run the first discovery round next.",
    }


def declare_confounders(confounder_columns_csv: str, tool_context: ToolContext, reason: str = "") -> dict[str, Any]:
    """Add confounders to the recorded analysis design, without disturbing the rest of it.

    A confounder is a column that plausibly causes BOTH a candidate feature and the outcome, so a
    feature that merely tracks it looks predictive while explaining nothing. Naming one here makes
    every later round residualise candidates against it before judging them, which is what separates
    a genuine predictor from an artefact of the confounder.

    Recognising a confounder is a judgement about the world, not about the schema, so it belongs to
    the agent that reasons over domain knowledge rather than to the Scout, which is deliberately
    restricted to what the profile shows. Unlike ``set_target`` this merges: it keeps the target and
    the participant/time/excluded roles already recorded, and adds to any confounders already there.

    Names that are not columns, or that are already serving as the target or the participant/time
    column, are ignored and reported back rather than silently dropped. ``reason`` (why each is a
    common cause of the features and the outcome) is recorded in the round summaries the report reads.
    Adding a confounder revises the design, so the loop runs at least one more round with it.
    """
    if not str(tool_context.state.get("target_column") or "").strip():
        return {"error": "Call set_target first; there is no analysis design to add confounders to."}

    requested = _split_csv(confounder_columns_csv)
    if not requested:
        return {"error": "declare_confounders needs at least one column name."}

    reserved = {
        str(tool_context.state.get("target_column") or "").strip(),
        str(tool_context.state.get("participant_id_column") or "").strip(),
        str(tool_context.state.get("time_column") or "").strip(),
        str(tool_context.state.get("survival_time_column") or "").strip(),
        str(tool_context.state.get("competing_event_column") or "").strip(),
    }
    reserved.discard("")

    columns: set[str] | None = None
    path = _resolve_csv_path(tool_context.state.get("csv_path"), "")
    if path is not None:
        try:
            columns = {str(c) for c in read_csv_dataset(path).columns}
        except Exception:
            columns = None  # fall through: record the names rather than lose a correct one

    accepted = list(tool_context.state.get("confounder_columns") or [])
    ignored: list[str] = []
    added: list[str] = []
    for name in requested:
        if name in accepted:
            continue
        if name in reserved or (columns is not None and name not in columns):
            ignored.append(name)
            continue
        accepted.append(name)
        added.append(name)
    tool_context.state["confounder_columns"] = accepted
    if added and tool_context.state.get("rounds"):
        # Rounds already ran without these; the loop must test the adjusted design before stopping.
        tool_context.state["design_revision"] = int(tool_context.state.get("design_revision") or 0) + 1
    if added:
        log = list(tool_context.state.get("confounder_log") or [])
        log.append({"columns": added, "reason": (reason or "").strip(),
                    "after_round": len(tool_context.state.get("rounds") or [])})
        tool_context.state["confounder_log"] = log

    return {
        "confounder_columns": accepted,
        "ignored": ignored,
        "note": "Recorded. Every later discovery round residualises candidates against these before "
                "assigning a verdict; a candidate that survives only because it tracks a confounder "
                "will now be rejected.",
    }


def exclude_features(columns_csv: str, reason: str, tool_context: ToolContext) -> dict[str, Any]:
    """Remove features that leak the target from every later discovery round.

    Use this only for target leakage: a column that is not an independent measurement but is computed
    from, or encodes, the outcome itself (for example a derived quantity whose formula takes the
    outcome, or part of it, as an input, or a value recorded after the outcome). A merely confounded
    feature is not leakage; declare the confounder with declare_confounders instead. Weak features are
    not leakage either.

    The excluded columns are dropped before feature engineering, so ratios and products built from
    them disappear too, and any proposed feature that uses them is withdrawn. The exclusion and its
    reason are recorded in shared memory and in every later round summary, so the report can state
    what was removed and why. Names that are not columns, or that are the target or the participant/time
    column, are ignored and reported back.
    """
    requested = _split_csv(columns_csv)
    if not requested:
        return {"error": "exclude_features needs at least one column name."}
    if not (reason or "").strip():
        return {"error": "exclude_features needs a reason: say how the column encodes the outcome."}

    reserved = {
        str(tool_context.state.get(key) or "").strip()
        for key in ("target_column", "participant_id_column", "time_column")
    }
    reserved.discard("")
    columns: set[str] | None = None
    path = _resolve_csv_path(tool_context.state.get("csv_path"), "")
    if path is not None:
        try:
            columns = {str(c) for c in read_csv_dataset(path, nrows=5).columns}
        except Exception:
            columns = None

    excluded = list(tool_context.state.get("excluded_columns") or [])
    accepted, ignored = [], []
    for name in requested:
        if name in reserved or (columns is not None and name not in columns):
            ignored.append(name)
        elif name not in excluded:
            excluded.append(name)
            accepted.append(name)
    if not accepted:
        return {"excluded_columns": excluded, "ignored": ignored, "note": "Nothing new to exclude."}

    proposals = list(tool_context.state.get("proposed_features") or [])
    withdrawn = [p["name"] for p in proposals if p.get("a") in accepted or p.get("b") in accepted]
    tool_context.state["proposed_features"] = [p for p in proposals if p["name"] not in withdrawn]
    tool_context.state["excluded_columns"] = excluded
    log = list(tool_context.state.get("exclusion_log") or [])
    log.append({"columns": accepted, "reason": reason.strip(), "after_round": len(tool_context.state.get("rounds") or [])})
    tool_context.state["exclusion_log"] = log
    tool_context.state["design_revision"] = int(tool_context.state.get("design_revision") or 0) + 1
    # Separate/quarantine any pre-exclusion data_memo or EDA text mentioning newly excluded leakage columns
    if accepted:
        q_note = f"[QUARANTINED PRE-EXCLUSION MEMO: columns excluded after initial EDA: {', '.join(accepted)} — do NOT cite prior stats for these columns]"
        prior_memo = str(tool_context.state.get("data_memo") or "")
        if prior_memo and any(col in prior_memo for col in accepted):
            tool_context.state["pre_exclusion_data_memo_archive"] = prior_memo
            tool_context.state["data_memo"] = f"{q_note}\n\n" + "\n".join(
                ln for ln in prior_memo.splitlines() if not any(col in ln for col in accepted)
            )
        prior_eda = str(tool_context.state.get("deep_eda_summary") or "")
        if prior_eda and any(col in prior_eda for col in accepted):
            tool_context.state["deep_eda_summary"] = f"{q_note}\n\n" + "\n".join(
                ln for ln in prior_eda.splitlines() if not any(col in ln for col in accepted)
            )
        tool_context.state["pre_exclusion_memo_quarantined"] = True
    return {
        "excluded_columns": excluded,
        "newly_excluded": accepted,
        "withdrawn_proposals": withdrawn,
        "ignored": ignored,
        "note": "Recorded. The next discovery round drops these columns and everything engineered from "
                "them; the loop runs at least one more round on the revised design.",
    }


def propose_feature(
    operation: str,
    feature_a: str,
    feature_b: str,
    tool_context: ToolContext,
    name: str = "",
) -> dict[str, Any]:
    """Propose a physiologically-motivated transformation of two existing features for the engine to
    evaluate (generative interpreters propose transformations which deterministic
    runners immediately evaluate — e.g. a steps/resting-heart-rate fitness index).

    ``operation`` is one of ratio, product, difference, sum, applied to two existing numeric columns
    (``feature_a``, ``feature_b``). There is no free-form expression evaluation. The proposal is
    registered so the NEXT discovery round screens and validates it with the SAME FDR correction and
    validation battery as every other feature — a proposal is evaluated, never trusted. An exploratory
    Spearman association is returned for immediate feedback; the authoritative verdict is the feature's
    entry in the validated candidate list, not this preview number.
    """
    op = (operation or "").strip().lower()
    if op not in _PROPOSE_OPS:
        return {"error": f"unsupported operation {operation!r}; use one of: {', '.join(_PROPOSE_OPS)}."}
    if not (feature_a or "").strip() or not (feature_b or "").strip():
        return {"error": "propose_feature needs two existing column names (feature_a, feature_b)."}
    state = tool_context.state
    blocked = {str(state.get("target_column") or "").strip(),
               str(state.get("survival_time_column") or "").strip(),
               *(state.get("excluded_columns") or []), *(state.get("confounder_columns") or []),
               *(state.get("context_columns") or []), *(state.get("availability_columns") or [])}
    blocked.discard("")
    fa, fb = feature_a.strip(), feature_b.strip()
    if fa == fb:
        return {"error": f"feature_a and feature_b are identical ({fa!r}); a self-{op} adds no signal."}
    used = [c for c in (fa, fb) if c in blocked]
    if used:
        return {"error": f"{', '.join(used)} cannot be a feature component: the design uses it as the target, "
                         "excludes it, or keeps it for adjustment only. Propose a transformation of other columns."}
    path = _resolve_csv_path(tool_context.state.get("csv_path"), "")
    if op == "ratio" and path is not None and path.exists():
        try:
            df_check = _read_csv_cached(path)
            if fb in df_check.columns:
                denom = pd.to_numeric(df_check[fb], errors="coerce").dropna()
                if len(denom) >= 20 and set(denom.unique().tolist()) <= {0.0, 1.0}:
                    return {"error": f"Cannot divide by binary indicator column {fb!r}; ratio denominators must be "
                                     "continuous physiological quantities."}
        except Exception:
            pass
    label = (name or f"{fa}_{op}_{fb}").strip()
    with _LOCK:
        proposals = list(tool_context.state.get("proposed_features") or [])
        if not any(p.get("name") == label for p in proposals):
            proposals.append({"op": op, "a": fa, "b": fb, "name": label})
        tool_context.state["proposed_features"] = proposals

    exploratory: dict[str, Any] | None = None
    target = str(tool_context.state.get("target_column") or "").strip()
    withheld = registration_open(tool_context.state)  # a priori: no association with the outcome yet
    if path is not None and target and not withheld:
        try:
            df = _read_csv_cached(path)
            if all(c in df.columns for c in (fa, fb, target)):
                a = pd.to_numeric(df[fa], errors="coerce")
                b = pd.to_numeric(df[fb], errors="coerce")
                col = {"ratio": a / b.replace(0.0, math.nan), "product": a * b,
                       "difference": a - b, "sum": a + b}[op]
                rho, _, n = safe_spearman(col, df[target])
                if math.isfinite(rho):
                    exploratory = {"spearman_rho": round(float(rho), 4), "n": int(n)}
        except Exception:
            exploratory = None

    return _json_safe({
        "registered": label,
        "operation": op,
        "feature_a": feature_a,
        "feature_b": feature_b,
        "exploratory_association": exploratory,
        "note": ("Registered. Its association with the outcome is withheld until the first discovery round, so "
                 "hypotheses registered now stay a priori." if withheld else
                 "Registered. The next discovery round screens and validates this feature with the full "
                 "FDR correction and validation battery; the exploratory rho is a preview, not the verdict."),
        "proposed_features": [p["name"] for p in proposals],
    })


def _round_summary(round_index: int, ratio_features: int, top_k: int, report: dict[str, Any]) -> dict[str, Any]:
    fact_sheet = report.get("fact_sheet", {})
    def adjusted(c: dict[str, Any]) -> float | None:
        test = next((t for t in c.get("tests") or [] if t.get("name") == "confounder_adjusted_robustness"
                     and t.get("applicable", True)), None)
        value = test.get("metric") if test else None
        return round(float(value), 4) if isinstance(value, (int, float)) and math.isfinite(value) else None

    passing = [
        {
            "feature": c.get("feature"),
            "rho": round(float(c["rho"]), 4) if isinstance(c.get("rho"), (int, float)) else None,
            "verdict": c.get("verdict"),
            # What an analyst needs to weigh a candidate: its FDR q, its confounder-adjusted rho, and
            # the checks it failed.
            "q": float(f"{c['q_value']:.3g}") if isinstance(c.get("q_value"), (int, float)) else None,
            "adjusted_rho": adjusted(c),
            "failed_checks": [t.get("name") for t in c.get("tests") or []
                              if t.get("applicable", True) and not t.get("passed")],
            # the adjusted screen's own effect (partial rho, or the Cox hazard ratio per SD), when it ran
            **({"screen_effect": c["screen"].get("effect")} if c.get("screen") else {}),
        }
        for c in report.get("candidates", [])
        if c.get("verdict") in {"validated", "conditional"}
    ]
    warnings = [str(w)[:300] for w in report.get("warnings", [])[:8]]
    if aou_mode():
        warnings = [mask_small_counts_in_text(w) for w in warnings]
    return {
        "round": round_index,
        "ratio_feature_budget": ratio_features,
        "top_k": top_k,
        "validated_count": int(fact_sheet.get("internal_battery_passing_variants") or 0),
        "evaluated_count": int(fact_sheet.get("internal_battery_evaluated_variants") or 0),
        "ml_metric_name": fact_sheet.get("ml_metric_name"),
        "ml_metric_value": fact_sheet.get("ml_metric_value"),
        "ml_above_chance": fact_sheet.get("ml_above_chance"),
        "passing_candidates": passing[:10],
        **({"screen": f"{fact_sheet['screen_measure']} adjusted for "
                      f"{', '.join(fact_sheet.get('screen_adjusted_for') or []) or 'nothing'}"}
           if fact_sheet.get("screen_measure") else {}),
        "warning_count": len(report.get("warnings", [])),
        "warnings": warnings,
    }


def run_discovery_round(tool_context: ToolContext, csv_path: str = "", target_column: str = "") -> dict[str, Any]:
    """Run the next deterministic discovery round on the shared dataset and record it in memory.

    Reads the dataset path and the analysis design (target/roles) from shared memory — call
    ``set_target`` first. The round index is the number of rounds already completed; each successive
    round widens the engineered-feature budget and the candidate count, so the search deepens over the
    loop. A compact summary (validated count, held-out model metric, surviving candidates) is appended
    to ``state['rounds']`` for the interpreters, the critic/defender, and the GapChecker to reason over.
    Pass ``target_column`` only to override what ``set_target`` recorded.
    """
    gate_st = str(tool_context.state.get("hypothesis_gate_status") or "").strip()
    if tool_context.state.get("phase_b_blocked") or (gate_st and gate_st != "CLEARED"):
        return {
            "error": (
                f"Outcome access blocked before Phase B: hypothesis_gate_status={gate_st or 'BLOCKED'} "
                f"(reasons={tool_context.state.get('phase_b_block_reasons') or tool_context.state.get('unresolved_hypothesis_flaws') or []})."
            )
        }
    path = _resolve_csv_path(tool_context.state.get("csv_path"), csv_path)
    if path is None:
        return {"error": "No dataset path in memory; seed state['csv_path'] or pass csv_path."}
    target = (target_column or "").strip() or str(tool_context.state.get("target_column") or "").strip()
    if not target:
        return {"error": "No target column set. Call set_target(target_column=...) first."}

    rounds: list[dict[str, Any]] = list(tool_context.state.get("rounds") or [])
    round_index = len(rounds)
    gm_active = _gate_m_allowlist_active(tool_context.state)
    # Under fail-closed Gate M, disable brute-force pairwise A_over_B ratio generation (which creates
    # unverified ratios that are immediately blocked downstream and crowd out legitimate candidates).
    ratio_features = 0 if gm_active else min(_RATIO_FEATURES_BASE + _RATIO_FEATURES_STEP * round_index, _RATIO_FEATURES_MAX)
    top_k = _TOPK_BASE + _TOPK_STEP * round_index
    staged_resamples = os.getenv("CODAS_STAGED_RESAMPLES", "0").strip().lower() in ("1", "true", "yes", "on")
    round_limit = int(tool_context.state.get("round_limit") or 0)
    resamples = (
        min(_ROUND_RESAMPLES, _EARLY_ROUND_RESAMPLES)
        if (staged_resamples and round_index == 0 and round_limit != 1)
        else _ROUND_RESAMPLES
    )

    excluded_for_round = list(tool_context.state.get("excluded_columns") or [])
    # On MacroPivot Cycle >= 1, exclude previously falsified features from negative_result_memory unless
    # explicitly re-registered in the current cycle's a_priori_hypotheses (forces genuinely orthogonal search).
    active_ap = {str(h.get("feature") or "").strip() for h in (tool_context.state.get("a_priori_hypotheses") or []) if isinstance(h, dict)}
    for nm in (tool_context.state.get("negative_result_memory") or []):
        if isinstance(nm, dict):
            for ff in (nm.get("falsified_features") or []):
                fs = str(ff or "").strip()
                if fs and fs not in active_ap and fs not in excluded_for_round:
                    excluded_for_round.append(fs)
    if gm_active:
        allowed_gm = _verified_allowed_features(tool_context.state)
        hdr_cols_all = list(pd.read_csv(path, nrows=0).columns)
        keep_non_cand = {
            target,
            str(tool_context.state.get("participant_id_column") or "").strip(),
            str(tool_context.state.get("time_column") or "").strip(),
            str(tool_context.state.get("survival_time_column") or "").strip(),
            str(tool_context.state.get("competing_event_column") or "").strip(),
            *(tool_context.state.get("confounder_columns") or []),
            *(tool_context.state.get("context_columns") or []),
            *(tool_context.state.get("availability_columns") or []),
        }
        for c in hdr_cols_all:
            if c not in keep_non_cand and c not in allowed_gm and c not in excluded_for_round:
                excluded_for_round.append(c)
    request = DiscoveryRequest(
        target_column=target,
        participant_id_column=str(tool_context.state.get("participant_id_column") or "").strip() or None,
        time_column=str(tool_context.state.get("time_column") or "").strip() or None,
        excluded_columns=excluded_for_round,
        confounder_columns=list(tool_context.state.get("confounder_columns") or []),
        context_columns=list(tool_context.state.get("context_columns") or []),
        proposed_features=list(tool_context.state.get("proposed_features") or []),
        top_k=top_k,
        max_ratio_features=ratio_features,
        validation_resamples=resamples,
        covariate_imputations=int(tool_context.state.get("covariate_imputations") or 0),
        # The screen ranks the way the holdout tests: adjusted for confounders, and whenever a survival
        # follow-up time column is declared, ALWAYS run Cox survival screening (never silently drop to timeless).
        screen_adjust=bool(tool_context.state.get("adjusted_screen") or str(tool_context.state.get("survival_time_column") or "").strip()),
        survival_time_column=(str(tool_context.state.get("survival_time_column") or "").strip() or None),
    )
    surv_req = str(tool_context.state.get("survival_time_column") or "").strip()
    if surv_req:
        hdr_cols = set(pd.read_csv(path, nrows=0).columns)
        if surv_req not in hdr_cols:
            return {
                "error": f"Configured survival_time_column {surv_req!r} is missing from {path.name}; refusing timeless fallback.",
                "round": round_index,
            }
    # A bad target/role choice makes the engine raise rather than crash the loop; return a recoverable
    # error so the agent can revise the design and retry.
    try:
        report = _json_safe(run_discovery_from_csv(path, request).to_dict())
    except InsufficientDataError as exc:
        return {"error": f"Discovery could not run for target '{target}': {exc}", "round": round_index}
    except Exception as exc:  # noqa: BLE001 - surface any engine failure to the agent, never abort the run
        return {"error": f"Discovery failed for target '{target}': {type(exc).__name__}: {exc}", "round": round_index}

    summary = _round_summary(round_index, ratio_features, top_k, report)
    # The design this round ran on, so the GapChecker can tell a saturated search from a revised one.
    summary["design_revision"] = int(tool_context.state.get("design_revision") or 0)
    summary["excluded_features"] = list(excluded_for_round)
    if tool_context.state.get("exclusion_log"):
        summary["exclusion_log"] = list(tool_context.state["exclusion_log"])
    summary["confounders"] = list(tool_context.state.get("confounder_columns") or [])
    if tool_context.state.get("confounder_log"):
        summary["confounder_log"] = list(tool_context.state["confounder_log"])
    context = list(tool_context.state.get("context_columns") or [])
    if context:
        summary["adjustment_covariates"] = _coverage(path, context)
        imputations = int(tool_context.state.get("covariate_imputations") or 0)
        summary["missing_covariate_handling"] = (
            f"multiply imputed ({imputations} draws, pooled)" if imputations > 0
            else "rows lacking a value are dropped from the adjusted tests")
    tool_context.state["rounds"] = rounds + [summary]
    tool_context.state["unscreened_features"] = 0
    tool_context.state["fact_sheet"] = report.get("fact_sheet", {})
    tool_context.state["latest_report"] = report
    if not rounds:  # registration has just closed: what earlier outcomes taught may now be shown
        tool_context.state["cohort_lessons"] = list(tool_context.state.get("prior_lessons") or [])
        if tool_context.state.get("prior_cross_outcome_memory"):
            tool_context.state["cross_outcome_memory"] = str(tool_context.state["prior_cross_outcome_memory"])
        _record_signal_map(tool_context.state, path)
        hyps = hypothesis_lifecycle.seed_from_preregistered(tool_context.state)
        tool_context.state["hypothesis_board"] = hypothesis_lifecycle.format_board(hyps)
    _refresh_evidence_ledger(tool_context.state)
    return summary


def _coverage(path: Path, columns: list[str]) -> dict[str, Any]:
    """Share of rows with a value for each adjustment covariate: what an agent weighs before declaring
    one (rows lacking it are dropped from adjusted tests unless missing values are imputed)."""
    try:
        frame = _read_csv_cached(path)
    except Exception:  # noqa: BLE001 - coverage is advisory; never fail the round over it
        return {}
    out: dict[str, Any] = {}
    for c in [c for c in columns if c in frame.columns]:
        have = int(frame[c].notna().sum())
        lacking = len(frame) - have
        if aou_mode() and (1 <= have <= SMALL_CELL_MAX or 1 <= lacking <= SMALL_CELL_MAX):
            # A fraction next to the row count would reveal a small count; describe it instead.
            out[c] = {"non_missing_fraction": f"{MASK} rows have a value" if have <= SMALL_CELL_MAX
                      else f"{MASK} rows lack a value"}
        else:
            out[c] = {"non_missing_fraction": round(have / len(frame), 3) if len(frame) else None}
    return out


# --- a-priori hypotheses -----------------------------------------------------------------------

_KNOWNNESS = ("established", "emerging", "unexplored")
_MAX_A_PRIORI = int(os.getenv("CODAS_MAX_A_PRIORI_HYPOTHESES", "12"))


def register_hypotheses(hypotheses_json: str, tool_context: ToolContext) -> dict[str, Any]:
    """Register falsifiable hypotheses BEFORE any discovery statistic exists. ``hypotheses_json`` is a JSON
    list of objects, each a complete hypothesis:
    ``feature`` (an existing column, or a feature you registered with propose_feature); ``direction``
    (positive/negative); ``construct`` (what the feature measures); ``incumbent`` (the established marker the
    feature has to beat, a column, or "none"); ``shape`` (monotone, threshold or u_shaped); ``magnitude``
    ({"measure", "low", "high", "source"}: the effect you expect, in the measure this outcome is tested with,
    hr_per_sd for a time to event and rho for a value, and where the range comes from, a retrieved paper's
    key or "analogy"); ``mechanism`` (at least two steps, feature -> intermediate -> outcome, citing keys);
    ``confounders`` and ``mediators`` (columns; a mediator is not adjusted for); ``alternatives`` (wear,
    reverse_causation, confounding, ascertainment, incumbent, between_person_confounding: each brings the
    prediction that tests it); ``predictions`` (negative_controls_null, survives_lag, adherence_robust,
    attenuation_below_half_after_incumbent, within_person_same_sign); ``citation`` (keys); ``knownness``
    (your own label: established, emerging or unexplored); ``relevance``.
    Every part is checked and a hypothesis with any part missing or untestable is refused with the reasons.
    When papers were retrieved in this run, the hypothesis must cite at least one of them by its key,
    [PMID:...] or [DOI:...], and no other key. The knownness that counts is the one the literature evidence
    gives the feature's construct; yours is kept beside it. Each is pre-registered and tested on the sealed
    holdout whatever discovery finds, where each prediction is scored. Registration closes when the first
    discovery round runs."""
    state = tool_context.state
    if state.get("rounds"):
        return {"error": "Registration is closed: a discovery round has already run, so new hypotheses would "
                         "no longer be a priori."}
    try:
        items = json.loads(hypotheses_json)
    except (TypeError, ValueError) as exc:
        return {"error": f"hypotheses_json is not valid JSON: {exc}"}
    if not isinstance(items, list):
        return {"error": "hypotheses_json must be a JSON list of hypothesis objects."}
    path = _resolve_csv_path(state.get("csv_path"), "")
    frame = read_csv_dataset(path) if path is not None else None
    columns = set(frame.columns) if frame is not None else set()
    candidates = set(_candidate_columns(frame, state)) if frame is not None else set()
    proposals = {p.get("name") for p in state.get("proposed_features") or []}
    blocked = {str(state.get("target_column") or ""), *(state.get("excluded_columns") or []),
               *(state.get("context_columns") or []), *(state.get("confounder_columns") or [])}
    registered = list(state.get("a_priori_hypotheses") or [])
    store = state.get("literature_store") or {}
    matrix, construct_of = state.get("literature_evidence") or {}, state.get("construct_of") or {}
    measure = "hr_per_sd" if str(state.get("survival_time_column") or "").strip() else "rho"
    testable = set(state.get("testable_predictions") or design.PREDICTIONS)
    usable = columns - {str(state.get("target_column") or ""), *(state.get("excluded_columns") or [])}
    attempts = list(state.get("hypothesis_attempts") or [])
    accepted, rejected = [], []
    for item in items:
        item = item if isinstance(item, dict) else {}
        feature = str(item.get("feature") or "").strip()
        knownness = str(item.get("knownness") or "").strip().lower()
        text = " ".join(str(x) for x in (item.get("citation"), item.get("mechanism"),
                                         (item.get("magnitude") or {}).get("source")
                                         if isinstance(item.get("magnitude"), dict) else "") if x)
        cited = literature.tokens(text)
        unknown = [k for k in cited if k not in store]
        feature_ok = ("it is the target, excluded, or adjustment-only" if feature in blocked
                      else "not a column or a proposed feature" if feature not in columns | proposals
                      else "already registered" if any(h["feature"] == feature for h in registered)
                      else f"at most {_MAX_A_PRIORI} hypotheses" if len(registered) >= _MAX_A_PRIORI else None)
        entry, problems = design.validate(item, feature_ok=feature_ok, measure=measure, columns=usable,
                                          blocked=columns - usable,  # an incumbent may be any other column
                                          confounders=set(state.get("confounder_columns") or []),
                                          citable=set(store), cite_keys=literature.tokens, testable=testable)
        if knownness not in _KNOWNNESS:
            problems.append(design.Problem("knownness", f"knownness must be one of {', '.join(_KNOWNNESS)}"))
        if unknown:
            problems.append(design.Problem("citation", f"{', '.join(unknown)} was not retrieved in this run; cite only "
                                                       "papers from the evidence or from search_papers"))
        elif store and not cited:
            problems.append(design.Problem("citation", "cite at least one retrieved paper by its key, [PMID:...] or "
                                                       "[DOI:...] (from the evidence or from search_papers)"))
        if entry is not None:  # complete: does the outcome-blind data summary allow testing it well?
            problems += design.objective_problems(
                entry, profile=_feature_profile(state, feature), testable=testable, wear_rho=eda.WEAR_RHO,
                incumbent_rho=_rank_with(frame, feature, entry["incumbent"], candidates))
        attempts.append({"feature": feature, "accepted": not problems, "problems": [str(p) for p in problems],
                         "parts": [getattr(p, "part", "feature") for p in problems]})
        if problems:
            rejected.append({"feature": feature, "reasons": [str(p) for p in problems]})
            continue
        evidence = matrix.get(construct_of.get(feature, ""), {})
        entry.update({
            # what the counted evidence says, which decides the family; the agent's own label beside it
            "knownness": evidence.get("novelty") or literature.NOT_ASSESSED, "declared_knownness": knownness,
            "evidence": ({k: evidence.get(k) for k in ("construct", "papers", "reviews", "earliest_year")}
                         if evidence.get("novelty") not in (None, literature.NOT_ASSESSED) else None),
            "citations": cited, "citation": str(item.get("citation") or "")[:300],
            "mechanism": " -> ".join(entry["mechanism_steps"])[:600]})
        registered.append(entry)
        accepted.append(entry)
    state["a_priori_hypotheses"] = registered
    state["hypothesis_attempts"] = attempts
    _refresh_evidence_ledger(state)
    return _json_safe({"registered": accepted, "rejected": rejected, "total_registered": len(registered),
                       "note": "Each registered hypothesis is tested once on the sealed holdout in the a-priori family; "
                               "its knownness is the one the literature evidence gives its construct."})


def _feature_profile(state: Any, feature: str) -> dict[str, Any]:
    """What the outcome-blind data summary says about ``feature``: near-constant, reliability, wear."""
    dossier = state.get("eda") or {}
    return {"near_constant": ((dossier.get("features") or {}).get(feature) or {}).get("near_constant"),
            "reliability": ((dossier.get("reliability") or {}).get(feature) or {}).get("reliability"),
            "wear": (dossier.get("wear_dependence") or {}).get(feature)}


def _rank_with(frame: Any, feature: str, other: str, candidates: set[str]) -> float | None:
    """Spearman rho of two candidate features (a correlation among wearable features says nothing about the
    outcome, so it may be computed before registration); None for anything else."""
    if frame is None or not other or feature not in candidates or other not in candidates:
        return None
    pair = frame[[feature, other]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(pair) < 3 * eda.MIN_TAIL:
        return None
    rho = pair[feature].corr(pair[other], method="spearman")
    return float(rho) if math.isfinite(rho) else None


_PHENOTYPE_BUDGET = int(os.getenv("CODAS_PHENOTYPE_BUDGET", "8"))  # phenotypes an outcome's agents may define
_SYNTHESIS_BUDGET = int(os.getenv("CODAS_SYNTHESIS_BUDGET", "24"))  # custom Python temporal features per outcome
_SYNTHESIZED_LEDGER_BY_CSV: dict[str, dict[str, dict[str, Any]]] = {}
_DAYS: dict[str, pd.DataFrame] = {}  # the day table, read once per process (keyed by path and modification time)


def _refresh_evidence_ledger(state: Any) -> dict[str, Any]:
    """Recompute the lossless per-candidate Evidence Ledger, consistency flags and Markdown board."""
    if state is None:
        return {}
    ledger, flags, board = evidence_ledger.build_ledger(state)
    if aou_mode():
        ledger = mask_small_counts(ledger)
        flags = mask_small_counts(flags)
        board = mask_small_counts_in_text(board)
    state["evidence_ledger"] = ledger
    state["consistency_flags"] = flags
    state["evidence_board"] = board
    return {"evidence_ledger": ledger, "consistency_flags": flags, "evidence_board": board}


def withdraw_hypothesis(feature: str, reason: str, tool_context: ToolContext) -> dict[str, Any]:
    """Withdraw a registered a-priori hypothesis BEFORE discovery opens (Phase A only), when independent
    referee review identifies a critical artefact risk, plausibility defect, or untestability. Refused once
    the first discovery round has run so registration integrity is preserved."""
    state = tool_context.state
    if not registration_open(state):
        return {"error": "Registration is closed: hypotheses cannot be withdrawn after discovery statistics exist."}
    name = (feature or "").strip()
    if not name or not (reason or "").strip():
        return {"error": "withdraw_hypothesis requires both feature and reason."}
    registered = list(state.get("a_priori_hypotheses") or [])
    kept = [h for h in registered if h.get("feature") != name]
    if len(kept) == len(registered):
        return {"error": f"{name!r} is not currently a registered a-priori hypothesis."}
    state["a_priori_hypotheses"] = kept
    withdrawn = list(state.get("withdrawn_hypotheses") or [])
    withdrawn.append({"feature": name, "reason": reason.strip()[:400]})
    state["withdrawn_hypotheses"] = withdrawn
    return {"withdrawn": name, "remaining": [h["feature"] for h in kept],
            "note": "Removed before discovery opened; it will not spend sealed-holdout LORD++ alpha."}


_HOURS: dict[str, pd.DataFrame] = {}


def _hour_table(state: Any) -> pd.DataFrame | None:
    """Discovery share's 48-bin hour-of-day x weekday/weekend profile store (``state['hours_path']``)."""
    from codas.aou import hourstore

    raw = str(state.get("hours_path") or "")
    if not raw:
        return None
    path = Path(raw)
    if not hourstore.has_hours(path):
        return None
    pq = daystore.parquet_path(path)
    actual = pq if (daystore._has_parquet() and pq.exists()) else path
    key = f"{actual}:{actual.stat().st_mtime_ns}"
    with _LOCK:
        if key not in _HOURS:
            _HOURS.clear()
            _HOURS[key] = hourstore.read_hours(path)
        return _HOURS[key]


def _day_table(state: Any) -> pd.DataFrame | None:
    """The discovery share's day-by-day baseline (``state['days_path']``), preferring Parquet when present."""
    raw = str(state.get("days_path") or "")
    if not raw:
        return None
    path = Path(raw)
    if not daystore.has_days(path):
        return None
    pq = daystore.parquet_path(path)
    actual = pq if (daystore._has_parquet() and pq.exists()) else path
    key = f"{actual}:{actual.stat().st_mtime_ns}"
    with _LOCK:
        if key not in _DAYS:
            _DAYS.clear()
            _DAYS[key] = daystore.read_days(path)
        return _DAYS[key]


def define_phenotype(definition_json: str, rationale: str, tool_context: ToolContext) -> dict[str, Any]:
    """Define a new phenotype from each participant's day-by-day baseline, the way an analyst would: how the
    days vary, drift, differ at weekends, or respond to the day before. ``definition_json`` is a JSON object
    {"name": a short lowercase name, "signal": a day-level column (the task lists them) or {"op": "ratio" |
    "difference" | "product" | "sum", "a": column, "b": column}, "where": optional conditions on the days used,
    [{"column": column, or "prev:column" for the previous day's value, "op": "<", "<=", ">", ">=", "==" or
    "!=", "value": number}], "summary": "mean" | "sd" | "cv" | "iqr" | "p10" | "p90" | "slope_per_30d" |
    "mean_abs_change" | "rmssd" | "weekend_minus_weekday" | "fraction" | "coupling", "fraction": {"op", "value"}
    for a fraction of days, "couple": {"with": column, "lag": 0 or 1} for a coupling (the within-person slope of
    the signal on that column the same day or the day before: how strongly the person responds to it),
    "min_days": days a person needs (default 14)}. ``rationale`` names the construct it measures and why it
    might matter. The phenotype becomes a column of the cohort table, named by its definition, so it can be
    registered as a hypothesis and is screened in later rounds; on the sealed holdout it is computed by the
    same definition. Until registration closes you see its coverage and distribution only."""
    state = tool_context.state
    days = _day_table(state)
    if days is None:
        return {"error": "This run has no day-by-day baseline (the cohort spec has no day_store), so a phenotype "
                         "cannot be defined; use propose_feature to combine existing columns."}
    try:
        definition = json.loads(definition_json)
    except (TypeError, ValueError) as exc:
        return {"error": f"definition_json is not valid JSON: {exc}"}
    signals = dsl.signal_columns(days)
    problems = dsl.validate(definition, set(signals))
    if problems:
        return {"error": "The definition cannot be computed.", "problems": problems, "day_signals": signals}
    path = _resolve_csv_path(state.get("csv_path"), "")
    if path is None:
        return {"error": "No dataset in memory yet: the target must be set first."}
    column = dsl.column_name(definition)
    with _LOCK:
        defined = list(state.get("defined_phenotypes") or [])
        earlier = next((d for d in defined if d["column"] == column), None)
        if earlier is not None:
            return {"column": column, "description": earlier["description"], "note": "already defined"}
        if len(defined) >= _PHENOTYPE_BUDGET:
            return {"error": f"At most {_PHENOTYPE_BUDGET} phenotypes per outcome; register or drop the ones defined."}
        dsl.add_columns([definition], days, path)
        _invalidate_csv_cache(path)
        table = _read_csv_cached(path)
        record = {"name": definition["name"], "column": column, "digest": dsl.digest(definition),
                  "definition": {"name": definition["name"], **dsl.canonical(definition)},
                  "description": dsl.describe(definition), "rationale": str(rationale or "")[:300]}
        state["defined_phenotypes"] = defined + [record]
        summary = eda.describe(table[column], _dossier_tail())
        dossier = state.get("eda")
        if dossier:  # the data summary knows the new column too
            dossier = dict(dossier)
            feats = dict(dossier.get("features") or {})
            feats[column] = summary
            dossier["features"] = feats
            state["eda"] = mask_small_counts(dossier) if aou_mode() else dossier
    out: dict[str, Any] = {"column": column, "description": record["description"], "distribution": summary}
    target = str(state.get("target_column") or "")
    if registration_open(state) or target not in table.columns:
        out["note"] = ("Defined; its association with the outcome is withheld until registration closes. Register "
                       "a hypothesis on it by this column name, or let the next rounds screen it.")
    else:
        rho, p, n = safe_spearman(table[column], pd.to_numeric(table[target], errors="coerce"))
        out["exploratory_association"] = {"spearman_rho": rho, "p": p, "n": n}
        state["unscreened_features"] = int(state.get("unscreened_features") or 0) + 1
    _refresh_evidence_ledger(state)
    return _json_safe(out)


def _select_incumbents(frame: pd.DataFrame, state: Any, exclude_feature: str = "") -> list[str]:
    """Domain-neutral incumbent baseline selector: registered incumbents first, then standard summary columns."""
    blocked = {"participant_id", "person_id", "row", "person_index", str(state.get("target_column") or ""), str(state.get("survival_time_column") or ""),
               str(state.get("participant_id_column") or ""), str(state.get("time_column") or ""),
               *(state.get("excluded_columns") or []), *(state.get("confounder_columns") or []),
               *(state.get("context_columns") or []), *(state.get("availability_columns") or []),
               exclude_feature}
    blocked.discard("")
    incumbents: list[str] = []
    for h in state.get("a_priori_hypotheses") or []:
        inc = str(h.get("incumbent") or "").strip()
        if inc and inc in frame.columns and inc not in blocked and inc not in incumbents:
            incumbents.append(inc)
    # Add non-synthesized base summary columns (preferring *_mean summaries if present).
    numeric = [c for c in frame.columns
               if c not in blocked and c not in incumbents and not c.startswith(("syn_", "phen_"))
               and pd.api.types.is_numeric_dtype(frame[c])]
    means = [c for c in numeric if c.endswith("_mean")]
    pool = means if means else numeric
    if exclude_feature and exclude_feature in frame.columns and pool:
        scored = []
        x = pd.to_numeric(frame[exclude_feature], errors="coerce")
        for c in pool:
            r, _, _ = safe_spearman(x, pd.to_numeric(frame[c], errors="coerce"))
            scored.append((abs(r) if math.isfinite(r) else 0.0, c))
        scored.sort(reverse=True)
        for _r, c in scored:
            if len(incumbents) >= 4:
                break
            incumbents.append(c)
    else:
        for c in pool[: max(0, 4 - len(incumbents))]:
            incumbents.append(c)
    return incumbents[:4]


def synthesize_phenotype(name: str, code: str, rationale: str, tool_context: ToolContext,
                         parent_column: str = "", panel: str = "day") -> dict[str, Any]:
    """Synthesize a custom physiological phenotype using a sandboxed pure Python function ``def compute(days):``
    (or ``def compute(df):`` for ``panel='period'``) returning a pandas Series.

    Supported ``panel`` modes:
    - ``panel='day'`` (default): day-by-day baselines (``row, day, weekday, <signals>``). Pre-injected primitives:
      ``event_recovery_rate``, ``cross_modal_coupling``, ``baseline_drift_slope``, ``lagged_autocorr``,
      ``state_transition_rate``, ``personal_zscore``, ``activity_persistence_vs_sedentary_break(days, mode='persistence'|'sedentary_break')``,
      ``orthogonalize_volume(target_series, *volume_series)``.
    - ``panel='hour'``: 48-bin intraday hour-of-day x weekday/weekend profile store (``row, half, is_weekend, hour, <signals>``).
      Prefer 24h date-shift-invariant, minutes-weighted Track A primitives over raw ``_hr_min`` or ``is_weekend``:
      ``collapse_24h_profile(hours)``, ``hour_activity_adjusted_hr_slope(hours)``,
      ``hour_matched_load_hr_excursion(hours, ref_steps=8.0)``, ``hour_post_peak_cardiac_recovery(hours)``,
      ``hour_nonexertional_hr_load(hours)``.
    - ``panel='period'``: multi-signal period-summary construct over wearable ``*_mean`` / ``*_sd`` columns
      (e.g. ``allometric_dispersion``, ``orthogonalize_volume``) that replays on BOTH baseline cohorts AND
      repeated-measures ``panel.csv`` for longitudinal within-person health-change testing!
    Also pre-injected: ``np``, ``pd``, ``math``, ``scipy_stats``, ``num(df, 'col')``. Pass ``parent_column`` when evolving Gen-1/Gen-2."""
    from codas.core import claim_adjudicator, provenance

    state = tool_context.state
    panel_kind = (panel or "day").strip().lower()
    author_agent = str(getattr(tool_context, "agent_name", "") or "hypotheses_agent")
    data_scope = (
        "outcome_blind_phase_a"
        if registration_open(state)
        else f"discovery_round_{len(state.get('rounds') or [])}"
    )
    if panel_kind not in ("day", "hour", "period", "minute", "sleep"):
        return {"error": f"panel must be 'day', 'hour', 'sleep', 'period', or 'minute', got {panel!r}."}
    path = _resolve_csv_path(state.get("csv_path"), "")
    if path is None or not path.exists():
        return {"error": "No dataset in memory yet: call set_target first."}

    def _log_rejected_mutation(err_msg: str) -> None:
        with _LOCK:
            state["hypothesis_provenance_ledger"] = provenance.record_failed_variant(
                state.get("hypothesis_provenance_ledger"),
                name=name,
                formula=code,
                failure_reason=err_msg,
                data_access_scope=data_scope,
                panel=panel_kind,
                parent_feature=(parent_column or "").strip() or None,
                author_agent=author_agent,
            )

    minute_gate_meta: dict[str, Any] = {}
    if panel_kind == "minute":
        min_raw = str(state.get("minute_signals_path") or "").strip()
        if not min_raw or not Path(min_raw).exists():
            return {"error": "This run has no continuous minute-level signal store (minute_signals_path); use panel='hour', 'day', or 'period'."}
        from codas.core import physiological_state_space as pss

        # Built-in state-space primitives (or sandboxed DataFrame compute when minute parquet/csv is supplied)
        min_path = Path(min_raw)
        clean_primitive = str(code or "").strip()
        allowed_prims = (
            "cardiac_gain", "walk60_hr", "recovery_overhang_gain",
            "semi_param_ambulatory_cost", "active_spell_log_persistence", "quiet_baseline_hr",
        )
        # Accept either a bare estimand name or a JSON ContinuousPhysiologySpec string
        parsed_spec_dict: dict[str, Any] | None = None
        if clean_primitive.startswith("{"):
            try:
                parsed_spec_dict = json.loads(clean_primitive)
            except Exception:
                parsed_spec_dict = None
        if min_path.suffix == ".npy":
            prim = parsed_spec_dict.get("estimand") if isinstance(parsed_spec_dict, dict) else clean_primitive
            if prim not in allowed_prims:
                return {"error": "Unknown or missing minute estimand"}
            from codas.core import assay_alignment
            try:
                assay_alignment.check(_read_csv_cached(path), min_path, state.get("minute_receipt"))
            except ValueError as exc:
                return {"error": str(exc)}
            expected_sign = int(
                parsed_spec_dict.get("expected_hba1c_sign", -1 if prim == "active_spell_log_persistence" else 1)
                if isinstance(parsed_spec_dict, dict)
                else (-1 if prim == "active_spell_log_persistence" else 1)
            )
            clean_cid = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in str(name or "cand").strip()) or "cand"
            pss_spec = pss.ContinuousPhysiologySpec(
                candidate_id=clean_cid,
                origin=f"adk_agent:{author_agent}",
                estimand=prim,
                workload_transform=str((parsed_spec_dict or {}).get("workload_transform") or "log1p60"),
                tau_fast_min=float((parsed_spec_dict or {}).get("tau_fast_min") or 2.0),
                tau_slow_min=float((parsed_spec_dict or {}).get("tau_slow_min") or 8.0),
                min_kernel_weight=float((parsed_spec_dict or {}).get("min_kernel_weight") or 0.70),
                change_operator=str((parsed_spec_dict or {}).get("change_operator") or "eb_shrunk_change"),
                expected_hba1c_sign=expected_sign,
                cadence_threshold_spm=int((parsed_spec_dict or {}).get("cadence_threshold_spm") or 30),
                mechanism=str(rationale or "")[:240],
            )
            cf_check = pss.verify_counterfactual_sign_and_specificity(pss_spec)
            if not cf_check.get("coherent"):
                msg = f"Counterfactual specificity gate failed for {prim!r}: {cf_check}"
                _log_rejected_mutation(msg)
                return {"error": f"Synthesized minute state-space phenotype rejected by Gate M: {msg}",
                        "panel": panel_kind, "counterfactual_audit": cf_check}
            np_mod = __import__("numpy")
            arr = np_mod.load(min_path, mmap_mode="r")
            base_df = _read_csv_cached(path)
            if arr.shape[0] != len(base_df):
                return {"error": f"minute_signals_path rows ({arr.shape[0]}) do not align with cohort rows ({len(base_df)})."}
            if arr.shape != (len(base_df), 2, 112, 1440) or arr.dtype != np_mod.uint8:
                return {"error": "Require canonical uint8 HR/steps tensor (N,2,112,1440) with missing=255"}
            person_rows = []
            for hr, st in arr:
                if (((hr != 255) & ((hr < 30) | (hr > 220))).any() or ((st != 255) & (st > 250)).any()):
                    return {"error": "Invalid sensor code"}
                joint = (hr != 255) & (st != 255)
                vol = np_mod.where(st == 255, 0, st).sum(axis=1)
                qual = ((joint.sum(axis=1) >= 600) & (vol >= 100) & (vol <= 45000)
                        & (joint.reshape(112, 4, 360).sum(2).min(1) >= 120))
                person_rows.append(pss.evaluate_person_windows(hr, st, qual, pss_spec))
            scored = pss.score_cohort_outcome_blind(person_rows, pss_spec)
            series = pd.Series(scored["change"], index=range(len(arr)), dtype=float)
            sb_rel = scored["fit_stats"]["change_sb"]
            from dataclasses import asdict as _asdict
            spec_json_str = json.dumps(_asdict(pss_spec), sort_keys=True, separators=(",", ":"))
            col_m = feature_sandbox.column_name(name, spec_json_str)
            cov_m = round(float(series.notna().mean()), 4) if len(series) else 0.0
            meta = {
                "name": str(name).strip(),
                "column": col_m,
                "code": spec_json_str,
                "sha256": pss_spec.digest(),
                "coverage": cov_m,
                "reliability_icc": None,
            }
            minute_gate_meta = {
                "change_reliability_sb": sb_rel,
                "counterfactual_passed": True,
                "counterfactual_audit": cf_check,
            }
        else:
            return {"error": "Unverified minute store. Materialize and bind the canonical tensor first."}
    elif panel_kind == "period":
        base_df = _read_csv_cached(path)
        blocked_period = {
            str(state.get("target_column") or "").strip(),
            str(state.get("survival_time_column") or "").strip(),
            str(state.get("time_column") or "").strip(),
            str(state.get("competing_event_column") or "").strip(),
            str(state.get("participant_id_column") or "").strip(),
            *(str(c).strip() for c in (state.get("excluded_columns") or [])),
            *(str(c).strip() for c in (state.get("outcome_columns") or [])),
        }
        blocked_period.discard("")
        sig_cols = [
            c for c in base_df.columns
            if c not in blocked_period
            and not c.startswith(("syn_", "phen_", "dsl_"))
            and pd.api.types.is_numeric_dtype(base_df[c])
        ]
        p_csv_raw = str(state.get("panel_csv_path") or "").strip()
        p_df = read_csv_dataset(Path(p_csv_raw)) if (p_csv_raw and Path(p_csv_raw).exists()) else None
        if p_df is not None:
            common_sigs = [c for c in sig_cols if c in p_df.columns]
            if common_sigs:
                sig_cols = common_sigs
        try:
            series, meta = feature_sandbox.verify_and_compute_period(
                name, code, base_df, allowed_columns=sig_cols, panel_df=p_df,
            )
        except feature_sandbox.SandboxError as exc:
            _log_rejected_mutation(str(exc))
            return {"error": f"Synthesized period phenotype rejected: {exc}",
                    "panel": panel_kind, "available_signals": sig_cols}
    elif panel_kind == "sleep":
        s_raw = str(state.get("sleep_signals_path") or "").strip()
        if not s_raw or not Path(s_raw).exists():
            return {"error": "This run has no night-by-night sleep-Markov store (sleep_signals_path); use panel='day', 'hour', or 'period'."}
        panel_df = pd.read_parquet(s_raw) if Path(s_raw).suffix.lower() == ".parquet" else read_csv_dataset(Path(s_raw))
        if "row" not in panel_df.columns:
            return {"error": "sleep_signals_path must contain a 'row' index column aligned to the cohort CSV."}
        sig_cols = [c for c in panel_df.columns if c not in ("row", "sleep_date", "person_id", "bad")]
        try:
            series, meta = feature_sandbox.verify_and_compute(name, code, panel_df)
        except feature_sandbox.SandboxError as exc:
            _log_rejected_mutation(str(exc))
            return {"error": f"Synthesized sleep phenotype rejected: {exc}",
                    "panel": panel_kind, "available_signals": sig_cols}
    elif panel_kind == "hour":
        panel_df = _hour_table(state)
        if panel_df is None:
            return {"error": "This run has no 48-bin hour-profile store (hour_store); use panel='day' or panel='period'."}
        sig_cols = [c for c in panel_df.columns if c not in ("row", "half", "is_weekend", "hour")]
        try:
            series, meta = feature_sandbox.verify_and_compute(name, code, panel_df)
        except feature_sandbox.SandboxError as exc:
            _log_rejected_mutation(str(exc))
            return {"error": f"Synthesized phenotype rejected: {exc}",
                    "panel": panel_kind, "available_signals": sig_cols}
    else:
        panel_df = _day_table(state)
        if panel_df is None:
            return {"error": "This run has no day-by-day baseline (no day_store); use panel='period' or propose_feature."}
        sig_cols = dsl.signal_columns(panel_df)
        try:
            series, meta = feature_sandbox.verify_and_compute(name, code, panel_df)
        except feature_sandbox.SandboxError as exc:
            _log_rejected_mutation(str(exc))
            return {"error": f"Synthesized phenotype rejected: {exc}",
                    "panel": panel_kind, "available_signals": sig_cols}

    code_audit = (
        {"warnings": []}
        if panel_kind == "minute" and minute_gate_meta.get("counterfactual_passed")
        else claim_adjudicator.audit_synthesized_code(code, rationale)
    )
    # Outcome-Blind Measurement Validity Gate (Gate M): longitudinal change reliability + code/wear audit.
    change_sb = minute_gate_meta.get("change_reliability_sb")
    if change_sb is None and panel_kind == "period":
        p_csv_raw = str(state.get("panel_csv_path") or "").strip()
        if p_csv_raw and Path(p_csv_raw).exists():
            try:
                p_df_rel = read_csv_dataset(Path(p_csv_raw))
                from codas.core.analyses import rebuild_feature
                p_ser = rebuild_feature(p_df_rel, meta["column"], {"synthesized": {**meta, "panel": "period"}})
                if p_ser is not None and "person_index" in p_df_rel.columns:
                    tmp_p = pd.DataFrame({"pid": p_df_rel["person_index"], "val": pd.to_numeric(p_ser, errors="coerce")}).dropna()
                    cnts = tmp_p.groupby("pid")["val"].count()
                    elig_pids = cnts[cnts >= 3].index
                    if len(elig_pids) >= 25:
                        sub_p = tmp_p[tmp_p["pid"].isin(elig_pids)]
                        d1 = sub_p.groupby("pid")["val"].nth(1) - sub_p.groupby("pid")["val"].nth(0)
                        d2 = sub_p.groupby("pid")["val"].nth(-1) - sub_p.groupby("pid")["val"].nth(0)
                        common_i = d1.index.intersection(d2.index)
                        r_chg, _, _ = safe_spearman(d1.loc[common_i], d2.loc[common_i])
                        if math.isfinite(r_chg):
                            change_sb = float(max(0.0, r_chg))
            except Exception:  # noqa: BLE001
                change_sb = None
    col = meta["column"]
    with _LOCK:
        existing = list(state.get("synthesized_phenotypes") or [])
        earlier = next((s for s in existing if s.get("column") == col), None)
        if earlier is not None:
            if panel_kind == "minute":
                return {"error": "Minute feature already registered. No reuse across receipt versions."}
            return _json_safe({"column": col, "sha256": earlier.get("sha256"),
                               "reliability_icc": earlier.get("reliability_icc"), "note": "already synthesized"})
        if len(existing) >= _SYNTHESIS_BUDGET:
            return {"error": f"At most {_SYNTHESIS_BUDGET} synthesized phenotypes per outcome."}
        frame = _read_csv_cached(path).copy()
        if col in frame:
            return {"error": "Existing unregistered column would be overwritten"}
        if panel_kind == "minute" and assay_alignment.ordered_hash(frame) != state["minute_receipt"]["ordered_keys"]:
            return {"error": "Cohort order changed during synthesis"}
        frame[col] = series.reindex(range(len(frame))).to_numpy(dtype=float)
        table = frame

        # Outcome-blind diagnostics: distribution, wear correlation, nearest incumbent correlation.
        summary = eda.describe(table[col], _dossier_tail())
        avail = [c for c in state.get("availability_columns") or [] if c in table.columns]
        wear_rhos = {}
        for a in avail:
            r, _, _ = safe_spearman(table[col], pd.to_numeric(table[a], errors="coerce"))
            if math.isfinite(r):
                wear_rhos[a] = float(r)
        max_wear = max((abs(v) for v in wear_rhos.values()), default=0.0)
        incumbents = _select_incumbents(table, state, exclude_feature=col)
        inc_rhos = {}
        for inc in incumbents:
            r, _, _ = safe_spearman(table[col], pd.to_numeric(table[inc], errors="coerce"))
            if math.isfinite(r):
                inc_rhos[inc] = float(r)
        max_inc = max((abs(v) for v in inc_rhos.values()), default=0.0)

        # Cross-outcome 3-level duplicate check (computational AST + semantic family + empirical)
        dup_info: dict[str, Any] = {"is_duplicate": False}
        wm_dir = str(state.get("world_model_dir") or "").strip()
        if wm_dir:
            try:
                from codas.core import world_model

                dup_info = world_model.check_duplicate_phenotype(
                    Path(wm_dir), name, code, exclude_stem=str(state.get("outcome_stem") or ""),
                )
            except Exception:  # noqa: BLE001
                dup_info = {"is_duplicate": False}
        if max_inc >= 0.85:
            dup_info["empirical_incumbent_duplicate"] = True

        parent = (parent_column or "").strip()
        parent_gen = next((int(s.get("generation", 0)) for s in existing if s.get("column") == parent), -1)
        static_icc = meta.get("reliability_icc")
        cf_ok = minute_gate_meta.get("counterfactual_passed")
        gate_m_mode = "STATE_CHANGE" if change_sb is not None else "TRAIT"
        null_tested = cf_ok is not None
        null_test_status = (
            "TESTED_COUNTERFACTUAL_PASSED" if cf_ok is True
            else ("TESTED_COUNTERFACTUAL_FAILED" if cf_ok is False else "NOT_APPLICABLE_STATIC_POINT_SUMMARY")
        )
        if (change_sb is not None and change_sb < 0.25) or (isinstance(static_icc, (int, float)) and static_icc < 0.25) or max_wear >= 0.50:
            gate_m_status = "FAIL_MEASUREMENT_VALIDITY"
        elif change_sb is not None and change_sb >= 0.55 and not code_audit["warnings"] and max_wear < 0.35:
            gate_m_status = "PASS"
        elif change_sb is not None and change_sb >= 0.45 and cf_ok is True and not code_audit["warnings"] and max_wear < 0.35:
            # Dual Gate M: State-change/trajectory biomarkers with verified counterfactual null pass at >=0.45
            gate_m_status = "PASS_STATE_CHANGE"
        elif isinstance(static_icc, (int, float)) and static_icc >= 0.55 and not code_audit["warnings"] and max_wear < 0.35:
            gate_m_status = "PASS_STATIC_RELIABILITY" if change_sb is None else "WARN_MODERATE_CHANGE_RELIABILITY"
        else:
            gate_m_status = "WARN_CHECK_RELIABILITY_OR_AUDIT"
        measurement_gate = {
            "status": gate_m_status,
            "gate_m_mode": gate_m_mode,
            "static_reliability_icc": static_icc,
            "change_reliability_sb": change_sb,
            "counterfactual_passed": cf_ok,
            "null_tested": null_tested,
            "null_test_status": null_test_status,
            "max_wear_rho": round(max_wear, 4),
            "ast_warning_count": len(code_audit["warnings"]),
            **(minute_gate_meta if minute_gate_meta else {}),
        }
        if (gate_m_status == "FAIL_MEASUREMENT_VALIDITY" or
                (panel_kind == "minute" and (gate_m_status != "PASS" or not cf_ok or
                 not scored["fit_stats"]["passed_sensor_gate"] or not wear_rhos or not inc_rhos or max_inc >= .70 or
                 set(wear_rhos) != set(state.get("availability_columns") or [])))):
            _log_rejected_mutation("Gate M rejected before publication")
            return {"error": "Gate M rejected before publication", "measurement_validity_gate": measurement_gate}
        tmp = path.with_name(path.name + ".tmp")
        frame.to_csv(tmp, index=False)
        tmp.replace(path)
        _invalidate_csv_cache(path)
        record: dict[str, Any] = {
            **meta,
            "panel": panel_kind,
            "rationale": str(rationale or "")[:400],
            "parent_column": parent or None,
            "generation": parent_gen + 1 if parent else 0,
            "max_wear_rho": round(max_wear, 4),
            "max_incumbent_rho": round(max_inc, 4),
            "code_audit_warnings": code_audit["warnings"],
            "measurement_validity_gate": measurement_gate,
            "cross_outcome_duplicate": dup_info if dup_info.get("is_duplicate") or dup_info.get("empirical_incumbent_duplicate") else None,
        }

        out: dict[str, Any] = {
            "column": col,
            "panel": panel_kind,
            "sha256": meta["sha256"],
            "coverage": meta["coverage"],
            "reliability_icc": meta["reliability_icc"],
            "measurement_validity_gate": measurement_gate,
            "distribution": summary,
            "max_wear_rho": record["max_wear_rho"],
            "incumbent_correlations": inc_rhos,
            **({"code_audit_warnings": code_audit["warnings"]} if code_audit["warnings"] else {}),
            **({"cross_outcome_duplicate_warning": dup_info} if record["cross_outcome_duplicate"] else {}),
        }
        target = str(state.get("target_column") or "")
        _gate_m_passed = gate_m_status in {"PASS", "PASS_STATIC_RELIABILITY", "PASS_STATE_CHANGE"}
        if registration_open(state) or target not in table.columns:
            record["fitness_reason"] = "outcome_blind_phase_a_pending_backscore"
            out["note"] = ("Synthesized and verified. Outcome association is withheld until registration closes "
                           "(outcome-blind). Register an a-priori hypothesis on this column name or screen it in discovery.")
        elif bool(state.get("enforce_gate_m_allowlist")) and not _gate_m_passed:
            record["fitness_reason"] = f"blocked_gate_m_not_passed:{gate_m_status}"
            out["note"] = (
                f"Synthesized, but outcome fitness is BLOCKED under fail-closed Gate M "
                f"(status={gate_m_status}). Only Gate-M PASS/PASS_STATIC_RELIABILITY constructs may enter clinical scoring."
            )
        else:
            time_col = str(state.get("survival_time_column") or "").strip() or None
            if time_col and time_col not in table.columns:
                time_col = None
            confs = [c for c in state.get("confounder_columns") or [] if c in table.columns and c != time_col]
            try:
                evo = feature_sandbox.evolution_fitness(
                    table[col], table, target, confs, incumbents,
                    time_col=time_col, availability=avail, reliability_icc=meta["reliability_icc"],
                )
                record["evolution"] = evo
                record["fitness_reason"] = "scored"
                out["evolution"] = evo
            except Exception as exc:  # noqa: BLE001 - never crash discovery on fitness scoring edge case
                record["fitness_reason"] = f"scoring_error:{type(exc).__name__}:{str(exc)[:100]}"
                out["fitness_reason"] = record["fitness_reason"]
            state["unscreened_features"] = int(state.get("unscreened_features") or 0) + 1
            out["note"] = ("Synthesized and scored against confounders and standard incumbents. It will be screened "
                           "in the next discovery round; evolve further via parent_column if fitness or ICC can improve.")

        # Lossless per-CSV registry prevents parallel same-turn ToolContext state overwrites
        csv_key = str(path.resolve())
        csv_reg = _SYNTHESIZED_LEDGER_BY_CSV.setdefault(csv_key, {})
        csv_reg[col] = dict(record)
        existing_now = list(state.get("synthesized_phenotypes") or [])
        by_col = {str(s.get("column")): s for s in existing_now if isinstance(s, dict) and s.get("column")}
        for k_col, k_rec in csv_reg.items():
            if k_col not in by_col:
                existing_now.append(dict(k_rec))
                by_col[k_col] = k_rec
        state["synthesized_phenotypes"] = existing_now
        state["dataset_columns"] = list(frame.columns)
        if bool(state.get("enforce_gate_m_allowlist")) and _gate_m_passed:
            allowed_now = list(state.get("allowed_clinical_features") or [])
            if col not in allowed_now:
                allowed_now.append(col)
                state["allowed_clinical_features"] = allowed_now
            receipts_now = dict(state.get("measurement_receipts") or {})
            receipts_now[col] = {
                "status": gate_m_status,
                "gate_m_mode": gate_m_mode,
                "reliability_metric": "spearman_brown",
                "split_half_sb_min": static_icc,
                "static_reliability_icc": None,
                "change_reliability_sb": change_sb,
                "null_tested": null_tested,
                "null_test_status": null_test_status,
                "max_wear_rho": round(max_wear, 4),
                "eligible_n": int(pd.to_numeric(table[col], errors="coerce").notna().sum()),
                "formula": f"synthesized:{panel_kind}:{meta['sha256'][:12]}",
                "input_sha256": meta["sha256"],
                "origin": "codas_autonomous_synthesis",
            }
            state["measurement_receipts"] = receipts_now
        state["hypothesis_provenance_ledger"] = provenance.record_provenance_entry(
            state.get("hypothesis_provenance_ledger"),
            feature=col,
            origin=provenance.ProvenanceOrigin.AI_AUTONOMOUS,
            data_access_scope=data_scope,
            formula=code,
            panel=panel_kind,
            rationale=rationale,
            prior_literature=sorted((state.get("literature_store") or {}).keys())[:20],
            parent_feature=record["parent_column"],
            generation=int(record["generation"]),
            author_agent=author_agent,
        )
        evo_log = list(state.get("feature_evolution") or [])
        evo_log.append({"column": col, "name": record["name"], "parent": record["parent_column"],
                        "generation": record["generation"], "icc": record["reliability_icc"],
                        "fitness": (record.get("evolution") or {}).get("fitness")})
        state["feature_evolution"] = evo_log
        cols = list(state.get("dataset_columns") or [])
        if col not in cols:
            state["dataset_columns"] = cols + [col]
        dossier = state.get("eda")
        if dossier:
            dossier = dict(dossier)
            feats = dict(dossier.get("features") or {})
            feats[col] = summary
            dossier["features"] = feats
            state["eda"] = mask_small_counts(dossier) if aou_mode() else dossier
        _refresh_evidence_ledger(state)
    return _json_safe(out)


def backscore_synthesized_phenotypes(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Deterministically score ``evolution_fitness`` for every Phase A synthesized phenotype once
    registration closes, ensuring 100% fitness accounting (zero unexplained ``fitness=null``)."""
    if registration_open(state):
        return []
    syn = [dict(s) for s in (state.get("synthesized_phenotypes") or [])]
    if not syn:
        return []
    path = _resolve_csv_path(state.get("csv_path"), "")
    target = str(state.get("target_column") or "")
    if path is None or not path.exists() or not target:
        return []
    table = _read_csv_cached(path)
    if target not in table.columns:
        return []
    time_col = str(state.get("survival_time_column") or "").strip() or None
    if time_col and time_col not in table.columns:
        time_col = None
    confs = [c for c in state.get("confounder_columns") or [] if c in table.columns and c != time_col]
    avail = [c for c in state.get("availability_columns") or [] if c in table.columns]

    updated = False
    scored_rows: list[dict[str, Any]] = []
    for rec in syn:
        if rec.get("evolution") and rec["evolution"].get("fitness") is not None:
            rec.setdefault("fitness_reason", "scored")
            continue
        col = str(rec.get("column") or "")
        if not col or col not in table.columns:
            rec["fitness_reason"] = "column_not_in_discovery_table"
            updated = True
            continue
        if _check_gate_m_before_clinical_tool(state, col) is not None:
            gm_st = str((rec.get("measurement_validity_gate") or {}).get("status") or "unverified")
            rec["fitness_reason"] = f"blocked_gate_m_not_passed:{gm_st}"
            updated = True
            continue
        incumbents = _select_incumbents(table, state, exclude_feature=col)
        try:
            evo = feature_sandbox.evolution_fitness(
                table[col], table, target, confs, incumbents,
                time_col=time_col, availability=avail, reliability_icc=rec.get("reliability_icc"),
            )
            rec["evolution"] = evo
            rec["fitness_reason"] = "scored" if evo.get("residual_effect") is not None else "insufficient_data_or_zero_variance"
            scored_rows.append({"column": col, "fitness": evo.get("fitness"), "residual_p": evo.get("residual_p")})
        except Exception as exc:  # noqa: BLE001
            rec["fitness_reason"] = f"scoring_error:{type(exc).__name__}:{str(exc)[:100]}"
        updated = True

    if updated:
        state["synthesized_phenotypes"] = syn
        state["feature_evolution"] = [
            {"column": s.get("column"), "name": s.get("name"), "parent": s.get("parent_column"),
             "generation": s.get("generation", 0), "icc": s.get("reliability_icc"),
             "fitness": (s.get("evolution") or {}).get("fitness"),
             "fitness_reason": s.get("fitness_reason")}
            for s in syn
        ]
    return scored_rows


def record_data_memo(memo_json: str, tool_context: ToolContext) -> dict[str, Any]:
    """Record the data-understanding memo the hypothesis designer works from. ``memo_json`` is a JSON object
    {"summary": two or three sentences on what these data can and cannot show, "claims": [{"statement": one
    finding, "fields": [the data-summary entries it rests on, as dotted paths: features.<column>.skew,
    features.<column>.missing, families.<column>, wear_dependence.<column>, missingness.<column>,
    reliability.<column>, covariates.<column>, outcome.overall.events, outcome_units], "implication": what it
    means for the design}]}. Each claim is checked against the data summary: every number in its statement
    must be a value of the cited entries, so write thresholds and percentile names in words. Claims the
    summary does not confirm are returned to be corrected and never reach the designer; calling again
    replaces the memo."""
    state = tool_context.state
    dossier = state.get("eda") or {}
    if not dossier:
        return {"error": "No data summary yet: the target must be set first."}
    try:
        memo = json.loads(memo_json)
    except (TypeError, ValueError) as exc:
        return {"error": f"memo_json is not valid JSON: {exc}"}
    if not isinstance(memo, dict) or not isinstance(memo.get("claims"), list):
        return {"error": 'memo_json must be an object {"summary": ..., "claims": [...]}.'}
    audit = eda.audit_memo(dossier, memo)
    audit["revisions"] = int((state.get("data_memo_audit") or {}).get("revisions", -1)) + 1
    state["data_memo_audit"] = audit
    state["data_memo"] = eda.memo_text(audit)
    return _json_safe({"checked": audit["checked"],
                       "to_correct": [{"statement": c["statement"], "status": c["status"], "detail": c["detail"]}
                                      for c in audit["claims"] if c["status"] in ("wrong value", "unknown field")],
                       "note": "Only the claims the data summary confirms reach the hypothesis designer."})


def record_hypothesis_review(reviews_json: str, tool_context: ToolContext) -> dict[str, Any]:
    """Record an independent referee's scores of the registered hypotheses. ``reviews_json`` is a JSON list
    with one object per registered hypothesis: {"feature", "specificity", "falsifiability", "plausibility",
    "novelty", "testability", "artefact_risk": each a whole number from 1 (poor) to 5 (excellent; for
    artefact_risk 5 means little risk), "comment": its weakest part in one sentence}. The scores are reported
    beside the objective measures of the design; they change nothing that is registered."""
    state = tool_context.state
    registered = [h["feature"] for h in state.get("a_priori_hypotheses") or []]
    if not registered:
        return {"error": "No hypothesis is registered, so there is nothing to review."}
    try:
        items = json.loads(reviews_json)
    except (TypeError, ValueError) as exc:
        return {"error": f"reviews_json is not valid JSON: {exc}"}
    reviews, problems = design.review_scores(items, registered)
    if problems:
        return {"error": "; ".join(problems)}
    state["hypothesis_review"] = reviews
    return {"recorded": len(reviews)}


# --- analysis tools: deeper, deterministic analyses an agent chooses (codas.core.analyses) ---------

_MAX_ANALYSIS_FEATURES = 12


def _sig(obj: Any, digits: int = 4) -> Any:
    """Round every float to ``digits`` significant digits (p-values keep their magnitude)."""
    if isinstance(obj, float):
        return float(f"{obj:.{digits}g}") if math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {k: _sig(v, digits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sig(v, digits) for v in obj]
    return obj


class _Refused(ValueError):
    pass


def _analysis_setup(
    tool_context: ToolContext,
    *,
    allow_extra_cols: set[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The shared dataset and design: target, follow-up time, confounders, what is blocked, and how the
    candidates and proposals are defined."""
    state = tool_context.state
    path = _resolve_csv_path(state.get("csv_path"), "")
    target = str(state.get("target_column") or "").strip()
    if path is None or not target:
        raise _Refused("No dataset or target in memory yet; the Scout sets them first.")
    frame = _read_csv_cached(path)
    frame = _filter_frame_for_gate_m(frame, state, allow_extra_cols=allow_extra_cols)
    time = str(state.get("survival_time_column") or "").strip() or None
    if time and time not in frame.columns:
        raise _Refused(
            f"Configured survival_time_column {time!r} is not in dataset columns; refusing silent timeless fallback."
        )
    competing = str(state.get("competing_event_column") or "").strip() or None
    if competing and competing not in frame.columns:
        raise _Refused(
            f"Configured competing_event_column {competing!r} is not in dataset columns; refusing silent fallback."
        )
    excluded = set(state.get("excluded_columns") or [])
    neg_ctrls = set(state.get("negative_control_columns") or []) | {c for c in frame.columns if str(c).startswith("neg_ctrl_")}
    design = {
        "target": target, "time": time, "competing": competing,
        "imputations": int(state.get("covariate_imputations") or 0),
        "confounders": [c for c in state.get("confounder_columns") or [] if c in frame.columns and c not in (time, competing)],
        "excluded": excluded,
        "blocked_features": {"participant_id", "person_id", "person_index", "row", target, *excluded, *neg_ctrls,
                             *(state.get("context_columns") or []),
                             *(state.get("confounder_columns") or []), *([time] if time else []),
                             *([competing] if competing else [])},
        "definitions": {**{c.get("feature"): {"components": list(c.get("components") or [])}
                           for c in (state.get("latest_report") or {}).get("candidates") or []},
                        **{p.get("name"): {"op": p.get("op"), "a": p.get("a"), "b": p.get("b")}
                           for p in state.get("proposed_features") or []},
                        **{s.get("column"): {"synthesized": s}
                           for s in state.get("synthesized_phenotypes") or [] if s.get("column")}},
        "candidates": [
            c.get("feature") for c in (state.get("latest_report") or {}).get("candidates") or []
            if c.get("verdict") in {"validated", "conditional"}
            and (not _gate_m_allowlist_active(state) or c.get("feature") in _verified_allowed_features(state))
        ],
        "state": state,
    }
    return frame, design


def _resolve_feature_alias(name: str, frame: pd.DataFrame, state: Any, definitions: dict[str, Any]) -> str:
    """Resolve an unambiguous short feature/phenotype name (e.g. ``cardiac_slope`` or ``syn_cardiac_slope``)
    to its full materialized column name (e.g. ``syn_cardiac_slope_7f3a1b9c`` or ``phen_...``) so agents do
    not fail with ``Unknown feature`` when omitting the 8-hex code SHA suffix."""
    clean = str(name or "").strip()
    if not clean or clean in frame.columns or clean in definitions:
        return clean
    matches: list[str] = []
    for rec in (state.get("synthesized_phenotypes") or []):
        col = str(rec.get("column") or "")
        rname = str(rec.get("name") or "")
        if not col:
            continue
        if rname == clean or col == clean or (clean.startswith("syn_") and col.startswith(clean + "_")) or col.startswith(f"syn_{clean}_"):
            if col not in matches:
                matches.append(col)
    for rec in (state.get("defined_phenotypes") or []):
        col = str(rec.get("column") or "")
        rname = str(rec.get("name") or "")
        if col and (rname == clean or col == clean):
            if col not in matches:
                matches.append(col)
    for rec in (state.get("proposed_features") or []):
        pcol = str(rec.get("name") or "")
        if pcol and pcol == clean and pcol not in matches:
            matches.append(pcol)
    return matches[0] if len(matches) == 1 else clean


def _with_features(frame: pd.DataFrame, design: dict[str, Any], names: list[str], state: Any = None) -> pd.DataFrame:
    from codas.core.analyses import rebuild_feature

    if not names:
        raise _Refused("Name at least one feature (a column, a proposed feature, or a candidate from the round).")
    eff_state = state if state is not None else design.get("state")
    out = frame.copy()
    for raw_name in names[:_MAX_ANALYSIS_FEATURES]:
        name = _resolve_feature_alias(raw_name, frame, eff_state or {}, design["definitions"]) if eff_state is not None else raw_name
        if name in design["blocked_features"]:
            raise _Refused(f"{name} is the target, the follow-up time, an excluded column, or an adjustment-only "
                           "column, so it cannot be analysed as a candidate feature.")
        series = rebuild_feature(frame, name, design["definitions"].get(name))
        if series is None:
            raise _Refused(f"Unknown feature {raw_name!r}: not a column, a proposed feature, or a candidate of the latest round.")
        out[name] = series
        if raw_name != name and raw_name not in out.columns:
            out[raw_name] = series
    return out


def _covariate(frame: pd.DataFrame, design: dict[str, Any], name: str) -> str:
    if name not in frame.columns or name in design["excluded"] or name in {design["target"], design["time"]}:
        raise _Refused(f"{name!r} is not an available covariate (it is missing, excluded, the target or the follow-up time).")
    return name


_ANALYSIS_SEQ = 0


def _next_analysis_id(prev: list[dict[str, Any]]) -> str:
    """Mint a run-wide unique monotonic ANL-NNNN identifier across concurrent parallel branches."""
    global _ANALYSIS_SEQ
    max_seen = 0
    for rec in prev:
        if not isinstance(rec, dict):
            continue
        aid = str(rec.get("analysis_id") or (rec.get("result") or {}).get("analysis_id") or "")
        if aid.startswith("ANL-") and aid[4:].isdigit():
            max_seen = max(max_seen, int(aid[4:]))
    _ANALYSIS_SEQ = max(_ANALYSIS_SEQ, max_seen) + 1
    return f"ANL-{_ANALYSIS_SEQ:04d}"


def verify_evidence_id_integrity(analyses: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit analyses for duplicate ANL-NNNN IDs pointing to distinct (tool, result_sha256) payloads."""
    by_id: dict[str, set[tuple[str, str, str]]] = {}
    total = 0
    for rec in analyses or []:
        if not isinstance(rec, dict):
            continue
        res = rec.get("result") if isinstance(rec.get("result"), dict) else {}
        aid = str(rec.get("analysis_id") or res.get("analysis_id") or "").strip()
        if not aid:
            continue
        total += 1
        tool_name = str(rec.get("tool") or "")
        feat = str((rec.get("args") or {}).get("feature") or res.get("feature") or "")
        sha = str(rec.get("result_sha256") or res.get("result_sha256") or "")
        by_id.setdefault(aid, set()).add((tool_name, feat, sha))
    collisions = [
        {"analysis_id": aid, "variants": [{"tool": t, "feature": f, "result_sha256": s} for (t, f, s) in sorted(sigs)]}
        for aid, sigs in sorted(by_id.items())
        if len(sigs) > 1
    ]
    return {
        "ok": len(collisions) == 0,
        "total_with_id": total,
        "unique_ids": len(by_id),
        "collision_count": len(collisions),
        "collisions": collisions[:25],
    }


def _gate_m_receipt_for_feature(state: dict[str, Any], feature: str) -> dict[str, Any]:
    """Return Gate M measurement validity receipt for ANY feature (raw OR synthesized).

    Checks ``state['measurement_receipts'][feature]`` first, then ``synthesized_phenotypes`` for
    synthesized features. Never returns None for candidate features so raw features like
    ``sleep_rate_rem_light_std`` cannot bypass Gate M."""
    feat = str(feature or "").strip()
    receipts = state.get("measurement_receipts") if isinstance(state.get("measurement_receipts"), dict) else {}
    if feat in receipts and isinstance(receipts[feat], dict):
        return receipts[feat]
    if feat.startswith(("syn_", "phen_", "dsl_")):
        for s in (state.get("synthesized_phenotypes") or []):
            if isinstance(s, dict) and s.get("column") == feat:
                gm = s.get("measurement_validity_gate")
                return gm if isinstance(gm, dict) else {"status": "MISSING_RECEIPT"}
    return {"status": "MISSING_RECEIPT"}


def _gate_m_allowlist_active(state: dict[str, Any]) -> bool:
    allowlist = state.get("allowed_clinical_features")
    return bool(state.get("enforce_gate_m_allowlist") or (isinstance(allowlist, (list, set, tuple)) and len(allowlist) > 0))


def _verified_allowed_features(state: dict[str, Any]) -> set[str]:
    allowed_raw = set(state.get("allowed_clinical_features") or [])
    out: set[str] = set()
    for f in allowed_raw:
        gm = _gate_m_receipt_for_feature(state, str(f))
        if str(gm.get("status") or "") in {"PASS", "PASS_STATIC_RELIABILITY", "PASS_STATE_CHANGE"}:
            out.add(str(f))
    return out


def _filter_frame_for_gate_m(
    frame: pd.DataFrame,
    state: dict[str, Any],
    *,
    allow_extra_cols: set[str] | None = None,
) -> pd.DataFrame:
    """Physically drop disallowed candidate columns and post-anchor negative-control columns from outcome-bearing
    frames when Gate M allowlist is active (unless specifically authorized via ``allow_extra_cols`` for dedicated
    specificity/pharmacology audits)."""
    extra = {str(c).strip() for c in (allow_extra_cols or set()) if str(c).strip()}
    neg_ctrls = {str(c).strip() for c in (state.get("negative_control_columns") or []) if str(c).strip()} | {
        c for c in frame.columns if str(c).startswith("neg_ctrl_")
    }
    if not _gate_m_allowlist_active(state):
        # Even without Gate M allowlist, strip post-anchor negative-control columns from general analytical frames
        drop_nc = [c for c in frame.columns if c in neg_ctrls and c not in extra]
        return frame.drop(columns=drop_nc).copy() if drop_nc else frame
    allowed = _verified_allowed_features(state)
    keep = {
        str(state.get(k) or "").strip()
        for k in ("target_column", "survival_time_column", "time_column", "competing_event_column", "participant_id_column")
    }
    keep.discard("")
    for key in ("confounder_columns", "context_columns", "availability_columns"):
        keep |= {str(c).strip() for c in (state.get(key) or []) if str(c).strip()}
    keep |= allowed
    keep -= (neg_ctrls - extra)
    keep |= extra
    cols = [c for c in frame.columns if c in keep]
    return frame[cols].copy()


def _check_gate_m_before_clinical_tool(state: dict[str, Any], feature: str) -> str | None:
    """Block clinical evaluation BEFORE outcome computation when Gate M allowlist enforcement is active
    and the candidate (raw OR synthesized) lacks a passing pre-outcome measurement receipt."""
    feat = str(feature or "").strip()
    if not feat:
        return None
    gm = _gate_m_receipt_for_feature(state, feat)
    gm_st = str(gm.get("status") or "MISSING_RECEIPT")
    if gm_st == "FAIL_MEASUREMENT_VALIDITY":
        return f"Gate M BLOCKED before outcome computation: {feat!r} failed measurement validity ({gm})."
    allowlist = state.get("allowed_clinical_features")
    if state.get("enforce_gate_m_allowlist") or (isinstance(allowlist, (list, set, tuple)) and len(allowlist) > 0):
        allowed_set = set(allowlist or [])
        if feat not in allowed_set or gm_st not in {"PASS", "PASS_STATIC_RELIABILITY", "PASS_STATE_CHANGE"}:
            return (
                f"Gate M BLOCKED before outcome computation: {feat!r} is not in allowed_clinical_features "
                f"with a passing pre-outcome measurement receipt (gate_m_status={gm_st!r}). "
                "Classify as EXPLORATORY_ONLY until repeatability & conditional-noise checks pass."
            )
    return None


def _record(tool_context: ToolContext, tool: str, args: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    import hashlib

    result = _json_safe(_sig(result))
    feat_arg = str((args or {}).get("feature") or (result.get("feature") if isinstance(result, dict) else "") or "").strip()
    if isinstance(result, dict) and feat_arg:
        gm = _gate_m_receipt_for_feature(tool_context.state, feat_arg)
        gm_st = str(gm.get("status") or "MISSING_RECEIPT")
        passed_gm = gm_st in {"PASS", "PASS_STATIC_RELIABILITY", "PASS_STATE_CHANGE"}
        result = {
            **result,
            "gate_m_status": gm_st,
            "gate_m_passed": passed_gm,
            **({"evidence_scope": "EXPLORATORY_ONLY_UNVERIFIED_MEASUREMENT"} if not passed_gm else {}),
        }
    res_sha = hashlib.sha256(json.dumps(result, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
    with _LOCK:
        prev = list(tool_context.state.get("analyses") or [])
        anl_id = _next_analysis_id(prev)
        if isinstance(result, dict):
            result = {**result, "analysis_id": anl_id, "result_sha256": res_sha}
        tool_context.state["analyses"] = prev + [
            {"analysis_id": anl_id, "result_sha256": res_sha, "tool": tool, "args": args, "result": result,
             "round": max(len(tool_context.state.get("rounds") or []) - 1, 0),
             "confounders": list(tool_context.state.get("confounder_columns") or [])}]
        tool_context.state["analyses_counts"] = analyses_counts(tool_context.state["analyses"])
        digest = analyses_digest(tool_context.state["analyses"])
        tool_context.state["analyses_digest"] = mask_small_counts_in_text(digest) if aou_mode() else digest
        _refresh_evidence_ledger(tool_context.state)
    return result


def _earlier(state: Any, tool: str, args: dict[str, Any]) -> dict[str, Any] | None:
    """The recorded result of the same analysis (tool, arguments and confounders) in this outcome, if any."""
    key = {"tool": tool, "args": args, "confounders": sorted(state.get("confounder_columns") or [])}
    for record in reversed(list(state.get("analyses") or [])):
        if {"tool": record.get("tool"), "args": record.get("args"),
                "confounders": sorted(record.get("confounders") or [])} == key:
            return record.get("result")
    return None


def _extract_candidate_features_from_args(args: dict[str, Any]) -> list[str]:
    """Extract all candidate feature names from single- or multi-feature clinical tool arguments."""
    feats: list[str] = []
    if not isinstance(args, dict):
        return feats
    for key in ("feature", "feature_a", "feature_b", "column"):
        v = str(args.get(key) or "").strip()
        if v and v not in feats:
            feats.append(v)
    for key in ("features", "columns"):
        raw = args.get(key)
        if isinstance(raw, str):
            for tok in raw.split(","):
                t = tok.strip()
                if t and t not in feats:
                    feats.append(t)
        elif isinstance(raw, (list, tuple, set)):
            for tok in raw:
                t = str(tok or "").strip()
                if t and t not in feats:
                    feats.append(t)
    return feats


def _run_analysis(
    tool_context: ToolContext,
    tool: str,
    args: dict[str, Any],
    body: Any,
    *,
    allow_extra_cols: set[str] | None = None,
) -> dict[str, Any]:
    for feat_arg in _extract_candidate_features_from_args(args):
        gm_block = _check_gate_m_before_clinical_tool(tool_context.state, feat_arg)
        if gm_block:
            return {
                "error": gm_block,
                "status": "BLOCKED_GATE_M",
                "blocked_feature": feat_arg,
                "evidence_scope": "EXPLORATORY_ONLY_UNVERIFIED_MEASUREMENT",
            }
    earlier = None if tool == "multiomics_triangulation" else _earlier(tool_context.state, tool, args)
    if earlier is not None:  # identical analysis: return it rather than spend minutes recomputing it
        return {**earlier, "note": "Already run in this analysis with the same arguments and confounders; this is "
                                   "that result. Run something new instead of repeating it."}
    try:
        frame, design = _analysis_setup(tool_context, allow_extra_cols=allow_extra_cols)
        return _record(tool_context, tool, args, body(frame, design))
    except _Refused as exc:
        return {"error": str(exc)}
    except Exception as exc:  # noqa: BLE001 - an analysis failure is reported to the agent, never fatal
        return {"error": f"{tool} failed: {type(exc).__name__}: {exc}"}


def run_survival_screen(tool_context: ToolContext, features_csv: str = "") -> dict[str, Any]:
    """Time-to-event screen: each feature's Cox hazard ratio per SD, adjusted for the declared confounders
    (missing confounder values imputed), with BH q-values across the listed features. Use it for an
    incident outcome to rank candidates the way the sealed holdout will test them (the discovery round
    treats the event as binary and ignores follow-up time). Defaults to the latest round's candidates."""
    def body(frame, design):
        if not design["time"]:
            return {
                "status": "BLOCKED",
                "evidence_grade": "BLOCKED",
                "reason": "This outcome has no survival follow-up time column; use partial correlation / OLS / repeated-measures panel decomposition instead.",
            }
        names = _split_csv(features_csv) or design["candidates"]
        data = _with_features(frame, design, names)
        from codas.core.analyses import survival_screen

        rows = survival_screen(data, names[:_MAX_ANALYSIS_FEATURES], design["target"], design["time"],
                               design["confounders"], design["imputations"])
        return {"adjusted_for": design["confounders"], "results": rows}
    return _run_analysis(tool_context, "survival_screen", {"features": features_csv}, body)


def run_subgroup_analysis(feature: str, by: str, tool_context: ToolContext) -> dict[str, Any]:
    """The feature's association within each level of ``by`` (tertiles when it is continuous, e.g. age),
    adjusted for the other confounders, with Cochran's Q and I^2 for heterogeneity. Use it to test
    whether an effect is specific to a group (sex, age band, a comorbidity) or consistent across them."""
    def body(frame, design):
        data = _with_features(frame, design, [feature.strip()])
        from codas.core.analyses import subgroup_analysis

        return subgroup_analysis(data, feature.strip(), design["target"], _covariate(frame, design, by.strip()),
                                 design["confounders"], design["time"], design["imputations"])
    return _run_analysis(tool_context, "subgroup_analysis", {"feature": feature, "by": by}, body)


def run_multivariable_model(tool_context: ToolContext, features_csv: str = "", covariates_csv: str = "") -> dict[str, Any]:
    """Fit the features jointly with covariates (OLS, logistic or Cox, by outcome type): each feature's
    independent effect given the others, and the cross-validated incremental value over a model of the
    covariates alone (delta R^2, AUC or C-index with a bootstrap CI) — what the wearable features add
    beyond what is already known. Defaults: the latest round's candidates and the declared confounders."""
    def body(frame, design):
        names = _split_csv(features_csv) or design["candidates"]
        data = _with_features(frame, design, names)
        covariates = ([_covariate(frame, design, c) for c in _split_csv(covariates_csv)] if covariates_csv.strip()
                      else design["confounders"])
        from codas.core.analyses import multivariable_model

        return multivariable_model(data, names[:_MAX_ANALYSIS_FEATURES], design["target"], covariates,
                                   design["time"], design["imputations"])
    return _run_analysis(tool_context, "multivariable_model", {"features": features_csv, "covariates": covariates_csv},
                         body)


def run_nonlinear_model(tool_context: ToolContext, features_csv: str = "") -> dict[str, Any]:
    """Gradient boosting against the linear model on the features plus the declared confounders (held-out
    R^2 or AUC), held-out permutation importance, and the shape of each feature's partial dependence
    (increasing, decreasing, U-shaped, inverted U, non-monotone, flat). Use it when an association may
    be non-linear or a threshold, or to see which features carry the prediction."""
    def body(frame, design):
        names = _split_csv(features_csv) or design["candidates"]
        data = _with_features(frame, design, names)
        from codas.core.analyses import nonlinear_model

        out = nonlinear_model(data, names[:_MAX_ANALYSIS_FEATURES], design["target"], design["confounders"],
                              time=design["time"])
        out["note"] = ("time to event: held-out cross-validated Harrell's C-index (IPCW gradient boosting vs penalised Cox)"
                       if design["time"] else "held-out cross-validated comparison")
        return out
    return _run_analysis(tool_context, "nonlinear_model", {"features": features_csv}, body)


def run_dose_response(feature: str, tool_context: ToolContext) -> dict[str, Any]:
    """Dose-response of one feature: a restricted cubic spline adjusted for the declared confounders, a test
    of non-linearity, and the effect at the 10th-90th percentiles against the median (mean difference,
    odds ratio or hazard ratio). Use it to tell a linear gradient from a threshold or a plateau."""
    def body(frame, design):
        data = _with_features(frame, design, [feature.strip()])
        from codas.core.analyses import spline_dose_response

        return spline_dose_response(data, feature.strip(), design["target"], design["confounders"], design["time"],
                                    design["imputations"])
    return _run_analysis(tool_context, "dose_response", {"feature": feature}, body)


def run_mixed_model(feature: str, tool_context: ToolContext) -> dict[str, Any]:
    """Within-person analysis on the repeated-measures panel (when the task provides one): every later
    measurement of the outcome paired with the wearable summary of the period before it. A linear mixed
    model with a random intercept per person splits the feature's effect into a within-person part (a
    person compared with themselves: stable differences between people such as adherence, body size or
    socioeconomic position cannot produce it) and a between-person part. A feature that only tracks a
    stable trait shows a between-person effect and a within-person effect near zero."""
    def body(frame, design):
        import numpy as np

        name = _resolve_feature_alias(feature.strip(), frame, tool_context.state, design["definitions"])
        path = str(tool_context.state.get("panel_csv_path") or "")
        if not path or not Path(path).exists():
            return {
                "feature": name,
                "status": "BLOCKED",
                "evidence_grade": "BLOCKED",
                "reason": "No repeated-measures panel is available for this outcome.",
            }
        panel = read_csv_dataset(Path(path))
        if name in design["blocked_features"]:
            raise _Refused(f"{name} is the target or an adjustment-only column, not a candidate feature.")
        from codas.core.analyses import rebuild_feature
        from codas.core.mixed import mixed_model

        series = rebuild_feature(panel, name, design["definitions"].get(name))
        if series is None:
            avail_p = [c for c in panel.columns if c not in ("person_index", "days_from_start", design["target"])][:25]
            return {
                "feature": name,
                "status": "BLOCKED",
                "evidence_grade": "BLOCKED",
                "reason": (
                    f"{name} depends on intraday or daily sequence stores not materialized in the 90-day period "
                    "panel.csv; within-person tracking is BLOCKED for this feature (do not retry; use panel='period' "
                    "constructs or period summary columns for longitudinal decomposition)."
                ),
                "panel_available_columns": avail_p,
            }
        panel = panel.assign(**{name: series})
        return mixed_model(panel, name, design["target"], [c for c in ("age", "days_from_start") if c in panel.columns])
    return _run_analysis(tool_context, "mixed_model", {"feature": feature.strip()}, body)


def run_within_between_decomposition(feature: str, tool_context: ToolContext) -> dict[str, Any]:
    """Personal Longitudinal Health-Tracking Decomposition on the repeated-measures panel (when available):
    decomposes ``feature -> target`` into standardized within-person change tracking (``within_std_beta``,
    ``within`` per-SD slope, ``tracks_individual_change``) versus between-person chronic trait differences
    (``between_std_beta``, ``between`` per-SD slope), plus longitudinal ``exposure_icc``,
    ``raw_within_to_between_slope_ratio``, ``common_unit_slope_diff`` (D = beta_W_raw - beta_B_raw),
    Griliches-Hausman reliability-deattenuated slopes, and ``tracking_regime`` (``WITHIN_AND_BETWEEN_TRACKER``,
    ``PURE_WITHIN_PERSON_SENSOR``, ``STABLE_TRAIT_BETWEEN_ONLY``). Supports standard features, ``propose_feature``
    ratios, AND ``synthesize_phenotype(..., panel='period')`` longitudinal constructs."""
    def body(frame, design):
        import numpy as np

        name = _resolve_feature_alias(feature.strip(), frame, tool_context.state, design["definitions"])
        path = str(tool_context.state.get("panel_csv_path") or "")
        if not path or not Path(path).exists():
            return {
                "feature": name,
                "status": "BLOCKED",
                "evidence_grade": "BLOCKED",
                "reason": "No repeated-measures panel is available for this outcome.",
            }
        panel = read_csv_dataset(Path(path))
        if name in design["blocked_features"]:
            raise _Refused(f"{name} is the target or an adjustment-only column, not a candidate feature.")
        from codas.core.longitudinal_engine import decompose_between_within

        qc_rel = ((tool_context.state.get("extraction_qc") or {}).get("reliability") or {}).get(name)
        win_rel = qc_rel.get("spearman_brown") if isinstance(qc_rel, dict) else (qc_rel if isinstance(qc_rel, (int, float)) else None)
        res = decompose_between_within(
            panel, name, design["target"],
            covariates=[c for c in ("age", "days_from_start") if c in panel.columns],
            definition=design["definitions"].get(name),
            window_reliability=float(win_rel) if isinstance(win_rel, (int, float)) else None,
        )
        if "error" in res:
            err_str = str(res["error"])
            if "cannot be built" in err_str.lower() or "missing required panel" in err_str.lower():
                avail_p = [c for c in panel.columns if c not in ("person_index", "days_from_start", design["target"])][:25]
                return {
                    "feature": name,
                    "status": "BLOCKED",
                    "evidence_grade": "BLOCKED",
                    "reason": (
                        f"{name} cannot be reconstructed on the 90-day period panel.csv (intraday/day-sequence store "
                        "not present in period panel). Within-person tracking is BLOCKED; do not retry this feature."
                    ),
                    "panel_available_columns": avail_p,
                }
            if "too few people" in err_str.lower():
                return {
                    "feature": name,
                    "status": "BLOCKED",
                    "evidence_grade": "INCONCLUSIVE",
                    "reason": err_str,
                }
            raise _Refused(err_str)
        return res
    return _run_analysis(tool_context, "within_between_decomposition", {"feature": feature.strip()}, body)


def run_preclinical_transition_analysis(feature: str, tool_context: ToolContext) -> dict[str, Any]:
    """V10-C Prospective Preclinical Transition Test on the repeated-measures panel (for continuous clinical
    biomarkers such as HbA1c, glucose, blood pressure, lipids): tests whether prior within-person physiological
    deterioration (``delta_feature_prior`` across earlier -> index windows) predicts FUTURE clinical biomarker
    shift (``future_target_change``) beyond strong linear AND nonlinear GBDT M1 baselines (clinical covariates +
    index lab + habitual step volume, intensity, sleep, resting HR, and prior lab trend), including within the
    habitually stable-activity subgroup."""
    def body(frame, design):
        import numpy as np

        name = _resolve_feature_alias(feature.strip(), frame, tool_context.state, design["definitions"])
        path = str(tool_context.state.get("panel_csv_path") or "")
        if not path or not Path(path).exists():
            return {
                "feature": name,
                "status": "BLOCKED",
                "evidence_grade": "BLOCKED",
                "reason": "No repeated-measures panel is available for preclinical transition testing on this outcome.",
            }
        panel = read_csv_dataset(Path(path))
        if name in design["blocked_features"]:
            raise _Refused(f"{name} is the target or an adjustment-only column, not a candidate feature.")
        from codas.core.analyses import rebuild_feature
        from codas.core.transition_engine import evaluate_preclinical_transition

        if name not in panel.columns:
            ser = rebuild_feature(panel, name, design["definitions"].get(name))
            if ser is None:
                return {
                    "feature": name,
                    "status": "BLOCKED",
                    "evidence_grade": "BLOCKED",
                    "reason": f"{name} cannot be reconstructed on the 90-day period panel.csv for preclinical transition testing.",
                }
            panel = panel.assign(**{name: ser})
        return evaluate_preclinical_transition(panel, feature=name, target=design["target"])
    return _run_analysis(tool_context, "preclinical_transition", {"feature": feature.strip()}, body)


def run_incumbent_benchmark(feature: str, tool_context: ToolContext, incumbents_csv: str = "") -> dict[str, Any]:
    """TRIPOD+AI 3-tier clinical-utility benchmark on the discovery share: compares out-of-fold discrimination
    (Harrell's C-index / AUROC / R^2 with bootstrap 95% CI), calibration (Brier, intercept, slope), Decision Curve
    Analysis (DCA net benefit across risk thresholds), and category-free NRI/IDI across M0 (clinical covariates),
    M1 (clinical + standard incumbent features), and M2 (M1 + candidate). Use this to verify whether a candidate
    adds genuine incremental value over established baseline markers rather than redoing them."""
    def body(frame, design):
        name = feature.strip()
        data = _with_features(frame, design, [name])
        inc_req = _split_csv(incumbents_csv)
        if inc_req:
            inc = [c for c in inc_req if c in data.columns and c not in design["blocked_features"] and c != name]
        else:
            inc = _select_incumbents(data, tool_context.state, exclude_feature=name)
        return clinical_eval.incumbent_benchmark(
            data, name, design["target"],
            clinical_covariates=design["confounders"],
            incumbents=inc,
            time=design["time"],
        )
    return _run_analysis(tool_context, "incumbent_benchmark", {"feature": feature.strip(), "incumbents": incumbents_csv}, body)


def run_sensitivity_battery(feature: str, tool_context: ToolContext) -> dict[str, Any]:
    """Epidemiological robustness battery on the discovery share: computes E-value (point + 95% CI bound for
    unmeasured confounding), 180-day and 365-day survival landmark lag sensitivity (reverse-causation stress test),
    wear-adherence adjustment attenuation, scale/outlier robustness (winsorized 1-99% + rank-inverse-normal),
    and consistency across clinical/utilization strata (effects only, small-cell safe)."""
    def body(frame, design):
        name = feature.strip()
        data = _with_features(frame, design, [name])
        avail = [c for c in tool_context.state.get("availability_columns") or [] if c in data.columns]
        strata = [c for c in dict.fromkeys([*(tool_context.state.get("context_columns") or []), *design["confounders"]])
                  if c in data.columns and c not in avail and c not in (design["target"], design["time"], name)]
        return clinical_eval.sensitivity_battery(
            data, name, design["target"],
            confounders=design["confounders"],
            time=design["time"],
            availability=avail,
            strata_cols=strata[:6],
        )
    return _run_analysis(tool_context, "sensitivity_battery", {"feature": feature.strip()}, body)


def run_trajectory_analysis(feature: str, tool_context: ToolContext) -> dict[str, Any]:
    """Longitudinal pre-diagnostic trajectory and 6-month lagged time-varying Cox analysis on the discovery
    share's monthly block store (when available). Accepts either a cohort baseline column (e.g. ``act_steps_mean``)
    or a raw monthly block column (e.g. ``act_steps``). Separates early/persistent risk factors (diverging years
    before diagnosis) from late prodromal reverse-causation signals (diverging only immediately prior to diagnosis)."""
    def body(frame, design):
        name = feature.strip()
        mpath = str(tool_context.state.get("months_csv_path") or "").strip()
        if not mpath or not Path(mpath).exists():
            return {
                "feature": name,
                "status": "BLOCKED",
                "evidence_grade": "BLOCKED",
                "reason": "No discovery-share monthly trajectory table is available for this outcome.",
            }
        if not design["time"]:
            return {
                "feature": name,
                "status": "BLOCKED",
                "evidence_grade": "BLOCKED",
                "reason": (
                    "run_trajectory_analysis applies only to time-to-event survival outcomes; for continuous "
                    "repeated-measure biomarkers (e.g. glucose, HbA1c, DBP, lipids), use run_within_between_decomposition "
                    "instead (do not retry run_trajectory_analysis)."
                ),
            }
        months = read_csv_dataset(Path(mpath))
        avail_mcols = [c for c in months.columns if c not in ("row", "block", "days")]
        if name in avail_mcols:
            # Raw monthly block column passed directly — scale using corresponding baseline *_mean if present.
            baseline_col = f"{name}_mean" if f"{name}_mean" in frame.columns else None
            data = frame
            feat_arg = baseline_col or name
        else:
            data = _with_features(frame, design, [name])
            feat_arg = name
        return clinical_eval.discovery_trajectory(
            data, months, feat_arg, design["target"], design["time"],
            block_days=int(tool_context.state.get("month_block_days") or 30),
            lag_days=int(tool_context.state.get("cohort_lag_days") or 90),
            min_cases=SMALL_CELL_MAX if aou_mode() else 5,
            confounders=design["confounders"],
        )
    return _run_analysis(tool_context, "trajectory_analysis", {"feature": feature.strip()}, body)


def run_ph_diagnostics(feature: str, tool_context: ToolContext) -> dict[str, Any]:
    """Proportional Hazards (PH) assumption diagnostics for a time-to-event outcome: tests Schoenfeld residual
    correlation with event time (linear and log-time) and splits follow-up at the median event time to compare
    early vs late Cox hazard ratios. Essential for detecting time-varying hazards and reverse causation."""
    def body(frame, design):
        name = feature.strip()
        if not design["time"]:
            return {
                "feature": name,
                "status": "BLOCKED",
                "evidence_grade": "BLOCKED",
                "reason": "Proportional hazards diagnostics apply only to time-to-event survival outcomes.",
            }
        data = _with_features(frame, design, [name])
        return clinical_eval.ph_diagnostics(data, name, design["target"], design["time"], design["confounders"])
    return _run_analysis(tool_context, "ph_diagnostics", {"feature": feature.strip()}, body)


def run_missingness_audit(feature: str, tool_context: ToolContext) -> dict[str, Any]:
    """Informative-missingness / MNAR sensitivity audit: tests whether covariate missingness itself predicts the
    outcome and compares complete-case vs missingness-indicator adjusted effects for ``feature``."""
    def body(frame, design):
        name = feature.strip()
        data = _with_features(frame, design, [name])
        confs = list(dict.fromkeys([*design["confounders"], *(tool_context.state.get("context_columns") or [])]))
        avail = set(tool_context.state.get("availability_columns") or [])
        confs = [c for c in confs if c in data.columns and c not in avail
                 and c not in (design["target"], design["time"], design.get("competing"), name)]
        return clinical_eval.missingness_audit(data, name, design["target"], confs, time=design["time"])
    return _run_analysis(tool_context, "missingness_audit", {"feature": feature.strip()}, body)


def run_equity_audit(feature: str, tool_context: ToolContext) -> dict[str, Any]:
    """TRIPOD+AI demographic equity & subgroup calibration/discrimination audit: evaluates subgroup effect
    consistency, discrimination gap (C-index/AUC/R^2), and Brier calibration across available demographic and
    utilization strata (strictly small-cell safe, omitting raw subgroup counts)."""
    def body(frame, design):
        name = feature.strip()
        data = _with_features(frame, design, [name])
        avail = set(tool_context.state.get("availability_columns") or [])
        strata = [c for c in dict.fromkeys([*design["confounders"], *(tool_context.state.get("context_columns") or [])])
                  if c in data.columns and c not in avail
                  and c not in (design["target"], design["time"], design.get("competing"), name)]
        return clinical_eval.equity_audit(data, name, design["target"], design["confounders"], strata[:5],
                                          time=design["time"])
    return _run_analysis(tool_context, "equity_audit", {"feature": feature.strip()}, body)


def run_competing_risk_analysis(feature: str, tool_context: ToolContext,
                                competing_column: str = "") -> dict[str, Any]:
    """Fine-Gray IPCW subdistribution hazard ratio (sHR) and Aalen-Johansen Cumulative Incidence Function
    (CIF) compared directly against cause-specific Cox HR when a competing event (e.g., all-cause mortality)
    is present. Flags competing-risk bias if Fine-Gray sHR diverges materially from cause-specific HR."""
    def body(frame, design):
        name = feature.strip()
        if not design["time"]:
            return {
                "feature": name,
                "status": "BLOCKED",
                "evidence_grade": "BLOCKED",
                "reason": "Competing-risk analysis applies only to time-to-event survival outcomes.",
            }
        comp_col = competing_column.strip() or design.get("competing") or ""
        if not comp_col or comp_col not in frame.columns:
            return {
                "feature": name,
                "status": "BLOCKED",
                "evidence_grade": "BLOCKED",
                "reason": "No competing-event column (e.g., competing_death) is present in this dataset.",
            }
        data = _with_features(frame, design, [name])
        return clinical_eval.competing_risk_analysis(
            data, name, design["target"], design["time"], competing_col=comp_col,
            confounders=design["confounders"],
        )
    return _run_analysis(tool_context, "competing_risk",
                         {"feature": feature.strip(), "competing_column": competing_column.strip()}, body)


def run_discovery_stability_audit(feature: str, tool_context: ToolContext) -> dict[str, Any]:
    """Discovery-split participant subsampling stability audit (24 resamples, zero holdout access).

    Measures sign consistency across 80% participant subsamples, subsample 95% interval, and optimism
    shrinkage ratio to catch fragile/outlier-driven associations that flip sign on independent holdout."""
    from codas.core import stability as stability_mod

    def body(frame, design):
        import numpy as np

        name = _resolve_feature_alias(feature.strip(), frame, tool_context.state, design["definitions"])
        data = _with_features(frame, design, [name], tool_context.state)
        res = stability_mod.assess_stability(
            data, name, design["target"], design["confounders"],
            time_col=design["time"], n_resamples=24,
        )
        with _LOCK:
            audits = dict(tool_context.state.get("stability_audits") or {})
            audits[name] = res
            tool_context.state["stability_audits"] = audits
        return res
    return _run_analysis(tool_context, "stability_audit", {"feature": feature.strip()}, body)


def run_interaction_and_synergy_test(feature_a: str, feature_b: str, tool_context: ToolContext) -> dict[str, Any]:
    """Test multiplicative interaction (feature_a x feature_b), additive synergy (RERI with 95% CI
    for survival/binary outcomes), and 2x2 high/low quadrant risk breakdown, adjusted for all declared
    confounders (with automatic AoU small-cell masking). Ideal for dual-hit / compensated-deterioration
    hypotheses (e.g. Cardiac Cost x Endurance, Daytime Autonomics x Nocturnal Sleep Fragility)."""
    from codas.core import analyses as anl_mod

    fa, fb = str(feature_a or "").strip(), str(feature_b or "").strip()
    def body(frame, design):
        data = _with_features(frame, design, [fa, fb])
        return anl_mod.interaction_and_synergy_test(
            data, fa, fb, design["target"],
            time_col=design["time"],
            confounders=design["confounders"],
            min_cell=(SMALL_CELL_MAX + 1) if aou_mode() else 5,
        )
    return _run_analysis(tool_context, "interaction_synergy_test", {"feature_a": fa, "feature_b": fb}, body)


def run_codeact_analysis(name: str, rationale: str, code: str, tool_context: ToolContext) -> dict[str, Any]:
    """CodeAct analytical sandbox (Code Mode): execute custom vectorized Python ``def analyze(df):``
    on the discovery cohort table inside an isolated subprocess to test custom statistical hypotheses
    not covered by fixed tools (e.g. multiplicative interactions, mediation/Sobel decomposition,
    piecewise landmark hazards, propensity weighting, quantile shifts, or custom contrast tests).

    Exact helper signatures (prefer ``num(df, 'col')`` for clean float64 extraction; NEVER use ``type()``):
    - ``num(df, 'col') -> 1D float64 np.ndarray`` (coerces strings/missing to NaN cleanly!)
    - ``safe_spearman(x, y) -> (rho, p, n)``  (3-tuple! Unpack as ``r, p, n = safe_spearman(x, y)``)
    - ``partial_spearman(x, y, cov_2d) -> (rho, p, n)``  (3-tuple!)
    - ``cox_ph(time, event, X_2d) -> CoxResult`` with ``.coef``, ``.se``, ``.p``, ``.hr``, ``.n``,
      ``.events``, ``.hazard_ratio(j) -> (hr, lo, hi)``.
    - ``orthogonalize_volume(target_series, *volume_series)``, ``allometric_dispersion(sd_s, mean_s)``.
    - Standard libraries: ``np``, ``pd``, ``math``, ``scipy_stats``.
    Privacy & safety invariant: return a compact dict of aggregate scalars ONLY (no DataFrames/Series;
    counts 1-20 are masked automatically in AoU mode). Every invocation is logged in ``codeact_ledger``."""
    clean_name = str(name or "custom_analysis").strip()[:80]
    sha = feature_sandbox.code_sha256(code)[:12]
    author = str(getattr(tool_context, "agent_name", "") or "agent")

    def _log_codeact(status: str, summary_or_err: str) -> None:
        with _LOCK:
            ledger = list(tool_context.state.get("codeact_ledger") or [])
            ledger.append({
                "name": clean_name, "sha256": sha, "agent": author,
                "round": len(tool_context.state.get("rounds") or []),
                "status": status, "detail": str(summary_or_err)[:200],
            })
            tool_context.state["codeact_ledger"] = ledger[-200:]

    def body(frame, design):
        gate_st = str(tool_context.state.get("hypothesis_gate_status") or "").strip()
        if tool_context.state.get("phase_b_blocked") or (gate_st and gate_st != "CLEARED"):
            raise _Refused(
                f"run_codeact_analysis blocked before outcome access: hypothesis_gate_status={gate_st or 'BLOCKED'}."
            )
        if registration_open(tool_context.state):
            raise _Refused("run_codeact_analysis inspects outcome associations and is only allowed after registration closes.")
        try:
            res = feature_sandbox.execute_analysis_code(code, frame)
        except Exception as exc:
            _log_codeact("error", f"{type(exc).__name__}: {exc}")
            raise
        _log_codeact("ok", f"keys={list(res.keys())[:8]}")
        return {
            "name": clean_name,
            "rationale": str(rationale or "").strip()[:300],
            "sha256": sha,
            "metrics": res,
        }
    return _run_analysis(tool_context, "codeact_analysis", {"name": clean_name, "sha256": sha}, body)


_MAX_ADVISOR_CALLS = int(os.getenv("CODAS_MAX_ADVISOR_CALLS", "3"))
_ADVISOR_OVERRIDE_FN: Any = None  # Injectable hook for deterministic offline unit tests


def _call_frontier_advisor(prompt: str) -> str:
    if callable(_ADVISOR_OVERRIDE_FN):
        return str(_ADVISOR_OVERRIDE_FN(prompt))
    from google import genai
    from google.genai import types
    from codas.core import model_tiers

    project = os.getenv("GOOGLE_CLOUD_PROJECT") or None
    location = os.getenv("GOOGLE_CLOUD_LOCATION") or "global"
    client = genai.Client(vertexai=True, project=project, location=location)
    resp = client.models.generate_content(
        model=model_tiers.model("frontier"),
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.15,
            thinking_config=types.ThinkingConfig(thinking_level="MEDIUM"),
        ),
    )
    return (getattr(resp, "text", None) or "").strip()


def consult_advisor(question: str, tool_context: ToolContext, context_summary: str = "") -> dict[str, Any]:
    """Anthropic/Claude-Code style Frontier Advisor consultation (read-only, zero tools, strictly budgeted).

    Call this when facing a difficult scientific or methodological fork — such as a confounder paradox,
    proportional-hazards violation, competing-risk divergence, stalled phenotype evolution, or unresolved
    critic/defender contradiction — to obtain crisp strategic guidance from the frontier reasoning model
    using ONLY masked aggregate evidence boards."""
    state = tool_context.state
    history = list(state.get("advisor_consultations") or [])
    if len(history) >= _MAX_ADVISOR_CALLS:
        return {"error": f"Advisor consultation budget ({_MAX_ADVISOR_CALLS}) exhausted for this outcome; act on prior advice."}
    q = str(question or "").strip()
    if len(q) < 10:
        return {"error": "Provide a concrete scientific/methodological question (at least 10 characters)."}
    caller = str(getattr(tool_context, "agent_name", "") or "worker")
    prompt = (
        "You are the Frontier Scientific Advisor (Nature Medicine / NEJM AI methodological referee level) "
        "for an autonomous biomedical discovery team. Give concise, concrete, falsifiable next-step advice "
        "(3-5 numbered bullets, <=220 words). NEVER fabricate statistics or citations; base guidance strictly "
        "on the masked aggregate boards below.\n\n"
        f"Caller: {caller}\n"
        f"Question: {q}\n"
        f"Worker Context: {str(context_summary or '')[:600]}\n\n"
        f"Evidence Board:\n{str(state.get('evidence_board') or '(none)')[:2200]}\n\n"
        f"Hypothesis Board:\n{str(state.get('hypothesis_board') or '(none)')[:1200]}\n\n"
        f"Collaboration / Conflicts:\n{str(state.get('collaboration_board') or '(none)')[:1200]}\n"
    )
    if aou_mode():
        from codas.aou.privacy import egress_sanitize_text

        prompt, _ = egress_sanitize_text(prompt)
    try:
        advice = _call_frontier_advisor(prompt)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"Advisor temporarily unavailable ({type(exc).__name__}: {str(exc)[:140]}). Proceed with available evidence."}
    if aou_mode():
        advice = mask_small_counts_in_text(advice)
    entry = {
        "id": f"ADV{len(history) + 1}",
        "caller": caller,
        "question": q[:260],
        "advice": advice[:1600],
    }
    state["advisor_consultations"] = history + [entry]
    return _json_safe({**entry, "remaining_consultations": max(0, _MAX_ADVISOR_CALLS - len(history) - 1)})


def update_working_hypothesis(
    feature: str,
    new_status: str,
    rationale: str,
    evidence_ref: str,
    tool_context: ToolContext,
    confidence: float = -1.0,
    refined_feature: str = "",
    refined_scope: str = "",
    next_test: str = "",
) -> dict[str, Any]:
    """Update the living Working-Hypothesis State Machine without altering immutable pre-registered
    ``a_priori_hypotheses``. ``new_status`` is one of PROPOSED, UNDER_TEST, SUPPORTED, REFINED, CHALLENGED,
    FALSIFIED, CONCEDED. Premature falsification of an a-priori hypothesis is blocked until deeper checks
    (dose-response, subgroup, survival/multivariable, or sensitivity) have been run. Use REFINED to record
    evidence-driven operationalization or subgroup scope updates and queue ``next_test``."""
    with _LOCK:
        import re as _re
        ref_ids = _re.findall(r"ANL-\d{4,}", str(evidence_ref or ""))
        if ref_ids:
            integrity = verify_evidence_id_integrity(list(tool_context.state.get("analyses") or []))
            collided_ids = {c["analysis_id"] for c in integrity.get("collisions") or []}
            bad_refs = [rid for rid in ref_ids if rid in collided_ids]
            if bad_refs:
                return {
                    "error": f"Ambiguous evidence_ref blocked: {bad_refs} map to multiple distinct analysis hashes; re-run or cite an unambiguous analysis_id.",
                    "collided_ids": bad_refs,
                }
        if str(new_status or "").strip().upper() == "SUPPORTED":
            gm = _gate_m_receipt_for_feature(tool_context.state, feature)
            if str(gm.get("status") or "") not in {"PASS", "PASS_STATIC_RELIABILITY", "PASS_STATE_CHANGE"}:
                return {
                    "error": (
                        f"Gate M enforcement: feature {feature!r} (raw or synthesized) lacks a passing pre-outcome "
                        f"measurement-validity receipt (gate_m_status={gm.get('status')!r}). "
                        "Keep as EXPLORATORY_ONLY / UNDER_TEST / CHALLENGED until Gate M passes."
                    ),
                    "gate_m_status": gm.get("status"),
                }
        res = hypothesis_lifecycle.update_belief(
            tool_context.state,
            feature=feature,
            new_status=new_status,
            rationale=rationale,
            evidence_ref=evidence_ref,
            confidence=(confidence if confidence >= 0.0 else None),
            refined_feature=refined_feature,
            refined_scope=refined_scope,
            next_test=next_test,
            actor=str(getattr(tool_context, "agent_name", "") or "agent"),
        )
    return _json_safe(res)


def post_agent_message(
    to_role: str,
    msg_type: str,
    feature: str,
    summary: str,
    evidence_ref: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Post a structured, evidence-anchored message to another specialist role on the shared Blackboard
    (``msg_type``: challenge, evidence_response, handoff_request, rescue_proposal, methodological_alert)."""
    with _LOCK:
        res = blackboard.post_message(
            tool_context.state,
            sender=str(getattr(tool_context, "agent_name", "") or "agent"),
            to_role=to_role,
            msg_type=msg_type,
            feature=feature,
            summary=summary,
            evidence_ref=evidence_ref,
        )
    return _json_safe(res)


def open_conflict(
    feature: str,
    position_a: str,
    position_b: str,
    deciding_test: str,
    evidence_ref: str,
    tool_context: ToolContext,
    severity: str = "high",
) -> dict[str, Any]:
    """Register an explicit inter-agent conflict (e.g. Critic vs Defender or Stat vs ML disagreement) along
    with the concrete deterministic test required to settle it empirically."""
    with _LOCK:
        res = blackboard.open_conflict(
            tool_context.state,
            opened_by=str(getattr(tool_context, "agent_name", "") or "agent"),
            feature=feature,
            position_a=position_a,
            position_b=position_b,
            deciding_test=deciding_test,
            evidence_ref=evidence_ref,
            severity=severity,
        )
    return _json_safe(res)


def resolve_conflict(
    conflict_id: str,
    resolution: str,
    winning_position: str,
    evidence_ref: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Close an open inter-agent conflict with deterministic empirical evidence."""
    with _LOCK:
        res = blackboard.resolve_conflict(
            tool_context.state,
            conflict_id=conflict_id,
            resolved_by=str(getattr(tool_context, "agent_name", "") or "agent"),
            resolution=resolution,
            winning_position=winning_position,
            evidence_ref=evidence_ref,
        )
    return _json_safe(res)


def run_multiomics_triangulation(feature: str, tool_context: ToolContext, top_k: int = 15) -> dict[str, Any]:
    """Exploratory cross-sectional assay associations with measured draw lag and BH correction."""
    def body(frame, design):
        raw_name = feature.strip()
        name = _resolve_feature_alias(raw_name, frame, tool_context.state, design["definitions"])
        omics_raw = str(tool_context.state.get("omics_store_path") or "").strip()
        if not omics_raw or not Path(omics_raw).exists():
            return {
                "feature": name,
                "status": "BLOCKED",
                "evidence_grade": "BLOCKED",
                "do_not_retry": True,
                "reason": "No multi-omics molecular store (omics_store_path: Olink proteomics / RNA-seq) is attached to this run.",
            }
        from codas.core import assay_alignment
        if any(c not in frame for c in (tool_context.state.get("confounder_columns") or [])):
            return {"status": "BLOCKED", "reason": "Missing adjustment variable"}
        omics_path = Path(omics_raw)
        receipt = tool_context.state.get("omics_receipt")
        # Strict Share-A isolation guard: block raw mixed-share omics manifests unless receipt certifies Share A
        low_omics = str(omics_path).lower()
        if (
            "manifest.tsv" in low_omics
            or "vwb-aou-datasets-controlled" in low_omics
            or "holdout" in low_omics
            or "sealed" in low_omics
        ):
            if not (isinstance(receipt, dict) and receipt.get("share") == "A" and receipt.get("share_a_verified") is True):
                return {
                    "feature": name,
                    "status": "BLOCKED",
                    "evidence_grade": "BLOCKED",
                    "do_not_retry": True,
                    "reason": "BLOCKED_MIXED_SHARE_OMICS: raw/unpartitioned omics manifest requires a Share-A-only verified extract receipt (share='A', share_a_verified=True).",
                }
        try:
            assay_alignment.check(frame, omics_path, receipt)
            omics_df = pd.read_parquet(omics_path) if omics_path.suffix == ".parquet" else read_csv_dataset(omics_path)
            data = _with_features(frame, design, [name], tool_context.state)
            merged, assay_cols = assay_alignment.align(data, omics_df, receipt)
        except ValueError as exc:
            return {"status": "BLOCKED", "evidence_grade": "BLOCKED", "reason": str(exc)}

        from codas.core import statistics as stats_mod
        cov_cols = [c for c in [*design["confounders"], "blood_draw_lag_days"] if c in merged.columns and c != name]
        x_vec = pd.to_numeric(merged[name], errors="coerce").to_numpy(dtype=float)
        cov_mat = merged[cov_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float) if cov_cols else None
        pvals: list[float] = []
        raw_hits: list[dict[str, Any]] = []
        for ac in assay_cols:
            m_vec = pd.to_numeric(merged[ac], errors="coerce").to_numpy(dtype=float)
            if cov_mat is not None and cov_mat.shape[1] > 0:
                rho, p_val, n_obs = stats_mod.partial_spearman(x_vec, m_vec, cov_mat)
            else:
                rho, p_val, n_obs = safe_spearman(pd.Series(x_vec), pd.Series(m_vec))
            if math.isfinite(rho) and math.isfinite(p_val) and n_obs > SMALL_CELL_MAX:
                raw_hits.append({"assay": ac, "partial_rho": float(rho), "p": float(p_val), "n": int(n_obs)})
                pvals.append(float(p_val))
        if not raw_hits:
            return {"feature": name, "n_assays_tested": 0, "fdr_significant_count": 0, "top_molecular_hits": []}

        # Benjamini-Hochberg FDR across all tested proteins/transcripts
        m_tot = len(pvals)
        order = sorted(range(m_tot), key=lambda i: pvals[i])
        qvals = [1.0] * m_tot
        running = 1.0
        for rank_rev in range(m_tot - 1, -1, -1):
            idx_o = order[rank_rev]
            running = min(running, pvals[idx_o] * len(assay_cols) / float(rank_rev + 1))
            qvals[idx_o] = running
        for idx_h, h in enumerate(raw_hits):
            h["q_fdr"] = float(qvals[idx_h])
            h["partial_rho"] = round(float(h["partial_rho"]), 4)

        raw_hits.sort(key=lambda h: (h["q_fdr"], -abs(h["partial_rho"])))
        k_lim = max(1, min(int(top_k or 15), 30))
        top_hits = raw_hits[:k_lim]

        # Do not access outcomes or report unsupported causal analyses.
        return {
            "feature": name,
            "n_assays_tested": m_tot,
            "adjusted_for": cov_cols,
            "fdr_significant_count": sum(1 for h in raw_hits if h["q_fdr"] < 0.05),
            "top_molecular_hits": top_hits,
            "cis_qtl_triangulation": "BLOCKED: no harmonized estimator",
            "interpretation": "exploratory association only",
        }
    return _run_analysis(tool_context, "multiomics_triangulation", {"feature": feature.strip(), "top_k": int(top_k or 15)}, body)


def run_negative_control_audit(
    feature: str,
    neg_control_col: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Biomarker specificity audit: test whether ``feature`` spuriously predicts an unrelated negative-control
    outcome column (e.g., accidental injury/fracture) adjusted for declared confounders. A genuine physiological
    biomarker should NOT predict an unrelated negative control."""
    def body(frame, design):
        import numpy as np

        name = _resolve_feature_alias(feature.strip(), frame, tool_context.state, design["definitions"])
        nc = neg_control_col.strip()
        if nc not in frame.columns:
            return {
                "feature": name,
                "neg_control_col": nc,
                "status": "BLOCKED",
                "do_not_retry": True,
                "reason": f"Negative control column {nc!r} is not materialized in this dataset.",
            }
        from codas.core import statistics as stats_mod

        data = _with_features(frame, design, [name], tool_context.state)
        covs = [c for c in design["confounders"] if c in data.columns and c not in (name, nc)]
        x = pd.to_numeric(data[name], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(data[nc], errors="coerce").to_numpy(dtype=float)
        imp_m = int(design.get("imputations") or 0)
        if covs:
            cmat = data[covs].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            if imp_m > 0 and not np.isfinite(cmat).all():
                from codas.core.imputation import pooled_partial_spearman_ci

                fit_nc = pooled_partial_spearman_ci(x, y, cmat, m=imp_m, seed=17)
                rho, p_val, n_obs = float(fit_nc["rho"]), float(fit_nc["p"]), int(fit_nc["n"])
            else:
                rho, p_val, n_obs = stats_mod.partial_spearman(x, y, cmat)
        else:
            rho, p_val, n_obs = safe_spearman(pd.Series(x), pd.Series(y))
        if not (math.isfinite(rho) and math.isfinite(p_val)) or n_obs <= SMALL_CELL_MAX:
            return {"feature": name, "neg_control_col": nc, "status": "INSUFFICIENT_DATA", "n": int(n_obs)}
        spurious = bool(abs(rho) >= 0.04 and p_val < 0.01)
        return {
            "feature": name,
            "neg_control_col": nc,
            "n": int(n_obs),
            "adjusted_for": covs,
            "imputations": imp_m,
            "neg_control_partial_rho": round(float(rho), 4),
            "neg_control_p": float(p_val),
            "specificity_verdict": "SPECIFICITY_FAIL_CONFOUNDED" if spurious else "SPECIFICITY_PASS",
            "interpretation": (
                "WARNING: candidate predicts an unrelated negative-control outcome (residual confounding / healthcare-utilization bias suspected)."
                if spurious
                else "No significant association with unrelated negative-control outcome."
            ),
        }
    nc_req = neg_control_col.strip()
    allowed_nc = set(tool_context.state.get("negative_control_columns") or [])
    extra_nc = {nc_req} if (nc_req and (nc_req in allowed_nc or nc_req.startswith("neg_ctrl_"))) else None
    return _run_analysis(
        tool_context,
        "negative_control_audit",
        {"feature": feature.strip(), "neg_control_col": nc_req},
        body,
        allow_extra_cols=extra_nc,
    )


def run_counterfactual_falsification(
    feature: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """In-E2E counterfactual measurement falsification battery (outcome-blind on feature + wear):
    1. Synthetic device-shift injection (+0.5 SD shift on 15% of participants): measures rank distortion.
    2. Wear-time confounding check across availability columns (flagging |rho| >= 0.35).
    3. Extreme-tail outlier leverage check (top/bottom 1% winsorization correlation)."""
    def body(frame, design):
        import numpy as np

        name = _resolve_feature_alias(feature.strip(), frame, tool_context.state, design["definitions"])
        data = _with_features(frame, design, [name], tool_context.state)
        vals = pd.to_numeric(data[name], errors="coerce").to_numpy(dtype=float)
        fin = np.isfinite(vals)
        n_obs = int(fin.sum())
        if n_obs < 50:
            return {"feature": name, "status": "INSUFFICIENT_DATA", "n": n_obs}
        v = vals[fin]
        sd_v = float(np.std(v, ddof=1))
        if sd_v < 1e-12:
            return {"feature": name, "status": "ZERO_VARIANCE", "n": n_obs}

        # 1. Synthetic device-shift perturbation (+0.5 SD shift in deterministic 15% subset)
        rng = np.random.default_rng(2026)
        shifted = v.copy()
        shift_mask = rng.random(n_obs) < 0.15
        shifted[shift_mask] += 0.5 * sd_v
        shift_rho, _, _ = safe_spearman(pd.Series(v), pd.Series(shifted))

        # 2. Extreme-tail leverage (winsorize 1%/99%)
        lo_q, hi_q = float(np.percentile(v, 1)), float(np.percentile(v, 99))
        wins = np.clip(v, lo_q, hi_q)
        wins_pearson = float(np.corrcoef(v, wins)[0, 1]) if np.std(wins) > 1e-12 else 1.0

        # 3. Wear/availability confounding
        avail_cols = [c for c in (tool_context.state.get("availability_columns") or ["wear_valid_days", "sleep_valid_nights"]) if c in data.columns and c != name]
        wear_rhos: dict[str, float] = {}
        for ac in avail_cols:
            r_w, _, _ = safe_spearman(pd.Series(vals), pd.to_numeric(data[ac], errors="coerce"))
            if math.isfinite(r_w):
                wear_rhos[ac] = round(float(r_w), 4)
        max_wear = max((abs(rv) for rv in wear_rhos.values()), default=0.0)

        flags: list[str] = []
        if max_wear >= 0.35:
            flags.append(f"FAIL_WEAR_CONFOUNDED(max_wear_rho={max_wear:.4f})")
        if wins_pearson < 0.90:
            flags.append(f"WARN_OUTLIER_LEVERAGE(winsor_r={wins_pearson:.4f})")
        if math.isfinite(shift_rho) and shift_rho < 0.92:
            flags.append(f"WARN_DEVICE_SHIFT_SENSITIVE(shift_rho={shift_rho:.4f})")

        verdict = (
            "FAIL_COUNTERFACTUAL" if any(f.startswith("FAIL_") for f in flags)
            else ("WARN_COUNTERFACTUAL" if flags else "PASS_COUNTERFACTUAL")
        )
        return {
            "feature": name,
            "n": n_obs,
            "device_shift_rank_rho": round(float(shift_rho), 4) if math.isfinite(shift_rho) else None,
            "winsor_1_99_pearson_r": round(float(wins_pearson), 4),
            "wear_rhos": wear_rhos,
            "max_wear_rho": round(float(max_wear), 4),
            "counterfactual_flags": flags,
            "counterfactual_verdict": verdict,
        }
    return _run_analysis(tool_context, "counterfactual_falsification", {"feature": feature.strip()}, body)


def run_drug_naive_sensitivity(
    feature: str,
    med_cols_csv: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Biomarker pharmacology sensitivity audit: compares confounder-adjusted effect of ``feature`` in
    medication-naive (all specified baseline ``med_*`` == 0) vs medicated (any ``med_*`` == 1) strata.
    Detects whether a wearable HR/sleep signal is confounded by beta-blockers, antihypertensives, or sedatives."""
    def body(frame, design):
        import numpy as np
        from codas.core import statistics as stats_mod
        from codas.core.analyses import _is_binary

        name = _resolve_feature_alias(feature.strip(), frame, tool_context.state, design["definitions"])
        data = _with_features(frame, design, [name], tool_context.state)
        req_meds = [c.strip() for c in str(med_cols_csv or "").split(",") if c.strip()]
        if not req_meds:
            req_meds = [c for c in data.columns if c.startswith("med_")]
        med_cols = [c for c in req_meds if c in data.columns and c != name]
        if not med_cols:
            return {
                "feature": name,
                "status": "BLOCKED",
                "do_not_retry": True,
                "reason": "No baseline medication indicator columns (med_*) are materialized in this dataset.",
            }
        med_mat = data[med_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        any_med = (med_mat > 0.0).any(axis=1)
        target = design["target"]
        time_col = design.get("time")
        covs = [c for c in design["confounders"] if c in data.columns and c not in (name, target, time_col) and c not in med_cols]
        y_all = pd.to_numeric(data[target], errors="coerce").to_numpy(dtype=float)
        use_cox = bool(time_col and time_col in data.columns and _is_binary(y_all))

        def _fit_stratum(mask_arr: np.ndarray) -> dict[str, Any]:
            sub = data.loc[mask_arr].copy()
            x = pd.to_numeric(sub[name], errors="coerce").to_numpy(dtype=float)
            y = pd.to_numeric(sub[target], errors="coerce").to_numpy(dtype=float)
            imp_m = int(design.get("imputations") or 0)
            if use_cox:
                from codas.core.survival import cox_ph

                t = pd.to_numeric(sub[time_col], errors="coerce").to_numpy(dtype=float)
                cmat = sub[covs].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float) if covs else np.empty((len(sub), 0), dtype=float)
                if imp_m > 0 and cmat.shape[1] > 0 and not np.isfinite(cmat).all():
                    from codas.core.imputation import pooled_cox

                    ok_base = np.isfinite(x) & np.isfinite(y) & np.isfinite(t) & (t > 0)
                    n_s = int(ok_base.sum())
                    n_ev = int(y[ok_base].sum())
                    if n_s <= SMALL_CELL_MAX or n_ev <= SMALL_CELL_MAX:
                        return {"n": n_s, "events": n_ev, "status": "UNDERPOWERED"}
                    x_ok = x[ok_base]
                    sd_x = float(np.std(x_ok, ddof=1))
                    if sd_x < 1e-12:
                        return {"n": n_s, "events": n_ev, "status": "ZERO_VARIANCE"}
                    xz = (x_ok - float(np.mean(x_ok))) / sd_x
                    pfit = pooled_cox(t[ok_base], y[ok_base], xz, cmat[ok_base], m=imp_m, seed=17)
                    ci_lo, ci_hi = pfit["ci95"]
                    return {
                        "model": "cox_ph_mi", "n": int(pfit["n"]), "events": int(pfit["events"]),
                        "imputations": int(pfit.get("imputations") or imp_m),
                        "effect": round(float(pfit["coef"]), 4),
                        "hr_per_sd": round(float(pfit["hr"]), 4),
                        "ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
                        "p": float(pfit["p"]),
                        "status": "OK",
                    }
                ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(t) & (t > 0)
                if cmat.shape[1] > 0:
                    ok &= np.isfinite(cmat).all(axis=1)
                n_s = int(ok.sum())
                n_ev = int(y[ok].sum())
                if n_s <= SMALL_CELL_MAX or n_ev <= SMALL_CELL_MAX:
                    return {"n": n_s, "events": n_ev, "status": "UNDERPOWERED"}
                x_ok = x[ok]
                sd_x = float(np.std(x_ok, ddof=1))
                if sd_x < 1e-12:
                    return {"n": n_s, "events": n_ev, "status": "ZERO_VARIANCE"}
                xz = (x_ok - float(np.mean(x_ok))) / sd_x
                X = np.column_stack([xz, cmat[ok]]) if cmat.shape[1] else xz.reshape(-1, 1)
                res = cox_ph(t[ok], y[ok], X)
                hr, lo, hi = res.hazard_ratio(0)
                return {
                    "model": "cox_ph", "n": n_s, "events": n_ev,
                    "effect": round(float(res.coef[0]), 4),
                    "hr_per_sd": round(float(hr), 4),
                    "ci95": [round(float(lo), 4), round(float(hi), 4)],
                    "p": float(res.p[0]),
                    "status": "OK",
                }
            # Continuous outcome (e.g. longitudinal delta_hba1c / delta_egfr)
            if covs:
                cmat = sub[covs].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
                if imp_m > 0 and not np.isfinite(cmat).all():
                    from codas.core.imputation import pooled_partial_spearman_ci

                    pfit_s = pooled_partial_spearman_ci(x, y, cmat, m=imp_m, seed=17)
                    rho, p_val, n_s = float(pfit_s["rho"]), float(pfit_s["p"]), int(pfit_s["n"])
                else:
                    rho, p_val, n_s = stats_mod.partial_spearman(x, y, cmat)
            else:
                rho, p_val, n_s = safe_spearman(pd.Series(x), pd.Series(y))
            if n_s <= SMALL_CELL_MAX or not (math.isfinite(rho) and math.isfinite(p_val)):
                return {"n": int(n_s), "status": "UNDERPOWERED"}
            return {
                "model": "partial_spearman", "n": int(n_s),
                "effect": round(float(rho), 4), "partial_rho": round(float(rho), 4),
                "p": float(p_val), "status": "OK",
            }

        naive_res = _fit_stratum(~any_med)
        med_res = _fit_stratum(any_med)
        verdict = "INCONCLUSIVE_OR_NULL"
        if naive_res.get("status") == "OK":
            p_naive = float(naive_res["p"])
            eff_naive = float(naive_res["effect"])
            if p_naive < 0.05:
                verdict = "DRUG_NAIVE_CONFIRMED"
            elif med_res.get("status") == "OK" and float(med_res["p"]) < 0.05 and (p_naive >= 0.10 or eff_naive * float(med_res["effect"]) <= 0):
                verdict = "CONFOUNDED_BY_MEDICATION"
        return {
            "feature": name,
            "medication_columns": med_cols,
            "adjusted_for": covs,
            "drug_naive": naive_res,
            "medicated": med_res,
            "medication_verdict": verdict,
        }
    req_med_extra = {c.strip() for c in str(med_cols_csv or "").split(",") if c.strip() and c.strip().startswith("med_")}
    if not req_med_extra:
        p_csv = _resolve_csv_path(tool_context.state.get("csv_path"), "")
        if p_csv is not None and p_csv.exists():
            req_med_extra = {c for c in _read_csv_cached(p_csv).columns if str(c).startswith("med_")}
    return _run_analysis(
        tool_context,
        "drug_naive_sensitivity",
        {"feature": feature.strip(), "med_cols_csv": str(med_cols_csv or "").strip()},
        body,
        allow_extra_cols=req_med_extra or None,
    )


def query_pathway_knowledge(
    query: str,
    tool_context: ToolContext,
    max_results: int = 6,
) -> dict[str, Any]:
    """Query Reactome (Homo sapiens pathways) & QuickGO (Gene Ontology terms) REST APIs to ground
    biomarker mechanisms in curated pathway identifiers (R-HSA-*, GO:*). Respects allow_literature."""
    q = str(query or "").strip()
    if not q:
        return {"error": "query must be a non-empty biological/pathway search string."}
    if not bool(tool_context.state.get("allow_literature", True)):
        return {"status": "BLOCKED", "reason": "External pathway queries disabled (allow_literature=False)."}
    import urllib.parse
    import urllib.request

    k = max(1, min(int(max_results or 6), 12))
    reactome_hits: list[dict[str, Any]] = []
    go_hits: list[dict[str, Any]] = []
    errors: list[str] = []
    try:
        url_r = (
            "https://reactome.org/ContentService/search/query?"
            + urllib.parse.urlencode({"query": q, "species": "Homo sapiens", "types": "Pathway", "cluster": "true"})
        )
        req_r = urllib.request.Request(url_r, headers={"Accept": "application/json", "User-Agent": "CoDaS/10.5"})
        with urllib.request.urlopen(req_r, timeout=8) as resp:
            data_r = json.loads(resp.read().decode("utf-8", errors="ignore"))
        for grp in (data_r.get("results") or []):
            for ent in (grp.get("entries") or [])[:k]:
                reactome_hits.append({
                    "id": ent.get("stId"),
                    "name": str(ent.get("name") or "").replace("<span class=\"highlighting\" >", "").replace("</span>", ""),
                    "species": ent.get("species"),
                })
                if len(reactome_hits) >= k:
                    break
            if len(reactome_hits) >= k:
                break
    except Exception as exc:  # noqa: BLE001
        errors.append(f"reactome:{type(exc).__name__}")
    try:
        url_g = "https://www.ebi.ac.uk/QuickGO/services/ontology/go/search?" + urllib.parse.urlencode({"query": q, "limit": k})
        req_g = urllib.request.Request(url_g, headers={"Accept": "application/json", "User-Agent": "CoDaS/10.5"})
        with urllib.request.urlopen(req_g, timeout=8) as resp:
            data_g = json.loads(resp.read().decode("utf-8", errors="ignore"))
        for ent in (data_g.get("results") or [])[:k]:
            go_hits.append({"id": ent.get("id"), "name": ent.get("name"), "aspect": ent.get("aspect")})
    except Exception as exc:  # noqa: BLE001
        errors.append(f"quickgo:{type(exc).__name__}")
    return _json_safe({
        "query": q,
        "reactome_pathways": reactome_hits,
        "go_terms": go_hits,
        "errors": errors,
    })


ANALYSIS_TOOLS = [run_survival_screen, run_subgroup_analysis, run_multivariable_model, run_nonlinear_model,
                  run_dose_response, run_mixed_model, run_within_between_decomposition,
                  run_preclinical_transition_analysis, run_incumbent_benchmark,
                  run_sensitivity_battery, run_trajectory_analysis, run_ph_diagnostics, run_missingness_audit,
                  run_negative_control_audit, run_counterfactual_falsification, run_drug_naive_sensitivity,
                  run_equity_audit, run_competing_risk_analysis, run_multiomics_triangulation, run_codeact_analysis]


# --- method pools: the deterministic runner and the gap finder's requests ------------------------

_METHOD_FEATURES = int(os.getenv("CODAS_METHOD_FEATURES", "8"))
_DIGEST_ITEMS = int(os.getenv("CODAS_ANALYSES_DIGEST_ITEMS", "12"))


def analyses_counts(records: list[dict[str, Any]]) -> str:
    """Every analysis tool run in this outcome with how many times, in order of first use: the digest
    shows only the latest analyses, so a report writer reading it alone could miss that a tool ran."""
    counts: dict[str, int] = {}
    for rec in records:
        counts[str(rec.get("tool", ""))] = counts.get(str(rec.get("tool", "")), 0) + 1
    return "; ".join(f"{tool} x{n}" for tool, n in counts.items())


def analyses_digest(records: list[dict[str, Any]], limit: int = _DIGEST_ITEMS) -> str:
    """The latest analyses as one line each: what the agents read instead of the raw results."""
    from codas.core.methods import record_headline

    lines = [f"- round {rec.get('round', '?')} {rec.get('tool', '')}: {record_headline(rec)}" for rec in records[-limit:]]
    return "\n".join(lines)


def _execute_method(frame: pd.DataFrame, design: dict[str, Any], request: dict[str, Any], default_features: list[str],
                    round_index: int) -> dict[str, Any]:
    """Run one method request on its features (or the default ones) and return the analysis record."""
    from codas.core import methods

    name = request["method"]
    features = [f for f in request.get("features") or default_features
                if f not in design["blocked_features"]][:_METHOD_FEATURES]
    try:
        data = _with_features(frame, design, features)
        options = {k: _covariate(frame, design, request[k]) for k in ("by", "mediator") if request.get(k)}
        result = methods.run_bounded(name, data, features, design["target"], design["confounders"], design["time"],
                                     design["imputations"], budget_s=float(os.getenv("CODAS_METHOD_BUDGET_S", "0")),
                                     **options)
    except _Refused as exc:
        result = {"method": name, "error": str(exc)}
    return {"tool": f"method:{name}", "round": round_index,
            "args": {k: v for k, v in request.items() if k != "method"}, "result": _json_safe(_sig(result))}


def _candidate_names(state: dict[str, Any], design: dict[str, Any]) -> list[str]:
    report = state.get("latest_report") or {}
    names = design["candidates"] or [c.get("feature") for c in sorted(
        report.get("candidates") or [], key=lambda c: -abs(float(c.get("rho") or 0)))]
    return [n for n in names if n and n not in design["blocked_features"]][:_METHOD_FEATURES]


def run_method(method: str, tool_context: ToolContext, features_csv: str = "", by: str = "",
               mediator: str = "") -> dict[str, Any]:
    """Run one method from the statistical or ML pool now (see the gap finder's list): e.g. mediation
    through a named ``mediator``, subgroup_stratified ``by`` a covariate, propensity_stratification,
    robust_regression, mutual_information, or an ML model with nested CV. Defaults to the latest round's
    candidates. Use it to settle a specific question with evidence."""
    from codas.core import methods

    if methods.pool_of(method) is None:
        return {"error": f"unknown method {method!r}; choose one of the statistical or ML pool methods."}
    args_key = {**({"features": _split_csv(features_csv)} if features_csv.strip() else {}),
                **({"by": by.strip()} if by.strip() else {}),
                **({"mediator": mediator.strip()} if mediator.strip() else {})}
    earlier = _earlier(tool_context.state, f"method:{method}", args_key)
    if earlier is not None:
        return {**earlier, "note": "Already run in this analysis with the same arguments and confounders; this is "
                                   "that result. Run something new instead of repeating it."}
    try:
        frame, design = _analysis_setup(tool_context)
        request = {"method": method, **args_key}
        for key in ("by", "mediator"):
            if request.get(key):
                _covariate(frame, design, request[key])
        state = tool_context.state
        record = _execute_method(frame, design, request, _candidate_names(state, design),
                                 max(len(state.get("rounds") or []) - 1, 0))
    except _Refused as exc:
        return {"error": str(exc)}
    if aou_mode():
        from codas.aou.privacy import mask_small_counts

        record = mask_small_counts(record)
    with _LOCK:
        state["analyses"] = list(state.get("analyses") or []) + [
            {**record, "confounders": list(state.get("confounder_columns") or [])}]
        explored = list(state.get("methods_explored") or [])
        state["methods_explored"] = explored + ([method] if method not in explored else [])
        digest = analyses_digest(state["analyses"])
        state["analyses_digest"] = mask_small_counts_in_text(digest) if aou_mode() else digest
        state["analyses_counts"] = analyses_counts(state["analyses"])
        _refresh_evidence_ledger(state)
    return record["result"]


def debate_candidates(state: dict[str, Any], cap: int = 5) -> list[dict[str, Any]]:
    """The final candidates to debate one by one, strongest first, each with its battery summary and the
    one-line results of every analysis that included it."""
    report = state.get("latest_report") or {}
    summary = {c.get("feature"): c for c in ((state.get("rounds") or [{}])[-1].get("passing_candidates") or [])}
    survival = bool(str(state.get("survival_time_column") or "").strip())
    gm_active = _gate_m_allowlist_active(state)
    allowed_gm = _verified_allowed_features(state) if gm_active else set()

    def _is_eligible(feat: str) -> bool:
        return bool(feat) and (not gm_active or feat in allowed_gm)

    def _strength(c: dict[str, Any]) -> float:
        screen = c.get("screen") or {}
        if survival and "cox" in str(screen.get("measure") or "").lower():
            eff = screen.get("effect")
            if isinstance(eff, (int, float)) and math.isfinite(eff) and eff > 0:
                return abs(math.log(eff))
        return abs(float(c.get("rho") or 0))

    rep_by_feat = {c.get("feature"): c for c in (report.get("candidates") or []) if c.get("feature")}
    chosen: list[dict[str, Any]] = []
    seen_feats: set[str] = set()

    # 1. Prioritize SUPPORTED / REFINED working hypotheses by highest confidence FIRST (so Cycle-1
    #    MacroPivot winners like nocturnal_rhr_bpm are NEVER crowded out by Cycle-0 nulls or blocked ratios).
    wh_list = [h for h in (state.get("working_hypotheses") or []) if isinstance(h, dict)]
    strong_wh = sorted(
        (h for h in wh_list if h.get("status") in ("SUPPORTED", "REFINED")),
        key=lambda h: (-float(h.get("confidence") or 0.0), str(h.get("feature") or "")),
    )
    for h in strong_wh:
        fn = str(h.get("refined_feature") or h.get("feature") or "").strip()
        if not _is_eligible(fn) or fn in seen_feats:
            continue
        base_c = rep_by_feat.get(fn) or {"feature": fn, "rho": None, "verdict": f"working:{h.get('status')}", "q_value": None}
        chosen.append(base_c)
        seen_feats.add(fn)
        if len(chosen) >= cap:
            break

    # 2. Next add validated / conditional candidates from latest_report (Gate-M verified only when active)
    if len(chosen) < cap:
        for c in sorted((c for c in report.get("candidates") or [] if c.get("verdict") in {"validated", "conditional"}),
                        key=lambda c: -_strength(c)):
            fn = str(c.get("feature") or "").strip()
            if not _is_eligible(fn) or fn in seen_feats:
                continue
            chosen.append(c)
            seen_feats.add(fn)
            if len(chosen) >= cap:
                break

    # 3. Next add active (latest-cycle) a_priori hypotheses not already falsified
    if len(chosen) < cap:
        wh_map = {str(h.get("feature") or ""): h for h in wh_list if h.get("feature")}
        for ap in (state.get("a_priori_hypotheses") or []):
            fn = str(ap.get("feature") or "").strip() if isinstance(ap, dict) else ""
            if not _is_eligible(fn) or fn in seen_feats:
                continue
            wh = wh_map.get(fn) or {}
            if wh.get("status") in ("FALSIFIED", "CONCEDED"):
                continue
            base_c = rep_by_feat.get(fn) or {"feature": fn, "rho": None, "verdict": f"working:{wh.get('status') or 'UNDER_TEST'}", "q_value": None}
            chosen.append(base_c)
            seen_feats.add(fn)
            if len(chosen) >= cap:
                break

    # 4. Fill any remaining slots with CHALLENGED working hypotheses (highest confidence first)
    if len(chosen) < cap:
        chal_wh = sorted(
            (h for h in wh_list if h.get("status") == "CHALLENGED"),
            key=lambda h: (-float(h.get("confidence") or 0.0), str(h.get("feature") or "")),
        )
        for h in chal_wh:
            fn = str(h.get("refined_feature") or h.get("feature") or "").strip()
            if not _is_eligible(fn) or fn in seen_feats:
                continue
            base_c = rep_by_feat.get(fn) or {"feature": fn, "rho": None, "verdict": "working:CHALLENGED", "q_value": None}
            chosen.append(base_c)
            seen_feats.add(fn)
            if len(chosen) >= cap:
                break
    out = []
    for c in chosen:
        name = c.get("feature")
        evidence = [line for line in analyses_digest(
            [a for a in state.get("analyses") or [] if name in json.dumps(a.get("result") or {}, default=str)],
            limit=8).splitlines()]
        info = summary.get(name, {})
        out.append({"feature": name, "rho": c.get("rho"), "verdict": c.get("verdict"), "q": info.get("q", c.get("q_value")),
                    "adjusted_rho": info.get("adjusted_rho"), "failed_checks": info.get("failed_checks", []),
                    "evidence": evidence})
    return out


_DEBATE_VERDICTS = ("keep", "caveat", "concede")


def record_debate(feature: str, verdict: str, reason: str, evidence: str, tool_context: ToolContext,
                  confidence: str = "") -> dict[str, Any]:
    """Close the debate on the candidate under discussion: ``verdict`` is keep (the evidence holds),
    caveat (it holds with a stated limitation) or concede (it fails a named check); ``reason`` in one or
    two sentences; ``evidence`` names the tool result relied on; optional ``confidence`` (high/medium/low).
    Conceding an exploratory candidate excludes it from spending sealed-holdout LORD++ alpha (logged under
    debated_out), so concede only when deterministic evidence refutes the candidate."""
    current = (tool_context.state.get("debate_candidate") or {}).get("feature")
    if feature.strip() != current:
        return {"error": f"The candidate under debate is {current!r}; record the verdict for it."}
    if verdict.strip().lower() not in _DEBATE_VERDICTS:
        return {"error": f"verdict must be one of {', '.join(_DEBATE_VERDICTS)}."}
    conf = (confidence or "").strip().lower()
    if conf and conf not in ("high", "medium", "low"):
        conf = ""
    entry = {"feature": current, "verdict": verdict.strip().lower(), "reason": reason.strip()[:600],
             "evidence": evidence.strip()[:300],
             "confidence": conf or "medium",
             "judge": str(getattr(tool_context, "agent_name", "") or "candidate_judge")}
    tool_context.state["debate_verdict"] = entry
    return {"recorded": entry}


_MAX_LESSONS = int(os.getenv("CODAS_MAX_LESSONS", "6"))


def record_lessons(lessons_json: str, tool_context: ToolContext) -> dict[str, Any]:
    """Record what a later analysis of OTHER outcomes in this same cohort should know. ``lessons_json`` is
    a JSON list of ``{"lesson": one sentence, "about": [column names], "evidence": what showed it}``:
    methodological facts about the data (a column that measures wear or data availability rather than
    physiology, one that scales with body size, a covariate mostly missing, an unstable feature family),
    from discovery evidence only. No outcome-specific findings."""
    try:
        items = json.loads(lessons_json)
    except (TypeError, ValueError) as exc:
        return {"error": f"lessons_json is not valid JSON: {exc}"}
    if not isinstance(items, list):
        return {"error": "lessons_json must be a JSON list of lessons."}
    columns = set(tool_context.state.get("dataset_columns") or [])
    lessons = list(tool_context.state.get("lessons") or [])
    recorded, rejected = [], []
    for item in items:
        item = item if isinstance(item, dict) else {}
        text = str(item.get("lesson") or "").strip()[:300]
        about = [str(c) for c in item.get("about") or []]
        unknown = [c for c in about if columns and c not in columns]
        problem = ("empty lesson" if not text else f"unknown columns: {', '.join(unknown)}" if unknown
                   else f"at most {_MAX_LESSONS} lessons" if len(lessons) >= _MAX_LESSONS else None)
        if problem:
            rejected.append({"lesson": text, "reason": problem})
            continue
        entry = {"lesson": text, "about": about, "evidence": str(item.get("evidence") or "")[:200]}
        lessons.append(entry)
        recorded.append(entry)
    tool_context.state["lessons"] = lessons
    # Synthesize self-improving execution_repair_playbook from tool_error_telemetry + methodological lessons
    tel = dict(tool_context.state.get("tool_error_telemetry") or {})
    by_tool = dict(tel.get("by_tool") or {})
    by_type = dict(tel.get("by_type") or {})
    playbook: list[str] = []
    if by_type.get("INVALID_ARGUMENT", 0) > 0:
        playbook.append("Verify exact feature/column names against allowed_clinical_features before calling clinical tools; never retry BLOCKED_GATE_M features.")
    if by_type.get("MISSING_COLUMN", 0) > 0:
        playbook.append("Inspect state['dataset_columns'] before writing run_codeact_analysis scripts to prevent KeyError/MISSING_COLUMN.")
    if by_type.get("IMPLEMENTATION_ERROR", 0) > 0:
        playbook.append("In CodeAct, handle NaN/constant arrays explicitly and unpack safe_spearman as (rho, p, n).")
    for les in lessons[-6:]:
        if isinstance(les, dict) and les.get("lesson"):
            playbook.append(str(les["lesson"]))
    tool_context.state["execution_repair_playbook"] = playbook[:12]
    return _json_safe({"recorded": recorded, "rejected": rejected, "execution_repair_playbook_count": len(playbook[:12])})


def run_method_batch(state: dict[str, Any], per_pool: int = 1) -> dict[str, Any]:
    """Run the requested methods (``state['next_methods']``), then the next unexplored method of each pool,
    on the round's candidates. Returns the state changes: the analyses with the new records, the methods
    explored, the latest round marked with what ran, and the digest the agents read."""
    from codas.core import methods

    context = SimpleNamespace(state=state)
    frame, design = _analysis_setup(context)
    names = _candidate_names(state, design)
    explored = list(state.get("methods_explored") or [])
    target = pd.to_numeric(frame[design["target"]], errors="coerce").to_numpy(float)
    from codas.core.analyses import _is_binary

    requests = methods.next_methods(explored, list(state.get("next_methods") or []), bool(design["time"]),
                                    _is_binary(target), per_pool)
    round_index = max(len(state.get("rounds") or []) - 1, 0)
    if len(requests) > 1:
        from concurrent.futures import ThreadPoolExecutor

        def _exec_one(req: dict[str, Any]) -> dict[str, Any]:
            return _execute_method(frame, design, req, names, round_index)

        with ThreadPoolExecutor(max_workers=min(4, len(requests))) as pool:
            records = list(pool.map(_exec_one, requests))
    else:
        records = [_execute_method(frame, design, request, names, round_index) for request in requests]
    ran = [request["method"] for request in requests]
    if aou_mode():
        from codas.aou.privacy import mask_small_counts

        records = mask_small_counts(records)
    analyses = list(state.get("analyses") or []) + records
    rounds = [dict(r) for r in state.get("rounds") or []]
    if rounds:
        rounds[-1]["methods_run"] = ran
    digest = analyses_digest(analyses)
    updated_state = {**state, "analyses": analyses, "rounds": rounds}
    ledger_delta = _refresh_evidence_ledger(updated_state)
    return {"analyses": analyses, "methods_explored": explored + [m for m in ran if m not in explored],
            "next_methods": [], "rounds": rounds, "method_pool_active": True,
            "analyses_digest": mask_small_counts_in_text(digest) if aou_mode() else digest,
            "analyses_counts": analyses_counts(analyses), **ledger_delta}


def record_gap_analysis(gaps_json: str, tool_context: ToolContext) -> dict[str, Any]:
    """Record what the analysis still leaves open and what to run next. ``gaps_json`` is a JSON object:
    ``gaps`` (list of open questions), ``next_methods`` (list of ``{"method": ..., "by": covariate,
    "mediator": column, "features": [...]}`` drawn from the statistical and ML pools), and ``constraints``
    (list of rules for later rounds; they are added to the earlier ones, never replace them). The
    deterministic runner executes the requested methods at the start of the next round."""
    from codas.core import methods

    try:
        payload = json.loads(gaps_json)
    except (TypeError, ValueError) as exc:
        return {"error": f"gaps_json is not valid JSON: {exc}"}
    if not isinstance(payload, dict):
        return {"error": "gaps_json must be a JSON object with gaps, next_methods and constraints."}
    state = tool_context.state
    try:
        frame, design = _analysis_setup(tool_context)
    except _Refused as exc:
        return {"error": str(exc)}
    accepted, rejected = [], []
    for item in payload.get("next_methods") or []:
        item = item if isinstance(item, dict) else {"method": str(item)}
        name = str(item.get("method") or "")
        try:
            if methods.pool_of(name) is None:
                raise _Refused(f"unknown method {name!r}")
            entry = {"method": name}
            for key in ("by", "mediator"):
                if item.get(key):
                    entry[key] = _covariate(frame, design, str(item[key]))
            if item.get("features"):
                entry["features"] = [str(f) for f in item["features"]][:_METHOD_FEATURES]
            accepted.append(entry)
        except _Refused as exc:
            rejected.append({"request": item, "reason": str(exc)})
    constraints = list(state.get("constraints") or [])
    constraints += [str(c)[:300] for c in payload.get("constraints") or [] if str(c)[:300] not in constraints]
    entry = {"round": max(len(state.get("rounds") or []) - 1, 0),
             "gaps": [str(g)[:300] for g in payload.get("gaps") or []], "next_methods": accepted}
    state["gap_analysis"] = list(state.get("gap_analysis") or []) + [entry]
    state["next_methods"] = accepted
    state["constraints"] = constraints
    return _json_safe({"accepted": accepted, "rejected": rejected, "constraints": constraints,
                       "available_methods": {pool: [f"{m}: {methods.describe(m)}" for m in names]
                                             for pool, names in methods.available(bool(design["time"])).items()}})


_JACCARD_STABLE = float(os.getenv("CODAS_CONVERGENCE_JACCARD", "0.9"))


def _jaccard(a: dict[str, Any], b: dict[str, Any]) -> float:
    x = {c.get("feature") for c in a.get("passing_candidates") or []}
    y = {c.get("feature") for c in b.get("passing_candidates") or []}
    return len(x & y) / len(x | y) if x | y else 1.0


def _method_pool_stop(state: dict[str, Any], rounds: list[dict[str, Any]]) -> str | None:
    """The paper's stop rules for a loop with method pools: both pools exhausted, or the candidate set
    unchanged (Jaccard above the threshold) for two consecutive rounds."""
    from codas.core import methods

    explored = list(state.get("methods_explored") or [])
    survival = bool(str(state.get("survival_time_column") or "").strip())
    if methods.exhausted(explored, survival) or methods.exhausted(explored, survival, binary=True):
        return "Both method pools are exhausted: every statistical and ML method has been run. Stopping."
    if len(rounds) >= 3 and all(_jaccard(rounds[i - 1], rounds[i]) > _JACCARD_STABLE for i in (-1, -2)):
        return (f"The candidate set has not changed for two rounds (Jaccard > {_JACCARD_STABLE}); further "
                "rounds would re-test the same candidates. Stopping.")
    return None


def check_convergence(tool_context: ToolContext) -> dict[str, Any]:
    """Adaptive Marginal-Gain GapChecker: tracks per-round improvement across validation count, held-out ML
    metric, best incumbent delta, evolved Gen>=1 phenotypes, and newly supported/refined working hypotheses.
    Stops only on explicit round_limit, clear fast-fail null, or ``patience`` (2) consecutive plateau rounds
    with zero pending design revisions, unscreened features, open high conflicts, or unexplored methods."""
    rounds: list[dict[str, Any]] = list(tool_context.state.get("rounds") or [])
    if not rounds:
        return {"converged": False, "reason": "No discovery round has run yet.", "rounds_completed": 0}

    current = rounds[-1]
    state = tool_context.state
    patience = max(1, int(os.getenv("CODAS_CONVERGENCE_PATIENCE", "2")))

    prev = rounds[-2] if len(rounds) >= 2 else None
    gain_validated = int(current.get("validated_count") or 0) - (int(prev.get("validated_count") or 0) if prev else 0)
    prev_metric = prev.get("ml_metric_value") if prev else None
    curr_metric = current.get("ml_metric_value")
    same_metric = bool(prev and prev.get("ml_metric_name") == current.get("ml_metric_name"))
    gain_metric = (
        float(curr_metric) - float(prev_metric)
        if same_metric and curr_metric is not None and prev_metric is not None
        else 0.0
    )
    ledger = state.get("evidence_ledger") or {}
    best_inc_delta = max(
        (
            float((v.get("incumbent_benchmark") or {}).get("delta_over_incumbents"))
            for v in ledger.values()
            if isinstance((v.get("incumbent_benchmark") or {}).get("delta_over_incumbents"), (int, float))
        ),
        default=0.0,
    )
    gen_ge1 = sum(1 for s in (state.get("synthesized_phenotypes") or []) if int(s.get("generation") or 0) >= 1)
    live_hyps = sum(
        1 for h in (state.get("working_hypotheses") or [])
        if h.get("status") in ("SUPPORTED", "REFINED")
    )
    high_conflicts = [c for c in state.get("open_conflicts") or []
                      if c.get("status") == "open" and c.get("severity") == "high"]

    traj = list(state.get("convergence_trajectory") or [])
    prior_pt = traj[-1] if traj else None
    gain_inc = best_inc_delta - (float(prior_pt.get("best_incumbent_delta") or 0.0) if prior_pt else 0.0)
    new_gen = gen_ge1 > (int(prior_pt.get("gen_ge1_evolved") or 0) if prior_pt else 0)
    new_live_hyp = live_hyps > (int(prior_pt.get("supported_or_refined_hyps") or 0) if prior_pt else 0)
    methods_ran = list(current.get("methods_run") or [])
    design_changed = int(state.get("design_revision") or 0) > int(current.get("design_revision") or 0)
    unscreened = int(state.get("unscreened_features") or 0) > 0

    marginal_gain = bool(
        (prev is None and (int(current.get("validated_count") or 0) > 0 or bool(current.get("ml_above_chance"))))
        or gain_validated > 0
        or gain_metric >= _MIN_METRIC_GAIN
        or gain_inc >= 0.002
        or new_gen
        or new_live_hyp
        or design_changed
        or unscreened
        or bool(high_conflicts)
    )
    prev_plateau = int(prior_pt.get("plateau_streak") or 0) if prior_pt else 0
    plateau_streak = 0 if marginal_gain else (prev_plateau + 1)

    point = {
        "round": len(rounds),
        "validated_count": int(current.get("validated_count") or 0),
        "gain_validated": gain_validated,
        "ml_metric_name": current.get("ml_metric_name"),
        "ml_metric_value": curr_metric,
        "gain_metric": round(gain_metric, 4),
        "best_incumbent_delta": round(best_inc_delta, 4),
        "gen_ge1_evolved": gen_ge1,
        "supported_or_refined_hyps": live_hyps,
        "open_high_conflicts": len(high_conflicts),
        "methods_run": methods_ran,
        "marginal_gain": marginal_gain,
        "plateau_streak": plateau_streak,
    }
    if not traj or traj[-1].get("round") != len(rounds):
        traj.append(point)
    else:
        traj[-1] = point
    state["convergence_trajectory"] = traj

    limit = int(state.get("round_limit") or 0)
    if limit and len(rounds) >= limit:
        tool_context.actions.escalate = True
        return {"converged": True, "reason": f"This run's limit of {limit} discovery round(s) is reached.",
                "rounds_completed": len(rounds), "plateau_streak": plateau_streak}
    if design_changed:
        return {
            "converged": False,
            "reason": "The analysis design changed after the latest round (features excluded or confounders added); "
                      "run one more round on the revised design before judging convergence.",
            "rounds_completed": len(rounds),
        }
    if unscreened:
        return {
            "converged": False,
            "reason": f"{int(state['unscreened_features'])} newly defined or synthesized phenotype(s) "
                      "have not yet been screened in a discovery round; run one more round before judging convergence.",
            "rounds_completed": len(rounds),
        }
    if high_conflicts:
        return {
            "converged": False,
            "reason": f"{len(high_conflicts)} high-severity inter-agent conflict(s) remain unresolved on the "
                      f"blackboard ({', '.join(c['id'] for c in high_conflicts[:3])}); run one more round to settle "
                      "them empirically before stopping.",
            "rounds_completed": len(rounds),
        }
    if len(rounds) == 1 and any(
        h.get("origin") == "a_priori" and h.get("status") in ("UNDER_TEST", "CHALLENGED", "REFINED")
        for h in state.get("working_hypotheses") or []
    ) and current.get("validated_count") == 0:
        return {"converged": False, "reason": "One bounded follow-up for unresolved prior hypotheses. "
                "Prefer an orthogonal falsification test, then stop if uninformative.", "rounds_completed": 1}
    if state.get("fast_fail_null"):
        tool_context.actions.escalate = True
        return {
            "converged": True,
            "reason": "Fast-fail early exit: zero surviving candidates after adjustment/falsification and zero open conflicts.",
            "rounds_completed": len(rounds),
        }
    if len(rounds) == 1:
        if current["validated_count"] == 0 and not current.get("ml_above_chance"):
            tool_context.actions.escalate = True
            return {
                "converged": True,
                "reason": "No validated candidate and the model is not above chance after the first "
                "round; the dataset shows no detectable signal. Stopping.",
                "rounds_completed": 1,
            }
        return {
            "converged": False,
            "reason": "Signal present after the first round; continuing deeper adaptive search.",
            "rounds_completed": 1,
        }

    if state.get("method_pool_active"):
        stop = _method_pool_stop(state, rounds)
        if stop and ("exhausted" in stop or plateau_streak >= patience):
            tool_context.actions.escalate = True
            return {"converged": True, "reason": stop, "rounds_completed": len(rounds), "plateau_streak": plateau_streak}
        if methods_ran:
            return {
                "converged": False,
                "gain_validated": gain_validated,
                "gain_metric": round(gain_metric, 4),
                "plateau_streak": plateau_streak,
                "reason": f"Round {len(rounds)} executed new methods ({', '.join(methods_ran)}); "
                          f"plateau_streak={plateau_streak}/{patience}. Continuing.",
                "rounds_completed": len(rounds),
            }

    if plateau_streak >= patience:
        tool_context.actions.escalate = True
        reason = (
            f"Adaptive search saturated after {plateau_streak} consecutive plateau rounds "
            f"(Δvalidated={gain_validated}, Δmetric={gain_metric:+.3f}, Δincumbent={gain_inc:+.4f})."
        )
    else:
        reason = (
            f"Continuing adaptive search (round {len(rounds)}, marginal_gain={marginal_gain}, "
            f"plateau_streak={plateau_streak}/{patience}, Δvalidated={gain_validated}, Δmetric={gain_metric:+.3f}, "
            f"Δincumbent={gain_inc:+.4f}, gen>=1={gen_ge1})."
        )
    return {
        "converged": plateau_streak >= patience,
        "reason": reason,
        "gain_validated": gain_validated,
        "gain_metric": round(gain_metric, 4),
        "plateau_streak": plateau_streak,
        "marginal_gain": marginal_gain,
        "rounds_completed": len(rounds),
    }
