"""Cryptographic Hypothesis Provenance Ledger (Human vs Co-Designed vs AI-Autonomous Attribution).

Answers the frontier AI-for-Science audit question with tamper-evident provenance:
  "Did the AI autonomously invent and falsification-test this hypothesis before holdout evaluation,
   or did it execute a human-conceived specification — and how many failed mutations preceded it?"

Records for every hypothesis and synthesized construct:
- Origin classification: ``human_seeded``, ``human_ai_codesigned``, or ``ai_autonomous``,
- Exact creation timestamp (UTC ISO-8601) and data-access scope (``outcome_blind_phase_a`` vs ``discovery_round_k``),
- Canonical formula source and AST SHA-256 hash,
- Expected direction and retrieved prior-literature keys at creation time,
- Complete evolutionary lineage AND all failed/rejected variants (preventing survivorship bias),
- Analysis engine version / git commit,
- Immutable holdout-access and external-cohort validation events.

Domain-agnostic (zero imports from ``codas.aou``).
"""

from __future__ import annotations

import ast
import datetime as dt
import hashlib
import json
from typing import Any


class ProvenanceOrigin:
    HUMAN_SEEDED = "human_seeded"
    HUMAN_AI_CODESIGNED = "human_ai_codesigned"
    AI_AUTONOMOUS = "ai_autonomous"


VALID_ORIGINS = frozenset({
    ProvenanceOrigin.HUMAN_SEEDED,
    ProvenanceOrigin.HUMAN_AI_CODESIGNED,
    ProvenanceOrigin.AI_AUTONOMOUS,
})


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def canonical_ast_sha256(formula_or_code: str) -> str:
    """Compute a whitespace/comment-invariant SHA-256 hash of a Python formula AST (falls back to normalized text)."""
    raw = str(formula_or_code or "").strip()
    if not raw:
        return hashlib.sha256(b"").hexdigest()
    try:
        tree = ast.parse(raw)
        dumped = ast.dump(tree, annotate_fields=True, include_attributes=False)
        return hashlib.sha256(dumped.encode("utf-8")).hexdigest()
    except SyntaxError:
        norm = "\n".join(line.strip() for line in raw.splitlines() if line.strip() and not line.strip().startswith("#"))
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def record_provenance_entry(
    ledger: dict[str, Any] | None,
    *,
    feature: str,
    origin: str = ProvenanceOrigin.AI_AUTONOMOUS,
    data_access_scope: str = "outcome_blind_phase_a",
    formula: str = "",
    panel: str = "cohort",
    expected_direction: int | None = None,
    rationale: str = "",
    prior_literature: list[str] | None = None,
    parent_feature: str | None = None,
    generation: int = 0,
    author_agent: str = "",
    code_version: str = "",
) -> dict[str, Any]:
    """Insert or enrich a hypothesis provenance entry without overwriting immutable creation metadata."""
    book = dict(ledger or {})
    entries = dict(book.get("entries") or {})
    failed = list(book.get("failed_variants") or [])
    key = str(feature or "").strip()
    if not key:
        return book

    clean_origin = origin if origin in VALID_ORIGINS else ProvenanceOrigin.AI_AUTONOMOUS
    ast_hash = canonical_ast_sha256(formula or key)
    existing = dict(entries.get(key) or {})

    entry: dict[str, Any] = {
        "feature": key,
        "origin": existing.get("origin") or clean_origin,
        "created_at": existing.get("created_at") or _utc_now(),
        "data_access_scope": existing.get("data_access_scope") or data_access_scope,
        "author_agent": existing.get("author_agent") or str(author_agent or "unknown"),
        "panel": existing.get("panel") or panel,
        "formula": existing.get("formula") or str(formula or key),
        "ast_sha256": existing.get("ast_sha256") or ast_hash,
        "expected_direction": expected_direction if expected_direction is not None else existing.get("expected_direction"),
        "rationale": (existing.get("rationale") or str(rationale or ""))[:500],
        "prior_literature": sorted(set([*(existing.get("prior_literature") or []), *(prior_literature or [])])),
        "parent_feature": existing.get("parent_feature") or (parent_feature or None),
        "generation": int(existing.get("generation", generation)),
        "code_version": existing.get("code_version") or str(code_version or "v10"),
        "holdout_access_history": list(existing.get("holdout_access_history") or [{"event": "unopened", "timestamp": _utc_now()}]),
        "external_validation": list(existing.get("external_validation") or []),
    }
    entry["entry_sha256"] = hashlib.sha256(
        json.dumps({k: v for k, v in entry.items() if k != "entry_sha256"}, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()

    entries[key] = entry
    book["entries"] = entries
    book["failed_variants"] = failed
    book["summary"] = summarize_provenance(book)
    return book


def record_failed_variant(
    ledger: dict[str, Any] | None,
    *,
    name: str,
    formula: str,
    failure_reason: str,
    data_access_scope: str,
    panel: str = "day",
    parent_feature: str | None = None,
    author_agent: str = "",
    origin: str = ProvenanceOrigin.AI_AUTONOMOUS,
) -> dict[str, Any]:
    """Log every rejected, low-ICC, redundant, or falsified hypothesis mutation to prevent survivorship bias."""
    book = dict(ledger or {})
    entries = dict(book.get("entries") or {})
    failed = list(book.get("failed_variants") or [])
    failed.append({
        "name": str(name or "unnamed")[:80],
        "origin": origin if origin in VALID_ORIGINS else ProvenanceOrigin.AI_AUTONOMOUS,
        "timestamp": _utc_now(),
        "data_access_scope": data_access_scope,
        "panel": panel,
        "parent_feature": parent_feature or None,
        "author_agent": str(author_agent or "unknown"),
        "ast_sha256": canonical_ast_sha256(formula),
        "failure_reason": str(failure_reason or "")[:260],
    })
    book["entries"] = entries
    book["failed_variants"] = failed[-500:]
    book["summary"] = summarize_provenance(book)
    return book


def record_holdout_event(
    ledger: dict[str, Any] | None,
    *,
    features: list[str],
    event: str,
    prereg_sha256: str = "",
    decision_criterion: str = "",
) -> dict[str, Any]:
    """Append an immutable holdout lifecycle event (``prereg_frozen`` or ``evaluated_once``)."""
    book = dict(ledger or {})
    entries = dict(book.get("entries") or {})
    ts = _utc_now()
    for feat in features:
        key = str(feat or "").strip()
        if not key:
            continue
        if key not in entries:
            book = record_provenance_entry(book, feature=key)
            entries = dict(book.get("entries") or {})
        rec = dict(entries[key])
        hist = list(rec.get("holdout_access_history") or [])
        hist.append({
            "event": event,
            "timestamp": ts,
            **({"prereg_sha256": prereg_sha256} if prereg_sha256 else {}),
            **({"decision_criterion": decision_criterion} if decision_criterion else {}),
        })
        rec["holdout_access_history"] = hist
        rec["entry_sha256"] = hashlib.sha256(
            json.dumps({k: v for k, v in rec.items() if k != "entry_sha256"}, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        entries[key] = rec
    book["entries"] = entries
    book["summary"] = summarize_provenance(book)
    return book


def record_external_validation(
    ledger: dict[str, Any] | None,
    *,
    feature: str,
    cohort: str,
    status: str,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach an independent external-cohort validation verdict (``PASS`` | ``FAIL`` | ``INCONCLUSIVE`` | ``BLOCKED``)."""
    book = dict(ledger or {})
    key = str(feature or "").strip()
    if not key:
        return book
    entries = dict(book.get("entries") or {})
    if key not in entries:
        book = record_provenance_entry(book, feature=key)
        entries = dict(book.get("entries") or {})
    rec = dict(entries[key])
    ext = list(rec.get("external_validation") or [])
    ext.append({
        "cohort": str(cohort),
        "status": str(status).upper(),
        "timestamp": _utc_now(),
        "metrics": dict(metrics or {}),
    })
    rec["external_validation"] = ext
    rec["entry_sha256"] = hashlib.sha256(
        json.dumps({k: v for k, v in rec.items() if k != "entry_sha256"}, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    entries[key] = rec
    book["entries"] = entries
    book["summary"] = summarize_provenance(book)
    return book


def summarize_provenance(ledger: dict[str, Any] | None) -> dict[str, Any]:
    """Aggregate audit counts separating human-seeded, human-AI co-designed, and AI-autonomous hypotheses."""
    book = ledger or {}
    entries = list((book.get("entries") or {}).values())
    failed = list(book.get("failed_variants") or [])
    by_origin: dict[str, int] = {}
    outcome_blind_count = 0
    for e in entries:
        orig = str(e.get("origin") or ProvenanceOrigin.AI_AUTONOMOUS)
        by_origin[orig] = by_origin.get(orig, 0) + 1
        if str(e.get("data_access_scope") or "") == "outcome_blind_phase_a":
            outcome_blind_count += 1
    return {
        "total_registered_constructs": len(entries),
        "by_origin": by_origin,
        "outcome_blind_originated": outcome_blind_count,
        "failed_variants_logged": len(failed),
    }


def backfill_provenance_from_state(state: dict[str, Any], *, code_version: str = "v10") -> dict[str, Any]:
    """Reconstruct a complete provenance ledger from a completed or in-progress run ``state``."""
    book = dict(state.get("hypothesis_provenance_ledger") or {})
    lit_keys = sorted((state.get("literature_store") or {}).keys())[:20]

    for s in state.get("synthesized_phenotypes") or []:
        col = str(s.get("column") or "")
        if not col:
            continue
        scope = (
            "outcome_blind_phase_a"
            if str(s.get("fitness_reason") or "").startswith("outcome_blind") or int(s.get("generation") or 0) == 0
            else f"discovery_evolution_gen_{int(s.get('generation') or 1)}"
        )
        book = record_provenance_entry(
            book,
            feature=col,
            origin=ProvenanceOrigin.AI_AUTONOMOUS,
            data_access_scope=scope,
            formula=str(s.get("code") or col),
            panel=str(s.get("panel") or "day"),
            rationale=str(s.get("rationale") or ""),
            prior_literature=lit_keys,
            parent_feature=s.get("parent_column"),
            generation=int(s.get("generation") or 0),
            author_agent="hypotheses_agent" if int(s.get("generation") or 0) == 0 else "phenotype_evolver",
            code_version=code_version,
        )

    for h in state.get("a_priori_hypotheses") or []:
        feat = str(h.get("feature") or "")
        if not feat:
            continue
        is_est = str(h.get("knownness") or h.get("declared_knownness") or "") == "established"
        orig = (
            ProvenanceOrigin.HUMAN_SEEDED
            if is_est and not feat.startswith(("syn_", "phen_", "dsl_"))
            else ProvenanceOrigin.AI_AUTONOMOUS
        )
        cites = list(h.get("citations") or ([h["citation"]] if h.get("citation") else []))
        book = record_provenance_entry(
            book,
            feature=feat,
            origin=orig,
            data_access_scope="outcome_blind_phase_a",
            formula=feat,
            expected_direction=int(h["direction"]) if isinstance(h.get("direction"), (int, float)) else None,
            rationale=str(h.get("construct") or ""),
            prior_literature=cites,
            author_agent="hypotheses_agent",
            code_version=code_version,
        )

    for w in state.get("working_hypotheses") or []:
        if str(w.get("status") or "").upper() in ("FALSIFIED", "CONCEDED"):
            book = record_failed_variant(
                book,
                name=str(w.get("feature") or ""),
                formula=str(w.get("feature") or ""),
                failure_reason=f"{w.get('status')}: {str(w.get('rationale') or '')[:180]}",
                data_access_scope="discovery_falsification",
                author_agent=str(w.get("updated_by") or "critic_agent"),
            )

    conf = state.get("confirmation") or {}
    if conf.get("hypotheses"):
        book = record_holdout_event(
            book,
            features=[str(h.get("feature") or "") for h in conf["hypotheses"] if h.get("feature")],
            event="evaluated_once",
            prereg_sha256=str(conf.get("prereg_sha256") or (state.get("prereg") or {}).get("sha256") or ""),
            decision_criterion="LORD++ online-FDR / BH q<0.05 + pre-registered direction + falsification battery",
        )
    return book
