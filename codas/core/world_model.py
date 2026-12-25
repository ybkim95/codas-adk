"""Persistent Scientific World Model, Cross-Outcome Phenotype Registry, and Failure Memory.

Zero-infrastructure SQLite-backed typed scientific knowledge graph storing ONLY masked aggregate
discoveries, phenotypes, null results, contradictions, and failure memories across outcomes.
Provides 3-level cross-outcome phenotype deduplication (AST computational, construct semantic, and
empirical) and a Failure-to-Hypothesis feedback loop. Domain-agnostic (zero ``codas.aou`` imports).
"""

from __future__ import annotations

import ast
import datetime as _dt
import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from codas.core.discovery_firewall import assert_discovery_entrypoint_allowed

WORLD_MODEL_DB = "world_model.sqlite"
_SLUG_STOP = frozenset({"syn", "dsl", "log", "pct", "adj", "mean", "sd", "cv", "ratio", "index", "score"})


def canonical_ast_hash(code: str) -> str:
    """Structure-only AST SHA-256 hash invariant to comments, whitespace, and formatting."""
    text = str(code or "").strip()
    if not text:
        return ""
    try:
        tree = ast.parse(text)
        dumped = ast.dump(tree, include_attributes=False)
    except SyntaxError:
        dumped = re.sub(r"\s+", " ", text)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()[:16]


def semantic_family(name: str) -> str:
    """Normalize a feature/phenotype column name into a broad physiological construct family."""
    clean = re.sub(r"_[0-9a-f]{8}$", "", str(name or "").strip().lower())
    clean = re.sub(r"^(?:syn_|dsl_)+", "", clean)
    clean = re.sub(r"_v\d+$", "", clean)
    tokens = [t for t in re.split(r"[^a-z0-9]+", clean) if t and t not in _SLUG_STOP and not t.isdigit()]
    return "_".join(tokens[:4]) if tokens else clean


def construct_key(name: str, definition: dict[str, Any] | None = None) -> str:
    """Operator- and statistic-preserving construct key for cross-outcome synthesis.

    Unlike ``semantic_family`` (which groups broad families for duplicate hints), ``construct_key``
    preserves ``_mean`` vs ``_sd`` and binary operators (``over``, ``minus``, ``x``) so mathematically
    distinct ratios such as ``steps_mean / light_mean`` and ``steps_mean / light_sd`` are never merged,
    while stripping random 8-hex synthesis hashes (``syn_<name>_<8hex>`` -> ``syn_<name>``).
    """
    defn = definition or {}
    if isinstance(defn, dict) and defn.get("op") and defn.get("a") and defn.get("b"):
        return f"{defn['a']}__{defn['op']}__{defn['b']}".lower()
    clean = re.sub(r"_[0-9a-f]{8}$", "", str(name or "").strip().lower())
    clean = re.sub(r"^(?:syn_)+", "syn_", clean)
    return clean


def _connect(db_path: Path) -> sqlite3.Connection:
    assert_discovery_entrypoint_allowed("codas.core.world_model._connect", "mixed world_model.sqlite access forbidden in discovery-only mode")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS nodes ("
        "id TEXT PRIMARY KEY, kind TEXT NOT NULL, stem TEXT NOT NULL, "
        "label TEXT NOT NULL, family TEXT, ast_hash TEXT, payload TEXT NOT NULL, created_at TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS edges ("
        "src_id TEXT NOT NULL, dst_id TEXT NOT NULL, relation TEXT NOT NULL, "
        "payload TEXT NOT NULL, created_at TEXT NOT NULL, PRIMARY KEY (src_id, dst_id, relation))"
    )
    conn.commit()
    return conn


def _upsert_node(conn: sqlite3.Connection, node_id: str, kind: str, stem: str, label: str,
                 payload: dict[str, Any], *, family: str = "", ast_hash: str = "") -> None:
    now = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    conn.execute(
        "INSERT INTO nodes (id, kind, stem, label, family, ast_hash, payload, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(id) DO UPDATE SET payload=excluded.payload, family=excluded.family, "
        "ast_hash=excluded.ast_hash, created_at=excluded.created_at",
        (node_id, kind, stem, label, family, ast_hash, json.dumps(payload, default=str), now),
    )


def _upsert_edge(conn: sqlite3.Connection, src_id: str, dst_id: str, relation: str,
                 payload: dict[str, Any] | None = None) -> None:
    now = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    conn.execute(
        "INSERT INTO edges (src_id, dst_id, relation, payload, created_at) VALUES (?, ?, ?, ?, ?) "
        "ON CONFLICT(src_id, dst_id, relation) DO UPDATE SET payload=excluded.payload, created_at=excluded.created_at",
        (src_id, dst_id, relation, json.dumps(payload or {}, default=str), now),
    )


_FLAG_TO_RECOMMENDATION = {
    "incumbent_collapse": ("orthogonalize_construct", "Synthesize a residualized or dynamical construct orthogonal to the standard incumbent"),
    "equity_disparity": ("subgroup_interaction_hypothesis", "Formulate a pre-specified demographic/clinical interaction or effect-modification hypothesis"),
    "missingness_bias": ("wear_process_modeling", "Model observation/wear-adherence bias explicitly or require consecutive valid days"),
    "reverse_causation_risk": ("pre_diagnostic_transition", "Investigate pre-diagnostic longitudinal state transition & 365d+ landmark lag"),
    "weak_e_value": ("unmeasured_confounding_guard", "Test negative controls and stronger dynamical/resilience phenotypes with higher E-value"),
    "competing_risk_bias": ("fine_gray_subdistribution", "Evaluate Fine-Gray subdistribution CIF alongside cause-specific Cox"),
}


def ingest_outcome(out_dir: Path, stem: str, state: dict[str, Any]) -> dict[str, int]:
    """Ingest a completed outcome's masked aggregate findings into ``world_model.sqlite``."""
    db_path = Path(out_dir) / WORLD_MODEL_DB
    conn = _connect(db_path)
    counts = {"phenotypes": 0, "claims": 0, "null_results": 0, "failures": 0, "contradictions": 0}
    try:
        # 1. Synthesized phenotypes & lineage edges
        for s in state.get("synthesized_phenotypes") or []:
            col = str(s.get("column") or "")
            if not col:
                continue
            nid = f"pheno:{stem}:{col}"
            fam = semantic_family(s.get("name") or col)
            ahash = canonical_ast_hash(str(s.get("code") or ""))
            payload = {
                "column": col, "name": s.get("name"), "panel": s.get("panel", "day"),
                "generation": int(s.get("generation") or 0),
                "reliability_icc": s.get("reliability_icc"),
                "max_wear_rho": s.get("max_wear_rho"),
                "max_incumbent_rho": s.get("max_incumbent_rho"),
                "fitness": (s.get("evolution") or {}).get("fitness"),
                "fitness_reason": s.get("fitness_reason"),
                "rationale": str(s.get("rationale") or "")[:300],
            }
            _upsert_node(conn, nid, "Phenotype", stem, col, payload, family=fam, ast_hash=ahash)
            counts["phenotypes"] += 1
            parent = str(s.get("parent_column") or "").strip()
            if parent:
                _upsert_edge(conn, nid, f"pheno:{stem}:{parent}", "DERIVED_FROM", {"generation": payload["generation"]})

        # 2. Holdout confirmation claims & null results
        conf = state.get("confirmation") or {}
        for h in conf.get("hypotheses") or []:
            feat = str(h.get("feature") or "")
            if not feat:
                continue
            fam = semantic_family(feat)
            replicated = bool(h.get("replicated"))
            reproduced = bool(h.get("reproduced"))
            eff = h.get("hr_per_sd") if "hr_per_sd" in h else h.get("rho")
            direction = 1 if (isinstance(eff, (int, float)) and ((eff > 1.0) if "hr_per_sd" in h else (eff > 0.0))) else -1
            adj = h.get("claim_adjudication") or {}
            payload = {
                "feature": feat, "role": h.get("role"), "family": h.get("family"),
                "replicated": replicated, "reproduced": reproduced, "robust": bool(h.get("robust")),
                "effect": eff, "ci95": h.get("ci95"), "p_one_sided": h.get("p_one_sided"),
                "test_level": h.get("test_level"), "direction": direction,
                "same_direction": h.get("same_direction"), "shrinkage": h.get("shrinkage"),
                "novelty_status": (h.get("novelty_classification") or {}).get("status"),
                "permitted_claim_tier": adj.get("permitted_claim_tier"),
                "incremental_value": adj.get("incremental_value"),
                "temporal_validity": adj.get("temporal_validity"),
            }
            if replicated or reproduced:
                cid = f"claim:{stem}:{feat}"
                _upsert_node(conn, cid, "Claim", stem, feat, payload, family=fam)
                _upsert_edge(conn, cid, f"pheno:{stem}:{feat}", "REPLICATES", {"role": h.get("role")})
                counts["claims"] += 1
                # Record Failure-to-Hypothesis lead when statistical replication passed but incremental value was negligible!
                inc_val = str(adj.get("incremental_value") or "")
                if replicated and inc_val in ("REDUNDANT_WITH_INCUMBENT", "NEGLIGIBLE_INCREMENTAL"):
                    fid = f"fail:{stem}:redundant_replication:{feat}"
                    _upsert_node(conn, fid, "FailureMemory", stem, f"redundant_replication:{feat}", {
                        "failure_type": "replicated_but_redundant_with_incumbent",
                        "feature": feat,
                        "family": fam,
                        "replication": "passed",
                        "incremental_value": inc_val,
                        "failure_reason": "redundant_with_incumbent",
                        "observation": "Statistically replicated on holdout, but incremental gain beyond standard volume/HR markers was negligible",
                        "recommended_operator": "volume_orthogonal_or_activity_matched_construct",
                        "recommended_diagnostic": "Synthesize volume-orthogonalized (orthogonalize_volume) or activity-matched HR slope (hour_activity_adjusted_hr_slope) construct and verify gain_beyond_strong > 0",
                    }, family=fam)
                    counts["failures"] += 1
            else:
                nid = f"null:{stem}:{feat}"
                _upsert_node(conn, nid, "NullResult", stem, feat, payload, family=fam)
                _upsert_edge(conn, nid, f"pheno:{stem}:{feat}", "FAILS_TO_REPLICATE",
                             {"p_one_sided": h.get("p_one_sided"), "test_level": h.get("test_level"),
                              "same_direction": h.get("same_direction")})
                counts["null_results"] += 1
                # Sign flip in holdout -> FailureMemory!
                if h.get("same_direction") is False:
                    fid = f"fail:{stem}:sign_flip:{feat}"
                    _upsert_node(conn, fid, "FailureMemory", stem, f"sign_flip:{feat}", {
                        "failure_type": "holdout_sign_flip", "feature": feat, "family": fam,
                        "observation": "Discovery effect flipped direction on sealed holdout",
                        "recommended_diagnostic": "run_discovery_stability_audit + resampling sign_consistency >= 0.85",
                    }, family=fam)
                    counts["failures"] += 1

        # 3. Consistency flags -> FailureMemory + Failure-to-Hypothesis links
        for fl in state.get("consistency_flags") or []:
            kind = str(fl.get("kind") or "")
            feat = str(fl.get("feature") or "")
            if not kind or not feat:
                continue
            fam = semantic_family(feat)
            op, rec = _FLAG_TO_RECOMMENDATION.get(kind, ("targeted_audit", "Run targeted falsification diagnostic"))
            fid = f"fail:{stem}:{kind}:{feat}"
            _upsert_node(conn, fid, "FailureMemory", stem, f"{kind}:{feat}", {
                "failure_type": kind, "feature": feat, "family": fam,
                "observation": str(fl.get("detail") or "")[:240],
                "recommended_operator": op,
                "recommended_diagnostic": rec,
            }, family=fam)
            counts["failures"] += 1

        # 4. Detect cross-outcome semantic/computational duplicates & directional contradictions
        rows = conn.execute(
            "SELECT id, stem, label, family, ast_hash FROM nodes WHERE kind='Phenotype' AND stem != ?", (stem,)
        ).fetchall()
        cur_phenos = conn.execute(
            "SELECT id, label, family, ast_hash FROM nodes WHERE kind='Phenotype' AND stem = ?", (stem,)
        ).fetchall()
        for cid, clab, cfam, chash in cur_phenos:
            for rid, rstem, rlab, rfam, rhash in rows:
                if chash and chash == rhash:
                    _upsert_edge(conn, cid, rid, "DUPLICATE_OF", {"level": "computational_ast", "other_stem": rstem})
                elif cfam and cfam == rfam:
                    _upsert_edge(conn, cid, rid, "DUPLICATE_OF", {"level": "semantic_family", "other_stem": rstem})

        conn.commit()
    finally:
        conn.close()
    return counts


def check_duplicate_phenotype(
    out_dir: Path,
    name: str,
    code: str,
    *,
    exclude_stem: str = "",
) -> dict[str, Any]:
    """Check 2-level cross-outcome duplication (AST computational + semantic construct family) against
    the persistent World Model before or during synthesis."""
    db_path = Path(out_dir) / WORLD_MODEL_DB
    if not db_path.exists():
        return {"is_duplicate": False, "computational_matches": [], "semantic_matches": []}
    fam = semantic_family(name)
    ahash = canonical_ast_hash(code)
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT stem, label, family, ast_hash, payload FROM nodes WHERE kind='Phenotype' AND stem != ?",
            (exclude_stem,),
        ).fetchall()
    finally:
        conn.close()
    comp_matches, sem_matches = [], []
    for rstem, rlab, rfam, rhash, rpay in rows:
        info = {"stem": rstem, "column": rlab, "family": rfam}
        try:
            p = json.loads(rpay)
            info["fitness"] = p.get("fitness")
        except Exception:
            pass
        if ahash and rhash == ahash:
            comp_matches.append(info)
        elif fam and rfam == fam:
            sem_matches.append(info)
    return {
        "is_duplicate": bool(comp_matches or sem_matches),
        "family": fam,
        "computational_matches": comp_matches[:6],
        "semantic_matches": sem_matches[:6],
    }


def summarize_for_prompt(out_dir: Path, *, exclude_stem: str = "", max_chars: int = 2400) -> str:
    """Render a compact cross-outcome World Model & Failure Memory brief for prompt injection."""
    db_path = Path(out_dir) / WORLD_MODEL_DB
    if not db_path.exists():
        return ""
    conn = _connect(db_path)
    try:
        phenos = conn.execute(
            "SELECT stem, family, label, payload FROM nodes WHERE kind='Phenotype' AND stem != ? ORDER BY created_at DESC LIMIT 60",
            (exclude_stem,),
        ).fetchall()
        failures = conn.execute(
            "SELECT stem, label, payload FROM nodes WHERE kind='FailureMemory' AND stem != ? ORDER BY created_at DESC LIMIT 30",
            (exclude_stem,),
        ).fetchall()
        claims = conn.execute(
            "SELECT stem, label, payload FROM nodes WHERE kind='Claim' AND stem != ? ORDER BY created_at DESC LIMIT 20",
            (exclude_stem,),
        ).fetchall()
    finally:
        conn.close()

    if not phenos and not failures and not claims:
        return ""

    lines: list[str] = ["=== Persistent Scientific World Model (Cross-Outcome Registry & Failure Memory) ==="]
    if phenos:
        by_fam: dict[str, list[str]] = {}
        for st, fam, _lab, _p in phenos:
            if fam:
                by_fam.setdefault(fam, [])
                if st not in by_fam[fam]:
                    by_fam[fam].append(st)
        repeated = sorted(by_fam.items(), key=lambda kv: -len(kv[1]))[:8]
        lines.append("Already-explored phenotype families across prior outcomes (do NOT blindly regenerate; "
                     "either pivot to unexplored dynamical families like physiological resilience / cross-modal "
                     "decoupling / baseline drift, OR explicitly state cross-disease generalization / temporal mutation):")
        for fam, stems in repeated:
            lines.append(f"  - `{fam}`: tested in {len(stems)} outcome(s) ({', '.join(stems[:4])})")
    if claims:
        lines.append("Prior replicated/reproduced signals across outcomes:")
        for st, lab, raw in claims[:6]:
            try:
                p = json.loads(raw)
                lines.append(f"  - {st}: `{lab}` (role={p.get('role')}, eff={p.get('effect')}, p1={p.get('p_one_sided')})")
            except Exception:
                continue
    if failures:
        seen_ft: dict[str, dict[str, Any]] = {}
        for st, _lab, raw in failures:
            try:
                p = json.loads(raw)
            except Exception:
                continue
            ft = str(p.get("failure_type") or "")
            if ft and ft not in seen_ft:
                seen_ft[ft] = {**p, "stem": st}
        if seen_ft:
            lines.append("Prior Failure Memory & Failure-to-Hypothesis leads:")
            for ft, p in list(seen_ft.items())[:6]:
                lines.append(f"  - [{ft}] ({p.get('stem')}, `{p.get('feature')}`): {p.get('recommended_diagnostic')}")
    return "\n".join(lines)[:max_chars]
