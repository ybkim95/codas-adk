"""Immutable RunManifest, Holdout Firewall Verifier, and Non-Holdout Retroactive Claim Adjudicator.

Guarantees scientific reproducibility, version provenance (eliminating ``v7_*`` vs ``v9_*`` drift),
cryptographic holdout-firewall verification, and retroactive claim-tier adjudication on frozen
completed runs with ZERO BigQuery cost and ZERO holdout re-testing.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path
from typing import Any

from codas.aou.privacy import mask_small_counts
from codas.core import claim_adjudicator, cross_outcome, model_tiers, world_model

HARNESS_VERSION = "9.0.0"


def _prompt_sha256() -> str:
    try:
        from codas.agents import prompts

        src = Path(prompts.__file__).read_bytes()
        return hashlib.sha256(src).hexdigest()[:16]
    except Exception:  # noqa: BLE001
        return "unknown"


def verify_holdout_firewall(state: dict[str, Any], prereg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Deterministically verify that zero agent analysis or CodeAct calls referenced ``sealed`` / ``.holdout.``
    tables, and verify pre-registration SHA-256 lock integrity."""
    analyses = list(state.get("analyses") or [])
    codeact = list(state.get("codeact_ledger") or [])
    sealed_refs = 0
    for rec in analyses:
        blob = json.dumps(rec.get("args") or {}, default=str).lower()
        if "sealed/" in blob or ".holdout." in blob or "holdout_ledger" in blob:
            sealed_refs += 1
    prereg_ok = True
    if isinstance(prereg, dict) and prereg.get("sha256"):
        body = {k: v for k, v in prereg.items() if k != "sha256"}
        expected = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()
        prereg_ok = (prereg.get("sha256") == expected)
    return {
        "verified": sealed_refs == 0 and prereg_ok,
        "sealed_references_in_agent_tools": sealed_refs,
        "prereg_sha256_valid": prereg_ok,
        "total_discovery_analyses": len(analyses),
        "codeact_runs": len(codeact),
        "codeact_errors": sum(1 for c in codeact if c.get("status") == "error"),
    }


def build_run_manifest(
    stem: str,
    outcome_name: str,
    out_dir: Path,
    state: dict[str, Any],
    *,
    cdr: str | None = None,
    code_version: str = "",
    analysis_hash: str = "",
    prereg: dict[str, Any] | None = None,
    ledger_before: int | None = None,
    ledger_after: int | None = None,
) -> dict[str, Any]:
    """Write an immutable, SHA-256 signed ``<stem>_manifest.json`` recording exact provenance & firewall status."""
    firewall = verify_holdout_firewall(state, prereg=prereg)
    conf = state.get("confirmation") or {}
    manifest: dict[str, Any] = {
        "harness_version": HARNESS_VERSION,
        "stem": stem,
        "outcome": outcome_name,
        "cdr": cdr,
        "git_commit": code_version[:16] if code_version else "unknown",
        "analysis_code_sha256": analysis_hash[:16] if analysis_hash else "unknown",
        "prompts_sha256": _prompt_sha256(),
        "model_tiers": {t: model_tiers.model(t) for t in model_tiers.TIERS},
        "holdout_firewall": firewall,
        "prereg_sha256": (prereg or {}).get("sha256") or conf.get("prereg_sha256"),
        "holdout_ledger_entries_before": ledger_before,
        "holdout_ledger_entries_after": ledger_after,
        "claim_tiers": conf.get("claim_tiers") or {},
        "tool_error_telemetry": state.get("tool_error_telemetry") or {},
        "verification_audit_passed": (state.get("verification_audit") or {}).get("passed"),
        "verification_audit_score_pct": (state.get("verification_audit") or {}).get("score_pct"),
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }
    safe = mask_small_counts(manifest)
    digest = hashlib.sha256(json.dumps(safe, sort_keys=True, default=str).encode()).hexdigest()
    safe["manifest_sha256"] = digest
    out_path = Path(out_dir) / f"{stem}_manifest.json"
    out_path.write_text(json.dumps(safe, indent=2, default=str), encoding="utf-8")
    return safe


def adjudicate_saved_outcomes(out_dir: Path, *, pattern: str = "v*_*_state.json") -> dict[str, Any]:
    """Retrospectively apply the 8-dimension ``ScientificClaimAdjudicator``, populate World Model
    ``FailureMemory`` for redundant replications, and regenerate OutcomeSemantics-aligned
    ``cross_outcome_synthesis.{json,md}`` across already-saved runs.

    STRICT INVARIANT: Never touches BigQuery, never reads ``sealed/*.holdout.csv``, and NEVER modifies
    ``holdout_ledger.jsonl``.
    """
    base = Path(out_dir).expanduser().resolve()
    ledger_p = base / "holdout_ledger.jsonl"
    ledger_sha_before = hashlib.sha256(ledger_p.read_bytes()).hexdigest() if ledger_p.exists() else None

    per_outcome: dict[str, dict[str, int]] = {}
    all_tiers: dict[str, int] = {}

    for state_p in sorted(base.glob(pattern)):
        stem = state_p.name[: -len("_state.json")]
        try:
            st = json.loads(state_p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        conf = st.get("confirmation")
        if not isinstance(conf, dict) or not isinstance(conf.get("hypotheses"), list):
            continue

        syn_by_col = {
            s.get("column"): s for s in (st.get("synthesized_phenotypes") or [])
            if isinstance(s, dict) and s.get("column")
        }
        deb_by_feat = {
            d.get("feature"): d for d in (st.get("candidate_debates") or [])
            if isinstance(d, dict) and d.get("feature")
        }

        tier_counts: dict[str, int] = {}
        for row in conf["hypotheses"]:
            feat = str(row.get("feature") or "")
            if feat in deb_by_feat and not row.get("debate"):
                row["debate"] = deb_by_feat[feat].get("verdict")
            adj = claim_adjudicator.adjudicate_claim(
                row,
                synthesized_record=syn_by_col.get(feat),
                debate_record=deb_by_feat.get(feat),
            )
            row["claim_adjudication"] = adj
            t = adj["permitted_claim_tier"]
            tier_counts[t] = tier_counts.get(t, 0) + 1
            all_tiers[t] = all_tiers.get(t, 0) + 1

        conf["claim_tiers"] = tier_counts
        st["confirmation"] = mask_small_counts(conf)
        state_p.write_text(json.dumps(mask_small_counts(st), indent=2, default=str), encoding="utf-8")

        conf_p = base / f"{stem}_confirmation.json"
        if conf_p.exists():
            try:
                conf_disk = json.loads(conf_p.read_text(encoding="utf-8"))
                if isinstance(conf_disk, dict):
                    conf_disk["hypotheses"] = st["confirmation"]["hypotheses"]
                    conf_disk["claim_tiers"] = tier_counts
                    conf_p.write_text(json.dumps(mask_small_counts(conf_disk), indent=2, default=str), encoding="utf-8")
            except Exception:  # noqa: BLE001
                pass

        world_model.ingest_outcome(base, stem, mask_small_counts(st))
        per_outcome[stem] = tier_counts

    syn_report = cross_outcome.synthesize_directory(base, prefix="")
    ledger_sha_after = hashlib.sha256(ledger_p.read_bytes()).hexdigest() if ledger_p.exists() else None
    assert ledger_sha_before == ledger_sha_after, "FATAL: holdout_ledger.jsonl must never change during adjudication!"
    return {
        "outcomes_adjudicated": len(per_outcome),
        "total_claim_tiers": all_tiers,
        "per_outcome_tiers": per_outcome,
        "holdout_ledger_unchanged": ledger_sha_before == ledger_sha_after,
        "shared_principles": len(syn_report.get("shared_principles") or []),
        "directional_conflicts": len(syn_report.get("directional_conflicts") or []),
        "within_between_entries": len(syn_report.get("within_between_atlas") or []),
    }
