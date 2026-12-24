"""Comprehensive intermediate-artifact and report verification suite (TRIPOD+AI / STROBE / AoU privacy).

Audits generated prose, Markdown tables, citations, cross-analysis consistency disclosures, causal/overclaim
language, TRIPOD+AI reporting completeness, and All of Us small-cell/identifier privacy — producing both a
structured ``verification_audit`` JSON report and concise repair instructions for ``GroundingGuardedReviser``.
"""

from __future__ import annotations

import re
from typing import Any

from codas.agents.evidence_ledger import build_ledger
from codas.agents.grounding import chance_claim_conflict, engine_numbers, ungrounded_claims
from codas.aou.privacy import aou_mode
from codas.core import literature

# Strong unhedged causal or deployment claims forbidden for observational/exploratory discovery reports.
_OVERCLAIM_PATTERNS = (
    (re.compile(r"\b(?:proves?|proved|proven)\s+(?:that\s+)?(?:a\s+)?caus", re.I), "claims causal proof"),
    (re.compile(r"\bready\s+for\s+(?:immediate\s+)?clinical\s+deployment\b", re.I), "claims deployment readiness"),
    (re.compile(r"\bdefinitively\s+(?:causes?|prevents?|treats?|cures?)\b", re.I), "unhedged definitive causal claim"),
    (re.compile(r"\bshould\s+be\s+used\s+(?:now\s+)?(?:to\s+diagnose|for\s+clinical\s+screening)\b", re.I),
     "premature clinical screening directive"),
)

# Minimum TRIPOD+AI / STROBE reporting sections checked deterministically in the final report.
_TRIPOD_CHECKS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sample_and_design", re.compile(r"\b(?:participants?|cohort|prospective|follow[- ]?up|discovery|baseline)\b", re.I)),
    ("confounders_and_missingness", re.compile(r"\b(?:confound|adjust|covariat|imput|missing)\b", re.I)),
    ("effect_sizes_and_uncertainty", re.compile(r"(?:95%\s*CI|confidence\s+interval|\bHR\b|\brho\b|\bAUC\b|C-index|R\^?2)", re.I)),
    ("incumbent_or_multivariable", re.compile(r"\b(?:multivariable|incumbent|incremental|benchmark|decision\s+curve|DCA)\b", re.I)),
    ("limitations_and_sensitivity", re.compile(r"\b(?:limitation|sensitivity|E-value|reverse\s+causation|wear|adherence|lag|bias)\b", re.I)),
    ("exploratory_framing", re.compile(r"\b(?:exploratory|hypothesis[- ]generating|observational|cannot\s+establish\s+caus|not\s+causal|holdout|replication)\b", re.I)),
)

_DISCLOSURE_TERMS: dict[str, tuple[str, ...]] = {
    "sign_flip": ("sign", "flip", "revers", "oppos", "paradox", "attenuat", "confound"),
    "between_person_only": ("between-person", "within-person", "trait", "null"),
    "incumbent_collapse": ("incumbent", "no incremental", "not improve", "did not improve", "attenuat", "collinear", "redundant"),
    "reverse_causation_risk": ("reverse causation", "lag", "landmark", "prodromal", "attenuat"),
    "wear_proxy_risk": ("wear", "adherence", "attenuat", "proxy"),
    "weak_e_value": ("e-value", "unmeasured confounding", "modest"),
    "prodromal_onset": ("prodromal", "trajectory", "reverse causation", "pre-diagnostic"),
}

_SMALL_CELL_PROSE = re.compile(
    r"(?<![\d.,<=])([1-9]|1\d|20)(\s+(?:participants?|people|persons?|patients?|cases?|controls?|events?)\b)",
    re.I,
)
_PERSON_ID = re.compile(r"(?<![\d.])2\d{11}(?![\d.])")


def _extra_engine_numbers(state: dict[str, Any], ledger: dict[str, Any] | None = None) -> set[float]:
    """Collect additional deterministic floats from evidence_ledger and synthesized phenotypes."""
    vals: set[float] = set()

    def walk(obj: Any) -> None:
        if isinstance(obj, bool) or obj is None:
            return
        if isinstance(obj, (int, float)):
            if obj == obj:  # not NaN
                vals.add(float(obj))
        elif isinstance(obj, dict):
            for v in obj.values():
                walk(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                walk(v)

    walk(ledger if ledger is not None else state.get("evidence_ledger"))
    walk(state.get("synthesized_phenotypes"))
    return vals


def verify_report(report: str, state: dict[str, Any]) -> dict[str, Any]:
    """Run all deterministic verification checks on a draft or final report."""
    text = str(report or "")
    fact_sheet = state.get("fact_sheet")
    # Build lossless ledger first so all round/analysis/sensitivity numbers are verified as engine values.
    ledger, flags, _board = build_ledger(state)
    engine_vals = engine_numbers(
        fact_sheet,
        (state.get("latest_report") or {}).get("candidates"),
        state.get("rounds"),
        state.get("analyses"),
    ) | _extra_engine_numbers(state, ledger)

    ungrounded, total_nums = ungrounded_claims(text, engine_vals)
    store = state.get("literature_store") or {}
    cited = literature.tokens(text)
    unverified_citations = [k for k in cited if k not in store]
    conflict = chance_claim_conflict(text, fact_sheet) or ""

    # Cross-analysis consistency disclosure check: require disclosure within a +/-600 char local window
    # around at least one mention of the flagged feature (not merely anywhere in a 45k-char document).
    lower = text.lower()
    undisclosed: list[dict[str, str]] = []
    for fl in flags:
        feat = str(fl.get("feature") or "")
        kind = str(fl.get("kind") or "")
        if not feat:
            continue
        f_low = feat.lower()
        positions = [m.start() for m in re.finditer(re.escape(f_low), lower)]
        if not positions:
            continue
        terms = _DISCLOSURE_TERMS.get(kind, ())
        if terms:
            disclosed = any(
                any(t in lower[max(0, pos - 600): min(len(lower), pos + len(f_low) + 600)] for t in terms)
                for pos in positions
            )
            if not disclosed:
                undisclosed.append({"feature": feat, "kind": kind, "detail": str(fl.get("detail") or "")})

    # Causal / deployment overclaim check
    overclaims = [label for pat, label in _OVERCLAIM_PATTERNS if pat.search(text)]

    # TRIPOD+AI / STROBE completeness checklist
    tripod = {name: bool(pat.search(text)) for name, pat in _TRIPOD_CHECKS}
    missing_tripod = [name for name, ok in tripod.items() if not ok]

    # Privacy check in AoU mode
    privacy_issues: list[str] = []
    if aou_mode():
        if _SMALL_CELL_PROSE.search(text):
            privacy_issues.append("unmasked participant/event count 1-20 in prose")
        if _PERSON_ID.search(text):
            privacy_issues.append("12-digit identifier-like number detected")

    critical_ok = not (ungrounded or unverified_citations or conflict or overclaims or privacy_issues)
    checks_total = 6 + len(_TRIPOD_CHECKS)
    checks_passed = (
        int(not ungrounded)
        + int(not unverified_citations)
        + int(not conflict)
        + int(not undisclosed)
        + int(not overclaims)
        + int(not privacy_issues)
        + sum(tripod.values())
    )
    return {
        "passed": bool(critical_ok and not undisclosed),
        "score_pct": round(100.0 * checks_passed / checks_total, 1),
        "numbers_checked": total_nums,
        "ungrounded": [{"keyword": k, "value": v} for k, v in ungrounded[:20]],
        "unverified_citations": unverified_citations[:20],
        "chance_conflict": conflict,
        "undisclosed_flags": undisclosed[:10],
        "overclaim_flags": overclaims,
        "tripod_checklist": tripod,
        "missing_tripod": missing_tripod,
        "privacy_issues": privacy_issues,
        "ledger_candidates": len(ledger),
    }


def format_repair_feedback(audit: dict[str, Any] | None) -> str:
    """Actionable bullet list for GroundingGuardedReviser; empty string when clean."""
    if not audit:
        return ""
    lines: list[str] = []
    ungrounded = audit.get("ungrounded") or []
    if ungrounded:
        items = ", ".join(f"{x['keyword']} {x['value']:g}" for x in ungrounded[:10])
        lines.append(f"- Ungrounded statistic figures (not produced by the engine): {items}. "
                     "Remove them or replace with exact engine/evidence-board values.")
    unverified = audit.get("unverified_citations") or []
    if unverified:
        lines.append(f"- Unretrieved citation keys: {', '.join(unverified[:10])}. "
                     "Remove them or replace only with retrieved [PMID:...]/[DOI:...] keys.")
    if audit.get("chance_conflict"):
        lines.append(f"- Predictive claim conflict: {audit['chance_conflict']}")
    for fl in audit.get("undisclosed_flags") or []:
        lines.append(f"- Undisclosed cross-check caveat for {fl['feature']} ({fl['kind']}): {fl['detail']}. "
                     "Explicitly disclose this caveat in the candidate's section and Limitations.")
    for oc in audit.get("overclaim_flags") or []:
        lines.append(f"- Overclaim language ({oc}): rephrase using exploratory/observational framing.")
    missing_t = audit.get("missing_tripod") or []
    if missing_t:
        lines.append(f"- TRIPOD+AI / STROBE checklist items missing: {', '.join(missing_t)}. "
                     "Briefly include these grounded elements from the Fact Sheet and Evidence Board.")
    for pi in audit.get("privacy_issues") or []:
        lines.append(f"- Privacy issue: {pi} (mask counts 1-20 as <=20 and remove identifiers).")
    return "\n".join(lines)
