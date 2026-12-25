"""Comprehensive intermediate-artifact and report verification suite (TRIPOD+AI / STROBE / AoU privacy).

Audits generated prose, Markdown tables, citations, cross-analysis consistency disclosures, causal/overclaim
language, TRIPOD+AI reporting completeness, and All of Us small-cell/identifier privacy — producing both a
structured ``verification_audit`` JSON report and concise repair instructions for ``GroundingGuardedReviser``.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable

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
    (re.compile(r"\b(?:primary\s+)?validated\s+mechanistic\s+biomarkers?\b", re.I),
     "claims validated mechanistic biomarker from observational data without mechanistic proof"),
    (re.compile(r"\bmechanistically\s+validated\s+biomarkers?\b", re.I),
     "claims mechanistic validation without experimental/physiological/genetic proof"),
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
    "ph_violation": ("proportional hazard", "schoenfeld", "time-varying", "non-proportional", "early", "late"),
    "missingness_bias": ("missing", "complete-case", "imput", "ascertainment"),
    "equity_disparity": ("equity", "fairness", "subgroup", "disparit", "heterogeneit", "sex", "age"),
    "competing_risk_bias": ("competing", "fine-gray", "fine–gray", "subdistribution", "mortality", "death", "cif"),
}

_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "were", "was", "are", "not", "but", "have", "has",
    "been", "into", "over", "after", "before", "between", "within", "across", "among", "during", "using",
    "study", "studies", "cohort", "data", "analysis", "results", "associated", "association", "risk",
    "model", "models", "effect", "effects", "higher", "lower", "more", "less", "than", "also", "may",
    "can", "could", "should", "such", "other", "these", "those", "their", "which", "where", "when",
})

_NON_VERIFIABLE_BOUNDARY_RE = re.compile(
    r"\b(?:external\s+(?:cohort|validation|replication)|randomi[sz]ed|interventional|causal\s+inference|"
    r"cannot\s+(?:establish|prove)\s+caus|observational\s+(?:design|study|nature)|unmeasured\s+confound|"
    r"mechanistic\s+(?:validation|studies)|uk\s+biobank|prospective\s+trial)\b",
    re.I,
)


def _content_tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in _STOPWORDS}


def audit_citation_alignment(text: str, store: dict[str, Any]) -> list[dict[str, Any]]:
    """Tier-2 literature audit: verify each cited [PMID:...]/[DOI:...] shares substantive biomedical
    content tokens with the sentence citing it (catches real-key misattribution hallucinations)."""
    if not store:
        return []
    warnings: list[dict[str, Any]] = []
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    for sent in sentences:
        keys = literature.tokens(sent)
        if not keys:
            continue
        sent_tokens = _content_tokens(re.sub(r"\[(?:PMID|DOI):[^\]]+\]", " ", sent))
        if len(sent_tokens) < 3:
            continue
        for key in keys:
            paper = store.get(key)
            if not isinstance(paper, dict):
                continue
            ref_text = f"{paper.get('title') or ''} {paper.get('abstract') or ''}"
            ref_tokens = _content_tokens(ref_text)
            if len(ref_tokens) < 4:
                continue
            overlap = sent_tokens & ref_tokens
            if not overlap:
                warnings.append({
                    "citation": key,
                    "paper_title": str(paper.get("title") or "")[:140],
                    "sentence": sent.strip()[:200],
                    "reason": "zero biomedical lexical overlap between citing sentence and retrieved title/abstract",
                })
    return warnings[:10]


_CONTRAST_CUES = re.compile(
    r"\b(?:in\s+contrast|contrary\s+to|unlike|whereas|however|although|null\s+finding|no\s+association|"
    r"failed\s+to\s+(?:find|show|replicate)|did\s+not\s+(?:find|show|replicate)|inconsistent\s+with)\b",
    re.I,
)
_NULL_PAPER_RE = re.compile(
    r"\b(?:no\s+(?:significant\s+)?(?:association|relationship|effect|link|evidence)|"
    r"not\s+(?:significantly\s+)?associated|failed\s+to\s+(?:show|demonstrate|find)|null\s+association)\b",
    re.I,
)
_POSITIVE_CLAIM_RE = re.compile(
    r"\b(?:significantly\s+(?:increas\w*|elevat\w*|associat\w*|predict\w*)|"
    r"strong(?:ly)?\s+(?:predict\w*|associat\w*)|"
    r"positively\s+associated|higher\s+risk|increased\s+(?:risk|incidence|hazard))\b",
    re.I,
)
_PROTECTIVE_PAPER_RE = re.compile(
    r"\b(?:protective|inversely\s+associated|lower\s+(?:risk|incidence|hazard|mortality)|"
    r"reduced\s+(?:risk|incidence|hazard|mortality)|decreased\s+(?:risk|incidence|hazard))\b",
    re.I,
)
_HARMFUL_CLAIM_RE = re.compile(
    r"\b(?:increas(?:es|ed|ing)\s+(?:risk|incidence|hazard|mortality)|higher\s+(?:risk|incidence|hazard|mortality)|"
    r"elevated\s+risk|positively\s+associated\s+with\s+(?:risk|disease|incident))\b",
    re.I,
)


def _extract_citation_pairs(text: str, store: dict[str, Any], limit: int = 16) -> list[dict[str, str]]:
    pairs: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for sent in re.split(r"(?<=[.!?])\s+|\n+", text):
        keys = literature.tokens(sent)
        if not keys:
            continue
        clean_sent = sent.strip()
        if len(clean_sent) < 20:
            continue
        for key in keys:
            paper = store.get(key)
            if not isinstance(paper, dict):
                continue
            title = str(paper.get("title") or "").strip()
            abstract = str(paper.get("abstract") or "").strip()
            if not (title or abstract):
                continue
            sig = (key, clean_sent[:120])
            if sig in seen:
                continue
            seen.add(sig)
            pairs.append({
                "citation": key,
                "sentence": clean_sent[:350],
                "title": title[:220],
                "abstract": abstract[:900],
            })
            if len(pairs) >= limit:
                return pairs
    return pairs


def _live_nli_batch(pairs: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Run one batched, low-cost Semantic NLI check via the lite LLM tier (temperature=0.0)."""
    from google import genai
    from google.genai import types
    from codas.agents import model_tiers

    project = os.getenv("GOOGLE_CLOUD_PROJECT") or None
    location = os.getenv("GOOGLE_CLOUD_LOCATION") or "global"
    client = genai.Client(vertexai=True, project=project, location=location)
    payload = [
        {"idx": i, "citation": p["citation"], "claim_sentence": p["sentence"],
         "paper_title": p["title"], "paper_abstract": p["abstract"]}
        for i, p in enumerate(pairs)
    ]
    prompt = (
        "You are a strict biomedical citation fact-checker (NLI).\n"
        "For each item below, check whether `paper_title` + `paper_abstract` SUPPORTS, CONTRADICTS, "
        "or is UNSUPPORTED for the specific attribution made in `claim_sentence`.\n"
        "Note: If `claim_sentence` explicitly contrasts with the paper (e.g. 'unlike [PMID:...] which found no effect'), "
        "mark SUPPORTS when that characterization matches the abstract.\n"
        "Return ONLY a JSON array of objects: "
        "[{\"idx\": 0, \"verdict\": \"SUPPORTS\"|\"CONTRADICTS\"|\"UNSUPPORTED\", \"reason\": \"<=20 words\"}].\n\n"
        + json.dumps(payload, ensure_ascii=False)
    )
    resp = client.models.generate_content(
        model=model_tiers.MODELS["lite"],
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            thinking_config=types.ThinkingConfig(thinking_level="LOW"),
        ),
    )
    raw = (getattr(resp, "text", None) or "").strip()
    data = json.loads(raw) if raw else []
    return data if isinstance(data, list) else []


def _can_run_live_nli() -> bool:
    if os.getenv("CODAS_NLI_CITATION_CHECK", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    if os.getenv("PYTEST_CURRENT_TEST"):
        return False
    if os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower() != "true":
        return False
    proj = (os.getenv("GOOGLE_CLOUD_PROJECT") or "").strip().lower()
    return bool(proj) and "test" not in proj


def audit_citation_polarity(
    text: str,
    store: dict[str, Any],
    *,
    nli_fn: Callable[[list[dict[str, str]]], list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Tier-2b citation polarity & NLI audit: detects when a real retrieved PMID/DOI is cited with an
    inverted polarity (e.g., citing a null or protective paper as showing increased risk).

    Always runs deterministic polarity-cue checks (0 LLM cost); additionally runs a batched semantic NLI
    check via ``nli_fn`` (or the live ``lite`` model when Vertex AI is active outside pytest)."""
    if not store:
        return []
    pairs = _extract_citation_pairs(text, store)
    if not pairs:
        return []

    warnings: list[dict[str, Any]] = []
    flagged_keys: set[tuple[str, str]] = set()

    # Layer 2a: deterministic polarity-inversion check (skips explicit contrast phrasing)
    for p in pairs:
        sent, ref = p["sentence"], f"{p['title']} {p['abstract']}"
        if _CONTRAST_CUES.search(sent):
            continue
        reason = ""
        if _NULL_PAPER_RE.search(ref) and _POSITIVE_CLAIM_RE.search(sent) and not _NULL_PAPER_RE.search(sent):
            reason = "retrieved abstract reports null/no association, but citing sentence claims a positive/risk association"
        elif (_PROTECTIVE_PAPER_RE.search(ref) and not _HARMFUL_CLAIM_RE.search(ref)
              and _HARMFUL_CLAIM_RE.search(sent) and not _PROTECTIVE_PAPER_RE.search(sent)):
            reason = "retrieved abstract reports a protective/inverse direction, but citing sentence claims increased risk"
        if reason:
            sig = (p["citation"], p["sentence"][:80])
            flagged_keys.add(sig)
            warnings.append({
                "citation": p["citation"],
                "paper_title": p["title"][:140],
                "sentence": p["sentence"][:200],
                "verdict": "CONTRADICTS",
                "method": "deterministic_polarity",
                "reason": reason,
            })

    # Layer 2b: semantic NLI entailment check (injectable nli_fn or live lite model)
    checker = nli_fn if nli_fn is not None else (_live_nli_batch if _can_run_live_nli() else None)
    if checker is not None:
        try:
            verdicts = checker(pairs)
            for item in verdicts or []:
                if not isinstance(item, dict):
                    continue
                idx = item.get("idx")
                verdict = str(item.get("verdict") or "").strip().upper()
                if not isinstance(idx, int) or not (0 <= idx < len(pairs)):
                    continue
                if verdict not in ("CONTRADICTS", "UNSUPPORTED"):
                    continue
                p = pairs[idx]
                sig = (p["citation"], p["sentence"][:80])
                if sig in flagged_keys:
                    continue
                flagged_keys.add(sig)
                warnings.append({
                    "citation": p["citation"],
                    "paper_title": p["title"][:140],
                    "sentence": p["sentence"][:200],
                    "verdict": verdict,
                    "method": "semantic_nli",
                    "reason": str(item.get("reason") or f"NLI verdict: {verdict}")[:220],
                })
        except Exception:  # noqa: BLE001 — degrade gracefully if live NLI call fails
            pass

    return warnings[:10]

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


def verify_report(report: str, state: dict[str, Any], *,
                  nli_fn: Callable[[list[dict[str, str]]], list[dict[str, Any]]] | None = None) -> dict[str, Any]:
    """Run all deterministic and Tier-2 NLI verification checks on a draft or final report."""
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

    # Tier 2: citation-to-title/abstract alignment & polarity NLI audit (catches misattributed/inverted real PMIDs)
    citation_alignment_warnings = audit_citation_alignment(text, store)
    citation_polarity_warnings = audit_citation_polarity(text, store, nli_fn=nli_fn)
    polarity_contradictions = [w for w in citation_polarity_warnings if w.get("verdict") == "CONTRADICTS"]

    # Tier 3: non-verifiable observational epistemic boundary acknowledgment
    non_verifiable_acknowledged = bool(_NON_VERIFIABLE_BOUNDARY_RE.search(text))

    # Privacy check in AoU mode
    privacy_issues: list[str] = []
    if aou_mode():
        if _SMALL_CELL_PROSE.search(text):
            privacy_issues.append("unmasked participant/event count 1-20 in prose")
        if _PERSON_ID.search(text):
            privacy_issues.append("12-digit identifier-like number detected")

    critical_ok = not (ungrounded or unverified_citations or polarity_contradictions or conflict or overclaims or privacy_issues)
    checks_total = 7 + len(_TRIPOD_CHECKS)
    checks_passed = (
        int(not ungrounded)
        + int(not unverified_citations)
        + int(not polarity_contradictions)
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
        "citation_alignment_warnings": citation_alignment_warnings,
        "citation_polarity_warnings": citation_polarity_warnings,
        "chance_conflict": conflict,
        "undisclosed_flags": undisclosed[:10],
        "overclaim_flags": overclaims,
        "tripod_checklist": tripod,
        "missing_tripod": missing_tripod,
        "privacy_issues": privacy_issues,
        "ledger_candidates": len(ledger),
        "epistemic_classification": {
            "tier1_deterministic_verified": bool(critical_ok and not undisclosed),
            "tier2_citation_alignment_issues": len(citation_alignment_warnings),
            "tier2_citation_polarity_issues": len(citation_polarity_warnings),
            "tier3_non_verifiable_boundaries_acknowledged": non_verifiable_acknowledged,
        },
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
    for ca in audit.get("citation_alignment_warnings") or []:
        lines.append(f"- Possible citation misattribution ({ca['citation']} — '{ca['paper_title']}'): "
                     f"{ca['reason']}. Verify this paper actually supports the sentence or remove the key.")
    for cp in audit.get("citation_polarity_warnings") or []:
        lines.append(f"- Citation polarity/entailment conflict ({cp['citation']} [{cp.get('verdict', 'CONTRADICTS')}] — "
                     f"'{cp['paper_title']}'): {cp['reason']}. Rewrite the sentence to reflect the paper's actual "
                     "finding or remove the citation.")
    for pi in audit.get("privacy_issues") or []:
        lines.append(f"- Privacy issue: {pi} (mask counts 1-20 as <=20 and remove identifiers).")
    epi = audit.get("epistemic_classification") or {}
    if epi and epi.get("tier3_non_verifiable_boundaries_acknowledged") is False:
        lines.append("- Epistemic boundary missing: explicitly distinguish empirical discovery results from "
                     "non-verifiable causal/clinical claims and state required next-step validation (e.g., external "
                     "cohort replication, interventional study, or mechanistic verification).")
    return "\n".join(lines)
