"""8-Dimension Scientific Claim Adjudicator & Code-vs-Prose AST Formula Auditor.

Strictly separates *statistical online-FDR role* from *scientific claim permission*, preventing
statistically replicated associations that merely proxy conventional activity volume (ΔR² ≈ 0),
lack literature verification (`UNASSESSED`), or carry extreme-value/date-shift measurement biases
from being overclaimed as novel clinical biomarkers.

Also reconciles agent debate verdicts (e.g. `concede` / `EXCLUDED` due to low incremental ΔR²)
with holdout statistical replication in one unified, transparent `ScientificClaim` record.
Domain-agnostic (zero imports from ``codas.aou``).
"""

from __future__ import annotations

import ast
import re
from typing import Any


class ClaimTier:
    TIER_1_VALIDATED_NOVEL_DISCOVERY = "TIER_1_VALIDATED_NOVEL_DISCOVERY"
    TIER_2_INCREMENTAL_CANDIDATE = "TIER_2_INCREMENTAL_CANDIDATE"
    TIER_3_REPLICATED_EXTENSION_OR_REDUNDANT = "TIER_3_REPLICATED_EXTENSION_OR_REDUNDANT"
    TIER_4_POSITIVE_CONTROL_REPRODUCTION = "TIER_4_POSITIVE_CONTROL_REPRODUCTION"
    TIER_5_NOT_CONFIRMED = "TIER_5_NOT_CONFIRMED"


_QUANTILE_COMMENT_RE = re.compile(r"\b(?:q|p|percentile|quantile)\s*[_-]?\s*0?(\d{1,2})\b", re.IGNORECASE)


def audit_synthesized_code(code: str, rationale: str = "") -> dict[str, Any]:
    """Deterministically inspect synthesized Python code AST for:
    1. Comment/rationale vs code quantile mismatch (e.g. comment says Q10 while code calls quantile(0.25)),
    2. Extreme-value sample-size sensitivity (`min()` / `max()` or `_min` / `_max` columns without observation-count guard),
    3. Date-shift calendar weekday dependence (`weekday` or `is_weekend` usage).
    """
    text = str(code or "").strip()
    if not text:
        return {"is_synthesized": False, "warnings": [], "ast_quantiles": [], "uses_extreme_min_max": False,
                "uses_weekday_weekend": False}

    warnings: list[str] = []
    ast_quantiles: list[int] = []
    uses_extreme = bool(re.search(r"_hr_min\b|_min\b|\.min\s*\(|\.max\s*\(|np\.min|np\.max|np\.nanmin|np\.nanmax", text))
    uses_obs_count = bool(re.search(r"_minutes\b|count\(|size", text))
    uses_weekday = bool(re.search(r"\b(?:weekday|is_weekend)\b", text))

    try:
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn_name = ""
                if isinstance(node.func, ast.Attribute):
                    fn_name = node.func.attr
                elif isinstance(node.func, ast.Name):
                    fn_name = node.func.id
                if fn_name in ("quantile", "nanquantile") and node.args:
                    arg_idx = 0 if fn_name == "quantile" and isinstance(node.func, ast.Attribute) else (1 if len(node.args) > 1 else 0)
                    if arg_idx < len(node.args):
                        q_node = node.args[arg_idx]
                        if isinstance(q_node, ast.Constant) and isinstance(q_node.value, (int, float)):
                            fv = float(q_node.value)
                            if 0.0 < fv < 1.0:
                                ast_quantiles.append(int(round(fv * 100)))
                elif fn_name in ("percentile", "nanpercentile") and len(node.args) >= 2:
                    p_node = node.args[1]
                    if isinstance(p_node, ast.Constant) and isinstance(p_node.value, (int, float)):
                        ast_quantiles.append(int(round(float(p_node.value))))
    except SyntaxError:
        warnings.append("syntax_unparseable")

    # Compare quantiles claimed in comments/rationale against actual AST quantile calls
    comment_lines = "\n".join(line for line in text.splitlines() if "#" in line) + "\n" + str(rationale or "")
    claimed_qs = {int(m.group(1)) for m in _QUANTILE_COMMENT_RE.finditer(comment_lines) if 1 <= int(m.group(1)) <= 99}
    actual_qs = set(ast_quantiles)
    if claimed_qs and actual_qs and not (claimed_qs <= actual_qs):
        missing_q = sorted(claimed_qs - actual_qs)
        warnings.append(
            f"comment_code_quantile_mismatch: prose/comments mention Q{missing_q} whereas AST computes Q{sorted(actual_qs)}"
        )
    if uses_extreme and not uses_obs_count:
        warnings.append(
            "extreme_value_observation_count_sensitivity: uses min/max without observation-count (`minutes`) weighting/guard"
        )
    if uses_weekday:
        warnings.append(
            "calendar_weekday_dependence: references weekday/is_weekend (verify invariance on 24h profile if using date-shifted Registered Tier)"
        )

    return {
        "is_synthesized": True,
        "ast_quantiles": sorted(actual_qs),
        "uses_extreme_min_max": uses_extreme,
        "uses_observation_count_guard": uses_obs_count,
        "uses_weekday_weekend": uses_weekday,
        "warnings": warnings,
    }


def _assess_incremental_value(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Evaluate incremental predictive/explanatory information beyond confounders and standard incumbents.

    Reads both ``codas.core.effects.evaluate_frozen`` keys (``gain_beyond_strong``, ``gain_beyond_incumbent``,
    ``gain``) and nested dict forms (``over_strong_baseline``) used in unit fixtures. Prioritizes gain beyond
    established wearable baselines over gain beyond demographics alone so volume proxies (ΔR² ≈ 0 over steps)
    are never misclassified as incremental discoveries.
    """
    inc_adj = row.get("incumbent_adjusted") or {}
    att = inc_adj.get("attenuation")
    holds_after_inc = bool(
        inc_adj.get("same_direction")
        and isinstance(inc_adj.get("p"), (int, float))
        and inc_adj["p"] < 0.05
    )

    eff_sizes = row.get("effect_sizes") or {}
    pred = eff_sizes.get("prediction") or {}

    delta_source = None
    delta_val = None
    delta_ci = None
    if "gain_beyond_strong" in pred and pred.get("gain_beyond_strong") is not None:
        delta_source = "gain_beyond_strong"
        delta_val = pred.get("gain_beyond_strong")
        delta_ci = pred.get("gain_beyond_strong_ci95")
    elif "gain_beyond_incumbent" in pred and pred.get("gain_beyond_incumbent") is not None:
        delta_source = "gain_beyond_incumbent"
        delta_val = pred.get("gain_beyond_incumbent")
        delta_ci = pred.get("gain_beyond_incumbent_ci95")
    elif isinstance(pred.get("over_strong_baseline"), dict) or isinstance(pred.get("over_incumbent"), dict):
        strong = pred.get("over_strong_baseline") or pred.get("over_incumbent") or {}
        delta_source = "over_strong_baseline"
        delta_val = strong.get("delta")
        delta_ci = strong.get("ci95")
    elif "gain" in pred and pred.get("gain") is not None and not pred.get("baseline") and not inc_adj:
        delta_source = "gain_over_covariates_only"
        delta_val = pred.get("gain")
        delta_ci = pred.get("gain_ci95")

    ci_positive = (
        isinstance(delta_ci, list) and len(delta_ci) == 2
        and isinstance(delta_ci[0], (int, float)) and delta_ci[0] > 0.0
    )

    details = {
        "incumbent": inc_adj.get("incumbent"),
        "attenuation_by_incumbent": att,
        "significant_after_incumbent": holds_after_inc if inc_adj else None,
        "prediction_delta_source": delta_source,
        "prediction_delta": delta_val,
        "prediction_delta_ci95": delta_ci,
        "partial_delta_r2_over_covariates": eff_sizes.get("partial_delta_r2"),
    }

    if isinstance(att, (int, float)) and att >= 0.55:
        return "REDUNDANT_WITH_INCUMBENT", details
    if delta_source in ("gain_beyond_strong", "gain_beyond_incumbent", "over_strong_baseline"):
        if ci_positive and (att is None or (isinstance(att, (int, float)) and att < 0.50)):
            if isinstance(delta_val, (int, float)) and delta_val >= 0.003:
                return "MEANINGFUL_INCREMENTAL", details
            return "MODEST_INCREMENTAL", details
        if isinstance(delta_val, (int, float)) and delta_val <= 0.0015 and not ci_positive:
            if holds_after_inc and isinstance(att, (int, float)) and att < 0.25 and delta_val > 0.0005:
                return "MODEST_INCREMENTAL", details
            return "NEGLIGIBLE_INCREMENTAL", details
    if holds_after_inc and isinstance(att, (int, float)) and att < 0.35:
        return "MEANINGFUL_INCREMENTAL", details
    if isinstance(delta_val, (int, float)) and delta_val <= 0.0015 and not holds_after_inc:
        return "NEGLIGIBLE_INCREMENTAL", details
    return "UNKNOWN_INCREMENTAL", details


def _assess_temporal_validity(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Evaluate longitudinal / temporal precedence evidence (within-person mixed model, time-varying Cox, 365d lag)."""
    wp = row.get("within_person") or {}
    within = wp.get("within") if isinstance(wp, dict) else None
    wp_ok = bool(
        isinstance(within, dict)
        and wp.get("same_direction") is True
        and isinstance(within.get("p"), (int, float))
        and within["p"] < 0.05
    )
    wp_err = wp.get("error") if isinstance(wp, dict) else None

    tv = row.get("time_varying") or {}
    tv_ok = bool(
        isinstance(tv, dict)
        and tv.get("same_direction") is True
        and isinstance(tv.get("p"), (int, float))
        and tv["p"] < 0.05
    )

    lag = row.get("lag_sensitivity") or {}
    lag_ok = bool(
        isinstance(lag, dict)
        and lag.get("same_direction") is True
        and isinstance(lag.get("p"), (int, float))
        and lag["p"] < 0.05
    )

    details = {
        "within_person_confirmed": wp_ok,
        "within_person_p": within.get("p") if isinstance(within, dict) else None,
        "within_person_error": wp_err,
        "time_varying_confirmed": tv_ok,
        "landmark_365d_lag_confirmed": lag_ok,
    }
    if wp_ok or (tv_ok and lag_ok):
        return "WITHIN_PERSON_LONGITUDINAL_CONFIRMED", details
    if lag_ok:
        return "PROSPECTIVE_LANDMARK_CONFIRMED", details
    if isinstance(within, dict) and isinstance(within.get("p"), (int, float)) and within["p"] >= 0.05:
        return "BETWEEN_PERSON_ONLY", details
    return "TEMPORAL_CHANGE_UNRESOLVED", details


def adjudicate_claim(
    row: dict[str, Any],
    *,
    synthesized_record: dict[str, Any] | None = None,
    debate_record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Produce a unified 8-dimension ``ScientificClaim`` adjudication for a confirmed hypothesis."""
    feat = str(row.get("feature") or "")
    role = str(row.get("role") or "novel")
    replicated = bool(row.get("replicated"))
    reproduced = bool(row.get("reproduced"))
    robust = bool(row.get("robust"))
    failed_checks = list(row.get("falsification_failed") or [])

    # 1. Statistical replication (decoupled from scientific novelty!)
    if role == "reference":
        stat_status = "REFERENCE_REPRODUCED" if reproduced else "REFERENCE_NOT_REPRODUCED"
    elif role == "non_confirmatory":
        stat_status = "NON_CONFIRMATORY"
    else:
        stat_status = "ONLINE_FDR_REPLICATED" if replicated else "NOT_REPLICATED"

    # 2. Measurement validity & AST audit
    syn = synthesized_record or ((row.get("definition") or {}).get("synthesized") if isinstance(row.get("definition"), dict) else None) or {}
    code_audit = audit_synthesized_code(str(syn.get("code") or ""), str(syn.get("rationale") or ""))
    icc = syn.get("reliability_icc")
    if icc is None:
        icc = (row.get("power_assessment") or {}).get("measurement_reliability")
    stab = (row.get("discovery_stability") or {}).get("sign_consistency")
    meas_ok = (icc is None or float(icc) >= 0.60) and (stab is None or float(stab) >= 0.80)
    meas_status = "RELIABLE_CLEAN" if (meas_ok and not code_audit["warnings"]) else ("RELIABLE_WITH_CAVEATS" if meas_ok else "FRAGILE_OR_LOW_ICC")

    # 3. Robustness
    rob_status = "PASSED_ALL" if robust else ("PARTIAL" if (replicated or reproduced) and len(failed_checks) <= 1 else "FAILED")

    # 4. Literature novelty (strictly refuses promoting standard features or UNASSESSED to confirmed-novel!)
    nov_info = row.get("novelty_classification") or {}
    nov_raw = str(nov_info.get("status") or "UNASSESSED")
    is_custom_construct = bool(
        feat.startswith(("syn_", "dsl_"))
        or "_over_" in feat
        or (isinstance(row.get("definition"), dict) and any(k in row["definition"] for k in ("synthesized", "phenotype", "op")))
    )
    if role == "reference" or nov_raw == "ESTABLISHED":
        lit_novelty = "ESTABLISHED_BENCHMARK"
    elif not is_custom_construct and feat.endswith(("_mean", "_sd", "_median")):
        # Standard daily wearable summaries (e.g. act_very_active_minutes_mean, hr10h_resting_hr, act_steps_sd)
        lit_novelty = "KNOWN_SUMMARY_EXTENSION" if nov_raw != "POTENTIALLY_NOVEL" else "STANDARD_FEATURE_ASSOCIATION"
    elif nov_raw == "UNASSESSED":
        lit_novelty = "CUSTOM_CONSTRUCT_LITERATURE_UNASSESSED"
    else:
        lit_novelty = "NOVEL_CONSTRUCT_CANDIDATE"

    # 5. Incremental value beyond standard incumbents
    inc_status, inc_details = _assess_incremental_value(row)

    # 6. Temporal / longitudinal validity
    temp_status, temp_details = _assess_temporal_validity(row)

    # 7. Debate reconciliation (resolves EXCLUDED/concede vs replicated tension transparently!)
    deb_verdict = str((debate_record or {}).get("verdict") or row.get("debate") or "").lower()
    unresolved_contradictions: list[str] = list(code_audit["warnings"])
    if failed_checks:
        unresolved_contradictions.append(f"failed_falsification:{','.join(failed_checks)}")
    if deb_verdict == "concede" and (replicated or reproduced):
        unresolved_contradictions.append(
            "debate_conceded_redundancy_or_confounding_despite_statistical_replication"
        )
    if inc_status in ("REDUNDANT_WITH_INCUMBENT", "NEGLIGIBLE_INCREMENTAL") and (replicated or reproduced):
        unresolved_contradictions.append(
            "association_replicated_but_incremental_gain_over_standard_incumbents_is_negligible"
        )

    # 8. Permitted Scientific Claim Tier
    if not (replicated or reproduced):
        tier = ClaimTier.TIER_5_NOT_CONFIRMED
        permitted = "Not confirmed on the sealed holdout; report as null or exploratory lead only."
    elif role == "reference" or lit_novelty == "ESTABLISHED_BENCHMARK":
        tier = ClaimTier.TIER_4_POSITIVE_CONTROL_REPRODUCTION
        permitted = "Reproduced positive-control / established benchmark association (validates cohort & statistical pipeline)."
    elif not is_custom_construct or inc_status in ("REDUNDANT_WITH_INCUMBENT", "NEGLIGIBLE_INCREMENTAL") or deb_verdict == "concede":
        tier = ClaimTier.TIER_3_REPLICATED_EXTENSION_OR_REDUNDANT
        permitted = (
            "Internally replicated association, but either uses a standard wearable summary or provides negligible "
            "incremental discrimination beyond conventional volume/HR markers; prioritize volume-orthogonalized "
            "or activity-matched follow-up rather than claiming a standalone new clinical biomarker."
        )
    elif (
        robust
        and inc_status in ("MEANINGFUL_INCREMENTAL", "MODEST_INCREMENTAL")
        and temp_status in ("WITHIN_PERSON_LONGITUDINAL_CONFIRMED", "PROSPECTIVE_LANDMARK_CONFIRMED")
        and lit_novelty == "NOVEL_CONSTRUCT_CANDIDATE"
        and not code_audit["warnings"]
    ):
        tier = ClaimTier.TIER_1_VALIDATED_NOVEL_DISCOVERY
        permitted = (
            "High-confidence internally replicated, falsification-robust, incremental, and temporally validated "
            "novel digital phenotype candidate; ready for external cohort replication."
        )
    else:
        tier = ClaimTier.TIER_2_INCREMENTAL_CANDIDATE
        permitted = (
            "Promising internally replicated novel construct candidate; resolve remaining caveats "
            f"({'; '.join(unresolved_contradictions) or 'complete literature/within-person/external validation'}) "
            "before claiming definitive clinical biomarker discovery."
        )

    return {
        "feature": feat,
        "statistical_replication": stat_status,
        "measurement_validity": meas_status,
        "code_ast_audit": code_audit,
        "robustness": rob_status,
        "literature_novelty": lit_novelty,
        "incremental_value": inc_status,
        "incremental_details": inc_details,
        "temporal_validity": temp_status,
        "temporal_details": temp_details,
        "debate_verdict": deb_verdict or None,
        "unresolved_contradictions": unresolved_contradictions,
        "permitted_claim_tier": tier,
        "permitted_claim": permitted,
    }
