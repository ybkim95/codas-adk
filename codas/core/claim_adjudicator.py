"""8-Dimension Scientific Claim Adjudicator, V10 8-Axis Deterministic Evidence Grader, & AST Formula Auditor.

Strictly separates *statistical online-FDR role* from *scientific claim permission*, preventing
statistically replicated associations that merely proxy conventional activity volume (ΔR² ≈ 0),
suffer multivariable collinearity sign flips, fail pre-registered dose-response/lag falsification,
lack literature verification (`UNASSESSED`), or carry extreme-value/date-shift measurement biases
from being overclaimed as novel or mechanistically validated clinical biomarkers.

Implements the V10 8-Axis Deterministic Evidence Matrix where every axis is graded strictly as
``PASS`` | ``FAIL`` | ``INCONCLUSIVE`` | ``BLOCKED`` by deterministic code — NEVER overridable by LLM prose:
1. ``association``
2. ``within_person_tracking``
3. ``incremental_prediction``
4. ``measurement_reliability``
5. ``temporal_precedence``
6. ``external_replication``
7. ``clinical_utility``
8. ``mechanistic_evidence``

Domain-agnostic (zero imports from ``codas.aou``).
"""

from __future__ import annotations

import ast
import math
import re
from typing import Any


class ClaimTier:
    TIER_1_VALIDATED_NOVEL_DISCOVERY = "TIER_1_VALIDATED_NOVEL_DISCOVERY"
    TIER_2_INCREMENTAL_CANDIDATE = "TIER_2_INCREMENTAL_CANDIDATE"
    TIER_3_REPLICATED_EXTENSION_OR_REDUNDANT = "TIER_3_REPLICATED_EXTENSION_OR_REDUNDANT"
    TIER_4_POSITIVE_CONTROL_REPRODUCTION = "TIER_4_POSITIVE_CONTROL_REPRODUCTION"
    TIER_5_NOT_CONFIRMED = "TIER_5_NOT_CONFIRMED"


class EvidenceGrade:
    PASS = "PASS"
    FAIL = "FAIL"
    INCONCLUSIVE = "INCONCLUSIVE"
    BLOCKED = "BLOCKED"


EVIDENCE_AXES: tuple[str, ...] = (
    "association",
    "within_person_tracking",
    "incremental_prediction",
    "measurement_reliability",
    "temporal_precedence",
    "external_replication",
    "clinical_utility",
    "mechanistic_evidence",
)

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
    uses_extreme = bool(re.search(
        r"_hr_min\b|(?<!asleep)(?<!awake)(?<!bed)(?<!deep)(?<!rem)(?<!light)(?<!wake)_min\b|\.min\s*\(|\.max\s*\(|np\.min|np\.max|np\.nanmin|np\.nanmax",
        text,
    ))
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


def _detect_collinearity_sign_flip(row: dict[str, Any]) -> bool:
    """Detect unstable multivariable sign reversals (e.g. discovery unadjusted vs adjusted sign flip or
    incumbent-adjusted sign flip), such as ``hr10h_sedentary_hr`` on DBP."""
    inc_adj = row.get("incumbent_adjusted") or {}
    if inc_adj.get("same_direction") is False:
        return True
    disc_rho = row.get("discovery_rho")
    disc_adj = row.get("discovery_adj_rho")
    if (
        isinstance(disc_rho, (int, float)) and isinstance(disc_adj, (int, float))
        and math.isfinite(disc_rho) and math.isfinite(disc_adj)
        and abs(disc_rho) >= 0.03 and abs(disc_adj) >= 0.005
        and (disc_rho * disc_adj < 0)
    ):
        return True
    return bool(row.get("collinearity_sign_flip"))


def _assess_incremental_value(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Evaluate incremental predictive/explanatory information beyond confounders and standard incumbents."""
    inc_adj = row.get("incumbent_adjusted") or {}
    att = inc_adj.get("attenuation")
    holds_after_inc = bool(
        inc_adj.get("same_direction")
        and isinstance(inc_adj.get("p"), (int, float))
        and inc_adj["p"] < 0.05
    )
    sign_flip = _detect_collinearity_sign_flip(row)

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

    ci_evaluated = (
        isinstance(delta_ci, list) and len(delta_ci) == 2
        and isinstance(delta_ci[0], (int, float)) and math.isfinite(delta_ci[0])
    )
    ci_positive = bool(ci_evaluated and float(delta_ci[0]) > 0.0)

    details = {
        "incumbent": inc_adj.get("incumbent"),
        "attenuation_by_incumbent": att,
        "significant_after_incumbent": holds_after_inc if inc_adj else None,
        "collinearity_sign_flip": sign_flip,
        "prediction_delta_source": delta_source,
        "prediction_delta": delta_val,
        "prediction_delta_ci95": delta_ci,
        "prediction_ci_excludes_zero": ci_positive if ci_evaluated else None,
        "partial_delta_r2_over_covariates": eff_sizes.get("partial_delta_r2"),
    }

    if sign_flip:
        return "COLLINEAR_OR_SIGN_UNSTABLE", details
    if isinstance(att, (int, float)) and att >= 0.55:
        return "REDUNDANT_WITH_INCUMBENT", details
    if delta_source in ("gain_beyond_strong", "gain_beyond_incumbent", "over_strong_baseline"):
        if ci_positive and (att is None or (isinstance(att, (int, float)) and att < 0.50)):
            if isinstance(delta_val, (int, float)) and delta_val >= 0.003:
                return "MEANINGFUL_INCREMENTAL", details
            return "MODEST_INCREMENTAL", details
        if ci_evaluated and not ci_positive:
            if isinstance(delta_val, (int, float)) and delta_val > 0.0015 and holds_after_inc and (att is None or att < 0.35):
                return "INCONCLUSIVE_CI_SPANS_ZERO", details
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
        and wp.get("same_direction") is not False
        and (wp.get("same_direction") is True or wp.get("tracks_individual_change") is True)
        and isinstance(within.get("p"), (int, float))
        and within["p"] < 0.05
    )
    wp_err = (wp.get("error") or wp.get("reason")) if isinstance(wp, dict) else None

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
        and (
            (isinstance(lag.get("p"), (int, float)) and lag["p"] < 0.05)
            or "lag" in (row.get("falsification_passed") or [])
        )
        and "lag" not in (row.get("falsification_failed") or [])
    )

    trans = row.get("preclinical_transition") or {}
    trans_ok = bool(isinstance(trans, dict) and trans.get("status") == "PASS")

    details = {
        "within_person_confirmed": wp_ok,
        "within_person_p": within.get("p") if isinstance(within, dict) else None,
        "within_person_error": wp_err,
        "time_varying_confirmed": tv_ok,
        "landmark_365d_lag_confirmed": lag_ok,
        "preclinical_transition_confirmed": trans_ok,
    }
    if wp_ok or (tv_ok and lag_ok) or trans_ok:
        return "WITHIN_PERSON_LONGITUDINAL_CONFIRMED", details
    if lag_ok:
        return "PROSPECTIVE_LANDMARK_CONFIRMED", details
    if isinstance(within, dict) and isinstance(within.get("p"), (int, float)) and within["p"] >= 0.05:
        return "BETWEEN_PERSON_ONLY", details
    return "TEMPORAL_CHANGE_UNRESOLVED", details


def evaluate_evidence_matrix(
    row: dict[str, Any],
    *,
    inc_status: str,
    inc_details: dict[str, Any],
    meas_status: str,
    icc: float | None,
    stab: float | None,
    code_warnings: list[str],
) -> dict[str, str]:
    """Compute the V10 8-Axis Deterministic Evidence Matrix (``PASS`` | ``FAIL`` | ``INCONCLUSIVE`` | ``BLOCKED``)."""
    role = str(row.get("role") or "novel")
    replicated = bool(row.get("replicated"))
    reproduced = bool(row.get("reproduced"))
    failed_checks = set(row.get("falsification_failed") or [])

    # 1. Association
    if role == "non_confirmatory" and "replicated" not in row and "reproduced" not in row:
        g_assoc = EvidenceGrade.INCONCLUSIVE
    elif replicated or reproduced:
        g_assoc = EvidenceGrade.PASS
    elif "p" in row or "p_one_sided" in row:
        g_assoc = EvidenceGrade.FAIL
    else:
        g_assoc = EvidenceGrade.INCONCLUSIVE

    # 2. Within-person tracking
    wp = row.get("within_person")
    if not isinstance(wp, dict) or not wp:
        g_wp = EvidenceGrade.BLOCKED
    elif wp.get("status") == "BLOCKED" or ("cannot be built" in str(wp.get("error") or "").lower()):
        g_wp = EvidenceGrade.BLOCKED
    elif "too few people" in str(wp.get("error") or "").lower():
        g_wp = EvidenceGrade.INCONCLUSIVE
    elif isinstance(wp.get("within"), dict) and isinstance(wp["within"].get("p"), (int, float)):
        w_p = float(wp["within"]["p"])
        same_dir = wp.get("same_direction") is not False and (
            wp.get("same_direction") is True or wp.get("tracks_individual_change") is True
        )
        g_wp = EvidenceGrade.PASS if (w_p < 0.05 and same_dir) else EvidenceGrade.FAIL
    else:
        g_wp = EvidenceGrade.BLOCKED if wp.get("error") else EvidenceGrade.INCONCLUSIVE

    # 3. Incremental prediction beyond strong baseline / incumbents
    if inc_status in ("MEANINGFUL_INCREMENTAL", "MODEST_INCREMENTAL"):
        g_inc = EvidenceGrade.PASS
    elif inc_status in ("REDUNDANT_WITH_INCUMBENT", "NEGLIGIBLE_INCREMENTAL", "COLLINEAR_OR_SIGN_UNSTABLE"):
        g_inc = EvidenceGrade.FAIL
    elif inc_status == "INCONCLUSIVE_CI_SPANS_ZERO":
        g_inc = EvidenceGrade.INCONCLUSIVE
    else:
        g_inc = EvidenceGrade.BLOCKED if inc_details.get("prediction_delta_source") is None and not row.get("incumbent_adjusted") else EvidenceGrade.INCONCLUSIVE

    # 4. Measurement reliability
    if (icc is not None and float(icc) < 0.50) or (stab is not None and float(stab) < 0.65):
        g_meas = EvidenceGrade.FAIL
    elif meas_status == "RELIABLE_CLEAN" and (icc is not None or stab is not None or not code_warnings):
        g_meas = EvidenceGrade.PASS if not code_warnings else EvidenceGrade.INCONCLUSIVE
    else:
        g_meas = EvidenceGrade.INCONCLUSIVE

    # 5. Temporal precedence
    lag = row.get("lag_sensitivity")
    tv = row.get("time_varying")
    trans = row.get("preclinical_transition")
    if "lag" in failed_checks:
        g_temp = EvidenceGrade.FAIL
    elif (
        (isinstance(trans, dict) and trans.get("status") == "PASS")
        or (isinstance(tv, dict) and tv.get("same_direction") is True and isinstance(tv.get("p"), (int, float)) and tv["p"] < 0.05)
        or (isinstance(lag, dict) and lag.get("same_direction") is True and isinstance(lag.get("p"), (int, float)) and lag["p"] < 0.05)
        or g_wp == EvidenceGrade.PASS
    ):
        g_temp = EvidenceGrade.PASS
    elif not lag and not tv and not trans and g_wp == EvidenceGrade.BLOCKED:
        g_temp = EvidenceGrade.BLOCKED
    else:
        g_temp = EvidenceGrade.INCONCLUSIVE

    # 6. External replication (strictly BLOCKED until evaluated on an external cohort outside the discovery/holdout registry)
    ext = row.get("external_validation")
    if isinstance(ext, list) and ext:
        statuses = {str(e.get("status") or "").upper() for e in ext if isinstance(e, dict)}
        if "PASS" in statuses and "FAIL" not in statuses:
            g_ext = EvidenceGrade.PASS
        elif "FAIL" in statuses:
            g_ext = EvidenceGrade.FAIL
        else:
            g_ext = EvidenceGrade.INCONCLUSIVE
    elif isinstance(ext, dict) and ext.get("status"):
        st_u = str(ext["status"]).upper()
        g_ext = st_u if st_u in (EvidenceGrade.PASS, EvidenceGrade.FAIL, EvidenceGrade.INCONCLUSIVE, EvidenceGrade.BLOCKED) else EvidenceGrade.INCONCLUSIVE
    else:
        g_ext = EvidenceGrade.BLOCKED

    # 7. Clinical utility (requires positive DCA net benefit + incremental_prediction PASS, or prospective trial)
    dca = ((row.get("clinical_utility") or {}).get("dca_max_delta_nb")
           if isinstance(row.get("clinical_utility"), dict) else None)
    pred_delta = inc_details.get("prediction_delta")
    if g_inc == EvidenceGrade.FAIL:
        g_clin = EvidenceGrade.FAIL
    elif g_inc == EvidenceGrade.PASS and isinstance(dca, (int, float)) and dca > 0.001 and isinstance(pred_delta, (int, float)) and pred_delta >= 0.005:
        g_clin = EvidenceGrade.PASS
    elif g_inc == EvidenceGrade.PASS:
        g_clin = EvidenceGrade.INCONCLUSIVE
    else:
        g_clin = EvidenceGrade.BLOCKED if dca is None else EvidenceGrade.INCONCLUSIVE

    # 8. Mechanistic evidence (requires strong genetic IV / MR or physiological CPET/lab construct validation; NEVER observational regression alone!)
    gen = row.get("genetic") or {}
    ivw = gen.get("ivw") if isinstance(gen, dict) else None
    f_stat = gen.get("f_statistic") if isinstance(gen, dict) else None
    phys = row.get("physiological_validation") or {}
    if isinstance(phys, dict) and str(phys.get("status") or "").upper() in (EvidenceGrade.PASS, EvidenceGrade.FAIL):
        g_mech = str(phys["status"]).upper()
    elif isinstance(ivw, dict) and isinstance(ivw.get("p"), (int, float)) and isinstance(f_stat, (int, float)) and f_stat >= 10.0:
        g_mech = EvidenceGrade.PASS if (ivw["p"] < 0.05 and gen.get("same_direction") is not False) else EvidenceGrade.INCONCLUSIVE
    else:
        g_mech = EvidenceGrade.BLOCKED

    return {
        "association": g_assoc,
        "within_person_tracking": g_wp,
        "incremental_prediction": g_inc,
        "measurement_reliability": g_meas,
        "temporal_precedence": g_temp,
        "external_replication": g_ext,
        "clinical_utility": g_clin,
        "mechanistic_evidence": g_mech,
    }


def adjudicate_claim(
    row: dict[str, Any],
    *,
    synthesized_record: dict[str, Any] | None = None,
    debate_record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Produce a unified 8-dimension + V10 8-Axis ``ScientificClaim`` adjudication for a hypothesis."""
    feat = str(row.get("feature") or "")
    role = str(row.get("role") or "novel")
    replicated = bool(row.get("replicated"))
    reproduced = bool(row.get("reproduced"))
    robust = bool(row.get("robust"))
    failed_checks = list(row.get("falsification_failed") or [])

    # 1. Statistical replication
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

    # 4. Literature novelty
    nov_info = row.get("novelty_classification") or {}
    nov_raw = str(nov_info.get("status") or "UNASSESSED")
    is_custom_construct = bool(
        feat.startswith(("syn_", "dsl_"))
        or "_over_" in feat
        or (isinstance(row.get("definition"), dict) and any(k in row["definition"] for k in ("synthesized", "phenotype", "op")))
    )
    if role == "reference" or nov_raw == "ESTABLISHED":
        lit_novelty = "ESTABLISHED_BENCHMARK"
    elif not is_custom_construct and (feat.endswith(("_mean", "_sd", "_median")) or feat.startswith(("hr10h_", "stepsday_", "mainsleep_"))):
        lit_novelty = "KNOWN_SUMMARY_EXTENSION" if nov_raw != "POTENTIALLY_NOVEL" else "STANDARD_FEATURE_ASSOCIATION"
    elif nov_raw == "UNASSESSED":
        lit_novelty = "CUSTOM_CONSTRUCT_LITERATURE_UNASSESSED"
    else:
        lit_novelty = "NOVEL_CONSTRUCT_CANDIDATE"

    # 5. Incremental value beyond standard incumbents
    inc_status, inc_details = _assess_incremental_value(row)

    # 6. Temporal / longitudinal validity
    temp_status, temp_details = _assess_temporal_validity(row)

    # 7. V10 8-Axis Deterministic Evidence Matrix (PASS / FAIL / INCONCLUSIVE / BLOCKED)
    evidence_matrix = evaluate_evidence_matrix(
        row,
        inc_status=inc_status,
        inc_details=inc_details,
        meas_status=meas_status,
        icc=float(icc) if isinstance(icc, (int, float)) else None,
        stab=float(stab) if isinstance(stab, (int, float)) else None,
        code_warnings=code_audit["warnings"],
    )

    # 8. Debate reconciliation & strict contradiction ledger (LLM prose can NEVER upgrade deterministic FAIL/INCONCLUSIVE!)
    deb_verdict = str((debate_record or {}).get("verdict") or row.get("debate") or "").lower()
    unresolved_contradictions: list[str] = list(code_audit["warnings"])
    if failed_checks:
        unresolved_contradictions.append(f"failed_falsification:{','.join(failed_checks)}")
    if inc_details.get("collinearity_sign_flip"):
        unresolved_contradictions.append("multivariable_or_adjusted_sign_flip_collinearity_detected")
    if deb_verdict == "concede" and (replicated or reproduced):
        unresolved_contradictions.append(
            "debate_conceded_redundancy_or_confounding_despite_statistical_replication"
        )
    if inc_status in ("REDUNDANT_WITH_INCUMBENT", "NEGLIGIBLE_INCREMENTAL", "COLLINEAR_OR_SIGN_UNSTABLE") and (replicated or reproduced):
        unresolved_contradictions.append(
            "association_replicated_but_incremental_gain_over_standard_incumbents_failed"
        )
    elif inc_status == "INCONCLUSIVE_CI_SPANS_ZERO" and (replicated or reproduced):
        unresolved_contradictions.append(
            "incremental_prediction_95ci_spans_zero"
        )

    forbidden_prose_claims: list[str] = []
    if evidence_matrix["mechanistic_evidence"] != EvidenceGrade.PASS:
        forbidden_prose_claims.append("validated_mechanistic_biomarker")
    if evidence_matrix["clinical_utility"] != EvidenceGrade.PASS:
        forbidden_prose_claims.append("clinically_actionable_or_deployment_ready")
    if evidence_matrix["incremental_prediction"] != EvidenceGrade.PASS:
        forbidden_prose_claims.append("incremental_predictive_gain_established")
    if evidence_matrix["external_replication"] != EvidenceGrade.PASS:
        forbidden_prose_claims.append("externally_replicated_biomarker")

    core_falsification_failed = any(chk in ("dose-response", "lag", "adherence adjustment") for chk in failed_checks)

    # 9. Permitted Scientific Claim Tier (strict deterministic ceiling)
    if not (replicated or reproduced):
        tier = ClaimTier.TIER_5_NOT_CONFIRMED
        permitted = "Not confirmed on the sealed holdout; report as null or exploratory lead only."
    elif role == "reference" or lit_novelty == "ESTABLISHED_BENCHMARK":
        tier = ClaimTier.TIER_4_POSITIVE_CONTROL_REPRODUCTION
        permitted = "Reproduced positive-control / established benchmark association (validates cohort & statistical pipeline)."
    elif (
        not is_custom_construct
        or evidence_matrix["incremental_prediction"] == EvidenceGrade.FAIL
        or (evidence_matrix["incremental_prediction"] != EvidenceGrade.PASS and core_falsification_failed)
        or core_falsification_failed
        or deb_verdict == "concede"
    ):
        tier = ClaimTier.TIER_3_REPLICATED_EXTENSION_OR_REDUNDANT
        permitted = (
            "Internally replicated association, but either uses a standard wearable summary, failed pre-registered "
            "falsification/sign-stability checks, or lacks significant incremental gain beyond conventional markers; "
            "do NOT claim as a standalone or mechanistically validated novel biomarker."
        )
    elif (
        robust
        and evidence_matrix["incremental_prediction"] == EvidenceGrade.PASS
        and temp_status in ("WITHIN_PERSON_LONGITUDINAL_CONFIRMED", "PROSPECTIVE_LANDMARK_CONFIRMED")
        and lit_novelty == "NOVEL_CONSTRUCT_CANDIDATE"
        and not code_audit["warnings"]
    ):
        tier = ClaimTier.TIER_1_VALIDATED_NOVEL_DISCOVERY
        permitted = (
            "High-confidence internally replicated, falsification-robust, incremental, and temporally validated "
            "novel digital phenotype candidate; external replication and mechanistic validation remain required."
        )
    else:
        tier = ClaimTier.TIER_2_INCREMENTAL_CANDIDATE
        permitted = (
            "Promising internally replicated novel construct candidate; resolve remaining caveats "
            f"({'; '.join(unresolved_contradictions) or 'complete literature/within-person/external validation'}) "
            "before claiming a validated novel biomarker."
        )

    return {
        "feature": feat,
        "statistical_replication": stat_status,
        "measurement_validity": meas_status,
        "robustness": rob_status,
        "literature_novelty": lit_novelty,
        "incremental_value": inc_status,
        "incremental_details": inc_details,
        "temporal_validity": temp_status,
        "temporal_details": temp_details,
        "evidence_matrix": evidence_matrix,
        "forbidden_prose_claims": forbidden_prose_claims,
        "code_ast_audit": code_audit,
        "debate_verdict": deb_verdict or None,
        "unresolved_contradictions": unresolved_contradictions,
        "permitted_claim_tier": tier,
        "permitted_claim_statement": permitted,
    }
