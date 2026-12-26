"""Versioned Scientific Claim Graph, Data Resolution Gate, Negative Result Memory, & Lineage Registry (V10.1–V10.3).

Implements Section D & Section G of the CoDaS Fresh-Session Discovery Specification:
1. ``DATA_RESOLUTION_DICTIONARY`` & ``DataResolutionGate``:
   Deterministically enforces what physiological claims are permitted vs withheld (`BLOCKED_RESOLUTION` /
   `PROXY_ONLY`) for each physical data granularity (`daily_summaries`, `hourly_totals`,
   `nightly_stage_count_summaries`, `ordered_sleep_epochs`, `aligned_minute_steps_and_hr`).
2. ``CandidateLineageRegistry``:
   Tracks AST-normalized formula Equivalence Classes + parent lineage so renaming a rejected or proxy
   feature (e.g. renaming ``mainsleep_minute_awake_mean / mainsleep_minute_in_bed_mean`` to
   ``novel_sleep_fragmentation``) CANNOT reset its multiplicity ``test_family_id`` or erase prior failures.
3. ``NegativeResultMemory``:
   Preserves negative results, resolution blocks, failed falsifications, and abandoned variants in a
   discovery-only ledger while strictly rejecting any protected/holdout path ingestion.
4. ``MeasurementValidityReviewer`` & ``ScientificReleaseGate``:
   Independent pre-promotion gate blocking claims on resolution mismatch, missing M0/Mraw comparator,
   untested competing explanation, temporal leakage, unsupported mechanistic prose, or failed regeneration.
5. ``ScientificClaimGraph``:
   Versioned DAG linking ``question -> competing_explanations -> observable_predictions ->
   required_resolution -> feature_formula -> cohort_and_time_contract -> test_family -> falsification ->
   evidence -> permissible_claim``.
6. ``propose_sandbox_competing_mechanisms``:
   Fixed-budget, outcome-blind sandbox generating alternative mechanisms and one discriminating test per
   mechanism without polluting the primary human-directed H1/H2 test family.

Domain-agnostic (zero imports from ``codas.aou``).
"""

from __future__ import annotations

import math
import ast
import datetime as dt
import hashlib
import json
import re
from typing import Any

from codas.core.discovery_firewall import _matches_protected_name


class ClaimVerdict:
    SUPPORTED_IN_DISCOVERY = "SUPPORTED_IN_DISCOVERY"
    PROXY_ONLY = "PROXY_ONLY"
    INCONCLUSIVE = "INCONCLUSIVE"
    CONTRADICTED = "CONTRADICTED"
    BLOCKED = "BLOCKED"
    BLOCKED_RESOLUTION = "BLOCKED_RESOLUTION"
    INVALID = "INVALID"


VALID_CLAIM_VERDICTS: frozenset[str] = frozenset({
    ClaimVerdict.SUPPORTED_IN_DISCOVERY,
    ClaimVerdict.PROXY_ONLY,
    ClaimVerdict.INCONCLUSIVE,
    ClaimVerdict.CONTRADICTED,
    ClaimVerdict.BLOCKED,
    ClaimVerdict.BLOCKED_RESOLUTION,
    ClaimVerdict.INVALID,
})


RESOLUTION_RANK: dict[str, int] = {
    "daily_summaries": 1,
    "hourly_totals": 2,
    "nightly_stage_count_summaries": 2,
    "ordered_sleep_epochs": 3,
    "aligned_minute_steps_and_hr": 4,
    "breath_by_breath_cpet": 5,
}


DATA_RESOLUTION_DICTIONARY: dict[str, dict[str, Any]] = {
    "daily_summaries": {
        "physical_tables": ["*.panel.csv (90d period means/SDs)", "*.csv (180d baseline summaries)", "activity_summary", "sleep_daily_summary", "heart_rate_summary"],
        "timestamp_granularity": "1 calendar day (shifted per participant in AoU)",
        "contains_ordered_intraday_arrays": False,
        "allowed_inferences": [
            "daily_volume",
            "day_to_day_variability",
            "wake_fraction",
            "volume_adjusted_mvpa_share",
            "activity_adjusted_zone_minutes_proxy",
        ],
        "withheld_inferences": [
            "within_day_sequences",
            "wake_transitions",
            "matched_cadence",
            "continuous_walking_spells",
            "rmst_active_spell_duration",
            "post_activity_minute_recovery",
        ],
    },
    "hourly_totals": {
        "physical_tables": ["*.hours.parquet (96 rows/person: half x is_weekend x clock_hour 0..23)"],
        "timestamp_granularity": "1 clock hour aggregated over ~90-day half-window",
        "contains_ordered_intraday_arrays": False,
        "allowed_inferences": [
            "between_hour_redistribution",
            "active_hour_runs_proxy",
            "hr_per_comparable_hourly_volume_proxy",
        ],
        "withheld_inferences": [
            "minute_cadence",
            "matched_cadence",
            "continuous_walking_spells",
            "rmst_active_spell_duration",
            "brief_interruptions",
            "post_activity_minute_recovery",
            "true_sleep_transitions",
        ],
    },
    "nightly_stage_count_summaries": {
        "physical_tables": ["*.days.parquet (sleepseg_wake_bouts, sleepseg_asleep, stepsday_active_min, stepsday_peak30, hr10h_day_rest)"],
        "timestamp_granularity": "1 night / 1 day derived from upstream intraday aggregation (no ordered epoch array retained)",
        "contains_ordered_intraday_arrays": False,
        "allowed_inferences": [
            "nightly_wake_bout_rate_per_sleep_hour_proxy",
            "daily_peak30_cadence_summary",
            "daily_low30_resting_hr_summary",
            "day_to_day_split_half_repeatability",
        ],
        "withheld_inferences": [
            "empirical_wake_bout_duration_distribution",
            "non_markov_sleep_bout_survival_curve",
            "matched_cadence",
            "continuous_walking_spells",
            "rmst_active_spell_duration",
        ],
    },
    "ordered_sleep_epochs": {
        "physical_tables": ["sleep_level (chronologically ordered stage segments with validated gaps)"],
        "timestamp_granularity": "30-second to 1-minute stage segments",
        "contains_ordered_intraday_arrays": True,
        "allowed_inferences": [
            "sleep_wake_transitions_per_eligible_hour",
            "empirical_wake_bout_duration_distribution",
            "sleep_bout_survival_curve",
            "transition_entropy_bits",
        ],
        "withheld_inferences": [
            "clinical_sleep_disorder_diagnosis_psg",
        ],
    },
    "aligned_minute_steps_and_hr": {
        "physical_tables": ["heart_rate_intraday (legacy heart_rate_minute_level) + steps_intraday (deduplicated 1-min aligned stream on >=600 HR-min days)"],
        "timestamp_granularity": "1 minute",
        "contains_ordered_intraday_arrays": True,
        "allowed_inferences": [
            "observed_steps_pulse_distribution_proxy",
            "cadence_matched_hr_response",
            "short_onset_early_walking_hr_response",
            "continuous_walking_spells",
            "rmst_active_spell_duration",
            "active_to_inactive_interruption_hazard",
            "walking_opportunity_frequency",
        ],
        "withheld_inferences": [
            "direct_vo2max_exercise_capacity",
            "maximal_chronotropic_reserve",
            "equivalent_external_mechanical_load_grade_or_carried_weight",
            "behavioral_or_environmental_reason_for_pauses",
        ],
    },
}


LEGACY_TO_CANONICAL_FEATURE_MAP: dict[str, dict[str, str]] = {
    "v10_sleep_wake_fragmentation": {
        "canonical_name": "wake_fraction",
        "legacy_id": "v10_sleep_wake_fragmentation",
        "max_permitted_resolution_claim": "daily_summaries",
        "what_it_actually_measures": "In-bed wake fraction (awake_minutes / in_bed_minutes = 1 - sleep_efficiency), NOT temporal sleep fragmentation.",
    },
    "v10_mvpa_persistence_orth": {
        "canonical_name": "volume_adjusted_mvpa_share",
        "legacy_id": "v10_mvpa_persistence_orth",
        "max_permitted_resolution_claim": "daily_summaries",
        "what_it_actually_measures": "Aggregate MVPA intensity share residualized on daily step volume, NOT active-bout duration or endurance.",
    },
    "v10_activity_conditioned_hr_zone_burden": {
        "canonical_name": "activity_adjusted_zone_minutes_proxy",
        "legacy_id": "v10_activity_conditioned_hr_zone_burden",
        "max_permitted_resolution_claim": "daily_summaries",
        "what_it_actually_measures": "90-day HR-zone minutes residualized on pooled activity totals (confounded by resting HR, zone thresholds, and sensor shifts), NOT matched-cadence cardiac cost.",
    },
    "hours_matched_cadence_hr_cost": {
        "canonical_name": "hours_comparable_hourly_volume_hr_proxy",
        "legacy_id": "hours_matched_cadence_hr_cost",
        "max_permitted_resolution_claim": "hourly_totals",
        "what_it_actually_measures": "Diurnal clock-hour HR elevation at comparable hourly mean step volume (96-bin profile), NOT minute-level matched-cadence walking HR cost.",
    },
    "hours_active_continuity": {
        "canonical_name": "hours_active_minute_fraction_proxy",
        "legacy_id": "hours_active_continuity",
        "max_permitted_resolution_claim": "hourly_totals",
        "what_it_actually_measures": "Step-weighted fraction of non-zero step minutes inside active clock hours, NOT continuous multi-minute bout survival.",
    },
}


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def alpha_normalize_ast(formula: str) -> str:
    """Compute variable-name-agnostic structural AST signature, while preserving column/attribute names
    so algebraically identical formulas with renamed local aliases hash to the exact same lineage ID."""
    raw = str(formula or "").strip()
    if not raw:
        return hashlib.sha256(b"").hexdigest()
    try:
        tree = ast.parse(raw)

        class _Normalizer(ast.NodeTransformer):
            def __init__(self) -> None:
                self._locals: dict[str, str] = {}

            def visit_Assign(self, node: ast.Assign) -> ast.AST:
                node.value = self.visit(node.value)
                new_targets = []
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        alias = self._locals.setdefault(tgt.id, f"_v{len(self._locals)}")
                        new_targets.append(ast.Name(id=alias, ctx=ast.Store()))
                    else:
                        new_targets.append(self.visit(tgt))
                node.targets = new_targets
                return node

            def visit_Name(self, node: ast.Name) -> ast.AST:
                if node.id in self._locals:
                    return ast.Name(id=self._locals[node.id], ctx=type(node.ctx)())
                return node

        norm_tree = _Normalizer().visit(tree)
        dumped = ast.dump(norm_tree, annotate_fields=True, include_attributes=False)
        return hashlib.sha256(dumped.encode("utf-8")).hexdigest()
    except SyntaxError:
        compact = re.sub(r"\s+", "", raw)
        return hashlib.sha256(compact.encode("utf-8")).hexdigest()


def check_data_resolution_gate(
    actual_input_resolution: str,
    requested_claim: str,
) -> dict[str, Any]:
    """Deterministically verify whether ``actual_input_resolution`` can identify ``requested_claim`` (§D)."""
    spec = DATA_RESOLUTION_DICTIONARY.get(actual_input_resolution)
    if spec is None:
        return {
            "allowed": False,
            "verdict": ClaimVerdict.INVALID,
            "reason": f"Unknown input resolution {actual_input_resolution!r}.",
        }
    req = str(requested_claim or "").strip()
    if req in spec["withheld_inferences"]:
        return {
            "allowed": False,
            "verdict": ClaimVerdict.BLOCKED_RESOLUTION,
            "actual_input_resolution": actual_input_resolution,
            "requested_claim": req,
            "reason": (
                f"Input {actual_input_resolution!r} (ordered_intraday={spec['contains_ordered_intraday_arrays']}) "
                f"cannot identify {req!r}; claim withheld as BLOCKED_RESOLUTION."
            ),
        }
    if req in spec["allowed_inferences"]:
        is_proxy = req.endswith("_proxy") or actual_input_resolution in ("daily_summaries", "hourly_totals", "nightly_stage_count_summaries")
        return {
            "allowed": True,
            "verdict": ClaimVerdict.PROXY_ONLY if ("_proxy" in req) else ClaimVerdict.SUPPORTED_IN_DISCOVERY,
            "actual_input_resolution": actual_input_resolution,
            "requested_claim": req,
            "is_proxy_construct": is_proxy,
            "reason": "Resolution matches permitted inference scope.",
        }
    return {
        "allowed": False,
        "verdict": ClaimVerdict.BLOCKED_RESOLUTION,
        "actual_input_resolution": actual_input_resolution,
        "requested_claim": req,
        "reason": f"Claim {req!r} is not in the verified allowed inference list for {actual_input_resolution!r}.",
    }


class CandidateLineageRegistry:
    """Prevents renaming a rejected or proxy feature from resetting its multiplicity family or failure history (§G)."""

    def __init__(self) -> None:
        self._by_ast: dict[str, dict[str, Any]] = {}
        self._by_name: dict[str, str] = {}

    def register(
        self,
        *,
        candidate_name: str,
        formula: str,
        declared_family_id: str,
        origin: str,
        parent_features: tuple[str, ...] | list[str] = (),
        required_resolution: str = "daily_summaries",
    ) -> dict[str, Any]:
        ast_hash = alpha_normalize_ast(formula)
        if ast_hash in self._by_ast:
            existing = self._by_ast[ast_hash]
            rename_attempt = candidate_name not in existing["aliases"]
            if rename_attempt:
                existing["aliases"].append(candidate_name)
                existing["rename_reset_attempts_blocked"] += 1
            self._by_name[candidate_name] = ast_hash
            return {
                "lineage_id": existing["lineage_id"],
                "ast_sha256": ast_hash,
                "locked_family_id": existing["locked_family_id"],
                "family_reset_blocked": bool(declared_family_id != existing["locked_family_id"] or rename_attempt),
                "prior_rejection_reasons": list(existing["rejection_reasons"]),
                "aliases": list(existing["aliases"]),
                "origin": existing["origin"],
            }

        lineage_id = f"LIN-{ast_hash[:12]}"
        rec = {
            "lineage_id": lineage_id,
            "ast_sha256": ast_hash,
            "primary_name": candidate_name,
            "aliases": [candidate_name],
            "locked_family_id": declared_family_id,
            "origin": origin,
            "parent_features": sorted(set(parent_features)),
            "required_resolution": required_resolution,
            "rejection_reasons": [],
            "rename_reset_attempts_blocked": 0,
            "registered_at_utc": _utc_now(),
        }
        self._by_ast[ast_hash] = rec
        self._by_name[candidate_name] = ast_hash
        return {
            "lineage_id": lineage_id,
            "ast_sha256": ast_hash,
            "locked_family_id": declared_family_id,
            "family_reset_blocked": False,
            "prior_rejection_reasons": [],
            "aliases": [candidate_name],
            "origin": origin,
        }

    def record_rejection(self, candidate_name: str, reason: str) -> None:
        ast_hash = self._by_name.get(candidate_name)
        if ast_hash and ast_hash in self._by_ast:
            self._by_ast[ast_hash]["rejection_reasons"].append(str(reason))

    def to_list(self) -> list[dict[str, Any]]:
        return list(self._by_ast.values())


class NegativeResultMemory:
    """Discovery-only memory preserving negative results, resolution blocks, and falsified variants (§G)."""

    def __init__(self) -> None:
        self._records: list[dict[str, Any]] = []

    def record(
        self,
        *,
        candidate_name: str,
        hypothesis_id: str,
        verdict: str,
        failure_stage: str,
        reason: str,
        evidence_summary: dict[str, Any] | None = None,
        source_artifact_path: str = "",
    ) -> dict[str, Any]:
        if source_artifact_path and _matches_protected_name(source_artifact_path) is not None:
            raise PermissionError(
                f"NegativeResultMemory refuses ingestion from protected/holdout path: {source_artifact_path!r}"
            )
        if verdict not in VALID_CLAIM_VERDICTS:
            raise ValueError(f"Unsupported verdict {verdict!r}")
        entry = {
            "recorded_at_utc": _utc_now(),
            "candidate_name": str(candidate_name),
            "hypothesis_id": str(hypothesis_id),
            "verdict": verdict,
            "failure_stage": str(failure_stage),
            "reason": str(reason),
            "evidence_summary": dict(evidence_summary or {}),
        }
        self._records.append(entry)
        return entry

    def entries(self) -> list[dict[str, Any]]:
        return list(self._records)


_OVERCLAIM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bchronotropic\s+reserve\b", re.IGNORECASE),
    re.compile(r"\bdirect\s+vo2\s*max\b", re.IGNORECASE),
    re.compile(r"\bconfirmed\s+causal\b", re.IGNORECASE),
    re.compile(r"\bautonomous(?:ly)?\s+invented\b", re.IGNORECASE),
)


def _preliminary_measurement_review(
    *,
    candidate_name: str,
    origin: str,
    actual_input_resolution: str,
    required_resolution: str,
    requested_claim: str,
    proposed_prose_claim: str,
    has_m0_comparator: bool,
    has_mraw_comparator: bool,
    competing_explanations_tested: bool,
    temporal_leakage_detected: bool,
    falsification_passed: bool | None,
    beats_m0_and_mraw_with_ci: bool,
    meaningful_margin_justified: bool,
) -> dict[str, Any]:
    """Independent Measurement Validity Reviewer & Scientific Release Gate (§G).

    Never averages scores across fatal failures: any single fatal failure deterministically blocks promotion.
    """
    blocks: list[str] = []
    if temporal_leakage_detected:
        blocks.append("FATAL_TEMPORAL_LEAKAGE")
    if not has_m0_comparator or not has_mraw_comparator:
        blocks.append("MISSING_MANDATORY_M0_OR_MRAW_COMPARATOR")
    if not competing_explanations_tested:
        blocks.append("UNTESTED_COMPETING_EXPLANATION")

    for pat in _OVERCLAIM_PATTERNS:
        if pat.search(proposed_prose_claim or ""):
            if pat.pattern.lower().find("autonomous") >= 0 and origin != "ai_autonomous":
                blocks.append("PROVENANCE_OVERCLAIM_HUMAN_DIRECTED_ADVERTISED_AS_AUTONOMOUS")
            else:
                blocks.append(f"UNSUPPORTED_MECHANISTIC_LANGUAGE:{pat.pattern}")

    res_check = check_data_resolution_gate(actual_input_resolution, requested_claim)
    actual_rank = RESOLUTION_RANK.get(actual_input_resolution, 0)
    req_rank = RESOLUTION_RANK.get(required_resolution, 99)
    if actual_rank < req_rank or not res_check["allowed"]:
        return {
            "candidate_name": candidate_name,
            "promotion_permitted": False,
            "permissible_verdict": ClaimVerdict.BLOCKED_RESOLUTION,
            "blocking_reasons": [*blocks, res_check["reason"]],
        }

    if blocks:
        return {
            "candidate_name": candidate_name,
            "promotion_permitted": False,
            "permissible_verdict": ClaimVerdict.INVALID if "FATAL_TEMPORAL_LEAKAGE" in blocks else ClaimVerdict.BLOCKED,
            "blocking_reasons": blocks,
        }

    if falsification_passed is False:
        return {
            "candidate_name": candidate_name,
            "promotion_permitted": False,
            "permissible_verdict": ClaimVerdict.CONTRADICTED,
            "blocking_reasons": ["FAILED_MANDATORY_FALSIFICATION"],
        }

    if res_check["verdict"] == ClaimVerdict.PROXY_ONLY:
        return {
            "candidate_name": candidate_name,
            "promotion_permitted": False,
            "permissible_verdict": ClaimVerdict.PROXY_ONLY,
            "blocking_reasons": ["PROXY_RESOLUTION_CANNOT_PASS_HIGH_RESOLUTION_GATE"],
        }

    if falsification_passed is True and beats_m0_and_mraw_with_ci and meaningful_margin_justified:
        return {
            "candidate_name": candidate_name,
            "promotion_permitted": True,
            "permissible_verdict": ClaimVerdict.SUPPORTED_IN_DISCOVERY,
            "blocking_reasons": [],
        }

    return {
        "candidate_name": candidate_name,
        "promotion_permitted": False,
        "permissible_verdict": ClaimVerdict.INCONCLUSIVE,
        "blocking_reasons": ["INSUFFICIENT_INCREMENTAL_PRECISION_OR_UNJUSTIFIED_MARGIN"],
    }


def review_measurement_and_release_gate(**kwargs):
    """Legacy flag-only reviews can reject claims, but only a graph with evidence can promote."""
    result = _preliminary_measurement_review(**kwargs)
    if result["promotion_permitted"]:
        result.update(promotion_permitted=False, permissible_verdict=ClaimVerdict.BLOCKED,
                      blocking_reasons=["EVIDENCE_GRAPH_REQUIRED"])
    return result


class ScientificClaimGraph:
    """Versioned DAG connecting scientific questions to competing explanations, resolution requirements,
    formulas, falsifications, machine-readable evidence, and permissible claims (§G)."""

    SCHEMA_VERSION = "v10.3.claim_graph.1"

    def __init__(self, code_commit: str = "unknown") -> None:
        self.code_commit = code_commit
        self.created_at_utc = _utc_now()
        self.lineage = CandidateLineageRegistry()
        self.negative_memory = NegativeResultMemory()
        self._nodes: list[dict[str, Any]] = []

    def add_claim_node(
        self,
        *,
        node_id: str,
        scientific_question: str,
        origin: str,
        competing_explanations: list[str],
        observable_predictions: list[str],
        required_resolution: str,
        actual_input_resolution: str,
        requested_claim_scope: str,
        feature_name: str,
        feature_formula: str,
        cohort_and_time_contract: dict[str, Any],
        test_family_id: str,
        falsification_protocol: list[str],
        falsification_passed: bool | None,
        evidence_metrics: dict[str, Any],
        has_m0_comparator: bool = True,
        has_mraw_comparator: bool = True,
        beats_m0_and_mraw_with_ci: bool = False,
        meaningful_margin_justified: bool = True,
        temporal_leakage_detected: bool = False,
        proposed_prose_claim: str = "",
    ) -> dict[str, Any]:
        lin = self.lineage.register(
            candidate_name=feature_name,
            formula=feature_formula,
            declared_family_id=test_family_id,
            origin=origin,
            required_resolution=required_resolution,
        )
        gate = _preliminary_measurement_review(
            candidate_name=feature_name,
            origin=origin,
            actual_input_resolution=actual_input_resolution,
            required_resolution=required_resolution,
            requested_claim=requested_claim_scope,
            proposed_prose_claim=proposed_prose_claim,
            has_m0_comparator=has_m0_comparator,
            has_mraw_comparator=has_mraw_comparator,
            competing_explanations_tested=bool(competing_explanations and falsification_protocol),
            temporal_leakage_detected=temporal_leakage_detected,
            falsification_passed=falsification_passed,
            beats_m0_and_mraw_with_ci=beats_m0_and_mraw_with_ci,
            meaningful_margin_justified=meaningful_margin_justified,
        )
        if not isinstance(evidence_metrics, dict):
            evidence_metrics = {}
        # Never treat a plan or an agent assertion as a measured result.
        if gate["promotion_permitted"]:
            checks = evidence_metrics.get("checks")
            valid = (isinstance(checks, dict) and bool(falsification_protocol)
                     and bool(self.code_commit) and self.code_commit != "unknown"
                     and bool(evidence_metrics.get("run_id")))
            for name in [*falsification_protocol, *competing_explanations]:
                record = checks.get(name) if isinstance(checks, dict) else None
                valid = (valid and isinstance(record, dict) and record.get("status") == "PASS"
                         and record.get("run_id") == evidence_metrics.get("run_id")
                         and bool(record.get("artifact_id"))
                         and type(record.get("estimate")) in (float, int) and math.isfinite(record["estimate"]))
            for key in ("m2_vs_m0", "m2_vs_mraw", "m2_vs_conventional"):
                pair = evidence_metrics.get(key)
                ci = pair.get("delta_r2_future_level_ci95_conditional_oof") if isinstance(pair, dict) else None
                point = pair.get("delta_r2_future_level") if isinstance(pair, dict) else None
                valid = (valid and isinstance(ci, (list, tuple)) and len(ci) == 2
                         and all(type(x) in (float,int) and math.isfinite(x) for x in (*ci, point))
                         and 0 < ci[0] <= point <= ci[1])
                if key == "m2_vs_conventional" and valid:
                    gain = pair.get("delta_mae_improvement")
                    valid = (ci[0] > 0.005 and type(gain) in (int,float) and math.isfinite(gain)
                             and gain >= 0.01 and cohort_and_time_contract.get("outcome") == "hba1c"
                             and evidence_metrics.get("independent_lab_timeline") is True
                             and evidence_metrics.get("calibration_acceptable") is True)
            if not valid:
                gate.update(promotion_permitted=False, permissible_verdict=ClaimVerdict.BLOCKED,
                            blocking_reasons=["INCOMPLETE_OR_INCONSISTENT_EXECUTED_EVIDENCE"])
        verdict = gate["permissible_verdict"]
        if verdict != ClaimVerdict.SUPPORTED_IN_DISCOVERY:
            reason_str = "; ".join(gate["blocking_reasons"]) or verdict
            self.lineage.record_rejection(feature_name, reason_str)
            self.negative_memory.record(
                candidate_name=feature_name,
                hypothesis_id=node_id,
                verdict=verdict,
                failure_stage="release_gate",
                reason=reason_str,
                evidence_summary=evidence_metrics,
            )

        node = {
            "node_id": node_id,
            "code_commit": self.code_commit,
            "origin": origin,
            "scientific_question": scientific_question,
            "competing_explanations": competing_explanations,
            "observable_predictions": observable_predictions,
            "required_resolution": required_resolution,
            "actual_input_resolution": actual_input_resolution,
            "requested_claim_scope": requested_claim_scope,
            "feature_name": feature_name,
            "canonical_mapping": LEGACY_TO_CANONICAL_FEATURE_MAP.get(feature_name),
            "lineage": lin,
            "cohort_and_time_contract": cohort_and_time_contract,
            "locked_test_family_id": lin["locked_family_id"],
            "falsification_protocol": falsification_protocol,
            "falsification_passed": falsification_passed,
            "evidence_metrics": evidence_metrics,
            "release_gate": gate,
            "permissible_claim_verdict": verdict,
        }
        node["node_sha256"] = hashlib.sha256(
            json.dumps(node, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        self._nodes.append(node)
        return node

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.SCHEMA_VERSION,
            "code_commit": self.code_commit,
            "created_at_utc": self.created_at_utc,
            "n_claim_nodes": len(self._nodes),
            "nodes": list(self._nodes),
            "candidate_lineage_registry": self.lineage.to_list(),
            "negative_result_memory": self.negative_memory.entries(),
        }


def propose_sandbox_competing_mechanisms(budget_cap: int = 4) -> dict[str, Any]:
    """Outcome-blind sandbox (§G bullet 4): CoDaS proposes a small fixed-budget set of competing mechanisms
    and one discriminating test per mechanism BEFORE outcome feedback, strictly isolated from primary H1/H2."""
    cap = max(1, min(int(budget_cap), 4))
    proposals = [
        {
            "mechanism_id": "SANDBOX-MECH-01",
            "origin": "ai_autonomous_sandbox_proposal",
            "fed_into_primary_analysis": False,
            "proposed_mechanism": "Autonomic / medication-induced basal resting-HR drift producing spurious subtraction cost changes without exertional HR rise",
            "discriminating_observable_test": "Decompose matched L-E shift into ΔHR_active vs ΔHR_quiet and fit HR_active | HR_quiet; reject exertional cost mechanism if |ΔHR_quiet| >= |ΔHR_active| or conditional active shift is null.",
        },
        {
            "mechanism_id": "SANDBOX-MECH-02",
            "origin": "ai_autonomous_sandbox_proposal",
            "fed_into_primary_analysis": False,
            "proposed_mechanism": "PPG firmware or hardware replacement shifting both step-detection threshold and optical HR offset simultaneously",
            "discriminating_observable_test": "Compare matched quiet pseudo-events (<=10 spm) and >3.5 MAD step-change blocks against random placebo-jump splits; downgrade to artifact if quiet pseudo-events shift concordantly.",
        },
        {
            "mechanism_id": "SANDBOX-MECH-03",
            "origin": "ai_autonomous_sandbox_proposal",
            "fed_into_primary_analysis": False,
            "proposed_mechanism": "Occupational or commuting schedule transition truncating active bout lengths without physiological endurance loss",
            "discriminating_observable_test": "Stratify H2 RMST(10) change across weekday vs weekend blocks and check concordance with H1 short-onset (1-2 min) HR cost; schedule shift concentrates in weekday blocks with flat H1 cost.",
        },
        {
            "mechanism_id": "SANDBOX-MECH-04",
            "origin": "ai_autonomous_sandbox_proposal",
            "fed_into_primary_analysis": False,
            "proposed_mechanism": "State-dependent clinical testing (informative lab return intervals and post-hospitalization wear dropout)",
            "discriminating_observable_test": "Compare unweighted FE/ANCOVA against past-only truncated IIW/IPCW weights and verify zero future-wearable eligibility conditioning.",
        },
    ][:cap]
    return {
        "sandbox_isolated_from_primary_family": True,
        "outcome_feedback_accessed": False,
        "budget_cap": cap,
        "n_mechanisms_proposed": len(proposals),
        "proposals": proposals,
    }
