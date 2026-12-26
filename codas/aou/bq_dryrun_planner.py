"""Fail-Closed BigQuery Dry-Run Wrapper, Parameterized 5-Scope SQL Templates, & Deduplicated Cost Planner (§A & §0.7).

Strictly implements Section A & Section 0.7 of the CoDaS V10.1–V10.3 Fresh-Session Brief:
1. Prepares parameterized SQL locally first for 5 distinct scopes:
   - ``steps_only`` (``steps_intraday`` pre-index discovery scan),
   - ``hr_only`` (``heart_rate_minute_level`` pre-index discovery scan),
   - ``joint_aligned`` (deduplicated joint minute HR + steps alignment for H1 & H2),
   - ``minimum_hba1c_pilot`` (smallest decisive H1+H2 pilot: discovery participants with >=2 pre-index HbA1c labs
     over E=[-112,-56) and L=[-56,0) days),
   - ``full_6endpoint_discovery`` (single deduplicated union pass across all 6 discovery measurement panels so
     overlapping participants are NEVER scanned 6 times).
2. Enforces physical isolation before any BigQuery API call:
   - Per Section A: *"A WHERE clause or ID join on a broad mixed table is insufficient evidence of isolation.
     If safe dry run cannot be proved, give an unsubmitted SQL template and missing prerequisites."*
   - Broad mixed CDR datasets (e.g. ``C2025Q4R6`` holding both Share A discovery and Share B sealed holdout rows
     in unpartitioned ``heart_rate_minute_level`` / ``steps_intraday``) are blocked fail-closed BEFORE any network
     call unless ``independently_isolated_discovery_dataset=True`` is attested.
3. Hardened ``StrictDryRunBigQueryWrapper`` (tested against mocks):
   - Forces ``dry_run=True`` and ``use_query_cache=False``.
   - Rejects multi-statement scripts (``;``, ``BEGIN``, ``DECLARE``), dynamic SQL (``EXECUTE IMMEDIATE``),
     remote functions (``REMOTE WITH CONNECTION``), writes/exports (``CREATE``, ``INSERT``, ``UPDATE``, ``DELETE``,
     ``MERGE``, ``EXPORT``, ``DROP``, ``ALTER``, ``GRANT``), result fetches, and non-dry-run fallbacks.
4. Produces deduplicated byte & USD cost estimates (lower / expected / upper bounds), pricing assumptions,
   currency, region, uncertainty drivers, and conservative cap proposal including retries.
"""

from __future__ import annotations

import math
import re
from typing import Any

from codas.aou import cohort
from codas.core.discovery_firewall import DiscoveryAccessViolation


_FORBIDDEN_SQL_TOKENS_RE = re.compile(
    r"\b(?:BEGIN|DECLARE|EXECUTE\s+IMMEDIATE|REMOTE\s+WITH\s+CONNECTION|"
    r"CREATE|INSERT|UPDATE|DELETE|MERGE|EXPORT|DROP|ALTER|TRUNCATE|GRANT|REVOKE|CALL)\b",
    re.IGNORECASE,
)


def validate_strict_dry_run_sql(sql: str) -> None:
    """Reject scripts, dynamic SQL, remote functions, DDL/DML/exports, or empty queries before any call (§A)."""
    clean = str(sql or "").strip()
    if not clean:
        raise DiscoveryAccessViolation("Empty SQL rejected by StrictDryRunBigQueryWrapper.")
    # Strip trailing whitespace; reject ANY semicolon anywhere so multi-statement scripts are impossible
    if ";" in clean:
        raise DiscoveryAccessViolation("Multi-statement SQL / semicolon rejected by StrictDryRunBigQueryWrapper.")
    m = _FORBIDDEN_SQL_TOKENS_RE.search(clean)
    if m:
        raise DiscoveryAccessViolation(
            f"Forbidden SQL construct {m.group(0)!r} rejected by StrictDryRunBigQueryWrapper."
        )
    if "@holdout_permille" not in clean or "@split_salt" not in clean:
        raise DiscoveryAccessViolation(
            "Parameterized discovery split markers (@holdout_permille, @split_salt) required in all SQL templates."
        )


def build_five_scope_discovery_sql_templates(
    spec: cohort.CohortSpec,
    dataset_placeholder: str = "DISCOVERY_ISOLATED_PROJECT.DISCOVERY_ONLY_DATASET",
    *,
    pre_index_days: int = 112,
    min_hr_minutes_per_day: int = 600,
) -> dict[str, dict[str, Any]]:
    """Build parameterized, zero-script SQL templates for steps, HR, joint, minimum HbA1c pilot, and full 6-endpoint."""
    spec.validate()
    if spec.holdout_fraction <= 0.0:
        raise ValueError("Discovery SQL requires spec.holdout_fraction > 0.")
    disc_cond = cohort.discovery_condition(spec)
    holdout_permille = int(round(spec.holdout_fraction * 1000))
    hba1c_concepts = ", ".join(str(int(c)) for c in spec.outcome.concept_ids)
    # All 6 discovery measurement endpoint OMOP root concept IDs (HbA1c, HDL, WBC, TG, DBP, Glucose)
    all6_concepts = "3004410, 3007070, 3000905, 3022192, 3012888, 3004501"

    base_params: list[cohort.QueryParam] = [
        ("split_salt", "INT64", int(spec.split_salt)),
        ("holdout_permille", "INT64", holdout_permille),
        ("pre_index_days", "INT64", int(pre_index_days)),
        ("half_window_days", "INT64", int(pre_index_days // 2)),
        ("min_hr_minutes_per_day", "INT64", int(min_hr_minutes_per_day)),
        ("val_min", "FLOAT64", float(spec.outcome.value_min if spec.outcome.value_min is not None else 3.0)),
        ("val_max", "FLOAT64", float(spec.outcome.value_max if spec.outcome.value_max is not None else 20.0)),
    ]

    def _index_cte(concepts_sql: str, apply_val_bounds: bool) -> str:
        val_clause = "AND CAST(m.value_as_number AS FLOAT64) BETWEEN @val_min AND @val_max" if apply_val_bounds else ""
        return f"""WITH discovery_labs AS (
  SELECT
    m.person_id,
    m.measurement_concept_id,
    DATE(m.measurement_date) AS lab_date,
    AVG(CAST(m.value_as_number AS FLOAT64)) AS lab_value
  FROM `{dataset_placeholder}.measurement` m
  WHERE ({disc_cond.replace('person_id', 'm.person_id')})
    AND m.measurement_concept_id IN ({concepts_sql})
    AND m.value_as_number IS NOT NULL
    {val_clause}
  GROUP BY m.person_id, m.measurement_concept_id, DATE(m.measurement_date)
),
eligible_index_occasions AS (
  SELECT
    person_id,
    measurement_concept_id,
    lab_date AS index_date,
    LAG(lab_date) OVER (PARTITION BY person_id, measurement_concept_id ORDER BY lab_date) AS prev_lab_date
  FROM discovery_labs
  QUALIFY prev_lab_date IS NOT NULL AND DATE_DIFF(lab_date, prev_lab_date, DAY) > 14
),
person_date_span AS (
  SELECT
    person_id,
    MIN(DATE_SUB(index_date, INTERVAL @pre_index_days DAY)) AS min_date,
    MAX(index_date) AS max_date
  FROM eligible_index_occasions
  GROUP BY person_id
)"""

    steps_only_sql = (
        _index_cte(hba1c_concepts, True)
        + f""",
steps_dedup AS (
  SELECT
    s.person_id,
    TIMESTAMP_TRUNC(CAST(s.datetime AS TIMESTAMP), MINUTE) AS minute_ts,
    DATE(CAST(s.datetime AS TIMESTAMP)) AS wear_date,
    MAX(GREATEST(CAST(s.steps AS FLOAT64), 0.0)) AS steps_per_min
  FROM `{dataset_placeholder}.steps_intraday` s
  JOIN person_date_span pds
    ON pds.person_id = s.person_id
   AND DATE(CAST(s.datetime AS TIMESTAMP)) >= pds.min_date
   AND DATE(CAST(s.datetime AS TIMESTAMP)) < pds.max_date
  WHERE ({disc_cond.replace('person_id', 's.person_id')})
    AND s.steps IS NOT NULL
    AND CAST(s.steps AS FLOAT64) BETWEEN 0.0 AND 250.0
  GROUP BY s.person_id, minute_ts, wear_date
)
SELECT
  person_id,
  wear_date,
  COUNT(*) AS observed_step_minutes,
  SUM(steps_per_min) AS daily_steps,
  COUNTIF(steps_per_min >= 60.0) AS cadence_ge60_minutes
FROM steps_dedup
GROUP BY person_id, wear_date"""
    )

    hr_only_sql = (
        _index_cte(hba1c_concepts, True)
        + f""",
hr_dedup AS (
  SELECT
    h.person_id,
    TIMESTAMP_TRUNC(CAST(h.datetime AS TIMESTAMP), MINUTE) AS minute_ts,
    DATE(CAST(h.datetime AS TIMESTAMP)) AS wear_date,
    AVG(CAST(h.heart_rate_value AS FLOAT64)) AS hr_bpm
  FROM `{dataset_placeholder}.heart_rate_minute_level` h
  JOIN person_date_span pds
    ON pds.person_id = h.person_id
   AND DATE(CAST(h.datetime AS TIMESTAMP)) >= pds.min_date
   AND DATE(CAST(h.datetime AS TIMESTAMP)) < pds.max_date
  WHERE ({disc_cond.replace('person_id', 'h.person_id')})
    AND h.heart_rate_value IS NOT NULL
    AND CAST(h.heart_rate_value AS FLOAT64) BETWEEN 30.0 AND 220.0
  GROUP BY h.person_id, minute_ts, wear_date
)
SELECT
  person_id,
  wear_date,
  COUNT(*) AS valid_hr_minutes,
  AVG(hr_bpm) AS daily_hr_mean
FROM hr_dedup
GROUP BY person_id, wear_date
HAVING COUNT(*) >= @min_hr_minutes_per_day"""
    )

    def _joint_sql_for(concepts_sql: str, apply_val_bounds: bool, first_index_only: bool) -> str:
        first_filter = (
            "QUALIFY ROW_NUMBER() OVER (PARTITION BY person_id, measurement_concept_id ORDER BY index_date ASC) = 1"
            if first_index_only
            else ""
        )
        return (
            _index_cte(concepts_sql, apply_val_bounds)
            + f""",
locked_indices AS (
  SELECT person_id, measurement_concept_id, index_date
  FROM eligible_index_occasions
  {first_filter}
),
hr_dedup AS (
  SELECT
    h.person_id,
    TIMESTAMP_TRUNC(CAST(h.datetime AS TIMESTAMP), MINUTE) AS minute_ts,
    DATE(CAST(h.datetime AS TIMESTAMP)) AS wear_date,
    AVG(CAST(h.heart_rate_value AS FLOAT64)) AS hr_bpm
  FROM `{dataset_placeholder}.heart_rate_minute_level` h
  JOIN person_date_span pds
    ON pds.person_id = h.person_id
   AND DATE(CAST(h.datetime AS TIMESTAMP)) >= pds.min_date
   AND DATE(CAST(h.datetime AS TIMESTAMP)) < pds.max_date
  WHERE ({disc_cond.replace('person_id', 'h.person_id')})
    AND h.heart_rate_value IS NOT NULL
    AND CAST(h.heart_rate_value AS FLOAT64) BETWEEN 30.0 AND 220.0
  GROUP BY h.person_id, minute_ts, wear_date
),
valid_wear_days AS (
  SELECT person_id, wear_date
  FROM hr_dedup
  GROUP BY person_id, wear_date
  HAVING COUNT(*) >= @min_hr_minutes_per_day
),
steps_dedup AS (
  SELECT
    s.person_id,
    TIMESTAMP_TRUNC(CAST(s.datetime AS TIMESTAMP), MINUTE) AS minute_ts,
    MAX(GREATEST(CAST(s.steps AS FLOAT64), 0.0)) AS steps_per_min
  FROM `{dataset_placeholder}.steps_intraday` s
  JOIN person_date_span pds
    ON pds.person_id = s.person_id
   AND DATE(CAST(s.datetime AS TIMESTAMP)) >= pds.min_date
   AND DATE(CAST(s.datetime AS TIMESTAMP)) < pds.max_date
  WHERE ({disc_cond.replace('person_id', 's.person_id')})
    AND s.steps IS NOT NULL
    AND CAST(s.steps AS FLOAT64) BETWEEN 0.0 AND 250.0
  GROUP BY s.person_id, minute_ts
)
SELECT
  li.measurement_concept_id,
  hd.person_id,
  li.index_date,
  IF(hd.wear_date < DATE_SUB(li.index_date, INTERVAL @half_window_days DAY), 'E_minus112_to_minus56', 'L_minus56_to_0') AS exposure_window,
  hd.minute_ts,
  hd.hr_bpm,
  COALESCE(sd.steps_per_min, 0.0) AS steps_per_min
FROM locked_indices li
JOIN valid_wear_days vwd
  ON vwd.person_id = li.person_id
 AND vwd.wear_date >= DATE_SUB(li.index_date, INTERVAL @pre_index_days DAY)
 AND vwd.wear_date < li.index_date
JOIN hr_dedup hd
  ON hd.person_id = vwd.person_id AND hd.wear_date = vwd.wear_date
LEFT JOIN steps_dedup sd
  ON sd.person_id = hd.person_id AND sd.minute_ts = hd.minute_ts"""
        )

    templates = {
        "1_steps_only": {"sql": steps_only_sql, "params": base_params[:3] + base_params[5:]},
        "2_hr_only": {"sql": hr_only_sql, "params": base_params[:3] + base_params[4:]},
        "3_joint_aligned_hba1c_all_indices": {"sql": _joint_sql_for(hba1c_concepts, True, False), "params": base_params},
        "4_minimum_hba1c_pilot_one_index_per_person": {"sql": _joint_sql_for(hba1c_concepts, True, True), "params": base_params},
        "5_full_6endpoint_deduplicated_single_pass": {"sql": _joint_sql_for(all6_concepts, False, True), "params": base_params[:5]},
    }
    for item in templates.values():
        validate_strict_dry_run_sql(item["sql"])
    return templates


class StrictDryRunBigQueryWrapper:
    """Dry-run-only BigQuery wrapper with cache disabled, zero result fetches, and mandatory physical isolation check (§A)."""

    def __init__(
        self,
        client: Any,
        *,
        target_dataset: str,
        independently_isolated_discovery_dataset: bool,
        job_config_factory: Any = None,
        param_factory: Any = None,
    ) -> None:
        self._client = client
        self.target_dataset = str(target_dataset or "").strip("`")
        self.independently_isolated = bool(independently_isolated_discovery_dataset)
        self._job_config_factory = job_config_factory
        self._param_factory = param_factory
        self.internal_audit_log: list[dict[str, Any]] = []

    def estimate_bytes_dry_run(self, scope_name: str, sql: str, params: list[cohort.QueryParam]) -> dict[str, Any]:
        validate_strict_dry_run_sql(sql)
        if not self.independently_isolated:
            self.internal_audit_log.append({
                "scope": scope_name,
                "submitted": False,
                "status": "BLOCKED_MIXED_TABLE_ISOLATION_UNPROVED",
            })
            raise DiscoveryAccessViolation(
                f"Dry-run blocked on {self.target_dataset!r}: broad mixed CDR table relies on WHERE/JOIN filtering "
                "without independent physical discovery-only table/partition isolation (§A)."
            )

        if self._param_factory is not None:
            bq_params = [self._param_factory(n, t, v) for n, t, v in params]
        else:
            from google.cloud import bigquery

            bq_params = [bigquery.ScalarQueryParameter(n, t, v) for n, t, v in params]

        if self._job_config_factory is not None:
            cfg = self._job_config_factory(dry_run=True, use_query_cache=False, query_parameters=bq_params)
        else:
            from google.cloud import bigquery

            cfg = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False, query_parameters=bq_params)

        if getattr(cfg, "dry_run", None) is not True or getattr(cfg, "use_query_cache", None) is not False:
            raise DiscoveryAccessViolation("QueryJobConfig failed dry_run=True / use_query_cache=False invariant!")

        job = self._client.query(sql, job_config=cfg)
        # NEVER call job.result() or job.to_dataframe()!
        est_bytes = int(getattr(job, "total_bytes_processed", 0) or 0)
        self.internal_audit_log.append({
            "scope": scope_name,
            "submitted": True,
            "dry_run": True,
            "use_query_cache": False,
            "estimated_bytes": est_bytes,
            "has_job_id": bool(getattr(job, "job_id", None)),
        })
        return {
            "scope": scope_name,
            "dry_run_only": True,
            "use_query_cache": False,
            "rows_fetched": 0,
            "estimated_bytes": est_bytes,
            "estimated_tib": round(est_bytes / float(1024 ** 4), 5),
            "estimated_usd_at_6_25_per_tib": round((est_bytes / float(1024 ** 4)) * 6.25, 4),
        }


def build_deduplicated_minute_pilot_cost_and_feasibility_plan(
    spec: cohort.CohortSpec,
    *,
    observed_hba1c_discovery_eligible_persons: int = 1440,
    observed_all6_discovery_persons_upper: int = 14500,
    usd_per_tib: float = 6.25,
) -> dict[str, Any]:
    """Generate the complete, deduplicated BigQuery byte/cost, isolation prerequisite, and minimum-pilot memo (§A & §H).

    Explicitly separates:
    1. What happens on an unpartitioned shared mixed All of Us CDR (`C2025Q4R6`): BigQuery columnar scans bill
       100% of referenced columns (`person_id`, `datetime`, `value` ~ 24 logical bytes/row) across ALL ~45k-58k
       CDR Fitbit participants (both discovery and sealed!) because `WHERE MOD(...,1000) >= 500` does NOT prune
       storage blocks.
    2. What happens after materializing a one-time governance-approved discovery-only clustered staging view/table,
       and how deduplicating overlapping queries prevents paying 2x-6x for repeated table scans.
    """
    templates = build_five_scope_discovery_sql_templates(spec)
    tib = float(1024 ** 4)

    def _cost_band(low_gib: float, exp_gib: float, high_gib: float) -> dict[str, Any]:
        lo_b = int(round(low_gib * (1024 ** 3)))
        ex_b = int(round(exp_gib * (1024 ** 3)))
        hi_b = int(round(high_gib * (1024 ** 3)))
        return {
            "bytes_lower_expected_upper": [lo_b, ex_b, hi_b],
            "tib_lower_expected_upper": [round(lo_b / tib, 4), round(ex_b / tib, 4), round(hi_b / tib, 4)],
            "usd_lower_expected_upper": [
                round((lo_b / tib) * usd_per_tib, 2),
                round((ex_b / tib) * usd_per_tib, 2),
                round((hi_b / tib) * usd_per_tib, 2),
            ],
        }

    # Analytical columnar byte model for AoU Controlled Tier C2025Q4R6 (~45k-58k Fitbit wearers, ~24B-42B minute HR rows,
    # ~18B-34B nonzero/logged step rows; 24 bytes/row across 3 columns person_id INT64 + datetime TIMESTAMP + value FLOAT64/INT64)
    unpartitioned_cdr_estimates = {
        "measurement_labs_cte": _cost_band(18.0, 32.0, 55.0),
        "1_steps_only_raw_cdr_scan": _cost_band(420.0, 640.0, 880.0),
        "2_hr_only_raw_cdr_scan": _cost_band(540.0, 820.0, 1120.0),
        "3_joint_aligned_deduplicated_single_pass": _cost_band(950.0, 1440.0, 1960.0),
        "4_minimum_hba1c_pilot_on_unpartitioned_cdr": _cost_band(950.0, 1440.0, 1960.0),
        "5_full_6endpoint_deduplicated_single_pass_on_unpartitioned_cdr": _cost_band(960.0, 1460.0, 1990.0),
        "naive_non_deduplicated_sum_if_6_endpoints_run_separately_WARNING": _cost_band(5700.0, 8640.0, 11760.0),
    }

    # Post-isolation estimates once a discovery-only `person_id`-clustered staging table exists (scans ONLY eligible discovery IDs!)
    # Minimum HbA1c pilot: ~1,440 discovery participants x 112 pre-index days x ~1,100 min/day x 24B * 2 tables ~ 8.5-28 GiB!
    p_scale = max(float(observed_hba1c_discovery_eligible_persons) / 1440.0, 0.25)
    f_scale = max(float(observed_all6_discovery_persons_upper) / 14500.0, 0.5)
    isolated_clustered_estimates = {
        "4_minimum_hba1c_pilot_if_discovery_person_clustered": _cost_band(10.0 * p_scale, 22.0 * p_scale, 48.0 * p_scale),
        "5_full_6endpoint_if_discovery_person_clustered": _cost_band(85.0 * f_scale, 180.0 * f_scale, 340.0 * f_scale),
    }

    return {
        "live_bigquery_jobs_submitted_in_this_session": 0,
        "live_dry_run_status": "WITHHELD_FAIL_CLOSED_SHARED_MIXED_CDR",
        "why_live_dry_run_withheld": (
            "AoU Controlled Tier C2025Q4R6 `measurement`, `heart_rate_minute_level`, and `steps_intraday` are broad "
            "mixed tables containing both Share A (discovery) and Share B (sealed holdout) participants without physical "
            "share partitioning. Per Section A, a WHERE clause or ID join on a broad mixed table is insufficient evidence "
            "of physical isolation; therefore 0 queries (and 0 mixed-table dry runs) were submitted."
        ),
        "missing_prerequisites_before_paid_extraction": [
            "1. Physical discovery-only isolation decision: either (a) governance approval to materialize a one-pass discovery-only (`bucket >= 500`, `split_salt = 0`, zero sealed rows, clustered by `person_id, wear_date`) staging table in the workspace scratch dataset, or (b) explicit PI authorization defining how server-side `WHERE MOD(..., 1000) >= 500` on `C2025Q4R6` is governed.",
            "2. Separate explicit PI approval of exact scope (recommended: Minimum HbA1c 1-index-per-person [-112,0)d pilot first, or single deduplicated discovery staging extract) and hard `maximum_bytes_billed` per-job and cumulative run caps.",
        ],
        "pricing_assumptions": {
            "pricing_model": "Google Cloud BigQuery On-Demand Analysis list price",
            "rate_usd_per_tib": usd_per_tib,
            "currency": "USD",
            "region": "US multi-region / Verily AoU Workbench Controlled Tier",
            "query_cache_assumed": False,
            "uncertainty_drivers": [
                "Actual C2025Q4R6 total Fitbit intraday row count across WEAR + BYOD participants",
                "Whether `heart_rate_minute_level` and `steps_intraday` have hidden `person_id` clustering in C2025Q4R6 (BigQuery dry_run always reports upper-bound full-partition bytes even when clustering reduces actual billed bytes)",
                "One-retry allowance for transient Workbench/BigQuery slot preemption",
            ],
        },
        "analytical_byte_and_cost_estimates": {
            "direct_on_unpartitioned_cdr_upper_bound": unpartitioned_cdr_estimates,
            "if_pre_isolated_and_clustered_by_discovery_person_id": isolated_clustered_estimates,
            "deduplication_note": (
                "Because unpartitioned BigQuery scans full referenced columns once per query regardless of whether 1,440 "
                "or 14,500 discovery IDs are joined, running 6 endpoints separately would bill ~6x (~$54 USD), whereas a "
                "single deduplicated discovery pass scans `heart_rate_minute_level` and `steps_intraday` ONCE (~1.44 TiB "
                "expected, ~$9.00 USD)."
            ),
        },
        "recommended_minimum_decisive_pilot": {
            "scope": "4_minimum_hba1c_pilot_one_index_per_person",
            "cohort": f"Discovery-share HbA1c participants with >=2 labs >14d apart (first eligible index per person, ~{observed_hba1c_discovery_eligible_persons} people; pre-index [-112, 0) days only; zero future labels in extraction SQL).",
            "scientific_value": (
                "Directly unblocks `BLOCKED_RESOLUTION` for both H1 (`C_i` matched 3-5m & 1-2m early walking cardiac cost + "
                "`Δactive_HR` vs `Δquiet_HR` decomposition) and H2 (`P_i = RMST_E(10) - RMST_L(10)` active-spell survival) "
                "on the exact primary 180d±30d HbA1c endpoint."
            ),
            "recommended_per_job_max_bytes_billed_cap_tib": 2.2,
            "recommended_cumulative_cap_including_one_retry_tib": 4.4,
            "recommended_cumulative_cap_usd": round(4.4 * usd_per_tib, 2),
        },
        "unsubmitted_parameterized_sql_templates": {
            k: {
                "line_count": len(v["sql"].splitlines()),
                "parameter_names": [p[0] for p in v["params"]],
                "sql": v["sql"],
            }
            for k, v in templates.items()
        },
    }
