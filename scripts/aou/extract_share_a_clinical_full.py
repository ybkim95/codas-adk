#!/usr/bin/env python3
"""Share-A-Only Clinical Covariates, Longitudinal Labs, Medications, Negative Controls & Omics Flags Extractor.

STRICT GOVERNANCE:
- DEFAULT MODE IS `--dry-run` ($0.00, `dry_run=True`, `bytes_billed=0`).
- Actual execution requires BOTH `--execute` AND `--confirm-max-usd <float>` and refuses to run if
  total dry-run estimated cost exceeds `--confirm-max-usd`.
- 100% SHARE-A ISOLATION: Every single SQL query enforces the exact locked Share-A predicate
  (bucket >= 500) INSIDE BigQuery `WHERE` before scanning/returning any rows. Share B (bucket < 500)
  is NEVER queried, joined, hashed, or materialized.
- NEVER reads mixed-share local omics manifests; checks Share-A omics flags strictly via BigQuery
  `cb_search_person` filtered by Share-A predicate.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Locked All of Us Share-A partition predicate (identical to v9_multiomics_dryrun_report.json)
SHARE_A_PREDICATE = (
    "MOD(MOD(MOD(MOD(MOD(person_id, 2147483647) * 48271 + 0, 2147483647) * "
    "MOD(MOD(person_id, 2147483647) * 48271 + 0, 2147483647), 2147483647) * 48271, 2147483647), 1000) >= 500"
)
DEFAULT_CDR = os.environ.get("WORKSPACE_CDR", "wb-silky-artichoke-2408.C2025Q4R6")
USD_PER_TIB = 6.25


def build_share_a_queries(cdr: str) -> dict[str, dict[str, str]]:
    """Return all 6 strictly Share-A-isolated BigQuery SQL queries covering the missing 85% clinical layers."""
    fitbit_cte = f"""
    WITH share_a_fitbit AS (
      SELECT DISTINCT person_id
      FROM `{cdr}.cb_search_person`
      WHERE has_fitbit = 1 AND has_ehr_data = 1 AND ({SHARE_A_PREDICATE})
    )
    """
    return {
        "q1_demographics_and_omics_flags": {
            "purpose": "Share-A Fitbit+EHR demographics (birth year, sex_at_birth, race, ethnicity) + Share-A omics availability flags (srWGS, lrWGS, array, proteomics/rnaseq flags where present)",
            "sql": f"""
            {fitbit_cte}
            SELECT
              p.person_id,
              p.year_of_birth,
              p.gender_concept_id,
              p.sex_at_birth_concept_id,
              p.race_concept_id,
              p.ethnicity_concept_id,
              csp.has_whole_genome_variant,
              csp.has_lr_whole_genome_variant,
              csp.has_array_data,
              csp.has_fitbit_heart_rate_intraday,
              csp.has_fitbit_steps_intraday,
              csp.has_fitbit_sleep_level
            FROM `{cdr}.person` p
            JOIN share_a_fitbit s ON p.person_id = s.person_id
            JOIN `{cdr}.cb_search_person` csp ON p.person_id = csp.person_id
            WHERE ({SHARE_A_PREDICATE.replace('person_id', 'p.person_id')})
            """,
        },
        "q2_physical_measurements_bmi_bp": {
            "purpose": "Share-A longitudinal BMI, height, weight, systolic BP, diastolic BP, resting heart rate from measurement",
            "sql": f"""
            {fitbit_cte}
            SELECT
              m.person_id,
              m.measurement_date,
              m.measurement_concept_id,
              m.value_as_number,
              m.unit_concept_id
            FROM `{cdr}.measurement` m
            JOIN share_a_fitbit s ON m.person_id = s.person_id
            WHERE m.measurement_concept_id IN (
              3038553,  -- BMI
              3025315,  -- Body weight
              3036277,  -- Body height
              3004249, 4152194,  -- Systolic BP
              3012888, 4154790,  -- Diastolic BP
              3027018   -- Heart rate
            )
            AND m.value_as_number IS NOT NULL
            AND ({SHARE_A_PREDICATE.replace('person_id', 'm.person_id')})
            """,
        },
        "q3_longitudinal_clinical_labs": {
            "purpose": "Share-A longitudinal continuous biomarkers (HbA1c, glucose, LDL, HDL, triglycerides, creatinine, eGFR, CRP, WBC) for within-person delta-X -> delta-Y trajectories",
            "sql": f"""
            {fitbit_cte}
            SELECT
              m.person_id,
              m.measurement_date,
              m.measurement_concept_id,
              m.value_as_number,
              m.unit_concept_id
            FROM `{cdr}.measurement` m
            JOIN share_a_fitbit s ON m.person_id = s.person_id
            WHERE m.measurement_concept_id IN (
              3004410, 3005673, 40758583,  -- HbA1c
              3004501, 3037110, 3000483,   -- Glucose / fasting glucose
              3028288, 3028437, 3007070, 3022192,  -- LDL, HDL, Triglycerides
              3016723, 3049187, 3053283, 40764999, -- Creatinine & eGFR
              3020460, 3010156,            -- CRP / hs-CRP
              3000905, 3010813             -- WBC / Leukocytes
            )
            AND m.value_as_number IS NOT NULL
            AND ({SHARE_A_PREDICATE.replace('person_id', 'm.person_id')})
            """,
        },
        "q4_cardio_metabolic_sleep_medications": {
            "purpose": "Share-A drug_exposure dates & ingredient classes (beta-blockers, antihypertensives, statins, antidiabetics, sedatives/hypnotics) via concept_ancestor",
            "sql": f"""
            {fitbit_cte},
            med_concepts AS (
              SELECT DISTINCT descendant_concept_id AS drug_concept_id, ancestor_concept_id
              FROM `{cdr}.concept_ancestor`
              WHERE ancestor_concept_id IN (
                21601664,  -- ATC C07 Beta blocking agents
                21601782,  -- ATC C09 Agents acting on renin-angiotensin system
                21601744,  -- ATC C08 Calcium channel blockers
                21601461,  -- ATC C03 Diuretics
                21601855,  -- ATC C10AA HMG CoA reductase inhibitors (statins)
                21600712,  -- ATC A10 Drugs used in diabetes
                21604686   -- ATC N05C Hypnotics and sedatives
              )
            )
            SELECT
              d.person_id,
              d.drug_exposure_start_date,
              d.drug_exposure_end_date,
              mc.ancestor_concept_id AS atc_class_concept_id
            FROM `{cdr}.drug_exposure` d
            JOIN share_a_fitbit s ON d.person_id = s.person_id
            JOIN med_concepts mc ON d.drug_concept_id = mc.drug_concept_id
            WHERE ({SHARE_A_PREDICATE.replace('person_id', 'd.person_id')})
            """,
        },
        "q5_negative_control_outcomes": {
            "purpose": "Share-A negative control outcomes (accidental fractures, sprains, superficial wounds, foreign body) to test biomarker specificity vs healthcare-utilization confounding",
            "sql": f"""
            {fitbit_cte}
            SELECT
              co.person_id,
              MIN(co.condition_start_date) AS first_neg_ctrl_date,
              co.condition_concept_id
            FROM `{cdr}.condition_occurrence` co
            JOIN share_a_fitbit s ON co.person_id = s.person_id
            WHERE co.condition_concept_id IN (
              4134304,   -- Fracture of forearm
              4053828,   -- Ankle sprain
              443865,    -- Open wound of finger
              4129404,   -- Superficial injury of limb
              380731     -- Ingrowing nail
            )
            AND ({SHARE_A_PREDICATE.replace('person_id', 'co.person_id')})
            GROUP BY co.person_id, co.condition_concept_id
            """,
        },
        "q6_fitbit_device_and_wear_metadata": {
            "purpose": "Share-A Fitbit daily wear depth & activity/HR summary coverage check (to detect device-shift / algorithm eras)",
            "sql": f"""
            {fitbit_cte}
            SELECT
              a.person_id,
              MIN(a.date) AS first_fitbit_date,
              MAX(a.date) AS last_fitbit_date,
              COUNT(DISTINCT a.date) AS total_activity_days
            FROM `{cdr}.activity_summary` a
            JOIN share_a_fitbit s ON a.person_id = s.person_id
            WHERE ({SHARE_A_PREDICATE.replace('person_id', 'a.person_id')})
            GROUP BY a.person_id
            """,
        },
    }


def run_dry_run_or_execute(
    cdr: str,
    out_dir: Path,
    *,
    execute: bool = False,
    confirm_max_usd: float = 0.0,
) -> dict[str, Any]:
    from google.cloud import bigquery

    out_dir.mkdir(parents=True, exist_ok=True)
    client = bigquery.Client()
    queries = build_share_a_queries(cdr)

    estimates: dict[str, Any] = {}
    total_bytes = 0
    for qname, spec in queries.items():
        job_cfg = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
        try:
            job = client.query(spec["sql"], job_config=job_cfg)
            b = int(job.total_bytes_processed or 0)
            total_bytes += b
            gib = b / float(1024 ** 3)
            usd = (b / float(1024 ** 4)) * USD_PER_TIB
            estimates[qname] = {
                "status": "DRY_RUN_OK",
                "purpose": spec["purpose"],
                "estimated_bytes": b,
                "estimated_gib": round(gib, 4),
                "estimated_usd_at_6_25_per_tib": round(usd, 5),
                "bytes_billed": 0,
            }
        except Exception as exc:  # noqa: BLE001
            estimates[qname] = {
                "status": "DRY_RUN_ERROR",
                "purpose": spec["purpose"],
                "error": f"{type(exc).__name__}: {str(exc)[:240]}",
                "bytes_billed": 0,
            }

    total_gib = total_bytes / float(1024 ** 3)
    total_usd = (total_bytes / float(1024 ** 4)) * USD_PER_TIB
    report: dict[str, Any] = {
        "schema_version": "share_a_clinical_full_dryrun_v1",
        "mode": "EXECUTE" if execute else "DRY_RUN_ZERO_DOLLAR_ONLY",
        "cdr": cdr,
        "share_isolation": "STRICT_SHARE_A_BUCKET_GE_500_ZERO_SHARE_B_TOUCH",
        "share_a_predicate": SHARE_A_PREDICATE,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_estimated_bytes": total_bytes,
        "total_estimated_gib": round(total_gib, 4),
        "total_estimated_usd": round(total_usd, 5),
        "queries": estimates,
    }

    if execute:
        if confirm_max_usd <= 0.0:
            raise RuntimeError("Refusing to execute paid BigQuery queries without explicit --confirm-max-usd > 0.")
        if total_usd > confirm_max_usd:
            raise RuntimeError(f"Dry-run estimated cost ${total_usd:.4f} exceeds --confirm-max-usd ${confirm_max_usd:.4f}.")
        executed_files: dict[str, Any] = {}
        for qname, spec in queries.items():
            if estimates[qname]["status"] != "DRY_RUN_OK":
                continue
            df = client.query(spec["sql"]).to_dataframe()
            out_pq = out_dir / f"{qname}.parquet"
            df.to_parquet(out_pq, index=False)
            executed_files[qname] = {"path": str(out_pq), "rows": int(len(df)), "cols": list(df.columns)}
        report["executed_files"] = executed_files

    out_json = out_dir / "dry_run_clinical_full_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cdr", default=DEFAULT_CDR)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--execute", action="store_true", help="Actually run BigQuery queries (requires --confirm-max-usd)")
    ap.add_argument("--confirm-max-usd", type=float, default=0.0)
    args = ap.parse_args()
    rep = run_dry_run_or_execute(
        args.cdr, Path(args.out_dir), execute=args.execute, confirm_max_usd=args.confirm_max_usd
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
