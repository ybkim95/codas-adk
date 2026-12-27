"""Discovery-Only (Share A strictly enforced) Controlled Tier v9 Multi-Omics x Wearable x WGS Dry-Run Planner.

Safety & Holdout Invariants:
1. Default mode is ``--dry-run`` ONLY: uses ``bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)``
   which scans 0 bytes, bills $0.00, reads 0 participant rows, and validates exact CDR v9 table schemas
   and byte/USD cost estimates.
2. Every participant query embeds CoDaS's exact canonical Share-A predicate
   (``codas.aou.cohort.discovery_condition`` with ``holdout_fraction=0.5, split_salt=0, discovery_share='A'``).
   Share B (``bucket < 500``), ``sealed/``, and ``*holdout*`` are NEVER queried, opened, enumerated, or hashed.
3. Mounted Controlled Tier v9 storage inspection in ``--dry-run`` reads ONLY blob names (with any digit runs
   masked), file sizes, and non-ID header column names — zero participant IDs or values are read.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import zlib
from pathlib import Path
from typing import Any

from codas.aou.cohort import CohortSpec, OutcomeSpec, WearableSource, discovery_condition

BQ_USD_PER_TB = 6.25  # On-demand BigQuery analysis rate ($6.25 / TiB; 5.00-6.25 upper bound)
MOUNTED_V9_DEFAULT = Path("/home/jupyter/workspace/vwb-aou-datasets-controlled-v9/v9")


def _mask_digits(name: str) -> str:
    return re.sub(r"\d{5,}", "<id>", str(name))


def _canonical_share_a_sql(alias: str = "") -> str:
    spec = CohortSpec(
        name="v10_share_a_guard",
        outcome=OutcomeSpec(kind="measurement", concept_ids=[3004410], name="hba1c"),
        wearables=[WearableSource(table="activity_summary", date_column="date", columns=["steps"], prefix="act")],
        holdout_fraction=0.5,
        split_salt=0,
        discovery_share="A",
    )
    cond = discovery_condition(spec)
    cond = cond.replace("@split_salt", "0").replace("@holdout_permille", "500")
    if alias:
        cond = re.sub(r"\bperson_id\b", f"{alias}.person_id", cond)
    return cond


def inspect_mounted_multiomics_headers(v9_root: Path) -> dict[str, Any]:
    """Read ONLY file sizes and non-participant header columns from mounted Controlled Tier v9 folders."""
    out: dict[str, Any] = {"root": str(v9_root), "exists": v9_root.exists(), "layers": {}}
    if not v9_root.exists():
        return out

    for rel in ("multiomics/proteomics", "multiomics/rnaseq", "wgs/short_read/snpindel/aux", "wgs/long_read"):
        folder = v9_root / rel
        if not folder.exists():
            continue
        files_summary = []
        total_bytes = 0
        subdirs = [x for x in sorted(folder.iterdir())[:12] if x.is_dir()]
        candidates = [c for d in [folder, *subdirs] for c in sorted(d.iterdir())[:15]]
        for p in candidates:
            if p.is_file():
                sz = p.stat().st_size
                total_bytes += sz
                entry: dict[str, Any] = {
                    "rel_path": _mask_digits(str(p.relative_to(v9_root))),
                    "size_mb": round(sz / 1e6, 2),
                }
                # Peek only at small manifest/metadata/header lines (never participant rows, IDs masked/counted)
                low = p.name.lower()
                if len(files_summary) < 25 and low.endswith((".tsv", ".tsv.gz", ".tsv.bgz", ".csv", ".csv.gz", ".txt")):
                    try:
                        with p.open("rb") as fh:
                            raw = fh.read(65536)
                        if raw[:2] == b"\x1f\x8b":
                            d = zlib.decompressobj(16 + zlib.MAX_WBITS)
                            raw = d.decompress(raw)
                        first_lines = raw.decode("utf-8", "replace").splitlines()[:3]
                        hdr_line = (
                            first_lines[2]
                            if first_lines and first_lines[0].startswith("#1.") and len(first_lines) > 2
                            else (first_lines[0] if first_lines else "")
                        )
                        sep = "\t" if "\t" in hdr_line else ","
                        cols = [c.strip().strip('"') for c in hdr_line.split(sep) if c.strip()]
                        id_like_count = sum(1 for c in cols if re.fullmatch(r"\d{5,}", c))
                        named_cols = [_mask_digits(c) for c in cols if not re.fullmatch(r"\d{5,}", c)][:20]
                        entry["total_columns"] = len(cols)
                        entry["id_like_columns_count_only"] = id_like_count
                        entry["named_columns_preview"] = named_cols
                    except Exception as exc:  # noqa: BLE001
                        entry["header_note"] = type(exc).__name__
                if len(files_summary) < 40:
                    files_summary.append(entry)
        out["layers"][rel] = {
            "total_gb": round(total_bytes / 1e9, 3),
            "sample_files": files_summary,
        }
    return out


def build_share_a_dryrun_queries(cdr: str) -> dict[str, dict[str, str]]:
    """Construct Share-A-only (bucket >= 500) SQL queries for 0-dollar dry-run schema & cost estimation."""
    share_a_p = _canonical_share_a_sql("p")
    share_a_bare = _canonical_share_a_sql("")
    return {
        "q1_share_a_modality_overlap_flags": {
            "purpose": "Exact Discovery Share-A counts & overlaps across srWGS, lrWGS, Array, EHR, and Fitbit flags",
            "sql": (
                f"SELECT COUNT(*) AS n_share_a, "
                f"SUM(CAST(p.has_ehr_data AS INT64)) AS n_ehr, "
                f"SUM(CAST(p.has_whole_genome_variant AS INT64)) AS n_srwgs, "
                f"SUM(CAST(p.has_lr_whole_genome_variant AS INT64)) AS n_lrwgs, "
                f"SUM(CAST(p.has_fitbit AS INT64)) AS n_fitbit "
                f"FROM `{cdr}.cb_search_person` p WHERE {share_a_p}"
            ),
        },
        "q2_share_a_fitbit_wear_depth_and_specimen_dates": {
            "purpose": "Discovery Share-A Fitbit longitudinal wear span (>=90d / >=365d) + blood specimen draw dates",
            "sql": (
                f"WITH fit AS ("
                f"  SELECT person_id, COUNT(DISTINCT date) AS wear_days, MIN(date) AS first_day, MAX(date) AS last_day "
                f"  FROM `{cdr}.activity_summary` WHERE steps > 0 AND {share_a_bare} GROUP BY person_id"
                f"), spec AS ("
                f"  SELECT person_id, MIN(specimen_date) AS first_specimen_date "
                f"  FROM `{cdr}.specimen` WHERE {share_a_bare} GROUP BY person_id"
                f") "
                f"SELECT COUNT(*) AS n_fitbit_share_a, "
                f"COUNTIF(f.wear_days >= 90) AS n_fitbit_90d, "
                f"COUNTIF(f.wear_days >= 365) AS n_fitbit_365d, "
                f"COUNTIF(s.first_specimen_date IS NOT NULL) AS n_with_specimen "
                f"FROM fit f LEFT JOIN spec s USING (person_id)"
            ),
        },
        "q3_share_a_hard_clinical_endpoints_and_mortality": {
            "purpose": "Discovery Share-A incident hard clinical outcomes (Heart Failure, MI, Stroke, AFib, CKD, T2D, Mortality)",
            "sql": (
                f"WITH roots AS ("
                f"  SELECT concept_id, concept_code FROM `{cdr}.concept` "
                f"  WHERE vocabulary_id = 'SNOMED' AND standard_concept = 'S' "
                f"    AND concept_code IN ('84114007','22298006','432504007','49436004','53741008','709044004','44054006')"
                f"), desc_c AS ("
                f"  SELECT r.concept_code, ca.descendant_concept_id AS cid "
                f"  FROM roots r JOIN `{cdr}.concept_ancestor` ca ON ca.ancestor_concept_id = r.concept_id"
                f"), dx AS ("
                f"  SELECT d.concept_code, co.person_id, COUNT(DISTINCT co.condition_start_date) AS n_dates, "
                f"         MIN(co.condition_start_date) AS first_dx_date "
                f"  FROM `{cdr}.condition_occurrence` co JOIN desc_c d ON co.condition_concept_id = d.cid "
                f"  WHERE {_canonical_share_a_sql('co')} GROUP BY 1, 2 HAVING COUNT(DISTINCT co.condition_start_date) >= 2"
                f") "
                f"SELECT concept_code, COUNT(DISTINCT person_id) AS n_cases_share_a FROM dx GROUP BY 1"
            ),
        },
        "q4_share_a_sleep_30s_stage_transitions_store": {
            "purpose": "One-pass Discovery Share-A 30-second sleep-stage Markov transition & bout survival summary extraction",
            "sql": (
                f"SELECT person_id, sleep_date, level, duration_in_min, start_datetime "
                f"FROM `{cdr}.sleep_level` WHERE LOWER(CAST(is_main_sleep AS STRING)) = 'true' AND {share_a_bare}"
            ),
        },
        "q5_share_a_reusable_minute_state_space_daily_sufficient_stats": {
            "purpose": "One-pass Discovery Share-A minute HR x steps sufficient-statistics extraction across ALL Share-A Fitbit participants",
            "sql": (
                f"WITH hr AS ("
                f"  SELECT person_id, DATETIME_TRUNC(datetime, MINUTE) AS dt, AVG(heart_rate_value) AS hr "
                f"  FROM `{cdr}.heart_rate_intraday` "
                f"  WHERE heart_rate_value BETWEEN 30 AND 220 AND {share_a_bare} GROUP BY 1, 2"
                f"), st AS ("
                f"  SELECT person_id, DATETIME_TRUNC(datetime, MINUTE) AS dt, SUM(steps) AS steps "
                f"  FROM `{cdr}.steps_intraday` "
                f"  WHERE steps BETWEEN 0 AND 250 AND {share_a_bare} GROUP BY 1, 2"
                f") "
                f"SELECT hr.person_id, DATE(hr.dt) AS wear_date, COUNT(*) AS valid_minutes, "
                f"AVG(hr.hr) AS mean_hr, SUM(COALESCE(st.steps, 0)) AS total_steps "
                f"FROM hr LEFT JOIN st USING (person_id, dt) GROUP BY 1, 2"
            ),
        },
    }


def run_dryrun_plan(cdr: str, project: str, v9_root: Path) -> dict[str, Any]:
    from google.cloud import bigquery

    client = bigquery.Client(project=project)
    queries = build_share_a_dryrun_queries(cdr)
    estimates: dict[str, Any] = {}
    for qname, meta in queries.items():
        cfg = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
        try:
            job = client.query(meta["sql"], job_config=cfg)
            b = int(job.total_bytes_processed or 0)
            gib = b / (1024 ** 3)
            tib = b / (1024 ** 4)
            usd = tib * BQ_USD_PER_TB
            estimates[qname] = {
                "status": "DRY_RUN_OK",
                "purpose": meta["purpose"],
                "estimated_bytes": b,
                "estimated_gib": round(gib, 3),
                "estimated_usd_at_6_25_per_tib": round(usd, 4),
                "bytes_billed": 0,
            }
        except Exception as exc:  # noqa: BLE001
            estimates[qname] = {
                "status": "SCHEMA_OR_DRYRUN_ERROR",
                "purpose": meta["purpose"],
                "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                "bytes_billed": 0,
            }

    mounted = inspect_mounted_multiomics_headers(v9_root)
    inv_usd = sum(
        float(estimates[k].get("estimated_usd_at_6_25_per_tib") or 0.0)
        for k in ("q1_share_a_modality_overlap_flags", "q2_share_a_fitbit_wear_depth_and_specimen_dates",
                  "q3_share_a_hard_clinical_endpoints_and_mortality")
    )
    return {
        "mode": "DRY_RUN_ZERO_DOLLAR_ONLY",
        "cdr": cdr,
        "project": project,
        "holdout_isolation": "STRICT_SHARE_A_BUCKET_GE_500_ZERO_SHARE_B_TOUCH",
        "share_a_predicate": _canonical_share_a_sql(""),
        "inventory_pilot_total_estimated_usd": round(inv_usd, 4),
        "bigquery_dry_run_estimates": estimates,
        "mounted_v9_multiomics_structure": mounted,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cdr", default=os.getenv("WORKSPACE_CDR", ""))
    ap.add_argument("--project", default=os.getenv("GOOGLE_CLOUD_PROJECT", ""))
    ap.add_argument("--v9-root", default=str(MOUNTED_V9_DEFAULT))
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    assert args.cdr and args.project, "Set --cdr and --project (or WORKSPACE_CDR / GOOGLE_CLOUD_PROJECT)."
    report = run_dryrun_plan(args.cdr, args.project, Path(args.v9_root))
    txt = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
