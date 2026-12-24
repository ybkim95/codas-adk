"""Zero-guesswork All of Us CDR Pre-Flight & Discovery Launch CLI.

Inspects environment configuration, Vertex AI / AoU privacy settings, exact CDR schema via
``INFORMATION_SCHEMA.COLUMNS`` (free metadata), OMOP ``death`` availability (for competing-risk
Fine-Gray modeling), Controlled Tier genomics paths, and BigQuery ``dry_run=True`` byte/cost
estimates BEFORE spending a single cent or running agents.

With ``--execute``, additionally runs cached masked ``inventory`` and discovery-share ``data_atlas``
(spending 0 holdout and masking all counts 1-20) and writes ``preflight_readiness_report.md``.

Usage:
    python -m codas.aou.preflight --cdr <project.dataset> --spec scripts/aou/hba1c_fitbit.example.json --out .codas_runs/preflight
    python -m codas.aou.preflight --cdr <project.dataset> --spec scripts/aou/hba1c_fitbit.example.json --out .codas_runs/preflight --execute
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from codas.aou import cohort, data_atlas, daystore, genomics, hourstore, inventory, phenome
from codas.aou.cohort import CohortSpec, resolve_cdr
from codas.aou.privacy import aou_mode, mask_small_counts, mask_small_counts_in_text

_FITBIT_HINTS = ("activity_summary", "heart_rate_summary", "sleep_daily_summary",
                 "sleep_level", "steps_intraday", "heart_rate_minute_level", "heart_rate_intraday")


def check_environment(cdr: str | None = None) -> dict[str, Any]:
    """Audit Vertex AI, AoU privacy mode, CDR resolution, and Controlled Tier genomic storage env vars."""
    vertex = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower() == "true"
    project = (os.getenv("GOOGLE_CLOUD_PROJECT") or "").strip()
    location = (os.getenv("GOOGLE_CLOUD_LOCATION") or "").strip()
    aou = aou_mode()
    resolved_cdr = ""
    cdr_err = ""
    try:
        resolved_cdr = resolve_cdr(cdr)
    except Exception as exc:  # noqa: BLE001
        cdr_err = str(exc)

    storage_root = (os.getenv("CDR_STORAGE_PATH") or "").strip()
    genomic_assets: dict[str, Any] = {"configured": bool(storage_root), "found": False}
    if storage_root:
        try:
            located = genomics.locate(storage_root)
            genomic_assets["found"] = bool(located)
            if isinstance(located, dict):
                genomic_assets["keys"] = sorted(located.keys())
        except Exception as exc:  # noqa: BLE001
            genomic_assets["error"] = f"{type(exc).__name__}: {str(exc)[:120]}"

    issues: list[str] = []
    if not vertex:
        issues.append("GOOGLE_GENAI_USE_VERTEXAI is not TRUE")
    if not project:
        issues.append("GOOGLE_CLOUD_PROJECT is unset")
    if not location:
        issues.append("GOOGLE_CLOUD_LOCATION is unset (recommended: global for Gemini 4)")
    if not aou:
        issues.append("CODAS_AOU_MODE is not enabled (set CODAS_AOU_MODE=1)")
    if cdr_err:
        issues.append(f"CDR unresolved: {cdr_err}")

    return {
        "vertex_ai": vertex,
        "project": project,
        "location": location or "(unset)",
        "aou_mode": aou,
        "cdr": resolved_cdr,
        "fast_fail_enabled": os.getenv("CODAS_FAST_FAIL", "1").strip().lower() not in ("0", "false", "no", "off"),
        "nli_citation_check": os.getenv("CODAS_NLI_CITATION_CHECK", "1").strip().lower() not in ("0", "false", "no", "off"),
        "genomics": genomic_assets,
        "issues": issues,
        "ready": not issues,
    }


def _estimate_stage(client: Any, label: str, sql: str, params: list[cohort.QueryParam]) -> dict[str, Any]:
    n_bytes = cohort._estimate(client, sql, params)
    if n_bytes is None:
        return {"stage": label, "bytes": None, "gb": None, "usd_est": None, "status": "estimate_unavailable"}
    gb = round(n_bytes / 1e9, 3)
    usd = round((n_bytes / (2**40)) * cohort.USD_PER_TIB, 4)
    return {"stage": label, "bytes": int(n_bytes), "gb": gb, "usd_est": usd, "status": "ok"}


def run_preflight(
    cdr: str | None,
    spec: CohortSpec,
    out_dir: str | Path,
    *,
    client: Any = None,
    execute: bool = False,
) -> dict[str, Any]:
    """Run AoU CDR pre-flight audit.

    When ``execute=False`` (default), runs ONLY free ``INFORMATION_SCHEMA`` metadata checks and
    BigQuery ``dry_run=True`` cost estimations (0 billed bytes).
    When ``execute=True``, also runs cached masked ``inventory`` and discovery-share ``data_atlas``."""
    out = Path(out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = check_environment(cdr)
    resolved_cdr = env["cdr"] or (cdr or "")

    if client is None:
        from google.cloud import bigquery

        client = bigquery.Client(project=os.getenv("GOOGLE_CLOUD_PROJECT") or None)

    # 1. Free schema inspection via INFORMATION_SCHEMA.COLUMNS
    columns_df = inventory.schema(resolved_cdr, client)
    present_pairs = list(zip(columns_df["table_name"], columns_df["column_name"]))
    tables_present = sorted({str(t) for t in columns_df["table_name"].unique()})
    fitbit_tables = [t for t in _FITBIT_HINTS if t in tables_present]
    minute_hr_tables = inventory.minute_heart_rate_tables(columns_df)

    death_cols = sorted(
        str(c) for t, c in present_pairs if str(t).lower() == "death"
    )
    has_death_table = "death_date" in [c.lower() for c in death_cols]

    resolved_spec, skipped_sources = cohort.resolve_sources(spec, present_pairs)
    missing_cols = cohort.missing_columns(resolved_spec, present_pairs)

    # 2. Free BigQuery dry-run byte/cost estimates for every planned stage
    estimates: list[dict[str, Any]] = []
    person_tbls = inventory.person_tables(columns_df)
    if person_tbls:
        primary_tbl = resolved_spec.wearables[0].table
        if primary_tbl in tables_present:
            estimates.append(_estimate_stage(
                client, "inventory_coverage",
                inventory.coverage_sql(resolved_cdr, person_tbls, primary_tbl), [],
            ))
    if not missing_cols:
        try:
            sql, params = cohort.build_cohort_sql(resolved_spec, resolved_cdr, phenotypes=False, qc=True)
            estimates.append(_estimate_stage(client, "cohort_extraction_daily", sql, params))
        except Exception as exc:  # noqa: BLE001
            estimates.append({"stage": "cohort_extraction_daily", "bytes": None, "status": f"error: {exc}"})
        if resolved_spec.phenotypes and resolved_spec.design == "incident":
            try:
                sql, params = cohort.build_phenotype_sql(resolved_spec, resolved_cdr)
                estimates.append(_estimate_stage(client, "intraday_phenotypes_cache_1x", sql, params))
            except Exception as exc:  # noqa: BLE001
                estimates.append({"stage": "intraday_phenotypes_cache_1x", "bytes": None, "status": f"error: {exc}"})
        if resolved_spec.day_store is not None and resolved_spec.design == "incident":
            try:
                sql, params = daystore.build_daystore_sql(resolved_spec, resolved_cdr)
                estimates.append(_estimate_stage(client, "day_store_cache_1x", sql, params))
            except Exception as exc:  # noqa: BLE001
                estimates.append({"stage": "day_store_cache_1x", "bytes": None, "status": f"error: {exc}"})
        if resolved_spec.hour_store is not None and resolved_spec.design == "incident":
            try:
                sql, params = hourstore.build_hourstore_sql(resolved_spec, resolved_cdr)
                estimates.append(_estimate_stage(client, "hour_store_48bin_cache_1x", sql, params))
            except Exception as exc:  # noqa: BLE001
                estimates.append({"stage": "hour_store_48bin_cache_1x", "bytes": None, "status": f"error: {exc}"})
        if resolved_spec.design == "incident":
            try:
                sql, params = phenome.person_sql(resolved_spec, resolved_cdr)
                estimates.append(_estimate_stage(client, "phenome_scan_person_table", sql, params))
            except Exception as exc:  # noqa: BLE001
                estimates.append({"stage": "phenome_scan_person_table", "bytes": None, "status": f"error: {exc}"})
            try:
                sql, params = data_atlas.coverage_sql(resolved_spec, resolved_cdr)
                estimates.append(_estimate_stage(client, "data_atlas_calendar_coverage", sql, params))
            except Exception as exc:  # noqa: BLE001
                estimates.append({"stage": "data_atlas_calendar_coverage", "bytes": None, "status": f"error: {exc}"})

    total_bytes = sum(int(e["bytes"]) for e in estimates if isinstance(e.get("bytes"), int))
    total_usd = round((total_bytes / (2**40)) * cohort.USD_PER_TIB, 4)

    # 3. Optional --execute: cached masked inventory + discovery-share data_atlas (0 holdout spent)
    inv_records: list[dict[str, Any]] = []
    atlas_summary: dict[str, Any] = {}
    if execute and not missing_cols:
        inv = inventory.inventory(
            resolved_cdr, client,
            wearable_table=resolved_spec.wearables[0].table,
            cache_dir=out / "inventory_cache",
        )
        tbl_df = inv["tables"]
        keep = [t for t in (*fitbit_tables, "person", "condition_occurrence", "measurement", "visit_occurrence", "death")
                if t in set(tbl_df["table_name"].astype(str))]
        sub_df = tbl_df[tbl_df["table_name"].isin(keep)] if keep else tbl_df.head(20)
        inv_records = mask_small_counts(sub_df.to_dict("records"))
        try:
            people_df = cohort._query(client, *phenome.person_sql(resolved_spec, resolved_cdr))
            atlas = data_atlas.build(resolved_spec, [], resolved_cdr, client, out, people_df)
            sel_flags = [
                row for row in (atlas.get("selection") or [])
                if any(isinstance(c.get("smd"), (int, float)) and abs(float(c["smd"])) >= data_atlas.SMD_NOTABLE
                       for c in (row.get("covariates") or []))
            ]
            atlas_summary = mask_small_counts({
                "discovery_participants": int(atlas.get("participants") or 0),
                "selection_flags_count": len(sel_flags),
                "wear_and_visits": atlas.get("wear_and_visits"),
                "atlas_file": str(out / data_atlas.FILE),
            })
        except Exception as exc:  # noqa: BLE001
            atlas_summary = {"status": f"skipped ({type(exc).__name__}: {str(exc)[:140]})"}

    recommendations: list[str] = []
    if has_death_table and not resolved_spec.competing_death:
        recommendations.append("OMOP `death` table detected: set `\"competing_death\": true` in your spec to enable Fine-Gray competing-risk analysis.")
    if minute_hr_tables and resolved_spec.hour_store is None:
        recommendations.append("Minute-level wearable table(s) detected: set `\"hour_store\": {\"from\": [...]}` to enable zero-TB-rescan intraday Python phenotype synthesis.")
    if missing_cols:
        recommendations.append(f"Schema mismatch: missing columns {', '.join(missing_cols[:10])}. Update spec before launching.")
    if not env["ready"]:
        recommendations.append("Fix environment issues before launching live agents: " + "; ".join(env["issues"]))

    summary = mask_small_counts({
        "cdr": resolved_cdr,
        "mode": "execute" if execute else "dry_run",
        "environment": env,
        "schema": {
            "total_tables": len(tables_present),
            "fitbit_tables": fitbit_tables,
            "minute_heart_rate_tables": minute_hr_tables,
            "has_omop_death_table": has_death_table,
            "skipped_optional_sources": skipped_sources,
            "missing_required_columns": missing_cols,
        },
        "bigquery_dry_run_estimates": estimates,
        "bigquery_estimated_total_gb": round(total_bytes / 1e9, 3),
        "bigquery_estimated_total_usd": total_usd,
        "inventory_highlights": inv_records,
        "data_atlas_highlights": atlas_summary,
        "recommendations": recommendations,
        "launch_ready": bool(env["ready"] and not missing_cols),
    })

    json_path = out / "preflight_summary.json"
    md_path = out / "preflight_readiness_report.md"
    json_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    md = _render_markdown(summary)
    md_path.write_text(mask_small_counts_in_text(md) if aou_mode() else md, encoding="utf-8")
    summary["files"] = {"json": str(json_path), "markdown": str(md_path)}
    return summary


def _render_markdown(s: dict[str, Any]) -> str:
    env = s["environment"]
    sch = s["schema"]
    lines = [
        f"# All of Us CoDaS Pre-Flight Readiness Report (`{s['cdr']}`)",
        "",
        f"- **Mode**: `{s['mode']}` | **Launch ready**: `{s['launch_ready']}`",
        f"- **Vertex AI**: `{env['vertex_ai']}` | **Project**: `{env['project']}` | **Location**: `{env['location']}`",
        f"- **AoU Privacy Mode**: `{env['aou_mode']}` | **Fast-Fail**: `{env['fast_fail_enabled']}` | **Tier-2 NLI**: `{env['nli_citation_check']}`",
        f"- **Controlled Tier Genomics**: `configured={env['genomics'].get('configured')}`, `found={env['genomics'].get('found')}`",
        "",
        "## 1. CDR Schema & Assets",
        f"- Total tables discovered: **{sch['total_tables']}**",
        f"- Fitbit tables found: `{', '.join(sch['fitbit_tables']) or 'none'}`",
        f"- Minute HR tables by shape: `{sch['minute_heart_rate_tables']}`",
        f"- OMOP `death` table (`death_date`): **{sch['has_omop_death_table']}**",
        f"- Skipped optional sources: `{sch['skipped_optional_sources']}`",
        f"- Missing required columns: `{sch['missing_required_columns'] or 'none'}`",
        "",
        "## 2. BigQuery Dry-Run Cost Estimates (Free Pre-Check)",
        "| Stage | Est. GB | Est. USD (@ \\$6.25/TiB) | Status |",
        "|---|---:|---:|---|",
    ]
    for e in s.get("bigquery_dry_run_estimates") or []:
        lines.append(f"| `{e.get('stage')}` | {e.get('gb')} | {e.get('usd_est')} | {e.get('status')} |")
    lines.append(
        f"| **TOTAL** | **{s['bigquery_estimated_total_gb']}** | **\\${s['bigquery_estimated_total_usd']:.4f}** | — |"
    )
    if s.get("inventory_highlights"):
        lines += ["", "## 3. Masked Participant Coverage (Counts 1-20 Masked)",
                  "| Table | Participants | Wearable Overlap |", "|---|---:|---:|"]
        for r in s["inventory_highlights"]:
            lines.append(f"| `{r.get('table_name')}` | {r.get('participants')} | {r.get('wearable_participants')} |")
    if s.get("recommendations"):
        lines += ["", "## 4. Recommendations"]
        for rec in s["recommendations"]:
            lines.append(f"- {rec}")
    lines += [
        "",
        "## 5. Recommended Launch Sequence",
        "1. Review BigQuery dry-run cost estimates above.",
        "2. Run Stage 1 phenome-wide discovery scan (discovery share only, 0 holdout spent, \\$0 LLM cost).",
        "3. Launch Stage 2 CoDaS v7 discovery on Top-K novel/specific outcomes with `CODAS_EXPLORE_WORKERS=4`.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="All of Us CoDaS CDR Pre-Flight & Cost Audit CLI")
    parser.add_argument("--cdr", default=None, help="BigQuery CDR dataset (project.dataset); defaults to CODAS_AOU_CDR/WORKSPACE_CDR")
    parser.add_argument("--spec", required=True, help="Path to CohortSpec JSON file")
    parser.add_argument("--out", default=".codas_runs/preflight", help="Output directory for preflight report")
    parser.add_argument("--execute", action="store_true", help="Also execute masked inventory + discovery-share data_atlas")
    args = parser.parse_args(argv)
    spec = CohortSpec.from_json(args.spec)
    res = run_preflight(args.cdr, spec, args.out, execute=args.execute)
    print(f"Pre-flight complete ({res['mode']}): launch_ready={res['launch_ready']}, "
          f"BQ est={res['bigquery_estimated_total_gb']} GB (~${res['bigquery_estimated_total_usd']:.4f})")
    print(f"Report: {res['files']['markdown']}")
    return 0 if res["launch_ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
