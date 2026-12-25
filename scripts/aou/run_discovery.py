"""Production CLI runner & forensic auditor for All of Us CoDaS v7 Discovery Runs.

Supports:
  --mode daily    : Option 1/2 — daily wearables + daily-only day_store (~$0.08) + month_store +
                    OMOP competing_death (Fine-Gray) + Controlled Tier genetics MR. Zero multi-TB scans.
  --mode intraday : Option 3 — adds 26 validated minute-level phenotypes (1x cache) + 48-bin hour_store
                    (1x cache, panel='hour' free-form intraday Python synthesis), while keeping daily-only
                    day_store to avoid a redundant 5.9 TB scan.
  --audit         : Prints a strictly masked forensic quality audit of completed outcomes (0 BigQuery cost,
                    never prints participant rows or small counts 1-20).

Usage:
  python scripts/aou/run_discovery.py --mode daily --outcomes hypertension --out .codas_runs/c2025q4r6_v7
  python scripts/aou/run_discovery.py --audit --outcomes hypertension --out .codas_runs/c2025q4r6_v7
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from codas.aou import cohort, feasibility as feas, phenome, runner
from codas.aou.cohort import CohortSpec, resolve_cdr
from codas.aou.privacy import aou_mode, mask_small_counts


def _build_base_spec(spec_path: str, mode: str, cdr: str, client: Any) -> CohortSpec:
    raw = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    raw["competing_death"] = True
    # Use bundled official NHGRI-EBI GWAS Catalog snapshot when present (avoids firewalled EBI timeouts).
    if isinstance(raw.get("genetics"), dict) and Path("scripts/aou/gwas_instruments_wearables.csv").exists():
        raw["genetics"]["instruments"] = "scripts/aou/gwas_instruments_wearables.csv"
    # Daily-only day_store avoids a redundant 5.9 TB minute scan while keeping full daily Python synthesis!
    raw["day_store"] = {"from": []}
    if mode == "daily":
        raw["phenotypes"] = []
        raw["hour_store"] = None
    elif mode == "intraday":
        raw["hour_store"] = {"from": ["hr10h", "stepsday"]}
    else:
        raise ValueError(f"Unknown mode {mode!r}; expected 'daily' or 'intraday'.")

    base = CohortSpec.from_dict(raw)
    present = cohort._query(client, *cohort.schema_check_sql(base, cdr))
    base, skipped = cohort.resolve_sources(base, list(zip(present["table_name"], present["column_name"])))
    if skipped:
        print(f"[schema] skipped optional sources: {skipped}", flush=True)
    base, dropped_covs = feas.verify_covariates(base, cdr, client, log=lambda m: print(f"[cov] {m}", flush=True))
    if dropped_covs:
        print(f"[cov] dropped unverified covariates/controls: {dropped_covs}", flush=True)
    return base


def _run_one_outcome(
    outcome: feas.CatalogOutcome,
    base: CohortSpec,
    cdr: str,
    out_dir: Path,
    client: Any,
    scan_profile: dict[str, dict[str, Any]] | None = None,
    prefix: str = "v9",
) -> dict[str, Any]:
    spec = feas.spec_for(outcome, base, prefix=prefix)
    # Remove any covariate whose name is identical to the outcome
    spec = replace(spec, covariates=[c for c in spec.covariates if c.name != spec.outcome.name])
    t0 = time.monotonic()
    print(f"\n=== [{outcome.name}] STARTING CoDaS {prefix} E2E ({outcome.label}) ===", flush=True)

    def _on_agent(name: str, phase: str = "") -> None:
        dt = time.monotonic() - t0
        print(f"  [{outcome.name} +{dt:5.0f}s] agent: {name}", flush=True)

    def _on_tool(agent_name: str, tool_name: str = "") -> None:
        dt = time.monotonic() - t0
        label_t = f"{agent_name}.{tool_name}" if tool_name else agent_name
        print(f"  [{outcome.name} +{dt:5.0f}s] tool: {label_t}", flush=True)

    summary = runner.run_spec(
        spec,
        cdr,
        label=outcome.label,
        client=client,
        out_dir=out_dir,
        check_schema=False,
        on_agent=_on_agent,
        on_tool_call=_on_tool,
        test_holdout=True,
        scan_profile=scan_profile,
    )
    dt = time.monotonic() - t0
    print(f"=== [{outcome.name}] DONE in {dt/60:.1f} min ===", flush=True)
    return summary


def forensic_audit(out_dir: Path, outcome_names: list[str], *, prefix: str = "v9") -> list[dict[str, Any]]:
    """Print strictly masked forensic diagnostics for each completed outcome."""
    results: list[dict[str, Any]] = []
    for name in outcome_names:
        stem = name if (out_dir / f"{name}_state.json").exists() else f"{prefix}_{name}"
        if not (out_dir / f"{stem}_state.json").exists() and (out_dir / f"v7_{name}_state.json").exists():
            stem = f"v7_{name}"
        state_p = out_dir / f"{stem}_state.json"
        trace_p = out_dir / f"{stem}_trace.jsonl"
        checklist_p = out_dir / f"{stem}_tripod_strobe_checklist.md"
        fig_audit_p = out_dir / f"{stem}_figures_audit.json"
        manifest_p = out_dir / f"{stem}_manifest.json"
        if not state_p.exists():
            print(f"\n[{stem}] NOT FOUND at {state_p}")
            continue
        st = json.loads(state_p.read_text(encoding="utf-8"))
        va = st.get("verification_audit") or {}
        conf = st.get("confirmation") or {}
        hyps = st.get("working_hypotheses") or []
        syn = st.get("synthesized_phenotypes") or []
        conflicts = st.get("open_conflicts") or []
        flags = st.get("consistency_flags") or []
        debates = st.get("candidate_debates") or []

        # Parse trace telemetry (calls, errors, tokens, thoughts, cost) from trace.jsonl + execution.json
        exec_p = out_dir / f"{stem}_execution.json"
        exec_doc = json.loads(exec_p.read_text(encoding="utf-8")) if exec_p.exists() else {}
        thought_events = tool_calls = tool_errors = 0
        if trace_p.exists():
            for line in trace_p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                kind = ev.get("kind") or ev.get("type")
                if kind == "thought":
                    thought_events += 1
                elif kind == "tool_call":
                    tool_calls += 1
                elif kind == "tool_response":
                    resp = ev.get("response")
                    if isinstance(resp, dict) and resp.get("error"):
                        tool_errors += 1

        calls_list = exec_doc.get("model_calls") or []
        model_calls = len(calls_list)
        model_errors = sum(1 for c in calls_list if isinstance(c, dict) and c.get("error"))
        total_in = sum(int(c.get("prompt") or 0) for c in calls_list if isinstance(c, dict))
        total_out = sum(int(c.get("output") or 0) for c in calls_list if isinstance(c, dict))
        total_think = sum(int(c.get("thoughts") or 0) for c in calls_list if isinstance(c, dict))
        est_usd = sum(float(c.get("cost_usd") or 0.0) for c in calls_list if isinstance(c, dict))

        replicated_list = [
            {
                "feature": h.get("feature"),
                "role": h.get("role"),
                "status": h.get("status"),
                "replicated": h.get("replicated"),
                "reproduced": h.get("reproduced"),
                "robust": h.get("robust"),
                "effect": h.get("hr_per_sd") if "hr_per_sd" in h else h.get("rho"),
                "ci95": h.get("ci95"),
                "p_one_sided": h.get("p_one_sided"),
                "test_level": h.get("test_level"),
                "incumbent_attenuation": (h.get("incumbent_adjusted") or {}).get("attenuation"),
                "gain_beyond_strong": (((h.get("effect_sizes") or {}).get("prediction") or {}).get("gain_beyond_strong")),
                "gain_beyond_strong_ci95": (((h.get("effect_sizes") or {}).get("prediction") or {}).get("gain_beyond_strong_ci95")),
                "within_person_p": (((h.get("within_person") or {}).get("within") or {}).get("p")
                                    if isinstance((h.get("within_person") or {}).get("within"), dict) else None),
                "tracking_regime": (h.get("within_person") or {}).get("tracking_regime") if isinstance(h.get("within_person"), dict) else None,
                "debate": h.get("debate"),
                "permitted_claim_tier": (h.get("claim_adjudication") or {}).get("permitted_claim_tier"),
                "incremental_value": (h.get("claim_adjudication") or {}).get("incremental_value"),
                "temporal_validity": (h.get("claim_adjudication") or {}).get("temporal_validity"),
                "code_warnings": ((h.get("claim_adjudication") or {}).get("code_ast_audit") or {}).get("warnings"),
            }
            for h in (conf.get("hypotheses") or [])
            if h.get("replicated") or h.get("reproduced")
        ]

        row = mask_small_counts({
            "stem": stem,
            "rounds": len(st.get("rounds") or []),
            "fast_fail_null": bool(st.get("fast_fail_null")),
            "model_calls": model_calls,
            "model_errors": model_errors,
            "tool_calls": tool_calls,
            "tool_errors": tool_errors,
            "tool_error_telemetry": st.get("tool_error_telemetry"),
            "codeact_runs": len(st.get("codeact_ledger") or []),
            "thought_events": thought_events,
            "tokens_in_out_think": [total_in, total_out, total_think],
            "est_llm_usd": round(est_usd, 3),
            "analyses_counts": st.get("analyses_counts"),
            "synthesized_count": len(syn),
            "synthesized": [
                {"col": s.get("column"), "panel": s.get("panel", "day"), "gen": s.get("generation", 0),
                 "icc": s.get("reliability_icc"), "wear_rho": s.get("max_wear_rho"),
                 "fitness": (s.get("evolution") or {}).get("fitness")}
                for s in syn
            ],
            "working_hypotheses": [
                {"feature": h.get("feature"), "status": h.get("status"), "updates": len(h.get("history") or [])}
                for h in hyps
            ],
            "conflicts_total_resolved": [len(conflicts), sum(1 for c in conflicts if c.get("status") == "resolved")],
            "consistency_flags": [{"feature": f.get("feature"), "kind": f.get("kind")} for f in flags],
            "debates": [{"feature": d.get("feature"), "verdict": d.get("verdict")} for d in debates],
            "verification_audit": {
                "passed": va.get("passed"),
                "score_pct": va.get("score_pct"),
                "numbers_checked": va.get("numbers_checked"),
                "ungrounded": len(va.get("ungrounded") or []),
                "unverified_citations": len(va.get("unverified_citations") or []),
                "alignment_warnings": len(va.get("citation_alignment_warnings") or []),
                "polarity_warnings": len(va.get("citation_polarity_warnings") or []),
                "undisclosed_flags": len(va.get("undisclosed_flags") or []),
                "overclaims": va.get("overclaim_flags") or [],
                "privacy_issues": va.get("privacy_issues") or [],
                "missing_tripod": va.get("missing_tripod") or [],
            },
            "holdout_confirmation": {
                "tested": conf.get("tested"),
                "replicated": conf.get("replicated"),
                "robust": conf.get("robust"),
                "claim_tiers": conf.get("claim_tiers"),
                "replicated_details": replicated_list,
                "positive_controls": conf.get("positive_controls"),
                "genetics_status": (conf.get("genetics") or {}).get("status") if isinstance(conf.get("genetics"), dict) else None,
            },
            "manifest": json.loads(manifest_p.read_text()) if manifest_p.exists() else None,
            "checklist_exists": checklist_p.exists(),
            "figures_audit": json.loads(fig_audit_p.read_text()) if fig_audit_p.exists() else None,
        })
        results.append(row)
        print(f"\n================ FORENSIC AUDIT: {stem} ================")
        print(json.dumps(row, indent=2, default=str))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="All of Us CoDaS v9 Discovery Runner & Forensic Auditor")
    parser.add_argument("--mode", choices=("daily", "intraday"), default="daily")
    parser.add_argument("--prefix", default="v9", help="Run stem prefix (default: v9)")
    parser.add_argument("--spec", default="scripts/aou/hba1c_fitbit.example.json")
    parser.add_argument("--catalog", default="scripts/aou/outcomes_catalog.json")
    parser.add_argument("--outcomes", default="", help="Comma-separated catalog outcome names")
    parser.add_argument("--cdr", default=None)
    parser.add_argument("--out", default=".codas_runs/c2025q4r6_v7")
    parser.add_argument("--scan-json", default=".codas_runs/preflight_c2025q4r6/phenome_scan.json")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--audit", action="store_true", help="Run offline masked forensic audit only")
    parser.add_argument("--adjudicate", action="store_true",
                        help="Retrospectively adjudicate claim tiers & OutcomeSemantics synthesis across saved runs (0 BQ, 0 holdout re-test)")
    parser.add_argument("--synthesize", action="store_true", help="Ingest all states into World Model & run cross-outcome synthesis")
    args = parser.parse_args(argv)

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [n.strip() for n in args.outcomes.split(",") if n.strip()]

    if args.adjudicate:
        from codas.aou import manifest as manifest_mod
        from codas.core import cross_outcome

        summary = manifest_mod.adjudicate_saved_outcomes(out_dir)
        print("=== RETROACTIVE CLAIM ADJUDICATION SUMMARY ===", flush=True)
        print(json.dumps(summary, indent=2, default=str), flush=True)
        syn_md = out_dir / "cross_outcome_synthesis.md"
        if syn_md.exists():
            print("\n" + syn_md.read_text(encoding="utf-8"), flush=True)
        return 0

    if args.synthesize:
        from codas.core import cross_outcome, world_model

        for p in sorted(out_dir.glob("v*_*_state.json")):
            stem = p.name[: -len("_state.json")]
            world_model.ingest_outcome(out_dir, stem, mask_small_counts(json.loads(p.read_text(encoding="utf-8"))))
        rep = cross_outcome.synthesize_directory(out_dir, prefix="")
        print(cross_outcome.synthesis_markdown(rep))
        return 0

    if args.audit:
        forensic_audit(out_dir, names, prefix=args.prefix)
        return 0

    if not names:
        print("ERROR: --outcomes is required unless --synthesize is passed.", file=sys.stderr)
        return 2

    if not aou_mode():
        print("ERROR: Set CODAS_AOU_MODE=1 before running AoU discovery.", file=sys.stderr)
        return 2

    from google.cloud import bigquery

    cdr = resolve_cdr(args.cdr)
    client = bigquery.Client(project=os.getenv("GOOGLE_CLOUD_PROJECT") or None)
    base = _build_base_spec(args.spec, args.mode, cdr, client)
    all_cat = feas.resolve_codes(feas.load_catalog(args.catalog), cdr, client)
    by_name = {o.name: o for o in all_cat}
    missing = [n for n in names if n not in by_name]
    if missing:
        print(f"ERROR: Outcomes not in catalog: {missing}", file=sys.stderr)
        return 2
    chosen = [by_name[n] for n in names]

    scan_data = None
    scan_p = Path(args.scan_json)
    if scan_p.exists():
        scan_data = json.loads(scan_p.read_text(encoding="utf-8"))

    # Pre-warm shared BigQuery caches once sequentially before launching parallel workers.
    if args.workers > 1 and chosen:
        from codas.aou import daystore, hourstore, monthstore

        print(f"[setup] pre-warming shared caches once for mode={args.mode}...", flush=True)
        if base.phenotypes and base.design == "incident":
            cohort._phenotype_table(client, base, cdr, out_dir)
        if base.day_store is not None and base.design == "incident":
            daystore.store(client, base, cdr, out_dir)
        if base.hour_store is not None and base.design == "incident":
            hourstore.store(client, base, cdr, out_dir)
        if base.month_store is not None and base.design == "incident":
            monthstore.store(client, base, cdr, out_dir)
        print(f"[setup] caches warm! Launching {len(chosen)} outcome(s) with {args.workers} workers.", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=int(args.workers)) as pool:
            futs = {
                pool.submit(
                    _run_one_outcome, o, base, cdr, out_dir,
                    bigquery.Client(project=os.getenv("GOOGLE_CLOUD_PROJECT") or None),
                    phenome.outcome_profile(scan_data, o.name) if scan_data else None,
                    args.prefix,
                ): o.name
                for o in chosen
            }
            for fut in concurrent.futures.as_completed(futs):
                nm = futs[fut]
                try:
                    fut.result()
                except Exception as exc:  # noqa: BLE001
                    print(f"[ERROR] outcome {nm} failed: {type(exc).__name__}: {exc}", flush=True)
    else:
        for o in chosen:
            try:
                _run_one_outcome(
                    o, base, cdr, out_dir, client,
                    scan_profile=phenome.outcome_profile(scan_data, o.name) if scan_data else None,
                    prefix=args.prefix,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[ERROR] outcome {o.name} failed: {type(exc).__name__}: {exc}", flush=True)

    forensic_audit(out_dir, names, prefix=args.prefix)
    try:
        from codas.core import cross_outcome

        cross_outcome.synthesize_directory(out_dir, prefix="")
    except Exception:  # noqa: BLE001
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
