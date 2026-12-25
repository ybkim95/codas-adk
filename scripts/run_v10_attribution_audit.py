"""Run the V10.1–V10.3 Six-World Equal-Budget Scientific Attribution Audit (§5 Deliverable 6)."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
os.environ.setdefault("SKLEARN_OMP_WAIT_POLICY", "passive")

from codas.core import attribution_benchmark
from codas.core.discovery_firewall import DiscoveryInputManifest, DiscoveryOnlyPolicy, enforce_discovery_only


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute 6-world CoDaS scientific attribution audit.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/Users/ybkim95/codas_aou/codas_v10_runs/v10_attribution_audit"),
    )
    parser.add_argument("--seeds", type=int, default=12)
    args = parser.parse_args()

    ws_root = Path(__file__).resolve().parents[1]
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = DiscoveryInputManifest(
        run_id="v10_6world_scientific_attribution_audit",
        output_root=str(out_dir),
        audit_log_path=str(out_dir / "access_audit.jsonl"),
        approved_code_dirs=(str(ws_root),),
        allow_paid_bigquery=False,
    )
    policy = DiscoveryOnlyPolicy(manifest)

    t0 = time.perf_counter()
    with enforce_discovery_only(policy):
        audit_res = attribution_benchmark.run_six_world_attribution_audit(n_seeds=args.seeds, base_seed=2026)
        elapsed = round(time.perf_counter() - t0, 3)
        payload = {
            "run_id": manifest.run_id,
            "elapsed_seconds": elapsed,
            "access_audit_summary": policy.summary(),
            "attribution_audit": audit_res,
        }
        out_file = out_dir / "v10_scientific_attribution_audit.json"
        out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "status": "OK",
        "elapsed_seconds": elapsed,
        "output": str(out_file),
        "overall_system_comparison": audit_res["overall_system_comparison"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
