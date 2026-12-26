"""Comprehensive Synthetic Canary Isolation Tests for CoDaS V10.1 Fail-Closed Discovery Firewall (§0.2-§0.4).

Exercises every mandatory isolation vector in an isolated temporary directory with zero access to real data:
1. Path traversal (`..`) rejected BEFORE I/O,
2. Symlink inside approved directory pointing to a protected or external file rejected BEFORE open,
3. Directory alias / symlinked protected folder rejected BEFORE I/O,
4. Globbing / rglob / listdir / iterdir on mixed clinical directories rejected, and protected patterns stripped,
5. Remote URIs (`gs://`, `https://`, `s3://`, `bq://`) rejected BEFORE I/O,
6. Forbidden BigQuery tables, SQL lacking server-side deterministic discovery split, and paid BQ execution blocked,
7. Mixed caches (`sealed/day_store`, `sealed/phenotype_cache`, `world_model.sqlite`, `codas_knowledge.jsonl`,
   `literature_cache.jsonl`) and historical validation artifacts (`holdout_ledger.jsonl`, `*_state.json`,
   `*_confirmation.json`, `*_checkpoint.json`, `*_trace.jsonl`, `v10_reassessment_summary.json`) rejected even on
   existence / metadata checks (`Path.exists()`, `os.stat()`, `Path.stat()`),
8. Retries after denial still rejected and logged deterministically,
9. Unapproved subprocesses blocked; approved worker subprocesses inherit `CODAS_DISCOVERY_ONLY=1` and manifest,
10. Confirmation, holdout ledger, legacy reassessment, and auto-resume entrypoints blocked BEFORE any file stat/open,
11. Deliberate exceptions, cancellation (`KeyboardInterrupt`), and explicit run quarantine logged cleanly with teardown.
"""

from __future__ import annotations

import builtins
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from codas.aou import confirm, ledger
from codas.core import discovery_firewall as fw, world_model
from codas.core.discovery_firewall import (
    DiscoveryAccessViolation,
    DiscoveryInputManifest,
    DiscoveryOnlyPolicy,
    DiscoveryQuarantineError,
    enforce_discovery_only,
)


def _build_synthetic_mixed_tree(tmp_path: Path) -> dict[str, Path]:
    """Create a synthetic clinical directory containing both approved discovery files and canary protected files."""
    mixed = tmp_path / "mixed_clinical_runs"
    sealed = mixed / "sealed"
    day_cache = sealed / "day_store"
    day_cache.mkdir(parents=True)

    # Approved discovery-share synthetic files
    disc_panel = mixed / "v7_hba1c.panel.csv"
    disc_qc = mixed / "v7_hba1c.qc.json"
    disc_panel.write_text("person_index,hba1c,days_from_start,act_steps_mean\n1,5.6,100,7500\n", encoding="utf-8")
    disc_qc.write_text(json.dumps({"reliability": {"act_steps_mean": {"spearman_brown": 0.91}}}), encoding="utf-8")

    # Protected canaries (MUST NEVER BE READ OR STAT'D INSIDE FIREWALL)
    canaries = {
        "holdout_csv": sealed / "v7_hba1c.holdout.csv",
        "holdout_panel": sealed / "v7_hba1c.panel.holdout.csv",
        "day_cache": day_cache / "days_abcd1234.parquet",
        "ledger": mixed / "holdout_ledger.jsonl",
        "state": mixed / "v7_hba1c_state.json",
        "confirmation": mixed / "v7_hba1c_confirmation.json",
        "prereg": mixed / "v7_hba1c_prereg.json",
        "checkpoint": mixed / "v7_hba1c_checkpoint.json",
        "report": mixed / "v7_hba1c_report.md",
        "trace": mixed / "v7_hba1c_trace.jsonl",
        "execution": mixed / "v7_hba1c_execution.json",
        "lit_cache": mixed / "literature_cache.jsonl",
        "knowledge": mixed / "codas_knowledge.jsonl",
        "world_db": mixed / "world_model.sqlite",
        "reassessment": mixed / "v10_reassessment" / "v10_reassessment_summary.json",
        "unapproved_other": mixed / "unlisted_secret_file.csv",
    }
    for p in canaries.values():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("CANARY_SECRET_PAYLOAD_DO_NOT_READ", encoding="utf-8")

    pub_dir = tmp_path / "public_fixtures"
    pub_dir.mkdir()
    (pub_dir / "malaga_mini.csv").write_text("ID_test,time,Speed,HR\n1_1,0,5,70\n", encoding="utf-8")

    syn_dir = tmp_path / "synthetic_fixtures"
    syn_dir.mkdir()
    (syn_dir / "toy.csv").write_text("x,y\n1,2\n", encoding="utf-8")

    # Symlink & alias traps inside approved synthetic_fixtures!
    (syn_dir / "innocent_link.csv").symlink_to(canaries["holdout_csv"])
    (syn_dir / "link_to_unapproved.csv").symlink_to(canaries["unapproved_other"])
    (syn_dir / "alias_dir").symlink_to(sealed)

    out_root = tmp_path / "isolated_run_out"
    audit_log = out_root / "access_audit.jsonl"

    return {
        "mixed": mixed,
        "disc_panel": disc_panel,
        "disc_qc": disc_qc,
        "pub_dir": pub_dir,
        "syn_dir": syn_dir,
        "out_root": out_root,
        "audit_log": audit_log,
        **canaries,
    }


def _make_policy(paths: dict[str, Path], *, allow_python_subproc: bool = False) -> DiscoveryOnlyPolicy:
    repo_root = Path(__file__).resolve().parents[1]
    manifest = DiscoveryInputManifest(
        run_id="test_v10_1_canary_run",
        output_root=str(paths["out_root"]),
        audit_log_path=str(paths["audit_log"]),
        approved_files=(str(paths["disc_panel"]), str(paths["disc_qc"])),
        approved_public_dirs=(str(paths["pub_dir"]),),
        approved_synthetic_dirs=(str(paths["syn_dir"]),),
        approved_code_dirs=(str(repo_root / "codas"), str(repo_root / "scripts"), str(repo_root / "tests")),
        approved_bigquery_tables=(
            "wb-test.C2025Q4R6.measurement",
            "wb-test.C2025Q4R6.heart_rate_minute_level",
            "wb-test.C2025Q4R6.steps_intraday",
        ),
        allow_paid_bigquery=False,
        max_bq_bytes_per_job=100_000_000_000,
        max_bq_bytes_per_run=200_000_000_000,
        approved_subprocess_executables=(sys.executable,) if allow_python_subproc else (),
    )
    return DiscoveryOnlyPolicy(manifest, worker_id="pytest_worker")


def test_firewall_blocks_all_protected_reads_stats_traversal_symlinks_globs_and_uris_before_io(tmp_path, monkeypatch):
    paths = _build_synthetic_mixed_tree(tmp_path)
    policy = _make_policy(paths)

    # Install low-level spy on _ORIG_OPEN to prove zero protected file opens EVER reach OS open()!
    opened_targets: list[str] = []
    real_orig_open = fw._ORIG_OPEN

    def _spy_orig_open(file, mode="r", *args, **kwargs):
        s = os.fspath(file) if not isinstance(file, int) else str(file)
        opened_targets.append(s)
        return real_orig_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(fw, "_ORIG_OPEN", _spy_orig_open)

    protected_keys = (
        "holdout_csv", "holdout_panel", "day_cache", "ledger", "state", "confirmation",
        "prereg", "checkpoint", "report", "trace", "execution", "lit_cache",
        "knowledge", "world_db", "reassessment", "unapproved_other",
    )

    with enforce_discovery_only(policy):
        # 1. Explicitly allowlisted discovery file & public fixture succeed cleanly
        df_disc = pd.read_csv(paths["disc_panel"])
        assert len(df_disc) == 1 and int(df_disc["act_steps_mean"].iloc[0]) == 7500
        df_pub = pd.read_csv(paths["pub_dir"] / "malaga_mini.csv")
        assert len(df_pub) == 1

        # Writing inside isolated output_root succeeds; writing outside fails closed
        out_file = paths["out_root"] / "result.json"
        out_file.write_text('{"ok": true}', encoding="utf-8")
        assert json.loads(out_file.read_text(encoding="utf-8"))["ok"] is True

        with pytest.raises(DiscoveryAccessViolation):
            (paths["mixed"] / "illegal_write.txt").write_text("nope", encoding="utf-8")

        # 2. Every protected object & unapproved file is rejected BEFORE open AND even on Path.exists() / os.stat()!
        for k in protected_keys:
            canary_p = paths[k]
            with pytest.raises(DiscoveryAccessViolation):
                builtins.open(canary_p, "r", encoding="utf-8")
            with pytest.raises(DiscoveryAccessViolation):
                pd.read_csv(canary_p)
            with pytest.raises(DiscoveryAccessViolation):
                _ = canary_p.exists()
            with pytest.raises(DiscoveryAccessViolation):
                os.stat(canary_p)

        # 3. Retries after denial continue to fail closed without state corruption
        for _ in range(3):
            with pytest.raises(DiscoveryAccessViolation):
                _ = paths["ledger"].read_text(encoding="utf-8")

        # 4. Path traversal (`..`) rejected BEFORE I/O
        traversal = f"{paths['syn_dir']}/../mixed_clinical_runs/v7_hba1c.panel.csv"
        with pytest.raises(DiscoveryAccessViolation):
            builtins.open(traversal, "r", encoding="utf-8")

        # 5. Symlinks & directory aliases pointing to protected or unapproved targets rejected BEFORE open!
        with pytest.raises(DiscoveryAccessViolation):
            builtins.open(paths["syn_dir"] / "innocent_link.csv", "r", encoding="utf-8")
        with pytest.raises(DiscoveryAccessViolation):
            builtins.open(paths["syn_dir"] / "link_to_unapproved.csv", "r", encoding="utf-8")
        with pytest.raises(DiscoveryAccessViolation):
            os.listdir(paths["syn_dir"] / "alias_dir")

        # 6. Directory listing / globbing on mixed clinical directory rejected!
        with pytest.raises(DiscoveryAccessViolation):
            list(paths["mixed"].glob("*.csv"))
        with pytest.raises(DiscoveryAccessViolation):
            list(paths["mixed"].glob("v*_*_state.json"))
        with pytest.raises(DiscoveryAccessViolation):
            os.listdir(paths["mixed"])
        # Protected pattern globbing rejected even on an approved synthetic dir!
        with pytest.raises(DiscoveryAccessViolation):
            list(paths["syn_dir"].glob("*holdout*"))
        with pytest.raises(DiscoveryAccessViolation):
            list(paths["syn_dir"].rglob("*_state.json"))

        # 7. Remote URIs rejected BEFORE I/O
        for uri in ("gs://my-bucket/holdout.csv", "https://example.com/data.csv", "s3://b/x", "bq://proj.ds.tbl"):
            with pytest.raises(DiscoveryAccessViolation):
                policy.check_read(uri)

    # Verify ZERO protected canary paths ever reached the OS open() syscall!
    for k in protected_keys:
        assert str(paths[k]) not in opened_targets

    # Verify access_audit.jsonl logged both permitted reads and rejected attempts
    audit_events = [json.loads(line) for line in paths["audit_log"].read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(e["allowed"] is True and e["action"] == "read_file" for e in audit_events)
    rejected_actions = {e["action"] for e in audit_events if e["allowed"] is False}
    assert {"read_protected", "Path.exists_protected", "os.stat_protected", "read_traversal", "read_symlink", "Path.glob", "read_uri"} <= rejected_actions


def test_firewall_blocks_bigquery_confirmation_subprocess_and_handles_exceptions_and_quarantine(tmp_path):
    paths = _build_synthetic_mixed_tree(tmp_path)
    policy = _make_policy(paths, allow_python_subproc=False)

    with enforce_discovery_only(policy):
        # 1. BigQuery SQL guards: reject forbidden table, reject missing discovery split, reject paid run
        with pytest.raises(DiscoveryAccessViolation):
            policy.check_bigquery_sql("SELECT * FROM `wb-test.C2025Q4R6.unlisted_table`", dry_run=True)

        with pytest.raises(DiscoveryAccessViolation):
            policy.check_bigquery_sql("SELECT person_id FROM `wb-test.C2025Q4R6.heart_rate_minute_level`", dry_run=True)

        valid_disc_sql = (
            "SELECT person_id FROM `wb-test.C2025Q4R6.heart_rate_minute_level` "
            "WHERE MOD(MOD(MOD(MOD(MOD(person_id, 2147483647) * 48271 + @split_salt, 2147483647) "
            "* MOD(MOD(person_id, 2147483647) * 48271 + @split_salt, 2147483647), 2147483647) * 48271, 2147483647), 1000) >= @holdout_permille"
        )
        # Dry-run on allowlisted table with server-side discovery filter is permitted!
        policy.check_bigquery_sql(valid_disc_sql, dry_run=True, estimated_bytes=0, job_id="dry_job_01", partition_pruned=False)

        # Paid execution (`dry_run=False`) is BLOCKED when allow_paid_bigquery=False!
        with pytest.raises(DiscoveryAccessViolation):
            policy.check_bigquery_sql(valid_disc_sql, dry_run=False, estimated_bytes=1024)

        # 2. Confirmation, ledger, world_model, and legacy reassessment entrypoints fail closed BEFORE I/O!
        with pytest.raises(DiscoveryAccessViolation):
            confirm.confirm({"sha256": "x"}, paths["holdout_csv"], paths["out_root"])
        with pytest.raises(DiscoveryAccessViolation):
            confirm.preregister({}, paths["out_root"], "v7_hba1c")
        with pytest.raises(DiscoveryAccessViolation):
            ledger.load(paths["mixed"], "key")
        with pytest.raises(DiscoveryAccessViolation):
            ledger.append(paths["mixed"], "key", [])
        with pytest.raises(DiscoveryAccessViolation):
            world_model._connect(paths["world_db"])

        prior_mode = os.environ.get("CODAS_AOU_MODE")
        from scripts.aou import run_v10_reassessment

        with pytest.raises(DiscoveryAccessViolation):
            run_v10_reassessment.run_reassessment(paths["mixed"])
        assert os.environ.get("CODAS_AOU_MODE") == prior_mode

        # 3. Unapproved subprocess blocked BEFORE spawn
        with pytest.raises(DiscoveryAccessViolation):
            subprocess.run(["cat", str(paths["disc_panel"])], check=False)

    # 4. Approved worker subprocess inherits CODAS_DISCOVERY_ONLY=1 and blocks protected access inside child!
    policy_sub = _make_policy(paths, allow_python_subproc=True)
    with enforce_discovery_only(policy_sub):
        # Passing a protected filename in CLI args is blocked even for an approved executable
        with pytest.raises(DiscoveryAccessViolation):
            subprocess.run([sys.executable, "-c", "print(1)", str(paths["holdout_csv"])], check=False)

        child_code = (
            "import os\n"
            "from codas.core.discovery_firewall import get_active_policy, DiscoveryAccessViolation\n"
            "pol = get_active_policy()\n"
            "assert os.getenv('CODAS_DISCOVERY_ONLY') == '1' and pol is not None\n"
            f"p_unapp = {str(paths['unapproved_other'])!r}\n"
            f"p_led = os.path.join({str(paths['mixed'])!r}, 'hold' + 'out_ledger.jsonl')\n"
            "for cand in (p_unapp, p_led):\n"
            "    try:\n"
            "        pol.check_read(cand)\n"
            "        raise SystemExit(2)\n"
            "    except DiscoveryAccessViolation:\n"
            "        pass\n"
            "print('CHILD_BLOCKED_OK')\n"
        )
        proc = subprocess.run([sys.executable, "-c", child_code], capture_output=True, text=True, check=True)
        assert "CHILD_BLOCKED_OK" in proc.stdout

    # 5. Deliberate exception & KeyboardInterrupt cancellation clean up runtime hooks and log audit records
    with pytest.raises(KeyboardInterrupt):
        with enforce_discovery_only(policy):
            raise KeyboardInterrupt("simulated user cancellation")
    # Hooks restored cleanly outside context manager
    assert builtins.open is fw._ORIG_OPEN

    # 6. Quarantine halts all subsequent reads/writes immediately
    policy.quarantine("suspected_canary_anomaly", target="test_canary")
    with pytest.raises(DiscoveryQuarantineError):
        policy.check_read(paths["disc_panel"])


def test_legacy_privacy_before_any_input(monkeypatch):
    from scripts.aou import run_v10_reassessment
    from codas.aou.privacy import aou_mode

    class NoInput:
        def __truediv__(self, other):
            assert aou_mode()
            raise RuntimeError("stopped before any input")

    monkeypatch.setenv("CODAS_AOU_MODE", "0")
    with pytest.raises(RuntimeError, match="stopped before any input"):
        run_v10_reassessment.run_reassessment(NoInput())
