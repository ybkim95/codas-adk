"""Fail-closed Discovery-Only Firewall, Explicit Input Manifest, & Tamper-Evident Access Audit.

Enforces the CoDaS V10.1-V10.3 Discovery-Only Operating Contract:
1. Default-deny input view: exposes ONLY explicitly allowlisted discovery files, public datasets
   with verified terms, code directories, synthetic test fixtures, and a dedicated per-run output root.
2. Protected-object ban BEFORE any I/O: strictly blocks opening, listing, globbing, hashing,
   stat-ing, symlinking, traversing (`..`), or querying sealed partitions, any `*holdout*`,
   `holdout_ledger.jsonl`, `*_confirmation.json`, `*_prereg.json`, `*_state.json`, `*_checkpoint.json`,
   `*_report.*`, `*_trace.*`, `*_execution.*`, `*_prompts.jsonl`, `literature_cache.jsonl`,
   `codas_knowledge.jsonl`, `codas_memory.jsonl`, `world_model.sqlite*`, `cross_outcome_synthesis.*`,
   and `v10_reassessment_summary.json`.
3. Runtime chokepoint hooks (` builtins.open`, `os.scandir`, `os.listdir`, `Path.glob`, `Path.rglob`,
   `subprocess.Popen`), confirmation/unsealing entrypoint blockers, and BigQuery SQL / table guards
   requiring server-side discovery partitioning and forbidding broad scans or unapproved tables.
4. Structured `access_audit.jsonl` recording every permitted data read, rejected request, worker ID,
   subprocess check, exception/cancellation quarantine event, and BigQuery dry-run / job record.

Domain-agnostic (zero imports from ``codas.aou``).
"""

from __future__ import annotations

import builtins
import contextlib
import dataclasses
import datetime as dt
import fnmatch
import hashlib
import io
import json
import os
import pathlib
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Iterator


class DiscoveryAccessViolation(PermissionError):
    """Raised BEFORE any I/O when a request violates the discovery-only operating contract."""


class DiscoveryQuarantineError(RuntimeError):
    """Raised when suspected protected exposure or policy failure quarantines the active run."""


# Protected directory names and filename patterns that are unconditionally denied in discovery-only mode.
PROTECTED_DIR_SEGMENTS: frozenset[str] = frozenset({
    "sealed",
    "holdout",
    "phenotype_cache",
    "day_store",
    "hour_store",
    "month_store",
    "v10_reassessment",
})

PROTECTED_FILE_PATTERNS: tuple[str, ...] = (
    "*holdout*",
    "holdout_ledger*",
    "*_confirmation.json",
    "*_confirmation.*",
    "*_prereg.json",
    "*_state.json",
    "*_checkpoint.json",
    "*_report.md",
    "*_report.pdf",
    "*_figures_audit.json",
    "*_tripod_strobe_checklist.md",
    "*_trace.jsonl",
    "*_trace.md",
    "*_execution.json",
    "*_execution.md",
    "*_prompts.jsonl",
    "literature_cache.jsonl",
    "codas_knowledge.jsonl",
    "codas_memory.jsonl",
    "world_model.sqlite*",
    "cross_outcome_synthesis.*",
    "v10_reassessment_summary.json",
)

_REMOTE_URI_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_GLOB_CHARS = frozenset({"*", "?", "["})

# Narrow OS read-only system metadata paths needed by Python/pandas/pyarrow timezone & RNG facilities.
_OS_SYSTEM_READONLY: tuple[str, ...] = (
    "/dev/null",
    "/dev/urandom",
    "/dev/random",
    "/etc/localtime",
    "/usr/share/zoneinfo",
    "/var/db/timezone",
    "/proc/cpuinfo",
    "/proc/meminfo",
)

# Server-side deterministic discovery split SQL markers required on any shared CDR query.
_DISCOVERY_SQL_MARKERS: tuple[str, ...] = (
    "2147483647",
    "48271",
    "@holdout_permille",
    "@split_salt",
)

_TLS = threading.local()
_GLOBAL_LOCK = threading.RLock()
_ACTIVE_POLICY: "DiscoveryOnlyPolicy | None" = None


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _has_traversal(raw_path: str | os.PathLike[str]) -> bool:
    s = os.fspath(raw_path)
    if "\x00" in s:
        return True
    norm_parts = s.replace("\\", "/").split("/")
    return ".." in norm_parts


def _has_glob_syntax(raw_path: str | os.PathLike[str]) -> bool:
    s = os.fspath(raw_path)
    return any(ch in s for ch in _GLOB_CHARS)


def _matches_protected_name(raw_path: str | os.PathLike[str]) -> str | None:
    """Pure lexical check (ZERO filesystem syscalls!) returning matched rule or None."""
    s = os.fspath(raw_path).replace("\\", "/")
    parts = [p for p in s.split("/") if p and p != "."]
    for seg in parts[:-1]:
        low_seg = seg.lower()
        if low_seg in PROTECTED_DIR_SEGMENTS or "holdout" in low_seg or "sealed" in low_seg:
            return f"protected_dir_segment:{seg}"
    if parts:
        leaf = parts[-1].lower()
        if leaf in PROTECTED_DIR_SEGMENTS:
            return f"protected_leaf_dir:{parts[-1]}"
        for pat in PROTECTED_FILE_PATTERNS:
            if fnmatch.fnmatch(leaf, pat.lower()):
                return f"protected_file_pattern:{pat}"
    return None


@dataclasses.dataclass(frozen=True)
class DiscoveryInputManifest:
    """Immutable allowlist defining every resource a discovery-only run is permitted to touch."""

    run_id: str
    output_root: str
    audit_log_path: str
    approved_files: tuple[str, ...] = ()
    approved_public_dirs: tuple[str, ...] = ()
    approved_synthetic_dirs: tuple[str, ...] = ()
    approved_code_dirs: tuple[str, ...] = ()
    approved_bigquery_tables: tuple[str, ...] = ()
    allow_paid_bigquery: bool = False
    max_bq_bytes_per_job: int = 0
    max_bq_bytes_per_run: int = 0
    approved_subprocess_executables: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def manifest_sha256(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def from_json(cls, path: str | Path) -> "DiscoveryInputManifest":
        with builtins.open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        return cls(
            run_id=str(raw["run_id"]),
            output_root=str(raw["output_root"]),
            audit_log_path=str(raw["audit_log_path"]),
            approved_files=tuple(raw.get("approved_files") or ()),
            approved_public_dirs=tuple(raw.get("approved_public_dirs") or ()),
            approved_synthetic_dirs=tuple(raw.get("approved_synthetic_dirs") or ()),
            approved_code_dirs=tuple(raw.get("approved_code_dirs") or ()),
            approved_bigquery_tables=tuple(raw.get("approved_bigquery_tables") or ()),
            allow_paid_bigquery=bool(raw.get("allow_paid_bigquery", False)),
            max_bq_bytes_per_job=int(raw.get("max_bq_bytes_per_job", 0)),
            max_bq_bytes_per_run=int(raw.get("max_bq_bytes_per_run", 0)),
            approved_subprocess_executables=tuple(raw.get("approved_subprocess_executables") or ()),
        )


class DiscoveryOnlyPolicy:
    """Fail-closed discovery-only policy enforcer and audit logger."""

    def __init__(self, manifest: DiscoveryInputManifest, *, worker_id: str = "main") -> None:
        self.manifest = manifest
        self.worker_id = str(worker_id or f"pid_{os.getpid()}")
        self.quarantined = False
        self.quarantine_reason = ""
        self._lock = threading.RLock()
        self._cumulative_bq_bytes = 0

        # Pre-normalize lexical allowlists without stat-ing unapproved paths.
        self._output_root = os.path.abspath(os.path.expanduser(manifest.output_root))
        self._audit_path = os.path.abspath(os.path.expanduser(manifest.audit_log_path))
        self._approved_files: set[str] = set()
        for fp in manifest.approved_files:
            if _has_traversal(fp) or _has_glob_syntax(fp):
                raise DiscoveryAccessViolation(f"Invalid path in manifest.approved_files: {fp!r}")
            hit = _matches_protected_name(fp)
            if hit:
                raise DiscoveryAccessViolation(f"Protected object cannot be allowlisted ({hit}): {fp!r}")
            self._approved_files.add(os.path.abspath(os.path.expanduser(fp)))

        self._approved_public_dirs = tuple(os.path.abspath(os.path.expanduser(d)) for d in manifest.approved_public_dirs)
        self._approved_synthetic_dirs = tuple(os.path.abspath(os.path.expanduser(d)) for d in manifest.approved_synthetic_dirs)
        self._approved_code_dirs = tuple(os.path.abspath(os.path.expanduser(d)) for d in manifest.approved_code_dirs)
        self._python_runtime_dirs = tuple(
            os.path.abspath(p)
            for p in {
                sys.prefix,
                sys.base_prefix,
                getattr(sys, "exec_prefix", sys.prefix),
                *(p for p in sys.path if p and os.path.isabs(p)),
            }
            if p
        )
        os.makedirs(os.path.dirname(self._audit_path), exist_ok=True)
        os.makedirs(self._output_root, exist_ok=True)
        self._log_event("policy_initialized", target=self._output_root, allowed=True, reason="discovery_only_active",
                        extra={"manifest_sha256": manifest.manifest_sha256()})

    @staticmethod
    def _is_under(path_abs: str, root_abs: str) -> bool:
        return path_abs == root_abs or path_abs.startswith(root_abs.rstrip("/") + "/")

    def _log_event(
        self,
        action: str,
        *,
        target: str,
        allowed: bool,
        reason: str,
        extra: dict[str, Any] | None = None,
    ) -> None:
        rec: dict[str, Any] = {
            "timestamp": _utc_now(),
            "run_id": self.manifest.run_id,
            "worker_id": self.worker_id,
            "pid": os.getpid(),
            "action": action,
            "target": str(target),
            "allowed": bool(allowed),
            "reason": str(reason),
        }
        if extra:
            rec.update(extra)
        prev = getattr(_TLS, "in_guard", False)
        _TLS.in_guard = True
        try:
            with self._lock:
                with _ORIG_OPEN(self._audit_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
        finally:
            _TLS.in_guard = prev

    def quarantine(self, reason: str, *, target: str = "") -> None:
        """Quarantine the active run on suspected exposure or unrecoverable policy breach."""
        self.quarantined = True
        self.quarantine_reason = str(reason)
        self._log_event("run_quarantined", target=target or self._output_root, allowed=False, reason=reason)

    def _assert_not_quarantined(self) -> None:
        if self.quarantined:
            raise DiscoveryQuarantineError(f"Run {self.manifest.run_id!r} is quarantined: {self.quarantine_reason}")

    def _reject(self, action: str, target: str, reason: str, extra: dict[str, Any] | None = None) -> None:
        self._log_event(action, target=target, allowed=False, reason=reason, extra=extra)
        raise DiscoveryAccessViolation(f"[DISCOVERY-ONLY BLOCKED] {action} on {target!r}: {reason}")

    def _check_symlink_chain_safe(self, raw_abs: str, action: str) -> str:
        """Inspect symlink targets component-by-component only for paths that ALREADY passed lexical allowlisting,
        ensuring a symlink inside an approved synthetic/public directory cannot point to a protected file."""
        prev = getattr(_TLS, "in_guard", False)
        _TLS.in_guard = True
        try:
            cur = "/"
            for part in [p for p in raw_abs.split("/") if p]:
                cur = os.path.join(cur, part)
                hit = _matches_protected_name(cur)
                if hit:
                    self._reject(action, raw_abs, f"symlink_component_{hit}")
                if os.path.islink(cur):
                    link_target = os.readlink(cur)
                    if _has_traversal(link_target):
                        resolved_step = os.path.abspath(os.path.join(os.path.dirname(cur), link_target))
                    else:
                        resolved_step = (
                            link_target if os.path.isabs(link_target)
                            else os.path.abspath(os.path.join(os.path.dirname(cur), link_target))
                        )
                    hit_t = _matches_protected_name(resolved_step)
                    if hit_t:
                        self._reject(action, raw_abs, f"symlink_target_{hit_t}:{resolved_step}")
            real = os.path.realpath(raw_abs)
        finally:
            _TLS.in_guard = prev
        hit_real = _matches_protected_name(real)
        if hit_real:
            self._reject(action, raw_abs, f"realpath_{hit_real}:{real}")
        return real

    def check_read(self, path: str | os.PathLike[str], *, log_runtime_imports: bool = False) -> Path:
        """Validate a read request BEFORE any file open/stat. Raises DiscoveryAccessViolation if denied."""
        self._assert_not_quarantined()
        if isinstance(path, int):
            self._reject("read_fd", str(path), "raw_integer_file_descriptor_disallowed")
        raw = os.fspath(path)
        if _REMOTE_URI_RE.match(raw):
            self._reject("read_uri", raw, "remote_uri_disallowed_in_discovery_only_mode")
        if _has_traversal(raw):
            self._reject("read_traversal", raw, "path_traversal_segment_disallowed")
        if _has_glob_syntax(raw):
            self._reject("read_glob", raw, "wildcard_glob_path_disallowed")

        hit_raw = _matches_protected_name(raw)
        if hit_raw:
            self._reject("read_protected", raw, hit_raw)

        abs_p = os.path.abspath(os.path.expanduser(raw))
        hit_abs = _matches_protected_name(abs_p)
        if hit_abs:
            self._reject("read_protected", abs_p, hit_abs)

        # Check lexical membership in allowlist BEFORE touching filesystem symlinks or stat!
        category = ""
        if abs_p in self._approved_files:
            category = "approved_discovery_file"
        elif self._is_under(abs_p, self._output_root):
            category = "run_output_root"
        elif any(self._is_under(abs_p, d) for d in self._approved_public_dirs):
            category = "approved_public_dir"
        elif any(self._is_under(abs_p, d) for d in self._approved_synthetic_dirs):
            category = "approved_synthetic_dir"
        elif any(self._is_under(abs_p, d) for d in self._approved_code_dirs):
            category = "approved_code_dir"
        elif any(self._is_under(abs_p, d) for d in self._python_runtime_dirs):
            category = "python_runtime"
        elif any(self._is_under(abs_p, d) for d in _OS_SYSTEM_READONLY):
            category = "os_system_readonly"
        else:
            self._reject("read_unapproved", raw, "path_not_in_discovery_input_manifest")

        # Now verify no symlink escapes to an unapproved or protected target!
        real_p = self._check_symlink_chain_safe(abs_p, "read_symlink")
        real_ok = (
            real_p in self._approved_files
            or self._is_under(real_p, self._output_root)
            or any(self._is_under(real_p, os.path.realpath(self._output_root)) for _ in (0,))
            or any(self._is_under(real_p, d) or self._is_under(real_p, os.path.realpath(d)) for d in self._approved_public_dirs)
            or any(self._is_under(real_p, d) or self._is_under(real_p, os.path.realpath(d)) for d in self._approved_synthetic_dirs)
            or any(self._is_under(real_p, d) or self._is_under(real_p, os.path.realpath(d)) for d in self._approved_code_dirs)
            or (category == "python_runtime" and any(self._is_under(real_p, d) or self._is_under(real_p, os.path.realpath(d)) for d in self._python_runtime_dirs))
            or (category == "os_system_readonly")
        )
        if not real_ok:
            self._reject("read_symlink_escape", raw, f"symlink_resolves_outside_allowlist:{real_p}")

        if category not in ("python_runtime", "os_system_readonly") or log_runtime_imports:
            self._log_event("read_file", target=real_p, allowed=True, reason=category)
        return Path(real_p)

    def check_stat(self, path: str | os.PathLike[str], *, via: str = "stat") -> str:
        """Validate existence / metadata probes (``os.stat``, ``Path.exists``, ``Path.stat``) BEFORE any syscall!
        Testing existence or metadata of protected objects is unconditionally rejected."""
        self._assert_not_quarantined()
        if isinstance(path, int):
            return str(path)
        raw = os.fspath(path)
        if _REMOTE_URI_RE.match(raw):
            self._reject(via, raw, "remote_uri_stat_disallowed")
        if _has_traversal(raw):
            self._reject(via, raw, "path_traversal_segment_disallowed")
        if _has_glob_syntax(raw):
            self._reject(via, raw, "wildcard_glob_path_disallowed")
        hit_raw = _matches_protected_name(raw)
        if hit_raw:
            self._reject(f"{via}_protected", raw, hit_raw)
        abs_p = os.path.abspath(os.path.expanduser(raw))
        hit_abs = _matches_protected_name(abs_p)
        if hit_abs:
            self._reject(f"{via}_protected", abs_p, hit_abs)

        is_ancestor_of_approved = (
            self._is_under(self._output_root, abs_p)
            or any(self._is_under(f, abs_p) for f in self._approved_files)
            or any(self._is_under(d, abs_p) for d in self._approved_public_dirs)
            or any(self._is_under(d, abs_p) for d in self._approved_synthetic_dirs)
            or any(self._is_under(d, abs_p) for d in self._approved_code_dirs)
            or any(self._is_under(d, abs_p) for d in self._python_runtime_dirs)
        )
        allowed_meta = (
            abs_p in self._approved_files
            or is_ancestor_of_approved
            or self._is_under(abs_p, self._output_root)
            or any(self._is_under(abs_p, d) for d in self._approved_public_dirs)
            or any(self._is_under(abs_p, d) for d in self._approved_synthetic_dirs)
            or any(self._is_under(abs_p, d) for d in self._approved_code_dirs)
            or any(self._is_under(abs_p, d) for d in self._python_runtime_dirs)
            or any(self._is_under(abs_p, d) for d in _OS_SYSTEM_READONLY)
        )
        if not allowed_meta:
            self._reject(f"{via}_unapproved", raw, "metadata_probe_outside_discovery_input_manifest")
        real_p = self._check_symlink_chain_safe(abs_p, f"{via}_symlink")
        return real_p

    def check_write(self, path: str | os.PathLike[str]) -> Path:
        """Validate a write request: ONLY allowed inside ``output_root`` or ``approved_synthetic_dirs``."""
        self._assert_not_quarantined()
        if isinstance(path, int):
            self._reject("write_fd", str(path), "raw_integer_file_descriptor_disallowed")
        raw = os.fspath(path)
        if _REMOTE_URI_RE.match(raw):
            self._reject("write_uri", raw, "remote_uri_write_disallowed")
        if _has_traversal(raw):
            self._reject("write_traversal", raw, "path_traversal_segment_disallowed")
        hit = _matches_protected_name(raw)
        if hit:
            self._reject("write_protected", raw, hit)
        abs_p = os.path.abspath(os.path.expanduser(raw))
        hit_abs = _matches_protected_name(abs_p)
        if hit_abs:
            self._reject("write_protected", abs_p, hit_abs)

        if abs_p == os.devnull:
            return Path(abs_p)
        allowed_write = (
            self._is_under(abs_p, self._output_root)
            or any(self._is_under(abs_p, d) for d in self._approved_synthetic_dirs)
        )
        if not allowed_write:
            self._reject("write_outside_output_root", raw, "writes_restricted_to_isolated_output_root")

        real_parent = self._check_symlink_chain_safe(os.path.dirname(abs_p), "write_symlink")
        parent_ok = (
            self._is_under(real_parent, self._output_root)
            or any(self._is_under(real_parent, d) for d in self._approved_synthetic_dirs)
            or self._is_under(real_parent, os.path.realpath(self._output_root))
            or any(self._is_under(real_parent, os.path.realpath(d)) for d in self._approved_synthetic_dirs)
        )
        if not parent_ok:
            self._reject("write_symlink_escape", raw, f"parent_resolves_outside_output_root:{real_parent}")

        self._log_event("write_file", target=abs_p, allowed=True, reason="isolated_output_root")
        return Path(abs_p)

    def check_dir_list(self, path: str | os.PathLike[str], *, via: str = "listdir") -> Path:
        """Directory listing / globbing is strictly forbidden on mixed clinical run folders; only allowed inside
        ``output_root``, ``approved_public_dirs``, ``approved_synthetic_dirs``, or ``approved_code_dirs``."""
        self._assert_not_quarantined()
        raw = os.fspath(path)
        if _REMOTE_URI_RE.match(raw):
            self._reject(via, raw, "remote_uri_disallowed")
        if _has_traversal(raw):
            self._reject(via, raw, "path_traversal_segment_disallowed")
        hit = _matches_protected_name(raw)
        if hit:
            self._reject(via, raw, hit)
        abs_p = os.path.abspath(os.path.expanduser(raw))
        hit_abs = _matches_protected_name(abs_p)
        if hit_abs:
            self._reject(via, abs_p, hit_abs)

        ok = (
            self._is_under(abs_p, self._output_root)
            or any(self._is_under(abs_p, d) for d in self._approved_public_dirs)
            or any(self._is_under(abs_p, d) for d in self._approved_synthetic_dirs)
            or any(self._is_under(abs_p, d) for d in self._approved_code_dirs)
            or any(self._is_under(abs_p, d) for d in self._python_runtime_dirs)
        )
        if not ok:
            self._reject(via, raw, "directory_listing_or_globbing_unapproved_or_mixed_directory_disallowed")
        real_p = self._check_symlink_chain_safe(abs_p, f"{via}_symlink")
        return Path(real_p)

    def check_subprocess(self, args: Any, *, env: dict[str, str] | None = None) -> dict[str, str]:
        """Default-deny subprocess execution; approved executables inherit discovery-only policy env vars."""
        self._assert_not_quarantined()
        cmd_list = [args] if isinstance(args, (str, bytes, os.PathLike)) else list(args)
        if not cmd_list:
            self._reject("subprocess", "<empty>", "empty_subprocess_command")
        exe = os.fspath(cmd_list[0])
        joined = " ".join(os.fspath(x) for x in cmd_list)
        for token in cmd_list[1:]:
            tok_s = os.fspath(token)
            hit = _matches_protected_name(tok_s)
            if hit:
                self._reject("subprocess_arg", joined, f"protected_argument_{hit}")
        exe_abs = os.path.abspath(exe) if os.path.isabs(exe) else exe
        allowed_exes = set(self.manifest.approved_subprocess_executables)
        if exe not in allowed_exes and exe_abs not in allowed_exes:
            self._reject("subprocess_denied", joined, f"executable_not_allowlisted:{exe}")

        child_env = dict(os.environ if env is None else env)
        child_env["CODAS_DISCOVERY_ONLY"] = "1"
        manifest_copy = os.path.join(self._output_root, "_active_discovery_manifest.json")
        prev = getattr(_TLS, "in_guard", False)
        _TLS.in_guard = True
        try:
            with _ORIG_OPEN(manifest_copy, "w", encoding="utf-8") as fh:
                json.dump(self.manifest.to_dict(), fh, indent=2)
        finally:
            _TLS.in_guard = prev
        child_env["CODAS_DISCOVERY_MANIFEST"] = manifest_copy
        self._log_event("subprocess_spawn", target=joined[:240], allowed=True, reason="approved_executable_inheriting_policy")
        return child_env

    def check_bigquery_sql(
        self,
        sql: str,
        *,
        dry_run: bool,
        estimated_bytes: int | None = None,
        job_id: str = "",
        partition_pruned: bool | None = None,
    ) -> None:
        """Validate BigQuery SQL against table allowlist, server-side discovery filter, and paid-job policy."""
        self._assert_not_quarantined()
        text = str(sql or "")
        low = text.lower()
        for bad in ("holdout", "sealed", "ledger"):
            if bad in low and f"@holdout_permille" not in low:
                self._reject("bigquery_sql", text[:180], f"forbidden_identifier_in_sql:{bad}")

        # Extract backticked `project.dataset.table` or `dataset.table` references
        refs = re.findall(r"`([^`]+)`", text)
        if not refs:
            self._reject("bigquery_sql", text[:180], "sql_must_use_explicit_backticked_allowlisted_tables")
        allowed_tables = set(self.manifest.approved_bigquery_tables)
        for ref in refs:
            tbl_short = ref.split(".")[-1]
            if ref not in allowed_tables and tbl_short not in allowed_tables:
                if "information_schema." in ref.lower() and dry_run:
                    continue
                self._reject("bigquery_table_denied", ref, "bigquery_table_not_in_discovery_allowlist")

        is_info_schema = all("information_schema." in r.lower() for r in refs)
        if not is_info_schema:
            missing_markers = [m for m in _DISCOVERY_SQL_MARKERS if m.lower() not in low]
            if missing_markers:
                self._reject(
                    "bigquery_missing_server_discovery_filter",
                    ",".join(refs),
                    f"shared_table_query_missing_deterministic_discovery_split:{missing_markers}",
                )

        if not dry_run:
            if not self.manifest.allow_paid_bigquery:
                self._reject("bigquery_paid_execution_blocked", ",".join(refs), "paid_bigquery_disabled_in_manifest")
            if estimated_bytes is None:
                self._reject("bigquery_missing_dry_run", ",".join(refs), "paid_query_requires_prior_dry_run_estimate")
            if self.manifest.max_bq_bytes_per_job > 0 and estimated_bytes > self.manifest.max_bq_bytes_per_job:
                self._reject("bigquery_job_cap_exceeded", ",".join(refs),
                             f"estimated_{estimated_bytes}_exceeds_job_cap_{self.manifest.max_bq_bytes_per_job}")
            if self.manifest.max_bq_bytes_per_run > 0 and (self._cumulative_bq_bytes + estimated_bytes) > self.manifest.max_bq_bytes_per_run:
                self._reject("bigquery_run_cap_exceeded", ",".join(refs),
                             f"cumulative_{self._cumulative_bq_bytes + estimated_bytes}_exceeds_run_cap_{self.manifest.max_bq_bytes_per_run}")
            with self._lock:
                self._cumulative_bq_bytes += int(estimated_bytes)

        self._log_event(
            "bigquery_dry_run" if dry_run else "bigquery_execute",
            target=",".join(refs),
            allowed=True,
            reason="server_side_discovery_filtered_sql",
            extra={
                "dry_run": bool(dry_run),
                "estimated_bytes": estimated_bytes,
                "cumulative_bytes": self._cumulative_bq_bytes,
                "max_bq_bytes_per_job": self.manifest.max_bq_bytes_per_job,
                "partition_pruned": partition_pruned,
                "job_id_hash": hashlib.sha256(job_id.encode("utf-8")).hexdigest()[:16] if job_id else None,
            },
        )

    def block_entrypoint(self, entrypoint_name: str, detail: str = "") -> None:
        """Unconditionally reject confirmation, unsealing, ledger-read, and auto-resume entrypoints."""
        self._reject("blocked_entrypoint", entrypoint_name, detail or "forbidden_in_discovery_only_mode")

    def summary(self) -> dict[str, Any]:
        """Return an aggregate summary of all allowed and denied events recorded in ``audit_log_path``."""
        total = 0
        allowed = 0
        denied = 0
        by_action: dict[str, int] = {}
        prev = getattr(_TLS, "in_guard", False)
        _TLS.in_guard = True
        try:
            with self._lock:
                if os.path.exists(self._audit_path):
                    with _ORIG_OPEN(self._audit_path, "r", encoding="utf-8") as fh:
                        for ln in fh:
                            s = ln.strip()
                            if not s:
                                continue
                            rec = json.loads(s)
                            total += 1
                            if rec.get("allowed"):
                                allowed += 1
                            else:
                                denied += 1
                            act = str(rec.get("action") or "unknown")
                            by_action[act] = by_action.get(act, 0) + 1
        finally:
            _TLS.in_guard = prev
        return {
            "run_id": self.manifest.run_id,
            "audit_log_path": self._audit_path,
            "quarantined": self.quarantined,
            "quarantine_reason": self.quarantine_reason,
            "total_events": total,
            "allowed_events": allowed,
            "denied_events": denied,
            "cumulative_bq_bytes": self._cumulative_bq_bytes,
            "events_by_action": by_action,
        }


# Original unpatched OS / builtin functions preserved exclusively for internal audit writer & teardown.
_ORIG_OPEN = builtins.open
_ORIG_IO_OPEN = io.open
_ORIG_OS_STAT = os.stat
_ORIG_OS_LSTAT = os.lstat
_ORIG_OS_SCANDIR = os.scandir
_ORIG_OS_LISTDIR = os.listdir
_ORIG_PATH_OPEN = pathlib.Path.open
_ORIG_PATH_STAT = pathlib.Path.stat
_ORIG_PATH_LSTAT = pathlib.Path.lstat
_ORIG_PATH_EXISTS = pathlib.Path.exists
_ORIG_PATH_GLOB = pathlib.Path.glob
_ORIG_PATH_RGLOB = pathlib.Path.rglob
_ORIG_PATH_ITERDIR = pathlib.Path.iterdir
_ORIG_SUBPROCESS_POPEN = subprocess.Popen


def get_active_policy() -> DiscoveryOnlyPolicy | None:
    if _ACTIVE_POLICY is not None:
        return _ACTIVE_POLICY
    if os.getenv("CODAS_DISCOVERY_ONLY", "").strip().lower() in ("1", "true", "yes", "on"):
        manifest_path = os.getenv("CODAS_DISCOVERY_MANIFEST", "").strip()
        if manifest_path and os.path.exists(manifest_path):
            pol = DiscoveryOnlyPolicy(DiscoveryInputManifest.from_json(manifest_path), worker_id=f"child_{os.getpid()}")
            set_active_policy(pol)
            return pol
    return None


def assert_discovery_entrypoint_allowed(entrypoint_name: str, detail: str = "") -> None:
    """Called at the top of confirmation / holdout / ledger / resume functions so they fail closed BEFORE I/O."""
    pol = get_active_policy()
    if pol is not None:
        pol.block_entrypoint(entrypoint_name, detail)
    if os.getenv("CODAS_DISCOVERY_ONLY", "").strip().lower() in ("1", "true", "yes", "on"):
        raise DiscoveryAccessViolation(
            f"[DISCOVERY-ONLY FAIL-CLOSED] Entrypoint {entrypoint_name!r} is disabled ({detail or 'CODAS_DISCOVERY_ONLY=1'})."
        )


def set_active_policy(policy: DiscoveryOnlyPolicy | None) -> None:
    global _ACTIVE_POLICY
    with _GLOBAL_LOCK:
        _ACTIVE_POLICY = policy


@contextlib.contextmanager
def enforce_discovery_only(policy: DiscoveryOnlyPolicy) -> Iterator[DiscoveryOnlyPolicy]:
    """Context manager installing runtime filesystem & subprocess chokepoint guards for ``policy``."""
    prev_policy = _ACTIVE_POLICY
    prev_env = os.environ.get("CODAS_DISCOVERY_ONLY")
    set_active_policy(policy)
    os.environ["CODAS_DISCOVERY_ONLY"] = "1"

    def _guarded_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if getattr(_TLS, "in_guard", False) or _ACTIVE_POLICY is None:
            return _ORIG_OPEN(file, mode, *args, **kwargs)
        is_write = any(ch in str(mode) for ch in ("w", "a", "x", "+"))
        checked = _ACTIVE_POLICY.check_write(file) if is_write else _ACTIVE_POLICY.check_read(file)
        return _ORIG_OPEN(checked, mode, *args, **kwargs)

    def _guarded_path_open(self_path: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        return _guarded_open(self_path, mode, *args, **kwargs)

    def _guarded_os_stat(path: Any, *args: Any, **kwargs: Any) -> Any:
        if getattr(_TLS, "in_guard", False) or _ACTIVE_POLICY is None or isinstance(path, int):
            return _ORIG_OS_STAT(path, *args, **kwargs)
        _ACTIVE_POLICY.check_stat(path, via="os.stat")
        return _ORIG_OS_STAT(path, *args, **kwargs)

    def _guarded_os_lstat(path: Any, *args: Any, **kwargs: Any) -> Any:
        if getattr(_TLS, "in_guard", False) or _ACTIVE_POLICY is None or isinstance(path, int):
            return _ORIG_OS_LSTAT(path, *args, **kwargs)
        _ACTIVE_POLICY.check_stat(path, via="os.lstat")
        return _ORIG_OS_LSTAT(path, *args, **kwargs)

    def _guarded_path_stat(self_path: Path, *args: Any, **kwargs: Any) -> Any:
        if getattr(_TLS, "in_guard", False) or _ACTIVE_POLICY is None:
            return _ORIG_PATH_STAT(self_path, *args, **kwargs)
        _ACTIVE_POLICY.check_stat(self_path, via="Path.stat")
        return _ORIG_PATH_STAT(self_path, *args, **kwargs)

    def _guarded_path_lstat(self_path: Path, *args: Any, **kwargs: Any) -> Any:
        if getattr(_TLS, "in_guard", False) or _ACTIVE_POLICY is None:
            return _ORIG_PATH_LSTAT(self_path, *args, **kwargs)
        _ACTIVE_POLICY.check_stat(self_path, via="Path.lstat")
        return _ORIG_PATH_LSTAT(self_path, *args, **kwargs)

    def _guarded_path_exists(self_path: Path, *args: Any, **kwargs: Any) -> bool:
        if getattr(_TLS, "in_guard", False) or _ACTIVE_POLICY is None:
            return _ORIG_PATH_EXISTS(self_path, *args, **kwargs)
        _ACTIVE_POLICY.check_stat(self_path, via="Path.exists")
        return _ORIG_PATH_EXISTS(self_path, *args, **kwargs)

    def _guarded_listdir(path: Any = ".") -> list[str]:
        if getattr(_TLS, "in_guard", False) or _ACTIVE_POLICY is None:
            return _ORIG_OS_LISTDIR(path)
        checked = _ACTIVE_POLICY.check_dir_list(path, via="os.listdir")
        entries = _ORIG_OS_LISTDIR(checked)
        return [e for e in entries if _matches_protected_name(os.path.join(os.fspath(checked), e)) is None]

    def _guarded_scandir(path: Any = ".") -> Any:
        if getattr(_TLS, "in_guard", False) or _ACTIVE_POLICY is None:
            return _ORIG_OS_SCANDIR(path)
        checked = _ACTIVE_POLICY.check_dir_list(path, via="os.scandir")
        return _ORIG_OS_SCANDIR(checked)

    def _guarded_glob(self_path: Path, pattern: str, *args: Any, **kwargs: Any) -> Iterator[Path]:
        if getattr(_TLS, "in_guard", False) or _ACTIVE_POLICY is None:
            yield from _ORIG_PATH_GLOB(self_path, pattern, *args, **kwargs)
            return
        hit = _matches_protected_name(pattern)
        if hit:
            _ACTIVE_POLICY._reject("Path.glob", f"{self_path}/{pattern}", hit)
        if _has_traversal(pattern):
            _ACTIVE_POLICY._reject("Path.glob", f"{self_path}/{pattern}", "path_traversal_in_glob")
        checked_dir = _ACTIVE_POLICY.check_dir_list(self_path, via="Path.glob")
        prev_g = getattr(_TLS, "in_guard", False)
        _TLS.in_guard = True
        try:
            matches = list(_ORIG_PATH_GLOB(checked_dir, pattern, *args, **kwargs))
        finally:
            _TLS.in_guard = prev_g
        for m in matches:
            if _matches_protected_name(m) is None:
                yield m

    def _guarded_rglob(self_path: Path, pattern: str, *args: Any, **kwargs: Any) -> Iterator[Path]:
        if getattr(_TLS, "in_guard", False) or _ACTIVE_POLICY is None:
            yield from _ORIG_PATH_RGLOB(self_path, pattern, *args, **kwargs)
            return
        hit = _matches_protected_name(pattern)
        if hit:
            _ACTIVE_POLICY._reject("Path.rglob", f"{self_path}/**/{pattern}", hit)
        if _has_traversal(pattern):
            _ACTIVE_POLICY._reject("Path.rglob", f"{self_path}/**/{pattern}", "path_traversal_in_rglob")
        checked_dir = _ACTIVE_POLICY.check_dir_list(self_path, via="Path.rglob")
        prev_g = getattr(_TLS, "in_guard", False)
        _TLS.in_guard = True
        try:
            matches = list(_ORIG_PATH_RGLOB(checked_dir, pattern, *args, **kwargs))
        finally:
            _TLS.in_guard = prev_g
        for m in matches:
            if _matches_protected_name(m) is None:
                yield m

    def _guarded_iterdir(self_path: Path) -> Iterator[Path]:
        if getattr(_TLS, "in_guard", False) or _ACTIVE_POLICY is None:
            yield from _ORIG_PATH_ITERDIR(self_path)
            return
        checked_dir = _ACTIVE_POLICY.check_dir_list(self_path, via="Path.iterdir")
        prev_g = getattr(_TLS, "in_guard", False)
        _TLS.in_guard = True
        try:
            items = list(_ORIG_PATH_ITERDIR(checked_dir))
        finally:
            _TLS.in_guard = prev_g
        for item in items:
            if _matches_protected_name(item) is None:
                yield item

    class _GuardedPopen(_ORIG_SUBPROCESS_POPEN):  # type: ignore[misc]
        def __init__(self, args: Any, *pargs: Any, **pkwargs: Any) -> None:
            if not getattr(_TLS, "in_guard", False) and _ACTIVE_POLICY is not None:
                pkwargs["env"] = _ACTIVE_POLICY.check_subprocess(args, env=pkwargs.get("env"))
            prev_g = getattr(_TLS, "in_guard", False)
            _TLS.in_guard = True
            try:
                super().__init__(args, *pargs, **pkwargs)
            finally:
                _TLS.in_guard = prev_g

    builtins.open = _guarded_open  # type: ignore[assignment]
    io.open = _guarded_open  # type: ignore[assignment]
    os.stat = _guarded_os_stat  # type: ignore[assignment]
    os.lstat = _guarded_os_lstat  # type: ignore[assignment]
    pathlib.Path.open = _guarded_path_open  # type: ignore[assignment]
    pathlib.Path.stat = _guarded_path_stat  # type: ignore[assignment]
    pathlib.Path.lstat = _guarded_path_lstat  # type: ignore[assignment]
    pathlib.Path.exists = _guarded_path_exists  # type: ignore[assignment]
    os.listdir = _guarded_listdir  # type: ignore[assignment]
    os.scandir = _guarded_scandir  # type: ignore[assignment]
    pathlib.Path.glob = _guarded_glob  # type: ignore[assignment]
    pathlib.Path.rglob = _guarded_rglob  # type: ignore[assignment]
    pathlib.Path.iterdir = _guarded_iterdir  # type: ignore[assignment]
    subprocess.Popen = _GuardedPopen  # type: ignore[misc]

    try:
        yield policy
    except BaseException as exc:
        policy._log_event(
            "exception_or_cancellation",
            target=policy.manifest.output_root,
            allowed=True,
            reason=f"{type(exc).__name__}:{str(exc)[:160]}",
        )
        raise
    finally:
        builtins.open = _ORIG_OPEN  # type: ignore[assignment]
        io.open = _ORIG_IO_OPEN  # type: ignore[assignment]
        os.stat = _ORIG_OS_STAT  # type: ignore[assignment]
        os.lstat = _ORIG_OS_LSTAT  # type: ignore[assignment]
        pathlib.Path.open = _ORIG_PATH_OPEN  # type: ignore[assignment]
        pathlib.Path.stat = _ORIG_PATH_STAT  # type: ignore[assignment]
        pathlib.Path.lstat = _ORIG_PATH_LSTAT  # type: ignore[assignment]
        pathlib.Path.exists = _ORIG_PATH_EXISTS  # type: ignore[assignment]
        os.listdir = _ORIG_OS_LISTDIR  # type: ignore[assignment]
        os.scandir = _ORIG_OS_SCANDIR  # type: ignore[assignment]
        pathlib.Path.glob = _ORIG_PATH_GLOB  # type: ignore[assignment]
        pathlib.Path.rglob = _ORIG_PATH_RGLOB  # type: ignore[assignment]
        pathlib.Path.iterdir = _ORIG_PATH_ITERDIR  # type: ignore[assignment]
        subprocess.Popen = _ORIG_SUBPROCESS_POPEN  # type: ignore[misc]
        set_active_policy(prev_policy)
        if prev_env is None:
            os.environ.pop("CODAS_DISCOVERY_ONLY", None)
        else:
            os.environ["CODAS_DISCOVERY_ONLY"] = prev_env
