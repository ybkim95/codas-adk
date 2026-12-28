"""Aggregate-only sandboxed Python feature synthesis and evolutionary fitness scoring.

Enables agents to invent temporal, dynamic and signal-processing constructs beyond the fixed
``phenotype_dsl`` operators (for example circadian phase/cosinor indices, multi-day recovery
half-lives, conditional reactivity curves, autocorrelation, or entropy) by writing a pure
vectorised ``def compute(days):`` function executed inside an isolated subprocess sandbox.

Security & privacy invariants:
* Static AST gate forbids all imports, dunder attribute access, file/network/OS builtins, and
  oversized scripts; only pre-injected ``np`` (numpy), ``pd`` (pandas), ``math``, and
  ``scipy_stats`` (scipy.stats) are available.
* Execution runs inside a fresh ``spawn`` subprocess with a hard wall-clock timeout and minimal
  safe builtins; raw participant rows are never returned to callers.
* Every accepted feature is SHA-256 hashed from its canonical source code, checked for
  determinism, coverage, non-degeneracy and odd/even-day split-half reliability (Spearman-Brown
  ICC), and can be replayed deterministically on a sealed holdout or external replication cohort.

Nothing here names a dataset, an outcome or a domain.
"""

from __future__ import annotations

import ast
import hashlib
import math
import pickle
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from codas.core.statistics import safe_spearman

MAX_CODE_CHARS = 40000
MAX_AST_NODES = 6000
DEFAULT_TIMEOUT_S = 45.0
_SLUG_RE = re.compile(r"[^a-z0-9_]+")

_FORBIDDEN_NAMES = frozenset({
    "__import__", "eval", "exec", "compile", "open", "input", "breakpoint", "getattr", "setattr",
    "delattr", "vars", "globals", "locals", "dir", "type", "object", "super", "classmethod",
    "staticmethod", "property", "memoryview", "bytearray", "help", "exit", "quit", "license",
    "credits", "copyright", "os", "sys", "subprocess", "socket", "urllib", "requests", "pathlib",
    "shutil", "pickle", "marshal", "ctypes", "importlib", "builtins",
})
_INTERNAL_IMPORT_ALLOWLIST = frozenset({
    "numpy", "pandas", "scipy", "sklearn", "math", "re", "warnings", "collections", "itertools", "functools",
    "operator", "datetime", "decimal", "typing", "numbers", "bisect", "heapq", "statistics",
    "bottleneck", "numexpr", "dateutil", "pytz", "zoneinfo", "tzdata", "_strptime", "threadpoolctl", "joblib",
})


def _safe_internal_import(name: str, globals: Any = None, locals: Any = None,
                          fromlist: tuple = (), level: int = 0) -> Any:
    """Allowlisted __import__ for pandas/numpy/scipy internal lazy imports only.
    User code is still blocked from writing import / __import__ by the AST gate."""
    root = str(name or "").split(".", 1)[0]
    if level == 0 and root in _INTERNAL_IMPORT_ALLOWLIST:
        return __import__(name, globals, locals, fromlist, level)
    raise ImportError(f"import of {name!r} is not permitted in the feature sandbox")


_SAFE_BUILTINS: dict[str, Any] = {
    "__import__": _safe_internal_import,
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict, "enumerate": enumerate,
    "float": float, "int": int, "isinstance": isinstance, "len": len, "list": list, "max": max,
    "min": min, "pow": pow, "range": range, "round": round, "set": set, "sorted": sorted,
    "str": str, "sum": sum, "tuple": tuple, "zip": zip, "True": True, "False": False, "None": None,
    "Exception": Exception, "ValueError": ValueError, "TypeError": TypeError, "KeyError": KeyError,
    "IndexError": IndexError, "ZeroDivisionError": ZeroDivisionError, "RuntimeError": RuntimeError,
    "FloatingPointError": FloatingPointError,
}
_DISALLOWED_NODES = (ast.Global, ast.Nonlocal, ast.ClassDef, ast.AsyncFunctionDef,
                     ast.AsyncFor, ast.AsyncWith, ast.With, ast.Delete, ast.Await, ast.Yield, ast.YieldFrom)
_USER_IMPORT_ALLOWLIST = frozenset({"numpy", "pandas", "math", "scipy", "sklearn", "statistics", "collections", "itertools", "functools"})
_USER_EDA_IMPORT_ALLOWLIST = _USER_IMPORT_ALLOWLIST | frozenset({"matplotlib"})


def _check_imports(tree: ast.AST, *, allow_matplotlib: bool = False) -> list[str]:
    """Allow strictly read-only scientific imports (numpy, pandas, math, scipy, and matplotlib in EDA);
    hard-block all OS, filesystem, network, subprocess, reflection, and arbitrary imports."""
    allowed = _USER_EDA_IMPORT_ALLOWLIST if allow_matplotlib else _USER_IMPORT_ALLOWLIST
    errs: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = str(alias.name or "").split(".", 1)[0]
                if root not in allowed:
                    errs.append(f"disallowed import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                errs.append("disallowed relative import")
                continue
            mod = str(node.module or "").split(".", 1)[0]
            if mod not in allowed:
                errs.append(f"disallowed import from: {node.module}")
    return errs


class SandboxError(ValueError):
    """Raised when synthesized feature code fails AST validation, execution, or quality checks."""


def normalize_code(code: str) -> str:
    return "\n".join(line.rstrip() for line in str(code or "").strip().splitlines()).strip()


def code_sha256(code: str) -> str:
    return hashlib.sha256(normalize_code(code).encode("utf-8")).hexdigest()


def column_name(name: str, code: str) -> str:
    slug = _SLUG_RE.sub("_", str(name or "feature").strip().lower()).strip("_")[:36] or "feature"
    return f"syn_{slug}_{code_sha256(code)[:8]}"


def validate_code(code: str) -> list[str]:
    """Static AST security and structure validation. Returns a list of problems (empty = valid)."""
    text = normalize_code(code)
    if not text:
        return ["code is empty"]
    if len(text) > MAX_CODE_CHARS:
        return [f"code exceeds {MAX_CODE_CHARS} characters"]
    try:
        tree = ast.parse(text, mode="exec")
    except SyntaxError as exc:
        return [f"syntax error at line {exc.lineno}: {exc.msg}"]

    problems: list[str] = []
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_AST_NODES:
        problems.append(f"code has {len(nodes)} AST nodes (max {MAX_AST_NODES})")

    has_compute = False
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "compute":
            if len(node.args.args) != 1:
                problems.append("compute(days) must accept exactly one positional argument")
            has_compute = True
    if not has_compute:
        problems.append("code must define a top-level function `def compute(days):` returning a Series indexed by row")

    problems.extend(_check_imports(tree, allow_matplotlib=False))
    for node in nodes:
        if isinstance(node, _DISALLOWED_NODES):
            problems.append(f"disallowed syntax: {type(node).__name__}")
        elif isinstance(node, ast.Name) and (node.id in _FORBIDDEN_NAMES or node.id.startswith("__")):
            problems.append(f"disallowed identifier: {node.id}")
        elif isinstance(node, ast.Attribute) and (node.attr.startswith("__") or node.attr in _FORBIDDEN_NAMES):
            problems.append(f"disallowed attribute access: .{node.attr}")
    return list(dict.fromkeys(problems))


def _num_helper(df_or_s: Any, col: str | None = None) -> pd.Series:
    """Safe float64 Series extractor injected into feature_sandbox & CodeAct (`num(df, 'col')` or `num(series)`).

    Returns a ``pd.Series`` (float64, preserving index) so BOTH pandas Series methods (``.notna()``,
    ``.where()``, ``.reindex()``, ``.clip()``, ``.fillna()``) AND NumPy/SciPy array functions work cleanly.
    """
    if col is not None:
        if not isinstance(df_or_s, pd.DataFrame) or col not in df_or_s.columns:
            avail = list(df_or_s.columns)[:25] if isinstance(df_or_s, pd.DataFrame) else []
            raise KeyError(f"Column {col!r} not in DataFrame; sample available columns: {avail}")
        return pd.to_numeric(df_or_s[col], errors="coerce").astype(float)
    if isinstance(df_or_s, pd.Series):
        return pd.to_numeric(df_or_s, errors="coerce").astype(float)
    return pd.Series(pd.to_numeric(df_or_s, errors="coerce"), dtype=float)


def _exec_in_namespace(code: str, days: pd.DataFrame) -> pd.Series:
    from codas.core.temporal_grammar import SANDBOX_PRIMITIVES

    env: dict[str, Any] = {
        "__builtins__": dict(_SAFE_BUILTINS),
        "np": np,
        "pd": pd,
        "math": math,
        "scipy_stats": stats,
        "num": _num_helper,
        **SANDBOX_PRIMITIVES,
    }
    compiled = compile(normalize_code(code), "<synthesized_phenotype>", "exec")
    exec(compiled, env, env)  # noqa: S102 - gated by validate_code + isolated subprocess + safe builtins
    fn = env.get("compute")
    if not callable(fn):
        raise SandboxError("compute is not callable")
    raw = fn(days.copy())
    if isinstance(raw, pd.DataFrame):
        if raw.shape[1] != 1:
            raise SandboxError("compute(days) must return a 1D Series indexed by row, not a multi-column DataFrame")
        raw = raw.iloc[:, 0]
    if not isinstance(raw, pd.Series):
        raise SandboxError(f"compute(days) must return a pandas Series indexed by row, got {type(raw).__name__}")
    rows = np.sort(days["row"].unique())
    aligned = pd.to_numeric(raw, errors="coerce").reindex(rows)
    arr = aligned.to_numpy(dtype=float)
    arr = np.where(np.isfinite(arr), arr, np.nan)
    return pd.Series(arr, index=pd.Index(rows, name="row"), dtype=float)


_SUBPROCESS_DRIVER = """
import pickle, sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
except Exception:
    pass
from codas.core.feature_sandbox import _exec_in_namespace
with open(sys.argv[1], "rb") as fh:
    code, days = pickle.load(fh)
try:
    series = _exec_in_namespace(code, days)
    payload = ("ok", series.index.to_numpy(), series.to_numpy(dtype=float))
except Exception as exc:
    payload = ("err", f"{type(exc).__name__}: {str(exc)[:240]}", None)
with open(sys.argv[2], "wb") as fh:
    pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
"""


def execute(code: str, days: pd.DataFrame, *, timeout_s: float = DEFAULT_TIMEOUT_S,
            use_subprocess: bool = True) -> pd.Series:
    """Validate and execute ``code`` on ``days``, returning a float Series indexed by ``row``.

    Uses an isolated ``subprocess.run([sys.executable, '-c', ...])`` with temp-file IPC rather than
    ``multiprocessing.spawn`` so it works reliably from Jupyter notebooks, interactive shells, and scripts
    alike with zero ``__main__`` re-import failures or OS pipe buffer deadlocks on multi-million-row tables."""
    problems = validate_code(code)
    if problems:
        raise SandboxError("; ".join(problems))
    if "row" not in days.columns or not any(c in days.columns for c in ("day", "hour", "sleep_date", "night", "date")):
        raise SandboxError("panel table must contain 'row' and a time index ('day', 'hour', 'sleep_date', 'night', or 'date')")
    if not use_subprocess:
        return _exec_in_namespace(code, days)
    with tempfile.TemporaryDirectory(prefix="codas_sandbox_") as tmpdir:
        in_path = Path(tmpdir) / "in.pkl"
        out_path = Path(tmpdir) / "out.pkl"
        with in_path.open("wb") as fh:
            pickle.dump((code, days), fh, protocol=pickle.HIGHEST_PROTOCOL)
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _SUBPROCESS_DRIVER, str(in_path), str(out_path)],
                capture_output=True, text=True, timeout=timeout_s, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise SandboxError(f"synthesized code exceeded {timeout_s:g}s timeout") from exc
        if not out_path.exists():
            err_tail = (proc.stderr or "").strip().splitlines()[-1:] or [f"exit code {proc.returncode}"]
            raise SandboxError(f"sandbox subprocess crashed: {err_tail[0][:200]}")
        with out_path.open("rb") as fh:
            status, payload, values = pickle.load(fh)
    if status != "ok":
        raise SandboxError(str(payload))
    return pd.Series(values, index=pd.Index(payload, name="row"), dtype=float)


def split_half_reliability(code: str, days: pd.DataFrame, *, timeout_s: float = DEFAULT_TIMEOUT_S,
                           use_subprocess: bool = True) -> float | None:
    """Outcome-blind temporal split-half reliability (Spearman-Brown ICC) of a synthesized feature.

    Uses exact baseline halves (``half == 1`` vs ``half == 2``) when present (e.g. 96-bin hour-profile store),
    otherwise splits each participant's daily baseline into contiguous first vs second half (preserving
    consecutive-day lags and autocorrelation), falling back to odd/even days if contiguous halves are underpowered."""
    if len(days) < 60:
        return None
    splits: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    if "half" in days.columns:
        half_num = pd.to_numeric(days["half"], errors="coerce")
        splits.append((days.loc[half_num == 1], days.loc[half_num == 2]))
    if "day" in days.columns:
        day_int = pd.to_numeric(days["day"], errors="coerce")
        med_day = day_int.groupby(days["row"]).transform("median")
        splits.append((days.loc[day_int < med_day], days.loc[day_int >= med_day]))
        splits.append((days.loc[(day_int % 2) == 0], days.loc[(day_int % 2) == 1]))
    elif any(c in days.columns for c in ("sleep_date", "night", "date")):
        tcol = next(c for c in ("sleep_date", "night", "date") if c in days.columns)
        order = days.groupby("row")[tcol].rank(method="first")
        med_ord = order.groupby(days["row"]).transform("median")
        splits.append((days.loc[order < med_ord], days.loc[order >= med_ord]))
        splits.append((days.loc[(order.astype(int) % 2) == 0], days.loc[(order.astype(int) % 2) == 1]))
    elif "is_weekend" in days.columns and not splits:
        wk = pd.to_numeric(days["is_weekend"], errors="coerce")
        splits.append((days.loc[wk == 0], days.loc[wk == 1]))
    if not splits:
        return None
    for half_a, half_b in splits:
        if half_a.empty or half_b.empty:
            continue
        try:
            sa = execute(code, half_a, timeout_s=timeout_s, use_subprocess=use_subprocess)
            sb_s = execute(code, half_b, timeout_s=timeout_s, use_subprocess=use_subprocess)
        except SandboxError:
            continue
        both = pd.concat([sa.rename("a"), sb_s.rename("b")], axis=1).dropna()
        if len(both) < 25:
            continue
        r, _p, _n = safe_spearman(both["a"], both["b"])
        if not math.isfinite(r):
            continue
        if r <= -0.99:
            return 0.0
        sb = (2.0 * r) / (1.0 + r) if r > 0 else r
        return round(float(max(-1.0, min(1.0, sb))), 4)
    return None


def verify_and_compute(name: str, code: str, days: pd.DataFrame, *, min_rows: int = 30,
                       min_coverage: float = 0.20, timeout_s: float = DEFAULT_TIMEOUT_S,
                       use_subprocess: bool = True) -> tuple[pd.Series, dict[str, Any]]:
    """Validate, verify determinism and non-degeneracy, compute on ``days``, and measure split-half ICC."""
    problems = validate_code(code)
    if problems:
        raise SandboxError("; ".join(problems))
    # Determinism check on a small participant subset (fast).
    sample_rows = np.sort(days["row"].unique())[: min(80, days["row"].nunique())]
    sub = days.loc[days["row"].isin(sample_rows)]
    r1 = execute(code, sub, timeout_s=timeout_s, use_subprocess=use_subprocess)
    r2 = execute(code, sub, timeout_s=timeout_s, use_subprocess=use_subprocess)
    if not np.allclose(r1.to_numpy(dtype=float), r2.to_numpy(dtype=float), equal_nan=True, rtol=1e-7, atol=1e-9):
        raise SandboxError("compute(days) is non-deterministic (different outputs on repeated runs); remove randomness")

    series = execute(code, days, timeout_s=timeout_s, use_subprocess=use_subprocess)
    valid = series.dropna()
    total = len(series)
    cov = len(valid) / total if total else 0.0
    if len(valid) < min(min_rows, max(10, total // 2)):
        raise SandboxError(f"too few valid participants ({len(valid)} of {total}; coverage {cov:.1%})")
    if cov < min_coverage:
        raise SandboxError(f"coverage too low ({cov:.1%} < {min_coverage:.0%}); relax day-count filters")
    if float(valid.std(ddof=0)) <= 1e-12 or valid.nunique() < 5:
        raise SandboxError("synthesized feature is constant or near-constant (< 5 unique values)")

    icc = split_half_reliability(code, days, timeout_s=timeout_s, use_subprocess=use_subprocess)
    col = column_name(name, code)
    meta = {
        "name": str(name).strip(),
        "column": col,
        "sha256": code_sha256(code),
        "code": normalize_code(code),
        "n_valid": int(len(valid)),
        "coverage": round(float(cov), 4),
        "reliability_icc": icc,
    }
    return series, meta


def _exec_period_in_namespace(code: str, frame: pd.DataFrame) -> pd.Series:
    """Execute ``def compute(df):`` on a period-summary table (1 row per baseline person or repeated occasion)."""
    from codas.core.temporal_grammar import SANDBOX_PRIMITIVES

    env: dict[str, Any] = {
        "__builtins__": dict(_SAFE_BUILTINS),
        "np": np,
        "pd": pd,
        "math": math,
        "scipy_stats": stats,
        "num": _num_helper,
        **SANDBOX_PRIMITIVES,
    }
    compiled = compile(normalize_code(code), "<synthesized_period_phenotype>", "exec")
    exec(compiled, env, env)  # noqa: S102
    fn = env.get("compute")
    if not callable(fn):
        raise SandboxError("compute is not callable")
    work = frame.reset_index(drop=True).copy()
    raw = fn(work)
    if isinstance(raw, pd.DataFrame):
        if raw.shape[1] != 1:
            raise SandboxError("compute(df) must return a 1D Series, not a multi-column DataFrame")
        raw = raw.iloc[:, 0]
    if isinstance(raw, np.ndarray) and raw.ndim == 1 and len(raw) == len(work):
        raw = pd.Series(raw, index=work.index)
    if not isinstance(raw, pd.Series):
        raise SandboxError(f"compute(df) must return a pandas Series aligned to df.index, got {type(raw).__name__}")
    aligned = pd.to_numeric(raw, errors="coerce").reindex(work.index)
    arr = aligned.to_numpy(dtype=float)
    arr = np.where(np.isfinite(arr), arr, np.nan)
    return pd.Series(arr, index=frame.index, dtype=float)


_PERIOD_SUBPROCESS_DRIVER = """
import pickle, sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
except Exception:
    pass
from codas.core.feature_sandbox import _exec_period_in_namespace
with open(sys.argv[1], "rb") as fh:
    code, df = pickle.load(fh)
try:
    series = _exec_period_in_namespace(code, df)
    payload = ("ok", series.to_numpy(dtype=float))
except Exception as exc:
    payload = ("err", f"{type(exc).__name__}: {str(exc)[:240]}")
with open(sys.argv[2], "wb") as fh:
    pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
"""


def execute_period(
    code: str,
    frame: pd.DataFrame,
    *,
    allowed_columns: list[str] | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    use_subprocess: bool = True,
) -> pd.Series:
    """Validate and execute ``def compute(df):`` on period-summary wearable columns (``panel='period'``)."""
    problems = validate_code(code)
    if problems:
        raise SandboxError("; ".join(problems))
    view = frame[[c for c in allowed_columns if c in frame.columns]].copy() if allowed_columns is not None else frame.copy()
    if view.empty or view.shape[1] == 0:
        raise SandboxError("no permitted wearable period-summary columns available")
    if not use_subprocess:
        return _exec_period_in_namespace(code, view)
    with tempfile.TemporaryDirectory(prefix="codas_period_") as tmpdir:
        in_path = Path(tmpdir) / "in.pkl"
        out_path = Path(tmpdir) / "out.pkl"
        with in_path.open("wb") as fh:
            pickle.dump((code, view), fh, protocol=pickle.HIGHEST_PROTOCOL)
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _PERIOD_SUBPROCESS_DRIVER, str(in_path), str(out_path)],
                capture_output=True, text=True, timeout=timeout_s, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise SandboxError(f"period phenotype exceeded {timeout_s:g}s timeout") from exc
        if not out_path.exists():
            err_tail = (proc.stderr or "").strip().splitlines()[-1:] or [f"exit code {proc.returncode}"]
            raise SandboxError(f"period sandbox subprocess crashed: {err_tail[0][:200]}")
        with out_path.open("rb") as fh:
            status, payload = pickle.load(fh)
    if status != "ok":
        raise SandboxError(str(payload))
    return pd.Series(payload, index=frame.index, dtype=float)


def verify_and_compute_period(
    name: str,
    code: str,
    frame: pd.DataFrame,
    *,
    allowed_columns: list[str] | None = None,
    panel_df: pd.DataFrame | None = None,
    person_col: str = "person_index",
    min_rows: int = 30,
    min_coverage: float = 0.20,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    use_subprocess: bool = True,
) -> tuple[pd.Series, dict[str, Any]]:
    """Verify determinism, non-degeneracy, and longitudinal occasion-to-occasion reliability ICC for ``panel='period'``."""
    sub = frame.iloc[: min(80, len(frame))]
    r1 = execute_period(code, sub, allowed_columns=allowed_columns, timeout_s=timeout_s, use_subprocess=use_subprocess)
    r2 = execute_period(code, sub, allowed_columns=allowed_columns, timeout_s=timeout_s, use_subprocess=use_subprocess)
    if not np.allclose(r1.to_numpy(dtype=float), r2.to_numpy(dtype=float), equal_nan=True, rtol=1e-7, atol=1e-9):
        raise SandboxError("compute(df) is non-deterministic; remove randomness")

    series = execute_period(code, frame, allowed_columns=allowed_columns, timeout_s=timeout_s, use_subprocess=use_subprocess)
    valid = series.dropna()
    total = len(series)
    cov = len(valid) / total if total else 0.0
    if len(valid) < min(min_rows, max(10, total // 2)):
        raise SandboxError(f"too few valid participants ({len(valid)} of {total}; coverage {cov:.1%})")
    if cov < min_coverage:
        raise SandboxError(f"coverage too low ({cov:.1%} < {min_coverage:.0%})")
    if float(valid.std(ddof=0)) <= 1e-12 or valid.nunique() < 5:
        raise SandboxError("synthesized period feature is constant or near-constant (< 5 unique values)")

    icc = None
    if panel_df is not None and person_col in panel_df.columns:
        try:
            p_cols = [c for c in (allowed_columns or list(panel_df.columns)) if c in panel_df.columns]
            if p_cols:
                p_ser = execute_period(code, panel_df, allowed_columns=p_cols, timeout_s=timeout_s, use_subprocess=use_subprocess)
                tmp = pd.DataFrame({person_col: panel_df[person_col].to_numpy(), "v": p_ser.to_numpy(dtype=float)}).dropna()
                cnt = tmp.groupby(person_col)["v"].transform("size")
                rep = tmp.loc[cnt >= 2].copy()
                if rep[person_col].nunique() >= 25:
                    rep["ord"] = rep.groupby(person_col).cumcount()
                    rep["half"] = (rep["ord"] >= (rep.groupby(person_col)["v"].transform("size") / 2.0)).astype(int)
                    piv = rep.groupby([person_col, "half"])["v"].mean().unstack("half").dropna()
                    if 0 in piv.columns and 1 in piv.columns and len(piv) >= 25:
                        r, _, _ = safe_spearman(piv[0], piv[1])
                        if math.isfinite(r):
                            sb = (2.0 * r) / (1.0 + r) if r > 0 else r
                            icc = round(float(max(-1.0, min(1.0, sb))), 4)
        except Exception:  # noqa: BLE001
            icc = None

    col = column_name(name, code)
    meta = {
        "name": str(name).strip(),
        "column": col,
        "sha256": code_sha256(code),
        "code": normalize_code(code),
        "n_valid": int(len(valid)),
        "coverage": round(float(cov), 4),
        "reliability_icc": icc,
    }
    return series, meta


def add_columns(specs: list[dict[str, Any]], days: pd.DataFrame, csv_path: Path, *,
                use_subprocess: bool = True, panel: str | None = None) -> list[str]:
    """Replay each synthesized feature spec (optionally filtered by ``panel='day'|'hour'``) onto
    ``days`` and merge its column into ``csv_path``."""
    selected = [s for s in (specs or []) if panel is None or (s.get("panel") or "day") == panel]
    if not selected:
        return []
    frame = pd.read_csv(csv_path, float_precision="round_trip")
    added: list[str] = []
    for spec in selected:
        code = str(spec.get("code") or "")
        col = str(spec.get("column") or column_name(spec.get("name", "feature"), code))
        series = execute(code, days, use_subprocess=use_subprocess)
        frame[col] = series.reindex(range(len(frame))).to_numpy(dtype=float)
        added.append(col)
    tmp = csv_path.with_name(csv_path.name + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(csv_path)
    return added


def evolution_fitness(series: pd.Series, frame: pd.DataFrame, target: str, confounders: list[str],
                      incumbents: list[str], *, time_col: str | None = None,
                      availability: list[str] | tuple[str, ...] = (),
                      reliability_icc: float | None = None, seed: int = 17) -> dict[str, Any]:
    """AlphaEvolve-style incumbent-adjusted fitness score on the discovery share (only after registration).

    Rewards features with strong residual signal beyond confounders AND standard incumbents, stable sign
    across random discovery halves, high temporal reliability (ICC), and low wear-adherence confounding."""
    from codas.core import analyses
    from codas.core.survival import cox_ph

    x = pd.to_numeric(series, errors="coerce").reindex(range(len(frame))).to_numpy(dtype=float)
    y = pd.to_numeric(frame[target], errors="coerce").to_numpy(dtype=float)
    t = pd.to_numeric(frame[time_col], errors="coerce").to_numpy(dtype=float) if (time_col and time_col in frame.columns) else None

    inc_cols = [c for c in incumbents if c in frame.columns and c != target]
    avail_cols = [c for c in availability if c in frame.columns]
    adj_cols = list(dict.fromkeys([c for c in [*confounders, *inc_cols] if c in frame.columns and c != target]))

    max_inc_rho = 0.0
    nearest_inc = None
    for c in inc_cols:
        r, _, _ = safe_spearman(x, pd.to_numeric(frame[c], errors="coerce").to_numpy(dtype=float))
        if math.isfinite(r) and abs(r) > max_inc_rho:
            max_inc_rho, nearest_inc = abs(r), c

    max_wear_rho = 0.0
    for c in avail_cols:
        r, _, _ = safe_spearman(x, pd.to_numeric(frame[c], errors="coerce").to_numpy(dtype=float))
        if math.isfinite(r) and abs(r) > max_wear_rho:
            max_wear_rho = abs(r)

    def _fit_effect(idx: np.ndarray) -> tuple[float, float]:
        xi, yi = x[idx], y[idx]
        ti = t[idx] if t is not None else None
        cov_mat = np.column_stack([pd.to_numeric(frame[c], errors="coerce").to_numpy(dtype=float)[idx]
                                   for c in adj_cols]) if adj_cols else None
        ok = np.isfinite(xi) & np.isfinite(yi) & (np.isfinite(ti) & (ti > 0) if ti is not None else True)
        if cov_mat is not None:
            # Median-fill covariates for fast screening fitness (exact MI runs in multivariable/confirm).
            cov_filled = cov_mat.copy()
            for j in range(cov_filled.shape[1]):
                col_v = cov_filled[:, j]
                med = np.nanmedian(col_v[ok]) if np.isfinite(col_v[ok]).any() else 0.0
                cov_filled[:, j] = np.where(np.isfinite(col_v), col_v, med)
        else:
            cov_filled = None
        if ok.sum() < 40:
            return math.nan, math.nan
        xv = xi[ok]
        sd = float(np.std(xv))
        if sd <= 1e-12:
            return math.nan, math.nan
        xz = (xv - float(np.mean(xv))) / sd
        if ti is not None:
            design = xz[:, None] if cov_filled is None else np.column_stack([xz, cov_filled[ok]])
            fit = cox_ph(ti[ok], yi[ok], design)
            return (float(fit.coef[0]), float(fit.p[0])) if np.isfinite(fit.coef[0]) else (math.nan, math.nan)
        if cov_filled is not None:
            from codas.core.statistics import partial_spearman
            r, p, _ = partial_spearman(xz, yi[ok], cov_filled[ok])
            return float(r), float(p)
        r, p, _ = safe_spearman(xz, yi[ok])
        return float(r), float(p)

    all_idx = np.arange(len(frame))
    eff, pval = _fit_effect(all_idx)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(frame))
    mid = len(frame) // 2
    e1, _ = _fit_effect(perm[:mid])
    e2, _ = _fit_effect(perm[mid:])
    half_consistent = bool(math.isfinite(e1) and math.isfinite(e2) and np.sign(e1) == np.sign(e2) and e1 != 0)

    icc_factor = 0.5 + 0.5 * max(0.0, float(reliability_icc)) if reliability_icc is not None else 0.75
    # Steep collinearity penalty prevents volume-proxy rediscovery (e.g. |rho| >= 0.85 with steps -> 0.08x)
    if max_inc_rho >= 0.85:
        novelty_factor = 0.08
    elif max_inc_rho >= 0.75:
        novelty_factor = 0.22
    else:
        novelty_factor = max(0.25, 1.0 - 0.55 * max_inc_rho)
    wear_factor = 0.4 if max_wear_rho > 0.5 else 1.0
    stab_factor = 1.0 if half_consistent else 0.35
    raw_mag = abs(eff) if math.isfinite(eff) else 0.0
    inc_r2_est = round(float(eff ** 2), 6) if (t is None and math.isfinite(eff)) else None
    fitness = round(float(raw_mag * novelty_factor * icc_factor * wear_factor * stab_factor), 5)

    return {
        "measure": "log_hr_per_sd" if t is not None else "partial_rho",
        "residual_effect": round(float(eff), 4) if math.isfinite(eff) else None,
        "residual_hr_per_sd": round(float(math.exp(eff)), 4) if (t is not None and math.isfinite(eff)) else None,
        "residual_p": float(f"{pval:.3g}") if math.isfinite(pval) else None,
        "incremental_r2_est": inc_r2_est,
        "adjusted_for": adj_cols,
        "half_split_consistent": half_consistent,
        "max_incumbent_rho": round(float(max_inc_rho), 4),
        "nearest_incumbent": nearest_inc,
        "max_wear_rho": round(float(max_wear_rho), 4),
        "reliability_icc": reliability_icc,
        "fitness": fitness,
    }


# --- General Analytical CodeAct Sandbox (aggregate-only, zero participant-row leakage) ----------

_MAX_ANALYSIS_SCALARS = 1000
_MAX_ANALYSIS_LIST = 150
_MAX_ANALYSIS_STR = 400
_MAX_ANALYSIS_DICT_KEYS = 250
MAX_ANALYSIS_CODE_CHARS = 40000
MAX_ANALYSIS_AST_NODES = 6000


def validate_analysis_code(code: str) -> list[str]:
    """Static AST security and structure validation for CodeAct ``def analyze(df):`` functions."""
    text = normalize_code(code)
    if not text:
        return ["code is empty"]
    if len(text) > MAX_ANALYSIS_CODE_CHARS:
        return [f"code exceeds {MAX_ANALYSIS_CODE_CHARS} characters"]
    try:
        tree = ast.parse(text, mode="exec")
    except SyntaxError as exc:
        return [f"syntax error at line {exc.lineno}: {exc.msg}"]

    problems: list[str] = []
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_ANALYSIS_AST_NODES:
        problems.append(f"code has {len(nodes)} AST nodes (max {MAX_ANALYSIS_AST_NODES})")

    has_analyze = False
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "analyze":
            if len(node.args.args) != 1:
                problems.append("analyze(df) must accept exactly one positional argument")
            has_analyze = True
    if not has_analyze:
        problems.append("code must define a top-level function `def analyze(df):` returning a compact aggregate dict")

    problems.extend(_check_imports(tree, allow_matplotlib=False))
    for node in nodes:
        if isinstance(node, _DISALLOWED_NODES):
            problems.append(f"disallowed syntax: {type(node).__name__}")
        elif isinstance(node, ast.Name) and (node.id in _FORBIDDEN_NAMES or node.id.startswith("__")):
            problems.append(f"disallowed identifier: {node.id}")
        elif isinstance(node, ast.Attribute) and (node.attr.startswith("__") or node.attr in _FORBIDDEN_NAMES):
            problems.append(f"disallowed attribute access: .{node.attr}")
    return list(dict.fromkeys(problems))


def _sanitize_aggregate_output(
    obj: Any,
    *,
    _depth: int = 0,
    _budget: list[int] | None = None,
    max_scalars: int = _MAX_ANALYSIS_SCALARS,
    max_list: int = _MAX_ANALYSIS_LIST,
    max_dict_keys: int = _MAX_ANALYSIS_DICT_KEYS,
) -> Any:
    """Strictly enforce aggregate-only output: forbids DataFrames, Series, long arrays, or row dumps."""
    if _budget is None:
        _budget = [max_scalars]
    if _depth > 8:
        raise SandboxError("analyze(df) output nesting exceeds max depth 8")
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        raise SandboxError("analyze(df) must return compact scalar aggregates in a dict, never a DataFrame or Series")
    if isinstance(obj, np.ndarray):
        if obj.ndim != 1 or len(obj) > max_list:
            raise SandboxError(f"analyze(df) array output exceeds aggregate limit ({max_list} elements)")
        obj = obj.tolist()
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        _budget[0] -= 1
        if _budget[0] < 0:
            raise SandboxError(f"analyze(df) returned too many scalar values (max {max_scalars})")
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        _budget[0] -= 1
        if _budget[0] < 0:
            raise SandboxError(f"analyze(df) returned too many scalar values (max {max_scalars})")
        v = float(obj)
        return round(v, 6) if math.isfinite(v) else None
    if isinstance(obj, str):
        _budget[0] -= 1
        if _budget[0] < 0:
            raise SandboxError(f"analyze(df) returned too many scalar values (max {max_scalars})")
        return obj[:_MAX_ANALYSIS_STR]
    if isinstance(obj, (list, tuple)):
        if len(obj) > max_list:
            raise SandboxError(f"analyze(df) list length {len(obj)} exceeds aggregate limit ({max_list})")
        return [_sanitize_aggregate_output(x, _depth=_depth + 1, _budget=_budget,
                                           max_scalars=max_scalars, max_list=max_list, max_dict_keys=max_dict_keys)
                for x in obj]
    if isinstance(obj, dict):
        if len(obj) > max_dict_keys:
            raise SandboxError(f"analyze(df) dict exceeds max {max_dict_keys} keys")
        return {str(k)[:60]: _sanitize_aggregate_output(v, _depth=_depth + 1, _budget=_budget,
                                                        max_scalars=max_scalars, max_list=max_list,
                                                        max_dict_keys=max_dict_keys)
                for k, v in obj.items()}
    raise SandboxError(f"analyze(df) returned disallowed type {type(obj).__name__}; return compact dict of aggregates")


def _codeact_safe_builtins(safe_plt: Any = None) -> dict[str, Any]:
    """Safe builtins allowing read-only scientific imports (and SafePlt wrapper for matplotlib.pyplot in EDA)."""
    allowed = _USER_EDA_IMPORT_ALLOWLIST if safe_plt is not None else _USER_IMPORT_ALLOWLIST

    def _safe_user_import(name: str, globals: Any = None, locals: Any = None,
                          fromlist: tuple = (), level: int = 0) -> Any:
        root = str(name or "").split(".", 1)[0]
        if safe_plt is not None and name in ("matplotlib.pyplot", "matplotlib"):
            if name == "matplotlib.pyplot":
                return safe_plt
            class _SafeMpl:
                pyplot = safe_plt
                @staticmethod
                def use(*_a: Any, **_kw: Any) -> None:
                    return None
            return _SafeMpl()
        if level == 0 and (root in _INTERNAL_IMPORT_ALLOWLIST or root in allowed):
            return __import__(name, globals, locals, fromlist, level)
        raise ImportError(f"import of {name!r} is not permitted in the sandbox")

    b = dict(_SAFE_BUILTINS)
    b["__import__"] = _safe_user_import
    return b


def _make_codeact_cox_ph(cox_ph_fn: Any):
    """Defensive wrapper around ``cox_ph`` accepting BOTH canonical ``cox_ph(time, event, X)`` AND
    common agent calling conventions (``cox_ph(df, time_col, event_col, x_cols)``, ``time_col=``,
    ``event_col=``, ``penalizer=``)."""
    def _wrapped(*args: Any, **kwargs: Any):
        kwargs.pop("penalizer", None)
        kwargs.pop("l2", None)
        if len(args) >= 4 and isinstance(args[0], pd.DataFrame) and isinstance(args[1], str) and isinstance(args[2], str):
            df_in, t_col, e_col, x_cols = args[0], args[1], args[2], args[3]
            if isinstance(x_cols, str):
                x_cols = [x_cols]
            x_mat = np.column_stack([_num_helper(df_in, c).to_numpy(dtype=float) for c in x_cols])
            return cox_ph_fn(
                _num_helper(df_in, t_col).to_numpy(dtype=float),
                _num_helper(df_in, e_col).to_numpy(dtype=float),
                x_mat,
                max_iter=int(kwargs.get("max_iter", 50)),
                tol=float(kwargs.get("tol", 1e-9)),
            )
        if "df" in kwargs and "time_col" in kwargs and "event_col" in kwargs:
            df_in = kwargs["df"]
            x_cols = kwargs.get("x_cols") or kwargs.get("features") or []
            if isinstance(x_cols, str):
                x_cols = [x_cols]
            x_mat = np.column_stack([_num_helper(df_in, c).to_numpy(dtype=float) for c in x_cols])
            return cox_ph_fn(
                _num_helper(df_in, kwargs["time_col"]).to_numpy(dtype=float),
                _num_helper(df_in, kwargs["event_col"]).to_numpy(dtype=float),
                x_mat,
                max_iter=int(kwargs.get("max_iter", 50)),
                tol=float(kwargs.get("tol", 1e-9)),
            )
        if len(args) == 3 and isinstance(args[0], (np.ndarray, pd.Series, list, tuple)):
            return cox_ph_fn(args[0], args[1], args[2],
                             max_iter=int(kwargs.get("max_iter", 50)),
                             tol=float(kwargs.get("tol", 1e-9)),
                             entry=kwargs.get("entry"))
        return cox_ph_fn(*args, **kwargs)

    return _wrapped


def _exec_analysis_in_namespace(code: str, df: pd.DataFrame) -> dict[str, Any]:
    from codas.core.statistics import partial_spearman
    from codas.core.survival import cox_ph
    from codas.core.temporal_grammar import SANDBOX_PRIMITIVES

    env: dict[str, Any] = {
        "__builtins__": _codeact_safe_builtins(None),
        "np": np,
        "pd": pd,
        "math": math,
        "scipy_stats": stats,
        "num": _num_helper,
        "cox_ph": _make_codeact_cox_ph(cox_ph),
        "safe_spearman": safe_spearman,
        "partial_spearman": partial_spearman,
        **SANDBOX_PRIMITIVES,
    }
    compiled = compile(normalize_code(code), "<codeact_analysis>", "exec")
    exec(compiled, env, env)  # noqa: S102 - gated by validate_analysis_code + isolated subprocess + safe builtins
    fn = env.get("analyze")
    if not callable(fn):
        raise SandboxError("analyze is not callable")
    raw = fn(df.reset_index(drop=True).copy())
    if not isinstance(raw, dict):
        raise SandboxError(f"analyze(df) must return a dict of aggregate metrics, got {type(raw).__name__}")
    return _sanitize_aggregate_output(raw)


_ANALYSIS_SUBPROCESS_DRIVER = """
import pickle, sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
except Exception:
    pass
from codas.core.feature_sandbox import _exec_analysis_in_namespace
with open(sys.argv[1], "rb") as fh:
    code, df = pickle.load(fh)
try:
    res = _exec_analysis_in_namespace(code, df)
    payload = ("ok", res)
except Exception as exc:
    payload = ("err", f"{type(exc).__name__}: {str(exc)[:240]}")
with open(sys.argv[2], "wb") as fh:
    pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
"""


def execute_analysis_code(code: str, df: pd.DataFrame, *, timeout_s: float = DEFAULT_TIMEOUT_S,
                          use_subprocess: bool = True) -> dict[str, Any]:
    """CodeAct analytical sandbox: validate and run ``def analyze(df):`` inside an isolated subprocess,
    returning strictly bounded aggregate scalar metrics (never participant rows)."""
    problems = validate_analysis_code(code)
    if problems:
        raise SandboxError("; ".join(problems))
    if not use_subprocess:
        return _exec_analysis_in_namespace(code, df)
    with tempfile.TemporaryDirectory(prefix="codas_codeact_") as tmpdir:
        in_path = Path(tmpdir) / "in.pkl"
        out_path = Path(tmpdir) / "out.pkl"
        with in_path.open("wb") as fh:
            pickle.dump((code, df), fh, protocol=pickle.HIGHEST_PROTOCOL)
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _ANALYSIS_SUBPROCESS_DRIVER, str(in_path), str(out_path)],
                capture_output=True, text=True, timeout=timeout_s, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise SandboxError(f"CodeAct analysis exceeded {timeout_s:g}s timeout") from exc
        if not out_path.exists():
            err_tail = (proc.stderr or "").strip().splitlines()[-1:] or [f"exit code {proc.returncode}"]
            raise SandboxError(f"CodeAct subprocess crashed: {err_tail[0][:200]}")
        with out_path.open("rb") as fh:
            status, payload = pickle.load(fh)
    if status != "ok":
        raise SandboxError(str(payload))
    return payload


# --- Outcome-Blind Iterative EDA & Diagnostic Plotting Sandbox (Phase A Deep Data Understanding) ---

MAX_EDA_AST_NODES = 8000
_MAX_EDA_SCALARS = 1500
_MAX_EDA_LIST = 200
_MAX_EDA_DICT_KEYS = 300
_MAX_EDA_PLOTS = 6


def validate_eda_code(code: str) -> list[str]:
    """AST validation for outcome-blind exploratory Python ``def explore(df, tables):`` scripts."""
    text = normalize_code(code)
    if not text:
        return ["code is empty"]
    if len(text) > 40000:
        return ["code exceeds 40000 character limit"]
    try:
        tree = ast.parse(text, mode="exec")
    except SyntaxError as exc:
        return [f"syntax error at line {exc.lineno}: {exc.msg}"]

    problems: list[str] = []
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_EDA_AST_NODES:
        problems.append(f"code has {len(nodes)} AST nodes (max {MAX_EDA_AST_NODES})")

    has_explore = False
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "explore":
            if len(node.args.args) not in (1, 2):
                problems.append("explore must accept 1 or 2 arguments: explore(df) or explore(df, tables)")
            has_explore = True
    if not has_explore:
        problems.append("code must define a top-level function `def explore(df, tables):` returning a compact aggregate dict")

    problems.extend(_check_imports(tree, allow_matplotlib=True))
    for node in nodes:
        if isinstance(node, _DISALLOWED_NODES):
            problems.append(f"disallowed syntax: {type(node).__name__}")
        elif isinstance(node, ast.Name) and (node.id in _FORBIDDEN_NAMES or node.id.startswith("__")):
            problems.append(f"disallowed identifier: {node.id}")
        elif isinstance(node, ast.Attribute) and (node.attr.startswith("__") or node.attr in _FORBIDDEN_NAMES):
            problems.append(f"disallowed attribute access: .{node.attr}")
    return list(dict.fromkeys(problems))


def _pca_profile_helper(frame_or_arr: Any, n_components: int = 5) -> dict[str, Any]:
    """Standardized SVD/PCA summary revealing latent dimensionality and non-redundant feature axes."""
    if isinstance(frame_or_arr, pd.DataFrame):
        cols = [c for c in frame_or_arr.columns if pd.api.types.is_numeric_dtype(frame_or_arr[c])]
        sub = frame_or_arr[cols].apply(pd.to_numeric, errors="coerce")
        sub = sub.loc[:, sub.notna().mean() >= 0.35]
        cols = list(sub.columns)
        arr = sub.fillna(sub.median()).to_numpy(dtype=float)
    else:
        arr = np.asarray(frame_or_arr, dtype=float)
        cols = [f"c{i}" for i in range(arr.shape[1])] if arr.ndim == 2 else []
    if arr.ndim != 2 or arr.shape[0] < 20 or arr.shape[1] < 2:
        return {"n_rows": int(arr.shape[0]) if arr.ndim >= 1 else 0, "n_features": int(arr.shape[1]) if arr.ndim == 2 else 0, "note": "insufficient matrix for PCA"}
    col_sd = np.nanstd(arr, axis=0)
    keep = np.isfinite(col_sd) & (col_sd > 1e-10)
    arr = arr[:, keep]
    cols = [c for c, k in zip(cols, keep) if k]
    if arr.shape[1] < 2:
        return {"n_rows": int(arr.shape[0]), "n_features": int(arr.shape[1]), "note": "fewer than 2 non-constant columns"}
    z = (arr - np.nanmean(arr, axis=0)) / np.nanstd(arr, axis=0)
    z = np.where(np.isfinite(z), z, 0.0)
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    eig = (s ** 2) / max(len(z) - 1, 1)
    tot = float(eig.sum()) or 1.0
    var_ratio = eig / tot
    eff_dim = float((eig.sum() ** 2) / max(float((eig ** 2).sum()), 1e-12))
    k = max(1, min(int(n_components), len(var_ratio), 8))
    top_loadings = {}
    for idx in range(k):
        order = np.argsort(-np.abs(vt[idx]))[:4]
        top_loadings[f"PC{idx + 1}"] = [f"{cols[j]}:{vt[idx, j]:+.2f}" for j in order]
    return {
        "n_rows": int(arr.shape[0]),
        "n_features": int(arr.shape[1]),
        "effective_dimensionality": round(eff_dim, 2),
        "explained_variance_ratio": [round(float(v), 4) for v in var_ratio[:k]],
        "cumulative_variance_k": round(float(var_ratio[:k].sum()), 4),
        "top_loadings": top_loadings,
    }


def _distribution_audit_helper(series: Any) -> dict[str, Any]:
    """Expert distributional audit: quantiles, skew, excess kurtosis, Sarle bimodality, zero & missing rates."""
    s = pd.to_numeric(pd.Series(series), errors="coerce")
    n_tot = len(s)
    v = s.dropna().to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 10:
        return {"n_valid": int(len(v)), "missing_pct": round(100.0 * (1.0 - len(v) / max(n_tot, 1)), 2)}
    q = np.quantile(v, [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])
    skew = float(stats.skew(v)) if len(v) >= 20 else 0.0
    kurt = float(stats.kurtosis(v)) if len(v) >= 20 else 0.0
    # Sarle's bimodality coefficient (> 0.555 suggests multimodality or heavy-tailed regime mixture)
    bimod = (skew ** 2 + 1.0) / max(kurt + 3.0, 1e-6)
    iqr = max(float(q[4] - q[2]), 1e-12)
    outliers_pct = float(np.mean((v < q[2] - 3.0 * iqr) | (v > q[4] + 3.0 * iqr)) * 100.0)
    return {
        "n_valid": int(len(v)),
        "missing_pct": round(100.0 * (1.0 - len(v) / max(n_tot, 1)), 2),
        "zero_pct": round(float(np.mean(v == 0.0) * 100.0), 2),
        "p05": round(float(q[1]), 4),
        "p25": round(float(q[2]), 4),
        "median": round(float(q[3]), 4),
        "p75": round(float(q[4]), 4),
        "p95": round(float(q[5]), 4),
        "skew": round(skew, 3),
        "excess_kurtosis": round(kurt, 3),
        "bimodality_coeff": round(float(bimod), 3),
        "extreme_outlier_pct": round(outliers_pct, 2),
    }


def _cross_modal_redundancy_helper(df_a: pd.DataFrame, df_b: pd.DataFrame | None = None,
                                   max_pairs: int = 8) -> dict[str, Any]:
    """Identify the most redundant (collinear) and most orthogonal (independent) feature pairs."""
    b = df_a if df_b is None else df_b
    same = df_b is None
    cols_a = [c for c in df_a.columns if pd.api.types.is_numeric_dtype(df_a[c])][:35]
    cols_b = [c for c in b.columns if pd.api.types.is_numeric_dtype(b[c])][:35]
    pairs: list[tuple[float, str, str]] = []
    for i, ca in enumerate(cols_a):
        xa = pd.to_numeric(df_a[ca], errors="coerce")
        for j, cb in enumerate(cols_b):
            if same and j <= i:
                continue
            if ca == cb:
                continue
            xb = pd.to_numeric(b[cb], errors="coerce")
            r, _p, n = safe_spearman(xa, xb)
            if math.isfinite(r) and n >= 30:
                pairs.append((float(r), ca, cb))
    if not pairs:
        return {"redundant_pairs": [], "orthogonal_pairs": []}
    k = max(1, min(int(max_pairs), 12))
    by_high = sorted(pairs, key=lambda x: -abs(x[0]))[:k]
    by_low = sorted(pairs, key=lambda x: abs(x[0]))[:k]
    return {
        "redundant_pairs": [f"{a}~{b}:rho={r:+.2f}" for r, a, b in by_high],
        "orthogonal_pairs": [f"{a}~{b}:rho={r:+.2f}" for r, a, b in by_low],
    }


def _strip_blocked_columns(frame: pd.DataFrame, blocked: set[str]) -> pd.DataFrame:
    """Physically remove outcome, survival, target, and excluded columns BEFORE entering the EDA sandbox."""
    blocked_l = {str(c).strip().lower() for c in blocked if str(c).strip()}
    drop_cols = [c for c in frame.columns if str(c).strip() in blocked or str(c).strip().lower() in blocked_l]
    return frame.drop(columns=drop_cols, errors="ignore").copy()


def _exec_eda_in_namespace(
    code: str,
    df: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    plot_dir: str | None = None,
) -> dict[str, Any]:
    from codas.core.statistics import partial_spearman
    from codas.core.temporal_grammar import SANDBOX_PRIMITIVES

    saved_plots: list[str] = []
    plt_mod = None
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as _plt
        plt_mod = _plt
    except Exception:  # noqa: BLE001
        plt_mod = None

    call_sha = code_sha256(code)[:8]

    def _save_plot(fig: Any, tag: str = "eda") -> str:
        if plt_mod is None or not plot_dir:
            return "plotting_disabled"
        if len(saved_plots) >= _MAX_EDA_PLOTS:
            raise SandboxError(f"maximum {_MAX_EDA_PLOTS} diagnostic plots per EDA call exceeded")
        safe_tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(tag or "eda")).strip("_")[:42] or "eda"
        out_dir = Path(plot_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        idx = len(saved_plots) + 1
        fname = f"{safe_tag}_{call_sha}_{idx}.png"
        fpath = out_dir / fname
        bump = 1
        while fpath.exists():
            fname = f"{safe_tag}_{call_sha}_{idx}_{bump}.png"
            fpath = out_dir / fname
            bump += 1
        fig.savefig(str(fpath), dpi=120, bbox_inches="tight")
        plt_mod.close(fig)
        saved_plots.append(str(fpath))
        return fname

    safe_plt = None
    if plt_mod is not None:
        # Expose plotting primitives without allowing arbitrary filesystem writes via plt.savefig
        class _SafePlt:
            subplots = staticmethod(plt_mod.subplots)
            figure = staticmethod(plt_mod.figure)
            close = staticmethod(plt_mod.close)
            plot = staticmethod(plt_mod.plot)
            hist = staticmethod(plt_mod.hist)
            scatter = staticmethod(plt_mod.scatter)
            bar = staticmethod(plt_mod.bar)
            barh = staticmethod(plt_mod.barh)
            imshow = staticmethod(plt_mod.imshow)
            colorbar = staticmethod(plt_mod.colorbar)
            legend = staticmethod(plt_mod.legend)
            xticks = staticmethod(plt_mod.xticks)
            yticks = staticmethod(plt_mod.yticks)
            grid = staticmethod(plt_mod.grid)
            title = staticmethod(plt_mod.title)
            xlabel = staticmethod(plt_mod.xlabel)
            ylabel = staticmethod(plt_mod.ylabel)
            tight_layout = staticmethod(plt_mod.tight_layout)
        safe_plt = _SafePlt

    env: dict[str, Any] = {
        "__builtins__": _codeact_safe_builtins(safe_plt),
        "np": np,
        "pd": pd,
        "math": math,
        "scipy_stats": stats,
        "num": _num_helper,
        "safe_spearman": safe_spearman,
        "partial_spearman": partial_spearman,
        "pca_profile": _pca_profile_helper,
        "distribution_audit": _distribution_audit_helper,
        "cross_modal_redundancy": _cross_modal_redundancy_helper,
        "save_plot": _save_plot,
        **SANDBOX_PRIMITIVES,
    }
    if safe_plt is not None:
        env["plt"] = safe_plt

    compiled = compile(normalize_code(code), "<outcome_blind_eda>", "exec")
    exec(compiled, env, env)  # noqa: S102 - AST-validated + isolated subprocess + outcome-stripped frames
    fn = env.get("explore")
    if not callable(fn):
        raise SandboxError("explore is not callable")
    import inspect
    n_args = len(inspect.signature(fn).parameters)
    clean_tables = {k: v.copy() for k, v in (tables or {}).items()}
    raw = fn(df.copy(), clean_tables) if n_args >= 2 else fn(df.copy())
    if not isinstance(raw, dict):
        raise SandboxError(f"explore(...) must return a compact dict of aggregate findings, got {type(raw).__name__}")
    sanitized = _sanitize_aggregate_output(
        raw,
        max_scalars=_MAX_EDA_SCALARS,
        max_list=_MAX_EDA_LIST,
        max_dict_keys=_MAX_EDA_DICT_KEYS,
    )
    if saved_plots:
        sanitized["_plots_saved"] = saved_plots
    return sanitized


_EDA_SUBPROCESS_DRIVER = """
import pickle, sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
except Exception:
    pass
from codas.core.feature_sandbox import _exec_eda_in_namespace
with open(sys.argv[1], "rb") as fh:
    code, df, tables, plot_dir = pickle.load(fh)
try:
    res = _exec_eda_in_namespace(code, df, tables, plot_dir=plot_dir)
    payload = ("ok", res)
except Exception as exc:
    payload = ("err", f"{type(exc).__name__}: {str(exc)[:240]}")
with open(sys.argv[2], "wb") as fh:
    pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
"""


def execute_outcome_blind_eda(
    code: str,
    df: pd.DataFrame,
    tables: dict[str, pd.DataFrame] | None = None,
    *,
    blocked_columns: set[str] | tuple[str, ...] = (),
    plot_dir: str | Path | None = None,
    timeout_s: float = 45.0,
    use_subprocess: bool = True,
) -> dict[str, Any]:
    """Outcome-blind exploratory Python sandbox for Phase A deep data understanding.

    Physically strips all ``blocked_columns`` (target, survival time, competing event, excluded leakage columns)
    from BOTH ``df`` and every auxiliary table in ``tables`` BEFORE execution, ensuring zero HARKing or target
    leakage while giving the agent full iterative Python, PCA/distribution/redundancy diagnostics, and plotting."""
    problems = validate_eda_code(code)
    if problems:
        raise SandboxError("; ".join(problems))
    blocked = set(blocked_columns or ())
    clean_df = _strip_blocked_columns(df, blocked)
    clean_tables = {k: _strip_blocked_columns(v, blocked) for k, v in (tables or {}).items() if isinstance(v, pd.DataFrame)}
    pdir_str = str(plot_dir) if plot_dir else None
    if not use_subprocess:
        return _exec_eda_in_namespace(code, clean_df, clean_tables, plot_dir=pdir_str)
    with tempfile.TemporaryDirectory(prefix="codas_eda_") as tmpdir:
        in_path = Path(tmpdir) / "in.pkl"
        out_path = Path(tmpdir) / "out.pkl"
        with in_path.open("wb") as fh:
            pickle.dump((code, clean_df, clean_tables, pdir_str), fh, protocol=pickle.HIGHEST_PROTOCOL)
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _EDA_SUBPROCESS_DRIVER, str(in_path), str(out_path)],
                capture_output=True, text=True, timeout=timeout_s, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise SandboxError(f"Outcome-blind EDA exceeded {timeout_s:g}s timeout") from exc
        if not out_path.exists():
            err_tail = (proc.stderr or "").strip().splitlines()[-1:] or [f"exit code {proc.returncode}"]
            raise SandboxError(f"Outcome-blind EDA subprocess crashed: {err_tail[0][:200]}")
        with out_path.open("rb") as fh:
            status, payload = pickle.load(fh)
    if status != "ok":
        raise SandboxError(str(payload))
    return payload
