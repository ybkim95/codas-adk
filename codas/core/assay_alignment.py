"""Bind discovery measurements to a trusted extraction receipt before computing associations."""

import hashlib
import numpy as np
import pandas as pd


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def ids(frame):
    key = "participant_id"
    if (
        key not in frame
        or not frame[key].is_unique
        or frame[key].isna().any()
        or frame.empty
    ):
        raise ValueError("unique participant_id required")
    return frame[key].astype(str)


def ordered_hash(frame):
    return hashlib.sha256(
        pd.util.hash_pandas_object(ids(frame), index=False).values.tobytes()
    ).hexdigest()


def check(frame, path, receipt):
    from codas.agents.callbacks import _is_allowed_path

    if not _is_allowed_path(str(path)) or "holdout" in str(path.resolve()).lower():
        raise ValueError("unapproved store")
    if (
        not receipt
        or receipt.get("share") != "A"
        or receipt.get("ordered_keys") != ordered_hash(frame)
        or receipt.get("sha256") != sha(path)
    ):
        raise ValueError("missing or mismatched A extraction receipt")


def align(frame, omics, receipt):
    ids(frame)
    ids(omics)
    cols = receipt.get("assays", [])
    if (
        not cols
        or len(set(cols)) != len(cols)
        or any(
            not c.startswith(("PROT_", "RNA_"))
            or c in frame
            or c not in omics
            or not pd.api.types.is_numeric_dtype(omics[c])
            for c in cols
        )
    ):
        raise ValueError("assay allowlist")
    lag = "blood_draw_lag_days"
    if (
        lag in frame
        or lag not in omics
        or receipt.get("time_source") != "assay_draw"
        or not receipt.get("same_release_linkage")
    ):
        raise ValueError("assay timing/linkage unavailable")
    m = frame.merge(
        omics[["participant_id", lag, *cols]],
        on="participant_id",
        validate="one_to_one",
    )
    days = pd.to_numeric(m[lag], errors="coerce")
    limit = receipt.get("max_abs_lag_days")
    if (
        not isinstance(limit, int)
        or limit < 0
        or m.empty
        or not np.isfinite(days).all()
        or (days.abs() > limit).any()
    ):
        raise ValueError("assay timing outside approved window")
    return m, cols
