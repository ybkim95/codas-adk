"""Per-participant 48-bin Hour-of-Day x Day-Type profile store (split by baseline half = 96 rows/person).

Enables safe, free-form Python synthesis of intraday circadian, nocturnal-vs-daytime, morning-surge,
post-prandial, and weekday-vs-weekend digital phenotypes inside ``codas.core.feature_sandbox`` WITHOUT
issuing arbitrary LLM BigQuery SQL over multi-terabyte minute-level tables.

Computed ONCE per CDR and ``CohortSpec`` in BigQuery and cached in ``sealed/hour_store/`` (Parquet +
optional gzip CSV). Each outcome's discovery and sealed shares are keyed solely by cohort ``row``
(never ``person_id`` or calendar dates), with columns:
  - ``row``: cohort table row index
  - ``half``: 1 (first half of baseline window) or 2 (second half) -> exact temporal split-half ICC
  - ``is_weekend``: 1 (Saturday/Sunday) or 0 (Monday-Friday)
  - ``hour``: 0..23 clock hour
  - from ``minute_activity`` sources: ``<prefix>_steps_mean``, ``<prefix>_steps_sd``,
    ``<prefix>_active_frac``, ``<prefix>_minutes``
  - from ``minute_heart_rate`` sources: ``<prefix>_hr_mean``, ``<prefix>_hr_sd``,
    ``<prefix>_hr_min``, ``<prefix>_minutes``
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

from codas.aou import cohort, daystore
from codas.aou.phenotypes import PhenotypeSource

KINDS = ("minute_activity", "minute_heart_rate")


def sources(spec: "cohort.CohortSpec") -> list[PhenotypeSource]:
    """Minute-level sources included in the hour-profile store (none without ``hour_store``)."""
    named = list((spec.hour_store or {}).get("from") or [])
    return [p for p in spec.phenotypes if p.prefix in named and p.kind in KINDS]


def validate(spec: "cohort.CohortSpec") -> None:
    if spec.hour_store is None:
        return
    if spec.design != "incident":
        raise ValueError("hour_store needs the incident design: there the baseline window belongs to the person.")
    named = (spec.hour_store or {}).get("from") or []
    known = {p.prefix: p.kind for p in spec.phenotypes}
    for prefix in named:
        if known.get(prefix) not in KINDS:
            raise ValueError(
                f"hour_store.from: {prefix!r} is not a minute_activity or minute_heart_rate phenotype source."
            )


def hour_columns(spec: "cohort.CohortSpec") -> list[str]:
    """Signal columns of the hour-profile store (excluding keys row/half/is_weekend/hour)."""
    out: list[str] = []
    for p in sources(spec):
        if p.kind == "minute_activity":
            out += [f"{p.prefix}_steps_mean", f"{p.prefix}_steps_sd",
                    f"{p.prefix}_active_frac", f"{p.prefix}_minutes"]
        elif p.kind == "minute_heart_rate":
            out += [f"{p.prefix}_hr_mean", f"{p.prefix}_hr_sd",
                    f"{p.prefix}_hr_min", f"{p.prefix}_minutes"]
    return out


def build_hourstore_sql(spec: "cohort.CohortSpec", cdr: str) -> tuple[str, list[cohort.QueryParam]]:
    """Pure BigQuery SQL building (person_id, half, is_weekend, hour, <signals>) in one pass."""
    spec.validate()
    validate(spec)
    if spec.design != "incident" or spec.hour_store is None:
        raise ValueError("The hour store needs the incident design and an hour_store section.")
    chosen = sources(spec)
    if not chosen:
        raise ValueError("hour_store.from must name at least one minute_activity or minute_heart_rate source.")
    cdr = cohort.resolve_cdr(cdr)
    t = lambda name: f"`{cdr}.{name}`"  # noqa: E731
    primary = spec.wearables[0]
    params: list[cohort.QueryParam] = [
        ("window_days", "INT64", int(spec.window_days)),
        ("half_days", "INT64", max(1, int(spec.window_days) // 2)),
    ]
    valid = cohort._valid_rule(spec, params)
    if primary.filter_column is not None:
        params.append(("w0_filter", cohort._scalar_type(primary.filter_value), primary.filter_value))

    # 1900-01-07 was a Sunday -> MOD(DATE_DIFF(d, DATE '1900-01-07', DAY), 7) IN (0, 6) is weekend.
    weekend_expr = "IF(MOD(DATE_DIFF(vd.d, DATE '1900-01-07', DAY), 7) IN (0, 6), 1, 0)"
    half_expr = "IF(vd.d < DATE_SUB(vd.index_date, INTERVAL @half_days DAY), 1, 2)"

    ctes = [
        cohort._first_wear_cte(primary, t, valid),
        "index_events AS (\n"
        "  SELECT person_id, DATE_ADD(first_wear_date, INTERVAL @window_days DAY) AS index_date\n"
        "  FROM first_wear\n"
        ")",
        "valid_days AS (\n"
        f"  SELECT DISTINCT ie.person_id, ie.index_date, DATE(s.{primary.date_column}) AS d\n"
        "  FROM index_events ie\n"
        f"  JOIN {t(primary.table)} s ON s.person_id = ie.person_id\n"
        f"    AND DATE(s.{primary.date_column}) >= DATE_SUB(ie.index_date, INTERVAL @window_days DAY)\n"
        f"    AND DATE(s.{primary.date_column}) < ie.index_date{valid.format(a='s')}"
        + (f"\n    AND LOWER(CAST(s.{primary.filter_column} AS STRING)) = LOWER(CAST(@w0_filter AS STRING))"
           if primary.filter_column is not None else "") + "\n"
        ")",
    ]
    selects: list[str] = []
    joins: list[str] = []
    union_keys: list[str] = []
    for i, ph in enumerate(chosen):
        alias = f"hp{i}"
        time_col = ph.column("time")
        val_col = ph.column("value")
        tbl = t(ph.tables()[0])
        if ph.kind == "minute_activity":
            ctes.append(
                f"{alias} AS (\n"
                f"  SELECT vd.person_id, {half_expr} AS half, {weekend_expr} AS is_weekend,\n"
                f"    EXTRACT(HOUR FROM s.{time_col}) AS hour,\n"
                f"    AVG(CAST(s.{val_col} AS FLOAT64)) AS {ph.prefix}_steps_mean,\n"
                f"    STDDEV_SAMP(CAST(s.{val_col} AS FLOAT64)) AS {ph.prefix}_steps_sd,\n"
                f"    AVG(IF(CAST(s.{val_col} AS FLOAT64) > 0, 1.0, 0.0)) AS {ph.prefix}_active_frac,\n"
                f"    COUNT(*) AS {ph.prefix}_minutes\n"
                f"  FROM {tbl} s\n"
                f"  JOIN valid_days vd ON vd.person_id = s.person_id AND vd.d = DATE(s.{time_col})\n"
                f"  WHERE s.{val_col} IS NOT NULL AND CAST(s.{val_col} AS FLOAT64) >= 0\n"
                "  GROUP BY 1, 2, 3, 4\n"
                ")"
            )
            selects += [f"{alias}.{ph.prefix}_steps_mean", f"{alias}.{ph.prefix}_steps_sd",
                        f"{alias}.{ph.prefix}_active_frac", f"{alias}.{ph.prefix}_minutes"]
        elif ph.kind == "minute_heart_rate":
            ctes.append(
                f"{alias} AS (\n"
                f"  SELECT vd.person_id, {half_expr} AS half, {weekend_expr} AS is_weekend,\n"
                f"    EXTRACT(HOUR FROM s.{time_col}) AS hour,\n"
                f"    AVG(CAST(s.{val_col} AS FLOAT64)) AS {ph.prefix}_hr_mean,\n"
                f"    STDDEV_SAMP(CAST(s.{val_col} AS FLOAT64)) AS {ph.prefix}_hr_sd,\n"
                f"    MIN(CAST(s.{val_col} AS FLOAT64)) AS {ph.prefix}_hr_min,\n"
                f"    COUNT(*) AS {ph.prefix}_minutes\n"
                f"  FROM {tbl} s\n"
                f"  JOIN valid_days vd ON vd.person_id = s.person_id AND vd.d = DATE(s.{time_col})\n"
                f"  WHERE CAST(s.{val_col} AS FLOAT64) BETWEEN 30 AND 220\n"
                "  GROUP BY 1, 2, 3, 4\n"
                ")"
            )
            selects += [f"{alias}.{ph.prefix}_hr_mean", f"{alias}.{ph.prefix}_hr_sd",
                        f"{alias}.{ph.prefix}_hr_min", f"{alias}.{ph.prefix}_minutes"]
        union_keys.append(f"SELECT person_id, half, is_weekend, hour FROM {alias}")
        joins.append(
            f"LEFT JOIN {alias} ON {alias}.person_id = k.person_id "
            f"AND {alias}.half = k.half AND {alias}.is_weekend = k.is_weekend AND {alias}.hour = k.hour"
        )
    ctes.append("hour_keys AS (\n  " + "\n  UNION DISTINCT\n  ".join(union_keys) + "\n)")
    sql = (
        "WITH " + ",\n".join(ctes) + "\n"
        "SELECT\n  k.person_id, k.half, k.is_weekend, k.hour,\n  " + ",\n  ".join(selects) + "\n"
        "FROM hour_keys k\n" + "\n".join(joins)
    )
    return sql, params


def store_path(out: Path, spec: "cohort.CohortSpec", cdr: str) -> Path:
    sql, params = build_hourstore_sql(spec, cdr)
    key = hashlib.sha256(json.dumps([cohort.resolve_cdr(cdr), sql, params], default=str).encode()).hexdigest()[:16]
    return cohort.sealed_dir(out) / "hour_store" / f"hours_{key}.csv.gz"


def store(client: Any, spec: "cohort.CohortSpec", cdr: str, out: Path) -> pd.DataFrame:
    """Compute the 96-bin hour-profile store once per CDR and cache in Parquet/CSV."""
    path = store_path(out, spec, cdr)
    pq = daystore.parquet_path(path)
    if daystore._has_parquet() and pq.exists():
        return pd.read_parquet(pq)
    if path.exists():
        frame = pd.read_csv(path, float_precision="round_trip")
        daystore._write_parquet(frame, pq)
        return frame
    frame = cohort._query(client, *build_hourstore_sql(spec, cdr))
    if daystore._has_parquet():
        daystore._write_parquet(frame, pq)
        return frame
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, index=False, compression="gzip")
    tmp.replace(path)
    return pd.read_csv(path, float_precision="round_trip")


def hours_path(discovery_csv: str | Path) -> Path:
    p = Path(discovery_csv)
    return p.with_name(p.stem + ".hours.csv.gz")


def holdout_hours_path(discovery_csv: str | Path) -> Path:
    p = Path(discovery_csv)
    return cohort.sealed_dir(p.parent) / (p.stem + ".hours.holdout.csv.gz")


def has_hours(path: str | Path) -> bool:
    p = Path(path)
    return p.exists() or (daystore._has_parquet() and daystore.parquet_path(p).exists())


def read_hours(path: str | Path, *, nrows: int | None = None) -> pd.DataFrame:
    return daystore.read_days(path, nrows=nrows)


def _keyed(hours: pd.DataFrame, people: pd.Series) -> pd.DataFrame:
    row_of = pd.Series(range(len(people)), index=people.to_numpy())
    rows = hours[hours["person_id"].isin(row_of.index)]
    keyed = rows.assign(row=row_of.reindex(rows["person_id"]).to_numpy()).drop(columns="person_id")
    cols = ["row", *[c for c in keyed.columns if c != "row"]]
    return keyed[cols].sort_values(["row", "half", "is_weekend", "hour"])


def split(hours: pd.DataFrame, discovery_people: pd.Series, sealed_people: pd.Series | None,
          discovery_csv: str | Path) -> Path:
    """Split the cached hour store into discovery & sealed files keyed solely by cohort row."""
    parquet_only = os.getenv("CODAS_DAYSTORE_PARQUET_ONLY", "").strip().lower() in ("1", "true", "yes", "on")
    path = hours_path(discovery_csv)
    disc = _keyed(hours, discovery_people)
    if daystore._has_parquet():
        daystore._write_parquet(disc, daystore.parquet_path(path))
    if not (parquet_only and daystore._has_parquet()):
        disc.to_csv(path, index=False, compression="gzip")
    if sealed_people is not None:
        holdout = holdout_hours_path(discovery_csv)
        holdout.parent.mkdir(parents=True, exist_ok=True)
        sealed = _keyed(hours, sealed_people)
        if daystore._has_parquet():
            daystore._write_parquet(sealed, daystore.parquet_path(holdout))
        if not (parquet_only and daystore._has_parquet()):
            sealed.to_csv(holdout, index=False, compression="gzip")
    return daystore.parquet_path(path) if (parquet_only and daystore._has_parquet()) else path
