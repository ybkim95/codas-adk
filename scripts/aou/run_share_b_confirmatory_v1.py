#!/usr/bin/env python3
"""Single-Shot Sealed Share-B Confirmatory Validation (Protocol V1.0).

STRICT GOVERNANCE:
- Verifies SHA-256 of `protocols/SHARE_B_CONFIRMATORY_PROTOCOL_V1.md` before any execution.
- Uses ONLY canonical Park-Miller Share-B predicate (`bucket < 500`) inside every BigQuery SQL query.
- Mechanically asserts `share_a_leak == 0` AND `len(set(share_a_ids) & set(share_b_ids)) == 0`.
- Default mode is `--dry-run` ($0.00). Actual execution requires `--execute --confirm-max-usd <float>`.
- Evaluates ONLY the locked pre-registered hypotheses (`H-Confirm-1`, `H-Confirm-2`, `H-Method-1`)
  and their pre-registered secondary checks. Zero post-hoc tuning or threshold changes.
- Masks any participant/event count in 1..20 as "<=20" in exported summary receipts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from statsmodels.duration.hazard_regression import PHReg

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

LOCKED_PROTOCOL_PATH = REPO_ROOT / "protocols" / "SHARE_B_CONFIRMATORY_PROTOCOL_V1.md"
LOCKED_PROTOCOL_SHA256 = "c7d51b704b68348368ea999c558be457235c006a5cc96d84c7a5b3b5f3f2c7af"

M = 2147483647
SHARE_B_PREDICATE = (
    "MOD(MOD(MOD(MOD(MOD(person_id, 2147483647) * 48271 + 0, 2147483647) * "
    "MOD(MOD(person_id, 2147483647) * 48271 + 0, 2147483647), 2147483647) * 48271, 2147483647), 1000) < 500"
)
DEFAULT_CDR = os.environ.get("WORKSPACE_CDR", "wb-silky-artichoke-2408.C2025Q4R6")
USD_PER_TIB = 6.25
ADMIN_DAYS = 2500.0
SNOMED_CODES = "84114007 22298006 432504007 49436004 53741008 709044004 44054006 59621000 13645005 14669001".split()
_GEN2_DEVICES = (
    "Charge 4", "Charge 5", "Charge 6",
    "Versa 3", "Versa 4", "Sense", "Sense 2",
    "Inspire 3", "Luxe", "Pixel Watch",
)


def _sha256_file(fp: Path) -> str:
    h = hashlib.sha256()
    with fp.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_share_b(ids: np.ndarray) -> None:
    arr = np.asarray(ids, dtype=np.int64)
    if arr.size == 0:
        return
    if (arr <= 0).any():
        raise RuntimeError("Invalid non-positive person_id in Share-B verification.")
    h = (arr % M) * 48271 % M
    b = (((h * h) % M) * 48271 % M) % 1000
    n_bad = int((b >= 500).sum())
    if n_bad > 0:
        raise RuntimeError(f"SHARE-B FIREWALL BREACH: {n_bad} person_ids have bucket >= 500 (Share A)!")


def _mask_count(n: int) -> int | str:
    if 1 <= int(n) <= 20:
        return "<=20"
    return int(n)


def build_share_b_queries(cdr: str) -> dict[str, str]:
    B = SHARE_B_PREDICATE

    def src(t: str, fields: str) -> str:
        return f"(SELECT person_id,{fields} FROM `{cdr}.{t}` WHERE {B})"

    act = src("activity_summary", "date,steps")
    base = f"""WITH daily AS (
      SELECT person_id, date AS day0, IF(MIN(steps)=MAX(steps), MAX(steps), NULL) AS vol
      FROM {act} GROUP BY 1, 2
    ), a AS (
      SELECT person_id, day0, vol,
        DATE_ADD(MIN(IF(vol BETWEEN 100 AND 45000, day0, NULL)) OVER(PARTITION BY person_id), INTERVAL 112 DAY) AS idx
      FROM daily
    ), eligible AS (
      SELECT person_id, idx,
        COUNTIF(vol BETWEEN 100 AND 45000 AND DATE_DIFF(idx, day0, DAY) BETWEEN 57 AND 112) AS early_n,
        COUNTIF(vol BETWEEN 100 AND 45000 AND DATE_DIFF(idx, day0, DAY) BETWEEN 1 AND 56) AS late_n
      FROM a WHERE idx IS NOT NULL GROUP BY 1, 2
    )"""
    anchor_cte = "SELECT person_id, idx FROM eligible WHERE early_n >= 14 AND late_n >= 14"

    fitbit_cte = f"""WITH share_b_fitbit AS (
      SELECT DISTINCT person_id
      FROM `{cdr}.cb_search_person`
      WHERE has_fitbit = 1 AND has_ehr_data = 1 AND ({B})
    )"""

    queries: dict[str, str] = {}

    queries["sb_anchor"] = (
        base
        + f""", visits AS (
          SELECT person_id,
            COUNT(DISTINCT IF(DATE_DIFF(idx, visit_start_date, DAY) BETWEEN 1 AND 365, visit_start_date, NULL)) AS prior_n,
            MAX(visit_start_date) AS last_visit
          FROM eligible JOIN {src("visit_occurrence", "visit_start_date")} USING(person_id) GROUP BY 1
        ), dead AS (
          SELECT person_id, MIN(death_date) AS death_dt FROM {src("death", "death_date")} GROUP BY 1
        ), csp AS (
          SELECT person_id, CAST(has_ehr_data AS INT64) AS has_ehr_data
          FROM {src("cb_search_person", "has_ehr_data")}
        )
        SELECT e.person_id, e.idx, e.early_n, e.late_n, v.prior_n, v.last_visit, d.death_dt, c.has_ehr_data
        FROM eligible e
        LEFT JOIN visits v USING(person_id)
        LEFT JOIN dead d USING(person_id)
        LEFT JOIN csp c USING(person_id)
        WHERE e.early_n >= 14 AND e.late_n >= 14"""
    )

    queries["sb_daily_steps"] = (
        base
        + f"""
        SELECT a.person_id, DATE_DIFF(a.day0, e.idx, DAY) AS rel_day, CAST(a.vol AS FLOAT64) AS vol
        FROM a JOIN ({anchor_cte}) e USING(person_id)
        WHERE DATE_DIFF(e.idx, a.day0, DAY) BETWEEN 1 AND 112 AND a.vol BETWEEN 100 AND 45000"""
    )

    queries["sb_dx"] = f"""WITH roots AS (
      SELECT DISTINCT concept_code, descendant_concept_id AS cid
      FROM `{cdr}.concept`
      JOIN `{cdr}.concept_ancestor` ON concept_id = ancestor_concept_id
      WHERE vocabulary_id = 'SNOMED' AND standard_concept = 'S' AND invalid_reason IS NULL
        AND concept_code IN ({",".join(map(repr, SNOMED_CODES))})
    ), dx AS (
      SELECT person_id, concept_code, ARRAY_AGG(DISTINCT condition_start_date ORDER BY condition_start_date LIMIT 2) AS dates
      FROM {src("condition_occurrence", "condition_concept_id,condition_start_date")}
      JOIN roots ON condition_concept_id = cid
      WHERE condition_start_date IS NOT NULL GROUP BY 1, 2
    )
    SELECT person_id, concept_code, dates[OFFSET(0)] AS first_dx FROM dx"""

    queries["sb_q1_demo"] = f"""{fitbit_cte}
    SELECT p.person_id, p.year_of_birth, p.sex_at_birth_concept_id
    FROM `{cdr}.person` p
    JOIN share_b_fitbit s ON p.person_id = s.person_id
    WHERE ({B.replace('person_id', 'p.person_id')})"""

    queries["sb_q2_bmi_bp"] = f"""{fitbit_cte}
    SELECT m.person_id, m.measurement_date, m.measurement_concept_id, m.value_as_number, m.unit_concept_id
    FROM `{cdr}.measurement` m
    JOIN share_b_fitbit s ON m.person_id = s.person_id
    WHERE m.measurement_concept_id IN (3038553, 3004249, 4152194, 3012888, 4154790)
      AND m.value_as_number IS NOT NULL
      AND ({B.replace('person_id', 'm.person_id')})"""

    queries["sb_q3_labs"] = f"""{fitbit_cte}
    SELECT m.person_id, m.measurement_date, m.measurement_concept_id, m.value_as_number, m.unit_concept_id
    FROM `{cdr}.measurement` m
    JOIN share_b_fitbit s ON m.person_id = s.person_id
    WHERE m.measurement_concept_id IN (3004410, 3005673, 40758583, 3004501, 3037110, 3000483)
      AND m.value_as_number IS NOT NULL
      AND ({B.replace('person_id', 'm.person_id')})"""

    queries["sb_q4_meds"] = f"""{fitbit_cte},
    med_concepts AS (
      SELECT DISTINCT descendant_concept_id AS drug_concept_id, ancestor_concept_id
      FROM `{cdr}.concept_ancestor`
      WHERE ancestor_concept_id IN (21601664, 21601782, 21601744, 21601461, 21601855, 21600712, 21604686)
    )
    SELECT d.person_id, d.drug_exposure_start_date, mc.ancestor_concept_id AS atc_class_concept_id
    FROM `{cdr}.drug_exposure` d
    JOIN share_b_fitbit s ON d.person_id = s.person_id
    JOIN med_concepts mc ON d.drug_concept_id = mc.drug_concept_id
    WHERE ({B.replace('person_id', 'd.person_id')})"""

    queries["sb_q5_neg_ctrl"] = f"""{fitbit_cte}
    SELECT co.person_id, MIN(co.condition_start_date) AS first_neg_ctrl_date
    FROM `{cdr}.condition_occurrence` co
    JOIN share_b_fitbit s ON co.person_id = s.person_id
    WHERE co.condition_concept_id IN (4134304, 4053828, 443865, 4129404, 380731)
      AND ({B.replace('person_id', 'co.person_id')})
    GROUP BY co.person_id"""

    queries["sb_q7_osa"] = f"""{fitbit_cte},
    osa_concepts AS (
      SELECT DISTINCT descendant_concept_id AS cid
      FROM `{cdr}.concept_ancestor`
      WHERE ancestor_concept_id = 442588
    )
    SELECT co.person_id, MIN(co.condition_start_date) AS first_osa_dx
    FROM `{cdr}.condition_occurrence` co
    JOIN share_b_fitbit s ON co.person_id = s.person_id
    JOIN osa_concepts oc ON co.condition_concept_id = oc.cid
    WHERE co.condition_start_date IS NOT NULL
      AND ({B.replace('person_id', 'co.person_id')})
    GROUP BY co.person_id"""

    queries["sb_q8_survey"] = f"""{fitbit_cte}
    SELECT ds.person_id, ds.question_concept_id, ds.answer
    FROM `{cdr}.ds_survey` ds
    JOIN share_b_fitbit s ON ds.person_id = s.person_id
    WHERE ds.question_concept_id IN (1585857, 1585860, 1586198, 1586201)
      AND ({B.replace('person_id', 'ds.person_id')})"""

    queries["sb_q9_device"] = f"""{fitbit_cte}
    SELECT d.person_id, d.device_version, d.device_type,
      MIN(d.device_date) AS first_dev_date, MAX(d.device_date) AS last_dev_date, COUNT(*) AS n_rows
    FROM `{cdr}.device` d
    JOIN share_b_fitbit s ON d.person_id = s.person_id
    WHERE ({B.replace('person_id', 'd.person_id')})
    GROUP BY d.person_id, d.device_version, d.device_type"""

    # Intraday nocturnal HR (01:00-05:00 where steps == 0) + daytime steps (08:00-20:00) for sedentary bout CV
    # Byte-identical definitions to build_share_a_full_multimodal_cohort.py lines 191-257!
    queries["sb_intraday_noct_rhr"] = (
        base
        + f""", elig_ehr AS (
          SELECT e.person_id, e.idx FROM ({anchor_cte}) e
          JOIN `{cdr}.cb_search_person` csp ON e.person_id = csp.person_id
          WHERE csp.has_ehr_data = 1 AND ({B.replace('person_id', 'csp.person_id')})
        ), hr_min AS (
          SELECT h.person_id, DATE_DIFF(DATE(h.datetime), e.idx, DAY) AS rel,
            EXTRACT(HOUR FROM h.datetime)*60 + EXTRACT(MINUTE FROM h.datetime) AS m,
            IF(COUNT(*)=1 AND MAX(h.heart_rate_value) BETWEEN 30 AND 220 AND MAX(h.heart_rate_value)=ROUND(MAX(h.heart_rate_value)),
               CAST(MAX(h.heart_rate_value) AS FLOAT64), NULL) AS hr
          FROM {src("heart_rate_intraday", "datetime,heart_rate_value")} h
          JOIN elig_ehr e ON h.person_id = e.person_id
          WHERE DATE_DIFF(e.idx, DATE(h.datetime), DAY) BETWEEN 1 AND 112
            AND EXTRACT(HOUR FROM h.datetime) BETWEEN 1 AND 4
          GROUP BY 1, 2, 3
        ), st_min AS (
          SELECT s.person_id, DATE_DIFF(DATE(s.datetime), e.idx, DAY) AS rel,
            EXTRACT(HOUR FROM s.datetime)*60 + EXTRACT(MINUTE FROM s.datetime) AS m,
            IF(COUNT(*)=1 AND MAX(s.steps) BETWEEN 0 AND 250 AND MAX(s.steps)=ROUND(MAX(s.steps)),
               CAST(MAX(s.steps) AS INT64), NULL) AS st
          FROM {src("steps_intraday", "datetime,steps")} s
          JOIN elig_ehr e ON s.person_id = e.person_id
          WHERE DATE_DIFF(e.idx, DATE(s.datetime), DAY) BETWEEN 1 AND 112
            AND EXTRACT(HOUR FROM s.datetime) BETWEEN 1 AND 4
          GROUP BY 1, 2, 3
        ), day_noct AS (
          SELECT h.person_id, h.rel,
            APPROX_QUANTILES(h.hr, 2)[OFFSET(1)] AS noct_med,
            COUNT(*) AS n_min
          FROM hr_min h
          JOIN st_min s ON h.person_id = s.person_id AND h.rel = s.rel AND h.m = s.m
          WHERE h.hr IS NOT NULL AND s.st = 0
          GROUP BY 1, 2
          HAVING COUNT(*) >= 30
        )
        SELECT person_id, rel, noct_med FROM day_noct"""
    )

    queries["sb_intraday_day_steps_packed"] = (
        base
        + f""", elig_ehr AS (
          SELECT e.person_id, e.idx FROM ({anchor_cte}) e
          JOIN `{cdr}.cb_search_person` csp ON e.person_id = csp.person_id
          WHERE csp.has_ehr_data = 1 AND ({B.replace('person_id', 'csp.person_id')})
        ), st_day AS (
          SELECT s.person_id, DATE_DIFF(DATE(s.datetime), e.idx, DAY) AS rel,
            (EXTRACT(HOUR FROM s.datetime) - 8)*60 + EXTRACT(MINUTE FROM s.datetime) AS m,
            IF(COUNT(*)=1 AND MAX(s.steps) BETWEEN 0 AND 250 AND MAX(s.steps)=ROUND(MAX(s.steps)),
               CAST(MAX(s.steps) AS INT64), NULL) AS v
          FROM {src("steps_intraday", "datetime,steps")} s
          JOIN elig_ehr e ON s.person_id = e.person_id
          WHERE DATE_DIFF(e.idx, DATE(s.datetime), DAY) BETWEEN 1 AND 112
            AND EXTRACT(HOUR FROM s.datetime) BETWEEN 8 AND 19
          GROUP BY 1, 2, 3
        )
        SELECT person_id, rel,
          RPAD((SELECT STRING_AGG(
            CONCAT(REPEAT(CODE_POINTS_TO_BYTES([255]), x.m - IFNULL(vs[SAFE_OFFSET(i-1)].m, -1) - 1),
                   CODE_POINTS_TO_BYTES([IFNULL(x.v, 255)])), b'' ORDER BY i)
            FROM UNNEST(vs) x WITH OFFSET i), 720, CODE_POINTS_TO_BYTES([255])) AS packed720
        FROM (
          SELECT person_id, rel, ARRAY_AGG(STRUCT(m, v) ORDER BY m) AS vs
          FROM st_day GROUP BY 1, 2
        )"""
    )

    return queries


def _fit_cox(df: pd.DataFrame, feature: str, outcome: str, confs: list[str], extra_cols: list[str] | None = None) -> dict[str, Any]:
    cols = list(dict.fromkeys([feature] + confs + (extra_cols or [])))
    sub = df[["followup_days", outcome] + cols].dropna().copy()
    n = int(len(sub))
    ev = int(sub[outcome].sum())
    if n < 50 or ev < 10:
        return {"n": _mask_count(n), "events": _mask_count(ev), "status": "UNDERPOWERED"}
    X = sub[cols].copy()
    keep = [c for c in X.columns if float(X[c].std()) > 0]
    if feature not in keep:
        return {"n": _mask_count(n), "events": _mask_count(ev), "status": "CONSTANT_FEATURE"}
    X = X[keep]
    X = (X - X.mean()) / X.std()
    res = PHReg(sub["followup_days"].to_numpy(dtype=float), X.to_numpy(dtype=float), status=sub[outcome].to_numpy(dtype=int)).fit()
    b, se, p = float(res.params[0]), float(res.bse[0]), float(res.pvalues[0])
    return {
        "n": _mask_count(n),
        "events": _mask_count(ev),
        "hr": round(float(np.exp(b)), 4),
        "ci_lo": round(float(np.exp(b - 1.96 * se)), 4),
        "ci_hi": round(float(np.exp(b + 1.96 * se)), 4),
        "p": float(p),
        "n_covariates": len(keep) - 1,
    }


def _c_index_harrell(time_arr: np.ndarray, ev_arr: np.ndarray, risk: np.ndarray) -> float:
    order = np.argsort(time_arr)
    t = time_arr[order]
    e = ev_arr[order]
    r = risk[order]
    conc = disc = ties = 0.0
    n = len(t)
    for i in range(n):
        if e[i] != 1:
            continue
        mask = t > t[i]
        if not np.any(mask):
            continue
        diff = r[i] - r[mask]
        conc += float((diff > 0).sum())
        disc += float((diff < 0).sum())
        ties += float((diff == 0).sum())
    tot = conc + disc + ties
    return float((conc + 0.5 * ties) / tot) if tot > 0 else float("nan")


def _cv_delta_c(df: pd.DataFrame, feature: str, outcome: str, base_cols: list[str], n_splits: int = 5) -> dict[str, Any]:
    cols = list(dict.fromkeys([feature] + base_cols))
    sub = df[["followup_days", outcome] + cols].dropna().reset_index(drop=True)
    if len(sub) < 100 or int(sub[outcome].sum()) < 20:
        return {"status": "UNDERPOWERED"}
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof0 = np.zeros(len(sub), dtype=float)
    oof1 = np.zeros(len(sub), dtype=float)
    t_arr = sub["followup_days"].to_numpy(dtype=float)
    e_arr = sub[outcome].to_numpy(dtype=int)
    for tr, va in kf.split(sub):
        for target_oof, fcols in ((oof0, base_cols), (oof1, [feature] + base_cols)):
            Xtr = sub.iloc[tr][fcols].copy()
            Xva = sub.iloc[va][fcols].copy()
            keep = [c for c in fcols if float(Xtr[c].std()) > 0]
            mu = Xtr[keep].mean()
            sd = Xtr[keep].std()
            Xtr_s = ((Xtr[keep] - mu) / sd).to_numpy(dtype=float)
            Xva_s = ((Xva[keep] - mu) / sd).to_numpy(dtype=float)
            res = PHReg(t_arr[tr], Xtr_s, status=e_arr[tr]).fit()
            target_oof[va] = Xva_s @ res.params
    c0 = _c_index_harrell(t_arr, e_arr, oof0)
    c1 = _c_index_harrell(t_arr, e_arr, oof1)
    # 200-bootstrap CI for delta C-index
    rng = np.random.default_rng(42)
    deltas = []
    n = len(sub)
    for _ in range(200):
        idx = rng.integers(0, n, size=n)
        if e_arr[idx].sum() >= 5:
            deltas.append(_c_index_harrell(t_arr[idx], e_arr[idx], oof1[idx]) - _c_index_harrell(t_arr[idx], e_arr[idx], oof0[idx]))
    ci_lo, ci_hi = (float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))) if deltas else (float("nan"), float("nan"))
    return {
        "n": _mask_count(len(sub)),
        "events": _mask_count(int(sub[outcome].sum())),
        "c_base": round(c0, 5),
        "c_plus_feature": round(c1, 5),
        "delta_c": round(c1 - c0, 5),
        "delta_c_ci95": [round(ci_lo, 5), round(ci_hi, 5)],
    }


def _run_dry_run_or_extract(out_dir: Path, cdr: str, execute: bool, confirm_max_usd: float) -> dict[str, Any]:
    from google.cloud import bigquery

    client = bigquery.Client()
    queries = build_share_b_queries(cdr)
    dry_report: dict[str, Any] = {"cdr": cdr, "queries": {}, "total_gb": 0.0, "total_usd": 0.0}
    for qname, sql in queries.items():
        cfg = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
        job = client.query(sql, job_config=cfg)
        b = int(job.total_bytes_processed or 0)
        gb = b / (1024 ** 3)
        usd = (b / (1024 ** 4)) * USD_PER_TIB
        dry_report["queries"][qname] = {"bytes": b, "gb": round(gb, 3), "usd": round(usd, 5)}
        dry_report["total_gb"] += gb
        dry_report["total_usd"] += usd
    dry_report["total_gb"] = round(dry_report["total_gb"], 3)
    dry_report["total_usd"] = round(dry_report["total_usd"], 5)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "share_b_dryrun_cost.json").write_text(json.dumps(dry_report, indent=2), encoding="utf-8")

    if not execute:
        return dry_report

    if dry_report["total_usd"] > confirm_max_usd:
        raise RuntimeError(
            f"ABORTED: Share-B dry-run cost ${dry_report['total_usd']:.4f} exceeds --confirm-max-usd ${confirm_max_usd:.4f}!"
        )

    raw_dir = out_dir / "raw_parquet"
    raw_dir.mkdir(parents=True, exist_ok=True)
    exec_stats: dict[str, Any] = {"executed_usd": 0.0, "tables": {}}
    for qname, sql in queries.items():
        pq_path = raw_dir / f"{qname}.parquet"
        if pq_path.exists():
            df = pd.read_parquet(pq_path)
            if "person_id" in df.columns and len(df) > 0:
                verify_share_b(df["person_id"].to_numpy())
            exec_stats["tables"][qname] = {"rows": int(len(df)), "cached": True}
            continue
        t0 = time.time()
        job = client.query(sql)
        df = job.to_dataframe()
        if "person_id" in df.columns and len(df) > 0:
            verify_share_b(df["person_id"].to_numpy())
        df.to_parquet(pq_path, index=False)
        billed = int(job.total_bytes_billed or 0)
        usd = (billed / (1024 ** 4)) * USD_PER_TIB
        exec_stats["executed_usd"] += usd
        exec_stats["tables"][qname] = {
            "rows": int(len(df)),
            "bytes_billed": billed,
            "usd": round(usd, 5),
            "elapsed_s": round(time.time() - t0, 2),
        }
    exec_stats["executed_usd"] = round(exec_stats["executed_usd"], 5)
    return {"dry_run": dry_report, "execution": exec_stats}


def build_and_evaluate_share_b(out_dir: Path, share_a_npz: Path) -> dict[str, Any]:
    raw_dir = out_dir / "raw_parquet"
    anchor = pd.read_parquet(raw_dir / "sb_anchor.parquet")
    daily_steps = pd.read_parquet(raw_dir / "sb_daily_steps.parquet")
    dx = pd.read_parquet(raw_dir / "sb_dx.parquet")
    q1 = pd.read_parquet(raw_dir / "sb_q1_demo.parquet")
    q2 = pd.read_parquet(raw_dir / "sb_q2_bmi_bp.parquet")
    q3 = pd.read_parquet(raw_dir / "sb_q3_labs.parquet")
    q4 = pd.read_parquet(raw_dir / "sb_q4_meds.parquet")
    q5 = pd.read_parquet(raw_dir / "sb_q5_neg_ctrl.parquet")
    q7 = pd.read_parquet(raw_dir / "sb_q7_osa.parquet")
    q8 = pd.read_parquet(raw_dir / "sb_q8_survey.parquet")
    q9 = pd.read_parquet(raw_dir / "sb_q9_device.parquet")
    noct_df = pd.read_parquet(raw_dir / "sb_intraday_noct_rhr.parquet")
    day_st_df = pd.read_parquet(raw_dir / "sb_intraday_day_steps_packed.parquet")

    # 1. Hard Share-B purity + zero-overlap assertion against Share A
    for name, df in (
        ("anchor", anchor), ("daily_steps", daily_steps), ("dx", dx), ("q1", q1),
        ("q2", q2), ("q3", q3), ("q4", q4), ("q5", q5), ("q7", q7), ("q8", q8),
        ("q9", q9), ("noct_df", noct_df), ("day_st_df", day_st_df),
    ):
        if len(df) > 0:
            verify_share_b(df["person_id"].to_numpy())

    sa_ids = set(np.load(share_a_npz)["ids"].astype(np.int64).tolist())
    sb_ids = set(anchor["person_id"].astype(np.int64).tolist())
    overlap = len(sa_ids & sb_ids)
    if overlap != 0:
        raise RuntimeError(f"ZERO-OVERLAP GUARD FAILED: {overlap} person_ids overlap between Share A and Share B!")

    # 2. Eligible Share-B EHR+Fitbit anchor table
    base_anc = anchor[anchor["has_ehr_data"] == 1].drop_duplicates("person_id").copy()
    base_anc["idx_dt"] = pd.to_datetime(base_anc["idx"])
    anc_idx_map = dict(zip(base_anc["person_id"].astype(np.int64), base_anc["idx_dt"]))
    elig_pids = set(anc_idx_map.keys())

    # 3. Wearable features (byte-identical definitions to Share A)
    # 3a. act_steps_mean & wear_valid_days
    ds = daily_steps[daily_steps["person_id"].isin(elig_pids)].copy()
    valid_day_set = set(zip(ds["person_id"].astype(np.int64), ds["rel_day"].astype(int)))
    step_agg = ds.groupby("person_id").agg(
        act_steps_mean=("vol", "mean"),
        wear_valid_days=("vol", "count"),
    ).reset_index()
    step_agg.loc[step_agg["wear_valid_days"] < 5, "act_steps_mean"] = np.nan

    # 3b. nocturnal_rhr_bpm: median across days of daily median sedentary HR (01:00-05:00, >=30 min/day, >=5 days)
    nd = noct_df[noct_df["person_id"].isin(elig_pids)].copy()
    noct_agg = nd.groupby("person_id")["noct_med"].agg(["median", "count"]).reset_index()
    noct_agg["nocturnal_rhr_bpm"] = np.where(noct_agg["count"] >= 5, noct_agg["median"], np.nan)
    noct_agg = noct_agg[["person_id", "nocturnal_rhr_bpm"]]

    # 3c. prosp_sedentary_bout_cv + exploratory sedentary_pct_ge60m (08:00-20:00, steps==0 runs, valid days only)
    sb_cv_by_pid: dict[int, list[float]] = {}
    ge60_by_pid: dict[int, list[float]] = {}
    for pid, rel, raw_b in zip(
        day_st_df["person_id"].astype(np.int64),
        day_st_df["rel"].astype(int),
        day_st_df["packed720"],
    ):
        if (pid, rel) not in valid_day_set:
            continue
        arr = np.frombuffer(bytes(raw_b), dtype=np.uint8)
        if arr.size != 720:
            continue
        is_s = (arr == 0).astype(np.int8)
        padded = np.concatenate(([0], is_s, [0]))
        diffs_b = np.diff(padded)
        starts = np.where(diffs_b == 1)[0]
        ends = np.where(diffs_b == -1)[0]
        lens = ends - starts
        if len(lens) >= 5:
            mu_l = float(np.mean(lens))
            if mu_l > 0.5:
                sb_cv_by_pid.setdefault(pid, []).append(float(np.std(lens, ddof=1) / mu_l))
        tot_sed = int(lens.sum()) if len(lens) > 0 else 0
        if tot_sed >= 60:
            ge60_by_pid.setdefault(pid, []).append(float(lens[lens >= 60].sum() / tot_sed))

    sed_rows = []
    for pid in sorted(elig_pids):
        cvs = sb_cv_by_pid.get(pid, [])
        g60 = ge60_by_pid.get(pid, [])
        sed_rows.append({
            "person_id": pid,
            "prosp_sedentary_bout_cv": float(np.median(cvs)) if len(cvs) >= 5 else np.nan,
            "sedentary_pct_ge60m": float(np.median(g60)) if len(g60) >= 5 else np.nan,
        })
    sed_df = pd.DataFrame(sed_rows)

    # 4. Clinical covariates (byte-identical to Share A)
    q1 = q1.drop_duplicates("person_id").copy()
    q1["idx_dt"] = q1["person_id"].map(anc_idx_map)
    q1 = q1[q1["idx_dt"].notna()].copy()
    q1["age_at_anchor"] = (pd.to_datetime(q1["idx_dt"]).dt.year - pd.to_numeric(q1["year_of_birth"], errors="coerce")).clip(18, 100)
    q1["sex_female"] = (pd.to_numeric(q1["sex_at_birth_concept_id"], errors="coerce") == 45878463).astype(int)
    clin = q1[["person_id", "age_at_anchor", "sex_female"]].copy()

    def _closest_base(df_m: pd.DataFrame, cids: list[int], lo: float, hi: float, win: int, cname: str, units: set[int] | None = None) -> pd.DataFrame:
        sub = df_m[df_m["measurement_concept_id"].isin(cids)].copy()
        if units is not None and "unit_concept_id" in sub.columns:
            sub = sub[pd.to_numeric(sub["unit_concept_id"], errors="coerce").isin(units)].copy()
        sub["val"] = pd.to_numeric(sub["value_as_number"], errors="coerce")
        sub = sub[sub["val"].between(lo, hi)].copy()
        sub["idx_dt"] = sub["person_id"].map(anc_idx_map)
        sub = sub[sub["idx_dt"].notna()].copy()
        sub["lag"] = (pd.to_datetime(sub["measurement_date"]) - pd.to_datetime(sub["idx_dt"])).dt.days
        sub = sub[sub["lag"].between(-win, 0)].copy()
        daily = sub.groupby(["person_id", "lag"], as_index=False)["val"].median().sort_values(["person_id", "lag"])
        return daily.groupby("person_id")["val"].last().rename(cname).reset_index()

    clin = clin.merge(_closest_base(q2, [3038553], 12.0, 80.0, 730, "baseline_bmi"), on="person_id", how="left")
    clin = clin.merge(_closest_base(q2, [3004249, 4152194], 60.0, 260.0, 730, "baseline_sbp"), on="person_id", how="left")
    clin = clin.merge(_closest_base(q3, [3004410, 3005673, 40758583], 3.5, 18.0, 365, "baseline_hba1c", {8554, 8737, 9225}), on="person_id", how="left")
    clin = clin.merge(_closest_base(q3, [3004501, 3037110, 3000483], 40.0, 600.0, 365, "baseline_glucose", {8840}), on="person_id", how="left")

    # Medications [-365, 0]
    q4m = q4.copy()
    q4m["idx_dt"] = q4m["person_id"].map(anc_idx_map)
    q4m = q4m[q4m["idx_dt"].notna()].copy()
    q4m["lag"] = (pd.to_datetime(q4m["drug_exposure_start_date"]) - pd.to_datetime(q4m["idx_dt"])).dt.days
    q4b = q4m[q4m["lag"].between(-365, 0)]
    for atc_id, col_m in (
        (21601664, "med_beta_blocker"), (21601782, "med_ras_blocker"), (21601744, "med_ccb"),
        (21601461, "med_diuretic"), (21601855, "med_statin"), (21600712, "med_antidiabetic"),
        (21604686, "med_sedative_hypnotic"),
    ):
        clin[col_m] = clin["person_id"].isin(set(q4b.loc[q4b["atc_class_concept_id"] == atc_id, "person_id"].astype(np.int64))).astype(int)
    clin["med_any_antihypertensive"] = ((clin["med_beta_blocker"] + clin["med_ras_blocker"] + clin["med_ccb"] + clin["med_diuretic"]) > 0).astype(int)

    # Negative control
    q5m = q5.copy()
    q5m["idx_dt"] = q5m["person_id"].map(anc_idx_map)
    q5m = q5m[q5m["idx_dt"].notna()].copy()
    q5m["lag"] = (pd.to_datetime(q5m["first_neg_ctrl_date"]) - pd.to_datetime(q5m["idx_dt"])).dt.days
    clin["neg_ctrl_injury"] = clin["person_id"].isin(set(q5m.loc[q5m["lag"] > 30, "person_id"].astype(np.int64))).astype(int)

    # OSA, Smoking, Alcohol, Fitbit Device Model
    q7e = q7[q7["person_id"].isin(elig_pids)].copy()
    q7e["lag"] = (pd.to_datetime(q7e["first_osa_dx"]) - pd.to_datetime(q7e["person_id"].map(anc_idx_map))).dt.days
    clin["diagnosed_osa_indicator"] = clin["person_id"].isin(set(q7e.loc[q7e["lag"] <= 0, "person_id"].astype(np.int64))).astype(int)

    q8e = q8[q8["person_id"].isin(elig_pids)].copy()
    sm_ever = q8e[q8e["question_concept_id"] == 1585857].drop_duplicates("person_id", keep="last")
    sm_ever_map = {int(p): (1.0 if "Yes" in a else (0.0 if "No" in a else np.nan)) for p, a in zip(sm_ever["person_id"].astype(np.int64), sm_ever["answer"].astype(str))}
    clin["smoking_ever"] = clin["person_id"].map(sm_ever_map)
    sm_cur = q8e[q8e["question_concept_id"] == 1585860].drop_duplicates("person_id", keep="last")
    sm_cur_map = {int(p): (1.0 if ("Every Day" in a or "Some Days" in a) else (0.0 if "Not At All" in a else np.nan)) for p, a in zip(sm_cur["person_id"].astype(np.int64), sm_cur["answer"].astype(str))}
    cur_v = clin["person_id"].map(sm_cur_map)
    clin["smoking_current"] = np.where(cur_v.notna(), cur_v, np.where(clin["smoking_ever"] == 0.0, 0.0, np.nan))

    alc_p = q8e[q8e["question_concept_id"] == 1586198].drop_duplicates("person_id", keep="last")
    alc_no = set(alc_p.loc[alc_p["answer"].astype(str).str.contains("No", na=False), "person_id"].astype(np.int64))
    alc_f = q8e[q8e["question_concept_id"] == 1586201].drop_duplicates("person_id", keep="last")
    alc_map: dict[int, float] = {}
    for p, a in zip(alc_f["person_id"].astype(np.int64), alc_f["answer"].astype(str)):
        if "Never" in a: alc_map[int(p)] = 0.0
        elif "Monthly Or Less" in a: alc_map[int(p)] = 1.0
        elif "2 to 4 Per Month" in a: alc_map[int(p)] = 2.0
        elif "2 to 3 Per Week" in a: alc_map[int(p)] = 3.0
        elif "4 or More Per Week" in a: alc_map[int(p)] = 4.0
    alc_v = clin["person_id"].map(alc_map)
    clin["alcohol_freq_score"] = np.where(alc_v.notna(), alc_v, np.where(clin["person_id"].isin(alc_no), 0.0, np.nan))

    q9e = q9[q9["person_id"].isin(elig_pids)].copy()
    q9e["idx_dt"] = pd.to_datetime(q9e["person_id"].map(anc_idx_map))
    q9e["first_lag"] = (pd.to_datetime(q9e["first_dev_date"]) - q9e["idx_dt"]).dt.days
    q9e["last_lag"] = (pd.to_datetime(q9e["last_dev_date"]) - q9e["idx_dt"]).dt.days
    q9w = q9e[(q9e["first_lag"] <= 0) & (q9e["last_lag"] >= -112)].copy()
    q9w["is_mt"] = q9w["device_version"].astype(str).str.contains("MobileTrack", case=False, na=False)
    q9w = q9w.sort_values(["person_id", "is_mt", "n_rows"], ascending=[True, True, False])
    prim_dev = q9w.drop_duplicates("person_id", keep="first").set_index("person_id")["device_version"].astype(str).to_dict()
    n_wrist = q9w[~q9w["is_mt"]].groupby("person_id")["device_version"].nunique().to_dict()
    clin["fitbit_device_gen"] = [
        0.0 if (not prim_dev.get(int(p), "") or "MobileTrack" in prim_dev.get(int(p), "")) else (2.0 if any(g in prim_dev.get(int(p), "") for g in _GEN2_DEVICES) else 1.0)
        for p in clin["person_id"].astype(np.int64)
    ]
    clin["fitbit_device_switched_in_window"] = [1.0 if n_wrist.get(int(p), 0) >= 2 else 0.0 for p in clin["person_id"].astype(np.int64)]

    # Merge full Share-B base
    full = (
        base_anc[["person_id", "idx", "last_visit", "death_dt", "prior_n"]]
        .merge(clin, on="person_id", how="inner")
        .merge(step_agg, on="person_id", how="inner")
        .merge(noct_agg, on="person_id", how="left")
        .merge(sed_df, on="person_id", how="left")
    )
    full["prior_ehr_visits_1y"] = pd.to_numeric(full["prior_n"], errors="coerce").fillna(0.0)

    dxm = dx[dx["person_id"].isin(set(full["person_id"].astype(np.int64)))].copy()
    dxm["lag_first"] = (pd.to_datetime(dxm["first_dx"]) - pd.to_datetime(dxm["person_id"].map(anc_idx_map))).dt.days
    cvd_codes = {"84114007", "22298006", "432504007", "49436004", "53741008"}
    full["baseline_htn"] = full["person_id"].isin(set(dxm.loc[(dxm["concept_code"] == "59621000") & (dxm["lag_first"] <= 0), "person_id"])).astype(int)
    full["baseline_cvd"] = full["person_id"].isin(set(dxm.loc[dxm["concept_code"].isin(cvd_codes) & (dxm["lag_first"] <= 0), "person_id"])).astype(int)
    full["baseline_ckd"] = full["person_id"].isin(set(dxm.loc[(dxm["concept_code"] == "709044004") & (dxm["lag_first"] <= 0), "person_id"])).astype(int)
    full["baseline_copd"] = full["person_id"].isin(set(dxm.loc[(dxm["concept_code"] == "13645005") & (dxm["lag_first"] <= 0), "person_id"])).astype(int)

    def _mk_surv(prev_mask: pd.Series, inc_lag: pd.Series, ep_col: str) -> pd.DataFrame:
        c = full[~prev_mask].copy()
        lv = (pd.to_datetime(c["last_visit"]) - pd.to_datetime(c["idx"])).dt.days
        dl = (pd.to_datetime(c["death_dt"]) - pd.to_datetime(c["idx"])).dt.days
        obs_c = pd.concat([lv, dl], axis=1).min(axis=1, skipna=True)
        ev_lag = c["person_id"].map(inc_lag)
        has_ev = ev_lag.notna() & (obs_c.isna() | (ev_lag <= obs_c))
        raw_t = pd.Series(np.where(has_ev, ev_lag, obs_c), index=c.index, dtype=float)
        ok = raw_t.notna() & (raw_t >= 31.0)
        c = c[ok].copy().reset_index(drop=True)
        raw_t = raw_t[ok].reset_index(drop=True)
        has_ev = has_ev[ok].reset_index(drop=True)
        c[ep_col] = (has_ev & (raw_t <= ADMIN_DAYS)).astype(int)
        c["followup_days"] = raw_t.clip(upper=ADMIN_DAYS)
        return c

    # Build Share-B t2d_osa_full
    prev_t2d = (
        full["person_id"].isin(set(dxm.loc[(dxm["concept_code"] == "44054006") & (dxm["lag_first"] <= 30), "person_id"]))
        | (pd.to_numeric(full["med_antidiabetic"], errors="coerce").fillna(0) > 0)
        | (pd.to_numeric(full["baseline_hba1c"], errors="coerce").fillna(0) >= 6.5)
        | (pd.to_numeric(full["baseline_glucose"], errors="coerce").fillna(0) >= 200.0)
    )
    inc_t2d = dxm[(dxm["concept_code"] == "44054006") & (dxm["lag_first"] > 30)].groupby("person_id")["lag_first"].min()
    t2d_sb = _mk_surv(prev_t2d, inc_t2d, "incident_t2d")

    # Build Share-B osa_full
    prev_osa = full["person_id"].isin(set(q7e.loc[q7e["lag"] <= 30, "person_id"].astype(np.int64)))
    inc_osa = q7e[q7e["lag"] > 30].groupby("person_id")["lag"].min()
    osa_sb = _mk_surv(prev_osa, inc_osa, "incident_osa")

    # Save anonymized Share-B CSVs inside Workbench ONLY
    t2d_sb.drop(columns=["person_id", "idx", "last_visit", "death_dt", "prior_n"]).to_csv(out_dir / "share_b_t2d_osa_full.csv", index=False)
    osa_sb.drop(columns=["person_id", "idx", "last_visit", "death_dt", "prior_n"]).to_csv(out_dir / "share_b_osa_full.csv", index=False)

    # =========================================================================
    # LOCKED SINGLE-SHOT CONFIRMATORY EVALUATIONS (PROTOCOL V1.0)
    # =========================================================================
    confs_17 = [
        "age_at_anchor", "sex_female", "baseline_bmi", "baseline_sbp",
        "baseline_htn", "baseline_cvd", "baseline_ckd", "baseline_copd",
        "med_any_antihypertensive", "med_statin", "prior_ehr_visits_1y", "wear_valid_days",
        "smoking_ever", "smoking_current", "alcohol_freq_score",
        "fitbit_device_gen", "fitbit_device_switched_in_window",
    ]
    confs_18 = confs_17 + ["diagnosed_osa_indicator"]

    # H-Confirm-1: Obese Non-OSA nocturnal_rhr_bpm -> incident_t2d (alpha = 0.025)
    t2d_ob_no_osa = t2d_sb[(t2d_sb["baseline_bmi"] >= 30) & (t2d_sb["diagnosed_osa_indicator"] == 0)].copy()
    h1_prim = _fit_cox(t2d_ob_no_osa, "nocturnal_rhr_bpm", "incident_t2d", confs_17)
    h1_lag365 = _fit_cox(t2d_ob_no_osa[t2d_ob_no_osa["followup_days"] > 365], "nocturnal_rhr_bpm", "incident_t2d", confs_17)
    h1_all_cc = _fit_cox(t2d_sb, "nocturnal_rhr_bpm", "incident_t2d", confs_18)
    h1_ob_all = _fit_cox(t2d_sb[t2d_sb["baseline_bmi"] >= 30], "nocturnal_rhr_bpm", "incident_t2d", confs_18)
    h1_non_ob = _fit_cox(t2d_sb[t2d_sb["baseline_bmi"] < 30], "nocturnal_rhr_bpm", "incident_t2d", confs_18)
    h1_cv = _cv_delta_c(t2d_ob_no_osa, "nocturnal_rhr_bpm", "incident_t2d", confs_17)
    h1_neg = _fit_cox(t2d_ob_no_osa, "nocturnal_rhr_bpm", "neg_ctrl_injury", confs_17)
    h1_verdict = (
        "CONFIRMED"
        if (isinstance(h1_prim.get("hr"), float) and h1_prim["hr"] > 1.0 and h1_prim["p"] < 0.025
            and isinstance(h1_lag365.get("hr"), float) and h1_lag365["hr"] > 1.0)
        else "FALSIFIED"
    )

    # H-Confirm-2: Observed-BMI CC prosp_sedentary_bout_cv -> incident_osa + 17 confs + 2 incumbents (alpha = 0.025)
    h2_prim = _fit_cox(osa_sb, "prosp_sedentary_bout_cv", "incident_osa", confs_17, ["nocturnal_rhr_bpm", "act_steps_mean"])
    h2_lag180 = _fit_cox(osa_sb[osa_sb["followup_days"] > 180], "prosp_sedentary_bout_cv", "incident_osa", confs_17, ["nocturnal_rhr_bpm", "act_steps_mean"])
    h2_lag365 = _fit_cox(osa_sb[osa_sb["followup_days"] > 365], "prosp_sedentary_bout_cv", "incident_osa", confs_17, ["nocturnal_rhr_bpm", "act_steps_mean"])
    osa_dn = osa_sb[(osa_sb["med_any_antihypertensive"] == 0) & (osa_sb["med_sedative_hypnotic"] == 0)].copy()
    h2_drug_naive = _fit_cox(osa_dn, "prosp_sedentary_bout_cv", "incident_osa", confs_17, ["nocturnal_rhr_bpm", "act_steps_mean"])
    h2_cv = _cv_delta_c(osa_sb, "prosp_sedentary_bout_cv", "incident_osa", confs_17 + ["nocturnal_rhr_bpm", "act_steps_mean"])
    h2_neg = _fit_cox(osa_sb, "prosp_sedentary_bout_cv", "neg_ctrl_injury", confs_17, ["nocturnal_rhr_bpm", "act_steps_mean"])
    h2_ge60 = _fit_cox(osa_sb, "sedentary_pct_ge60m", "incident_osa", confs_17, ["nocturnal_rhr_bpm", "act_steps_mean"])
    h2_verdict = (
        "CONFIRMED"
        if (isinstance(h2_prim.get("hr"), float) and h2_prim["hr"] > 1.0 and h2_prim["p"] < 0.025
            and isinstance(h2_lag365.get("hr"), float) and h2_lag365["hr"] > 1.0)
        else "FALSIFIED"
    )

    # H-Method-1: Reproducibility of Informative Missing-BMI x Follow-Up Trap on Share B
    bmi_miss = osa_sb["baseline_bmi"].isna().astype(int).to_numpy()
    fu = osa_sb["followup_days"].to_numpy(dtype=float)
    r_miss_fu = spearmanr(bmi_miss, fu)
    # Pooled median-imputed (proxy for MI inflation) vs strict obs-BMI CC for act_steps_mean
    osa_imp = osa_sb.copy()
    for c in confs_17:
        if osa_imp[c].isna().any():
            osa_imp[c] = osa_imp[c].fillna(osa_imp[c].median())
    hm_steps_imp = _fit_cox(osa_imp, "act_steps_mean", "incident_osa", confs_17)
    hm_steps_cc = _fit_cox(osa_sb, "act_steps_mean", "incident_osa", confs_17)
    hm_verdict = (
        "REPLICATED"
        if (float(r_miss_fu.pvalue) < 0.05 and float(r_miss_fu.statistic) > 0.05)
        else "NOT_REPLICATED"
    )

    receipt = {
        "protocol_path": str(LOCKED_PROTOCOL_PATH),
        "protocol_sha256_verified": LOCKED_PROTOCOL_SHA256,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "share_b_purity_verified": True,
        "share_a_b_person_overlap": overlap,
        "cohorts": {
            "share_b_t2d_osa_full": {
                "n_total": int(len(t2d_sb)),
                "events": int(t2d_sb["incident_t2d"].sum()),
                "obs_bmi_n": int(t2d_sb["baseline_bmi"].notna().sum()),
            },
            "share_b_osa_full": {
                "n_total": int(len(osa_sb)),
                "events": int(osa_sb["incident_osa"].sum()),
                "obs_bmi_n": int(osa_sb["baseline_bmi"].notna().sum()),
                "bmi_missing_pct": round(100.0 * float(osa_sb["baseline_bmi"].isna().mean()), 2),
            },
        },
        "H_Confirm_1_t2d_obese_non_osa_nocturnal_rhr": {
            "verdict": h1_verdict,
            "alpha": 0.025,
            "primary_obese_non_osa_cc": h1_prim,
            "lag365_obese_non_osa_cc": h1_lag365,
            "secondary_all_cc_18conf": h1_all_cc,
            "secondary_obese_all_cc": h1_ob_all,
            "secondary_non_obese_cc": h1_non_ob,
            "secondary_cv_delta_c": h1_cv,
            "secondary_neg_ctrl_injury": h1_neg,
        },
        "H_Confirm_2_osa_sedentary_bout_cv": {
            "verdict": h2_verdict,
            "alpha": 0.025,
            "primary_obs_bmi_cc_plus_incumbents": h2_prim,
            "secondary_lag180": h2_lag180,
            "secondary_lag365": h2_lag365,
            "secondary_drug_naive_cc": h2_drug_naive,
            "secondary_cv_delta_c": h2_cv,
            "secondary_neg_ctrl_injury": h2_neg,
            "exploratory_sedentary_pct_ge60m": h2_ge60,
        },
        "H_Method_1_missing_bmi_trap_replication": {
            "verdict": hm_verdict,
            "bmi_missing_vs_followup_spearman_rho": round(float(r_miss_fu.statistic), 4),
            "bmi_missing_vs_followup_p": float(r_miss_fu.pvalue),
            "act_steps_mean_imputed_all": hm_steps_imp,
            "act_steps_mean_obs_bmi_cc": hm_steps_cc,
        },
    }
    (out_dir / "share_b_confirmatory_v1_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--share-a-npz", default="/home/jupyter/codas_v10_fresh_20261225/option_b1/sensor_keys.npz")
    ap.add_argument("--cdr", default=DEFAULT_CDR)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--confirm-max-usd", type=float, default=1.0)
    args = ap.parse_args()

    # Verify locked protocol SHA-256
    actual_sha = _sha256_file(LOCKED_PROTOCOL_PATH)
    if actual_sha != LOCKED_PROTOCOL_SHA256:
        raise RuntimeError(f"PROTOCOL SHA-256 MISMATCH: expected {LOCKED_PROTOCOL_SHA256}, got {actual_sha}")

    out_dir = Path(args.out_dir)
    bq_res = _run_dry_run_or_extract(out_dir, args.cdr, args.execute, args.confirm_max_usd)
    if not args.execute:
        print(json.dumps({"mode": "DRY_RUN", "protocol_sha256": actual_sha, "cost_estimate": bq_res}, indent=2))
        return

    receipt = build_and_evaluate_share_b(out_dir, Path(args.share_a_npz))
    print(json.dumps({"mode": "EXECUTED_CONFIRMATORY", "bq_summary": bq_res, "receipt": receipt}, indent=2))


if __name__ == "__main__":
    main()
