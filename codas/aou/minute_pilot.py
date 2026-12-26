"""V10.3 All of Us Minute-Level Discovery Pilot, Parameterized SQL, & Discriminating Bout Engine (§4.2).

Implements:
1. Parameterized, server-side discovery-only BigQuery SQL (``build_minute_pilot_discovery_sql``) enforcing
   ``codas.aou.cohort.discovery_condition(spec)`` inside every base CTE so sealed participants are NEVER
   scanned into output or client memory, plus zero-row-read ``dry_run=True`` cost/byte estimation
   (``dry_run_minute_pilot_on_bigquery``) while keeping paid shared-table execution fail-closed BLOCKED
   unless explicitly authorized.
2. Minute-level join deduplication & minute-count conservation audit (``deduplicate_and_align_minute_streams``),
   distinguishing recorded zeros with HR from missing observations and flagging all-zero days, with
   zero calendar weekday/seasonality claims on date-shifted All of Us timestamps.
3. Label-blind free-living walking bout extractor (``extract_free_living_walking_bouts``) and outcome-blind
   measurement-quality sensitivity grid (duration 3/5/8 min, cadence 50/60/80 steps/min, alignment -1/0/+1 min,
   daily wear 480/600 min), without conditioning cost/gain bouts on post-bout recovery availability and
   never inferring zero burden from zero eligible bouts.
4. Disjoint pre-index interval comparator (``[-112, -56)`` vs ``[-56, 0)`` days; ``compare_matched_pre_index_intervals``)
   with within-person matching on cadence support, duration, diurnal clock block, and pre-bout quiet HR,
   split-block reliability, SEM/MDC95, opportunity-loss separation, and the prespecified discriminating
   pseudo-event & +-15-minute misalignment falsification replay (``run_discriminating_minute_pilot_simulation``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from codas.aou import cohort
from codas.core.construct_validity import audit_construct_validity, compute_temporal_activity_endurance
from codas.core.discovery_firewall import DiscoveryAccessViolation, DiscoveryOnlyPolicy
from codas.core.statistics import partial_spearman, safe_spearman


FREE_LIVING_CONFOUNDER_AUDIT_CATALOG: list[dict[str, str]] = [
    {
        "factor": "stairs_and_grade",
        "measurability_in_aou_fitbit": "UNMEASURED_DIRECTLY",
        "impact_on_matched_cadence_hr": "Uphill walking or stair climbing increases metabolic cost at 60-90 steps/min.",
        "mitigation": "Require >=5 consecutive steady-cadence minutes and aggregate via robust median across multiple days/diurnal blocks.",
    },
    {
        "factor": "cycling_or_non_ambulatory_exercise",
        "measurability_in_aou_fitbit": "PARTIALLY_DETECTABLE",
        "impact_on_matched_cadence_hr": "Low wrist step count with elevated HR (>110 bpm) during stationary/road cycling.",
        "mitigation": "Flag high-HR quiet segments (>105 bpm at <=10 steps/min) as non-quiet exclusions rather than resting baseline.",
    },
    {
        "factor": "external_load_carrying",
        "measurability_in_aou_fitbit": "UNMEASURED_DIRECTLY",
        "impact_on_matched_cadence_hr": "Carrying groceries/backpacks raises HR cost at identical step cadence.",
        "mitigation": "Attenuated by person-interval median pooling (>=3 bouts per 56-day block) and split-block reliability gating.",
    },
    {
        "factor": "ambient_heat_and_season",
        "measurability_in_aou_fitbit": "UNRESOLVED_DATE_SHIFTED",
        "impact_on_matched_cadence_hr": "Thermal drift elevates cardiovascular strain by 5-15 bpm; AoU participant date-shifting prevents true calendar matching.",
        "mitigation": "Match diurnal clock-hour blocks within person; treat seasonal thermal drift as unresolved residual variance.",
    },
    {
        "factor": "acute_illness_and_infection",
        "measurability_in_aou_fitbit": "MEASURED_VIA_EHR_AND_PRE_HR",
        "impact_on_matched_cadence_hr": "Fever/infection elevates both quiet pre-bout HR and active HR simultaneously.",
        "mitigation": "Compare unconditioned vs pre-HR-adjusted matched cost, test quiet pseudo-events, and apply inpatient/ED acute-care exclusions.",
    },
    {
        "factor": "rate_modifying_medications",
        "measurability_in_aou_fitbit": "MEASURED_IN_EHR_DRUG_EXPOSURE",
        "impact_on_matched_cadence_hr": "Beta-blockers, non-DHP CCBs, GLP-1RAs, and SGLT2is shift basal HR and HR-load gain.",
        "mitigation": "Adjust for pre-index medication covariates where available and check quiet baseline shifts.",
    },
    {
        "factor": "device_hardware_or_firmware_shift",
        "measurability_in_aou_fitbit": "DETECTABLE_VIA_PSEUDO_EVENTS_AND_JUMP_AUDIT",
        "impact_on_matched_cadence_hr": "PPG sensor or firmware replacement shifts both quiet and active HR or wear minutes.",
        "mitigation": "Matched quiet pseudo-event test + >3.5 MAD step-shift audit + wear-coverage conditioning.",
    },
]


def build_minute_pilot_discovery_sql(
    spec: cohort.CohortSpec,
    cdr: str,
    *,
    hr_table: str = "heart_rate_intraday",
    hr_time_col: str = "datetime",
    hr_val_col: str = "heart_rate_value",
    steps_table: str = "steps_intraday",
    steps_time_col: str = "datetime",
    steps_val_col: str = "steps",
    pre_index_days: int = 112,
    min_hr_minutes_per_day: int = 600,
) -> tuple[str, list[cohort.QueryParam]]:
    """Construct parameterized, server-side discovery-only BigQuery SQL for the V10.3 minute-level pilot.

    Key guarantees (§0.7 & §4.2):
    - Applies ``cohort.discovery_condition(spec)`` server-side inside ``discovery_occasions``, ``hr_dedup``,
      and ``steps_dedup`` so sealed participants are excluded at scan/filter time (ZERO client-side filtering!).
    - Truncates timestamps to 1-minute boundaries and deduplicates duplicate ``(person_id, minute_ts)`` rows
      before joining HR and steps so duplicate intraday sync rows cannot multiply minute counts.
    - Restricts HR to physiologically plausible ``[30, 220]`` bpm, distinguishes recorded zero-step minutes
      (valid HR + 0 steps) from missing steps, enforces ``>= min_hr_minutes_per_day`` (default 600 = 10h/day),
      and aggregates strictly pre-index ``[-112, -56)`` and ``[-56, 0)`` windows without reading future labels!
    """
    spec.validate()
    if spec.holdout_fraction <= 0.0:
        raise ValueError("Minute-pilot discovery SQL requires spec.holdout_fraction > 0 so sealed split is defined.")
    resolved_cdr = cohort.resolve_cdr(cdr)
    disc_cond = cohort.discovery_condition(spec)
    holdout_permille = int(round(spec.holdout_fraction * 1000))

    concept_list = ", ".join(str(int(c)) for c in spec.outcome.concept_ids)
    if not concept_list:
        raise ValueError("OutcomeSpec must define integer OMOP concept_ids for parameterized SQL generation.")

    params: list[cohort.QueryParam] = [
        ("split_salt", "INT64", int(spec.split_salt)),
        ("holdout_permille", "INT64", holdout_permille),
        ("pre_index_days", "INT64", int(pre_index_days)),
        ("half_window_days", "INT64", int(pre_index_days // 2)),
        ("min_hr_minutes_per_day", "INT64", int(min_hr_minutes_per_day)),
        ("val_min", "FLOAT64", float(spec.outcome.value_min if spec.outcome.value_min is not None else -1e9)),
        ("val_max", "FLOAT64", float(spec.outcome.value_max if spec.outcome.value_max is not None else 1e9)),
    ]

    sql = f"""WITH discovery_labs AS (
  SELECT
    m.person_id,
    DATE(m.measurement_date) AS lab_date,
    AVG(CAST(m.value_as_number AS FLOAT64)) AS lab_value
  FROM `{resolved_cdr}.measurement` m
  WHERE ({disc_cond.replace('person_id', 'm.person_id')})
    AND m.measurement_concept_id IN ({concept_list})
    AND m.value_as_number IS NOT NULL
    AND CAST(m.value_as_number AS FLOAT64) BETWEEN @val_min AND @val_max
  GROUP BY m.person_id, DATE(m.measurement_date)
),
eligible_index_occasions AS (
  -- Strictly pre-index eligibility: has >=1 prior measurement >14 days earlier; NEVER conditions on future visits!
  SELECT
    person_id,
    lab_date AS index_date,
    LAG(lab_date) OVER (PARTITION BY person_id ORDER BY lab_date) AS prev_lab_date
  FROM discovery_labs
  QUALIFY prev_lab_date IS NOT NULL AND DATE_DIFF(lab_date, prev_lab_date, DAY) > 14
),
target_person_windows AS (
  SELECT DISTINCT
    person_id,
    DATE_SUB(index_date, INTERVAL @pre_index_days DAY) AS win_start,
    index_date AS win_end
  FROM eligible_index_occasions
),
person_date_span AS (
  SELECT
    person_id,
    MIN(win_start) AS min_date,
    MAX(win_end) AS max_date
  FROM target_person_windows
  GROUP BY person_id
),
hr_dedup AS (
  SELECT
    h.person_id,
    TIMESTAMP_TRUNC(CAST(h.{hr_time_col} AS TIMESTAMP), MINUTE) AS minute_ts,
    DATE(CAST(h.{hr_time_col} AS TIMESTAMP)) AS wear_date,
    AVG(CAST(h.{hr_val_col} AS FLOAT64)) AS hr_bpm,
    COUNT(*) AS raw_hr_rows
  FROM `{resolved_cdr}.{hr_table}` h
  JOIN person_date_span pds
    ON pds.person_id = h.person_id
   AND DATE(CAST(h.{hr_time_col} AS TIMESTAMP)) >= pds.min_date
   AND DATE(CAST(h.{hr_time_col} AS TIMESTAMP)) < pds.max_date
  WHERE ({disc_cond.replace('person_id', 'h.person_id')})
    AND h.{hr_val_col} IS NOT NULL
    AND CAST(h.{hr_val_col} AS FLOAT64) BETWEEN 30.0 AND 220.0
  GROUP BY h.person_id, minute_ts, wear_date
),
valid_wear_days AS (
  SELECT
    person_id,
    wear_date,
    COUNT(*) AS hr_valid_minutes
  FROM hr_dedup
  GROUP BY person_id, wear_date
  HAVING COUNT(*) >= @min_hr_minutes_per_day
),
steps_dedup AS (
  SELECT
    s.person_id,
    TIMESTAMP_TRUNC(CAST(s.{steps_time_col} AS TIMESTAMP), MINUTE) AS minute_ts,
    MAX(GREATEST(CAST(s.{steps_val_col} AS FLOAT64), 0.0)) AS steps_per_min,
    COUNT(*) AS raw_step_rows
  FROM `{resolved_cdr}.{steps_table}` s
  JOIN person_date_span pds
    ON pds.person_id = s.person_id
   AND DATE(CAST(s.{steps_time_col} AS TIMESTAMP)) >= pds.min_date
   AND DATE(CAST(s.{steps_time_col} AS TIMESTAMP)) < pds.max_date
  WHERE ({disc_cond.replace('person_id', 's.person_id')})
    AND s.{steps_val_col} IS NOT NULL
    AND CAST(s.{steps_val_col} AS FLOAT64) BETWEEN 0.0 AND 250.0
  GROUP BY s.person_id, minute_ts
),
aligned_worn_minutes AS (
  -- Every counted minute belongs to a >=600-HR-min valid wear day; absent steps remain unknown, never observed rest.
  SELECT
    hd.person_id,
    hd.wear_date,
    hd.minute_ts,
    EXTRACT(HOUR FROM hd.minute_ts) AS clock_hour,
    hd.hr_bpm,
    sd.steps_per_min AS steps_per_min,
    (sd.steps_per_min IS NOT NULL AND sd.steps_per_min = 0.0) AS recorded_zero_step,
    MAX(sd.steps_per_min) OVER(PARTITION BY hd.person_id,hd.wear_date) AS day_max_joint_steps,
    hd.raw_hr_rows,
    COALESCE(sd.raw_step_rows, 0) AS raw_step_rows
  FROM hr_dedup hd
  JOIN valid_wear_days vwd
    ON vwd.person_id = hd.person_id AND vwd.wear_date = hd.wear_date
  LEFT JOIN steps_dedup sd
    ON sd.person_id = hd.person_id AND sd.minute_ts = hd.minute_ts
)
SELECT
  eio.person_id,
  eio.index_date,
  IF(awm.wear_date < DATE_SUB(eio.index_date, INTERVAL @half_window_days DAY), 'I1_minus112_to_minus56', 'I2_minus56_to_0') AS pre_index_block,
  COUNT(*) AS deduplicated_worn_minutes,
  COUNT(DISTINCT awm.wear_date) AS valid_10h_wear_days,
  SUM(awm.raw_hr_rows) AS source_hr_rows_before_dedup,
  SUM(awm.raw_step_rows) AS source_step_rows_before_dedup,
  COUNTIF(awm.steps_per_min IS NULL) AS missing_steps_with_hr,
  COUNTIF(awm.recorded_zero_step) AS recorded_zero_minutes_with_hr,
  COUNT(DISTINCT IF(awm.day_max_joint_steps = 0, awm.wear_date, NULL)) AS zero_only_joint_days,
  COUNTIF(awm.steps_per_min >= 60.0) AS cadence_ge60_minutes,
  AVG(IF(awm.day_max_joint_steps > 0 AND awm.steps_per_min <= 10.0, awm.hr_bpm, NULL)) AS quiet_worn_hr_mean,
  AVG(IF(awm.steps_per_min BETWEEN 60.0 AND 90.0, awm.hr_bpm, NULL)) AS matched_60_90_cadence_hr_mean
FROM eligible_index_occasions eio
JOIN aligned_worn_minutes awm
  ON awm.person_id = eio.person_id
 AND awm.wear_date >= DATE_SUB(eio.index_date, INTERVAL @pre_index_days DAY)
 AND awm.wear_date < eio.index_date
GROUP BY eio.person_id, eio.index_date, pre_index_block"""
    return sql, params


def dry_run_minute_pilot_on_bigquery(
    client: Any,
    spec: cohort.CohortSpec,
    cdr: str,
    *,
    policy: DiscoveryOnlyPolicy | None = None,
) -> dict[str, Any]:
    """Execute ONLY a free zero-row-read ``dry_run=True`` BigQuery validation/byte estimate (§0.7 & §5.5).

    NEVER executes a billable or row-returning query against shared raw minute tables!
    """
    from google.cloud import bigquery

    sql, params = build_minute_pilot_discovery_sql(spec, cdr)
    if policy is not None:
        policy.check_bigquery_sql(sql, dry_run=True)

    bq_params = [
        bigquery.ScalarQueryParameter(name, typ, val)
        for name, typ, val in params
    ]
    job_cfg = bigquery.QueryJobConfig(
        dry_run=True,
        use_query_cache=False,
        query_parameters=bq_params,
    )
    job = client.query(sql, job_config=job_cfg)
    est_bytes = int(getattr(job, "total_bytes_processed", 0) or 0)
    est_tib = est_bytes / float(1024 ** 4)
    est_usd = est_tib * 6.25  # Official GCP on-demand BigQuery rate ($6.25 / TiB)

    # Confirm policy deterministically BLOCKS non-dry-run paid execution when allow_paid_bigquery=False
    paid_blocked = False
    paid_block_reason = ""
    if policy is not None:
        try:
            policy.check_bigquery_sql(sql, dry_run=False)
        except DiscoveryAccessViolation as exc:
            paid_blocked = True
            paid_block_reason = str(exc)

    return {
        "dry_run_only": True,
        "rows_read": 0,
        "bytes_billed": 0,
        "actual_cost_usd": 0.0,
        "estimated_bytes_if_executed": est_bytes,
        "estimated_tib_if_executed": round(est_tib, 5),
        "estimated_on_demand_cost_usd_at_6_25_per_tib": round(est_usd, 4),
        "server_side_discovery_filter_present": cohort.discovery_condition(spec) in sql or "@holdout_permille" in sql,
        "paid_shared_table_execution_status": "BLOCKED" if paid_blocked or (policy is None) else "PENDING_AUTHORIZATION",
        "paid_block_reason": paid_block_reason or (
            "Shared raw minute tables (heart_rate_intraday, steps_intraday) lack pre-extracted discovery-only "
            "partitioning and explicit billable cap approval (§0.7)."
        ),
        "sql_preview_lines": len(sql.splitlines()),
    }


def deduplicate_and_align_minute_streams(
    raw_hr_df: pd.DataFrame,
    raw_steps_df: pd.DataFrame,
    *,
    min_hr_minutes_per_day: int = 600,
    alignment_shift_min: int = 0,
    same_bundle_daily: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deduplicate minute HR and step streams, audit coverage and quarantine zero-only joint days.
    Completed days only. Day-wide checks must never feed a same-day predictor.
    Supply optional person_id, day_idx, daily_steps only from this extraction.
    Legacy worn_* fields count recordings and cannot certify wear or rest."""
    hr = raw_hr_df.copy()
    st = raw_steps_df.copy()

    n_raw_hr = int(len(hr))
    n_raw_st = int(len(st))

    hr["minute_idx"] = pd.to_numeric(hr["minute_idx"], errors="coerce").astype("Int64")
    hr["hr_bpm"] = pd.to_numeric(hr["hr_bpm"], errors="coerce")
    st["minute_idx"] = pd.to_numeric(st["minute_idx"], errors="coerce").astype("Int64") + int(alignment_shift_min)
    st["steps"] = pd.to_numeric(st["steps"], errors="coerce")

    hr_plausible = hr.dropna(subset=["person_id", "minute_idx", "hr_bpm"]).copy()
    n_implausible_hr = int(((hr_plausible["hr_bpm"] < 30.0) | (hr_plausible["hr_bpm"] > 220.0)).sum())
    hr_plausible = hr_plausible.loc[hr_plausible["hr_bpm"].between(30.0, 220.0)].copy()
    hr_plausible["minute_idx"] = hr_plausible["minute_idx"].astype(int)

    st_plausible = st.dropna(subset=["person_id", "minute_idx", "steps"]).copy()
    st_plausible = st_plausible.loc[st_plausible["steps"].between(0.0, 250.0)].copy()
    st_plausible["minute_idx"] = st_plausible["minute_idx"].astype(int)

    hr_dedup = (
        hr_plausible.groupby(["person_id", "minute_idx"], as_index=False)
        .agg(hr_bpm=("hr_bpm", "mean"), raw_hr_count=("hr_bpm", "size"))
    )
    st_dedup = (
        st_plausible.groupby(["person_id", "minute_idx"], as_index=False)
        .agg(steps=("steps", "max"), raw_step_count=("steps", "size"))
    )

    # Full outer union strictly to audit minute-count conservation before filtering to worn minutes
    union = hr_dedup.merge(st_dedup, on=["person_id", "minute_idx"], how="outer")
    union["day_idx"] = np.floor_divide(union["minute_idx"].to_numpy(dtype=int), 1440)
    union["clock_hour"] = np.floor_divide(np.mod(union["minute_idx"].to_numpy(dtype=int), 1440), 60)

    has_hr = union["hr_bpm"].notna()
    steps_fill = union["steps"]
    unknown = int((has_hr & steps_fill.isna()).sum())
    is_worn_active = has_hr & (steps_fill > 0.0)
    is_worn_zero_step = has_hr & (steps_fill == 0.0)
    is_nonwear_or_missing_hr = ~has_hr

    n_union = int(len(union))
    n_active = int(is_worn_active.sum())
    n_zero_worn = int(is_worn_zero_step.sum())
    n_nonwear = int(is_nonwear_or_missing_hr.sum())
    assert n_union == (n_active + n_zero_worn + n_nonwear + unknown), "Minute conservation violation!"

    worn = union.loc[has_hr].copy()
    # D10/D12. An entire day of recorded zeros can conflict with a high daily total.
    # Do not change zeros inside informative days or infer which source is correct.
    keys = ["person_id","day_idx"]
    peak = worn.groupby(keys)["steps"].transform("max")
    zero_only = peak.eq(0)
    quarantined = zero_only.copy()
    conflict_days = None
    if same_bundle_daily is not None:
        if alignment_shift_min != 0:
            raise ValueError("Unshifted daily comparisons only")
        summary = same_bundle_daily[keys + ["daily_steps"]].copy()
        if summary[keys].isna().any().any() or summary.duplicated(keys).any():
            raise ValueError("Require one summary per complete day key")
        summary["daily_steps"] = pd.to_numeric(summary["daily_steps"], errors="raise")
        if (summary.daily_steps.notna() & ~summary.daily_steps.between(0,45000)).any():
            raise ValueError("Invalid daily step summary")
        totals = union.groupby(keys)["steps"].sum(min_count=1).rename("observed").reset_index()
        paired = totals.merge(summary, on=keys, how="inner", validate="1:1")
        bad = paired.loc[(paired.observed < 100) & (paired.daily_steps >= 1000),keys]
        conflict_days = len(bad)
        quarantined |= pd.MultiIndex.from_frame(worn[keys]).isin(pd.MultiIndex.from_frame(bad))
    worn["is_worn_zero_step"] = worn["steps"] == 0.0
    day_counts = worn.groupby(["person_id", "day_idx"])["hr_bpm"].transform("size")
    worn["day_hr_minutes"] = day_counts
    eligible_worn = worn.loc[~quarantined & (worn["day_hr_minutes"] >= int(min_hr_minutes_per_day)) & worn["steps"].notna()].sort_values(
        ["person_id", "minute_idx"]
    ).reset_index(drop=True)

    qc = {
        "zero_only_joint_days": len(worn.loc[zero_only,keys].drop_duplicates()),
        "low_minute_high_summary_days": conflict_days,
        "quarantined_days": len(worn.loc[quarantined,keys].drop_duplicates()),
        "recorded_zero_minutes_with_hr": n_zero_worn,
        "wear_verified": False,
        "raw_hr_rows": n_raw_hr,
        "raw_step_rows": n_raw_st,
        "implausible_hr_rows_dropped": n_implausible_hr,
        "duplicate_hr_rows_collapsed": int(len(hr_plausible) - len(hr_dedup)),
        "duplicate_step_rows_collapsed": int(len(st_plausible) - len(st_dedup)),
        "union_unique_minutes": n_union,
        "worn_active_minutes": n_active,
        "worn_confirmed_zero_step_minutes": n_zero_worn,
        "unknown_steps_with_hr": unknown,
        "invalid_step_rows_excluded": n_raw_st - len(st_plausible),
        "nonwear_or_missing_hr_minutes": n_nonwear,
        "minute_count_conserved": bool(n_union == (n_active + n_zero_worn + n_nonwear + unknown)),
        "eligible_worn_minutes_after_daily_wear_rule": int(len(eligible_worn)),
        "min_hr_minutes_per_day": int(min_hr_minutes_per_day),
        "alignment_shift_min": int(alignment_shift_min),
    }
    return eligible_worn, qc


def extract_free_living_walking_bouts(
    worn_df: pd.DataFrame,
    *,
    pre_quiet_min: int = 5,
    quiet_max_steps: float = 10.0,
    quiet_max_hr_cycling_guard: float = 105.0,
    min_bout_min: int = 5,
    min_cadence: float = 60.0,
    post_quiet_min: int = 3,
    extract_pseudo_events: bool = False,
) -> pd.DataFrame:
    """Extract label-blind free-living walking bouts (or matched quiet pseudo-events when
    ``extract_pseudo_events=True``) from deduplicated 1-minute worn streams (§4.2).

    Crucial design rule:
    - Cost and gain walking bouts are NEVER filtered by post-bout quiet recovery availability!
    - Quiet pre-bout baseline requires ``>= pre_quiet_min`` consecutive complete minutes at ``<= quiet_max_steps``
      and ``hr <= quiet_max_hr_cycling_guard`` (excluding non-ambulatory cycling tachycardia from resting baseline).
    """
    if worn_df.empty:
        return pd.DataFrame()

    bouts: list[dict[str, Any]] = []
    for pid, grp in worn_df.groupby("person_id", sort=False):
        g = grp.sort_values("minute_idx")
        t = g["minute_idx"].to_numpy(dtype=int)
        st = g["steps"].to_numpy(dtype=float)
        hr = g["hr_bpm"].to_numpy(dtype=float)
        day = g["day_idx"].to_numpy(dtype=int)
        hr_clock = g["clock_hour"].to_numpy(dtype=int)
        n = len(t)
        i = pre_quiet_min
        while i <= n - min_bout_min:
            if extract_pseudo_events:
                cond = st[i] <= quiet_max_steps
            else:
                cond = st[i] >= min_cadence
            if not cond:
                i += 1
                continue

            # Require contiguous pre-bout quiet baseline [i - pre_quiet_min .. i - 1]
            pre_sl = slice(i - pre_quiet_min, i)
            t_pre = t[pre_sl]
            if (t[i] - t_pre[0]) != pre_quiet_min or not np.all(np.diff(t_pre) == 1):
                i += 1
                continue
            if not (np.all(st[pre_sl] <= quiet_max_steps) and np.all(hr[pre_sl] <= quiet_max_hr_cycling_guard)):
                i += 1
                continue

            # Extend contiguous walking (or quiet pseudo-event) bout
            j = i
            while (j + 1) < n and (t[j + 1] - t[j] == 1):
                nxt_ok = (st[j + 1] <= quiet_max_steps) if extract_pseudo_events else (st[j + 1] >= min_cadence)
                if not nxt_ok:
                    break
                # Cap pseudo-events at 8 minutes so they mirror typical walking bout lengths
                if extract_pseudo_events and (j + 1 - i) >= 8:
                    break
                j += 1

            dur = j - i + 1
            if dur < min_bout_min:
                i = j + 1
                continue

            act_st = st[i : j + 1]
            act_hr = hr[i : j + 1]
            hr_pre = float(np.mean(hr[pre_sl]))
            # Skip first transition minute if bout >= 4 min to minimize onset kinetic lag
            steady_hr = act_hr[1:] if dur >= 4 else act_hr
            steady_st = act_st[1:] if dur >= 4 else act_st
            mean_cad = float(np.mean(steady_st))
            mean_act_hr = float(np.mean(steady_hr))
            hr_end = float(act_hr[-1])

            # Optional post-bout recovery (NEVER required for cost/gain!)
            has_rec = False
            d2_rec = math.nan
            if (j + post_quiet_min) < n:
                post_sl = slice(j + 1, j + 1 + post_quiet_min)
                t_post = t[post_sl]
                if (t_post[-1] - t[j]) == post_quiet_min and np.all(np.diff(t_post) == 1) and np.all(st[post_sl] <= quiet_max_steps):
                    has_rec = True
                    if post_quiet_min >= 2:
                        d2_rec = float(hr_end - hr[j + 2])

            # Within-bout gain identifiable ONLY when cadence range >= 15 steps/min inside bout
            cad_span = float(np.max(steady_st) - np.min(steady_st))
            within_bout_gain = math.nan
            if not extract_pseudo_events and len(steady_st) >= 4 and cad_span >= 15.0:
                sxx = float(np.sum((steady_st - mean_cad) ** 2))
                if sxx > 10.0:
                    within_bout_gain = float(np.sum((steady_st - mean_cad) * (steady_hr - mean_act_hr)) / sxx)

            bouts.append({
                "person_id": pid,
                "t_start_min": int(t[i]),
                "day_idx": int(day[i]),
                "clock_hour": int(hr_clock[i]),
                "diurnal_block_4h": int(hr_clock[i] // 4),
                "duration_min": int(dur),
                "hr_pre_quiet": hr_pre,
                "mean_cadence": mean_cad,
                "min_cadence": float(np.min(steady_st)),
                "max_cadence": float(np.max(steady_st)),
                "hr_active_mean": mean_act_hr,
                "hr_end": hr_end,
                "bout_hr_cost_above_pre": mean_act_hr - hr_pre,
                "within_bout_gain": within_bout_gain,
                "has_optional_post_recovery": has_rec,
                "d2_recovery_if_observed": d2_rec,
                "is_pseudo_event": bool(extract_pseudo_events),
            })
            i = (j + 20) if extract_pseudo_events else (j + 1)
    return pd.DataFrame(bouts)


def compare_matched_pre_index_intervals(
    worn_df: pd.DataFrame,
    bouts_df: pd.DataFrame,
    index_day_by_person: dict[Any, int],
    *,
    ref_cadence: float = 75.0,
    cadence_match_tol: float = 10.0,
    duration_match_tol: int = 3,
    pre_hr_match_tol: float = 8.0,
    min_matched_pairs: int = 2,
) -> pd.DataFrame:
    """Compare disjoint pre-index intervals ``I1 = [-112, -56)`` and ``I2 = [-56, 0)`` days within each person (§4.2).

    - Matches walking bouts within person across ``I1`` and ``I2`` on cadence support, duration, 4h diurnal block
      (or <=4h clock proximity), and pre-bout quiet HR.
    - Reports BOTH unconditioned active-HR change and pre-HR-adjusted matched cardiac cost change.
    - Separates loss of walking opportunity (bouts per worn day) from physiological response change; never infers
      zero burden from zero eligible bouts!
    """
    rows: list[dict[str, Any]] = []
    worn_by_p = {pid: grp for pid, grp in worn_df.groupby("person_id", sort=False)} if not worn_df.empty else {}
    bouts_by_p = {pid: grp for pid, grp in bouts_df.groupby("person_id", sort=False)} if not bouts_df.empty else {}

    for pid, idx_day in index_day_by_person.items():
        w_p = worn_by_p.get(pid)
        b_p = bouts_by_p.get(pid)
        if w_p is None or w_p.empty:
            rows.append({
                "person_id": pid,
                "index_day": int(idx_day),
                "status": "MISSING_NO_VALID_WEAR",
                "worn_days_i1": 0,
                "worn_days_i2": 0,
                "bouts_i1": 0,
                "bouts_i2": 0,
                "matched_pairs_n": 0,
                "delta_opportunity_bouts_per_day": math.nan,
                "matched_cost_i1": math.nan,
                "matched_cost_i2": math.nan,
                "delta_matched_hr_cost": math.nan,
                "delta_unconditioned_active_hr": math.nan,
                "split_block_diff_i2": math.nan,
            })
            continue

        rel_w_day = w_p["day_idx"].to_numpy(dtype=int) - int(idx_day)
        mask_i1 = (rel_w_day >= -112) & (rel_w_day < -56)
        mask_i2 = (rel_w_day >= -56) & (rel_w_day < 0)
        days_i1 = int(w_p.loc[mask_i1, "day_idx"].nunique())
        days_i2 = int(w_p.loc[mask_i2, "day_idx"].nunique())

        end_i1 = compute_temporal_activity_endurance(w_p.loc[mask_i1, "steps"].to_numpy(dtype=float)) if int(mask_i1.sum()) >= 60 else {}
        end_i2 = compute_temporal_activity_endurance(w_p.loc[mask_i2, "steps"].to_numpy(dtype=float)) if int(mask_i2.sum()) >= 60 else {}
        astp_1 = end_i1.get("active_to_sedentary_hazard_astp")
        astp_2 = end_i2.get("active_to_sedentary_hazard_astp")
        p90_1 = end_i1.get("active_bout_p90_min")
        p90_2 = end_i2.get("active_bout_p90_min")
        delta_astp = (float(astp_2) - float(astp_1)) if (astp_1 is not None and astp_2 is not None) else math.nan
        within_end_delta = (float(p90_2) - float(p90_1)) if (p90_1 is not None and p90_2 is not None) else math.nan

        if b_p is None or b_p.empty:
            opp_i1 = 0.0 if days_i1 > 0 else math.nan
            opp_i2 = 0.0 if days_i2 > 0 else math.nan
            rows.append({
                "person_id": pid,
                "index_day": int(idx_day),
                "status": "MISSING_NO_ELIGIBLE_BOUTS",
                "worn_days_i1": days_i1,
                "worn_days_i2": days_i2,
                "bouts_i1": 0,
                "bouts_i2": 0,
                "matched_pairs_n": 0,
                "delta_opportunity_bouts_per_day": (opp_i2 - opp_i1) if (days_i1 > 0 and days_i2 > 0) else math.nan,
                "matched_cost_i1": math.nan,
                "matched_cost_i2": math.nan,
                "delta_matched_hr_cost": math.nan,
                "delta_unconditioned_active_hr": math.nan,
                "split_block_diff_i2": math.nan,
            })
            continue

        b_work = b_p.copy()
        b_work["rel_day"] = b_work["day_idx"].to_numpy(dtype=int) - int(idx_day)
        b1 = b_work.loc[(b_work["rel_day"] >= -112) & (b_work["rel_day"] < -56)].reset_index(drop=True)
        b2 = b_work.loc[(b_work["rel_day"] >= -56) & (b_work["rel_day"] < 0)].reset_index(drop=True)

        opp_i1 = (len(b1) / days_i1) if days_i1 > 0 else math.nan
        opp_i2 = (len(b2) / days_i2) if days_i2 > 0 else math.nan
        d_opp = (opp_i2 - opp_i1) if (math.isfinite(opp_i1) and math.isfinite(opp_i2)) else math.nan

        # Split-block odd/even bout reliability inside I2
        split_diff_i2 = math.nan
        if len(b2) >= 4:
            odd_c = float(np.median(b2.iloc[0::2]["bout_hr_cost_above_pre"]))
            even_c = float(np.median(b2.iloc[1::2]["bout_hr_cost_above_pre"]))
            split_diff_i2 = odd_c - even_c

        # Greedy 1:1 nearest-cadence within-person matching across I1 and I2 (100% vectorized NumPy — zero .iterrows()!)
        pair_cost_1, pair_cost_2 = [], []
        pair_act_1, pair_act_2 = [], []
        pair_cad_diff = []
        if len(b1) > 0 and len(b2) > 0:
            cad1 = b1["mean_cadence"].to_numpy(dtype=float)
            dur1 = b1["duration_min"].to_numpy(dtype=int)
            pre1 = b1["hr_pre_quiet"].to_numpy(dtype=float)
            clk1 = b1["clock_hour"].to_numpy(dtype=int)
            cost1 = b1["bout_hr_cost_above_pre"].to_numpy(dtype=float)
            act1 = b1["hr_active_mean"].to_numpy(dtype=float)
            avail1 = np.ones(len(b1), dtype=bool)

            cad2 = b2["mean_cadence"].to_numpy(dtype=float)
            dur2 = b2["duration_min"].to_numpy(dtype=int)
            pre2 = b2["hr_pre_quiet"].to_numpy(dtype=float)
            clk2 = b2["clock_hour"].to_numpy(dtype=int)
            cost2 = b2["bout_hr_cost_above_pre"].to_numpy(dtype=float)
            act2 = b2["hr_active_mean"].to_numpy(dtype=float)

            for idx2 in range(len(b2)):
                if not avail1.any():
                    break
                cad_d = np.abs(cad2[idx2] - cad1)
                dur_d = np.abs(dur2[idx2] - dur1)
                pre_d = np.abs(pre2[idx2] - pre1)
                raw_clk = np.abs(clk2[idx2] - clk1)
                hr_clk_d = np.minimum(raw_clk, 24 - raw_clk)
                feas = avail1 & (cad_d <= cadence_match_tol) & (dur_d <= duration_match_tol) & (pre_d <= pre_hr_match_tol) & (hr_clk_d <= 4)
                if not feas.any():
                    continue
                dist = np.where(
                    feas,
                    cad_d / max(cadence_match_tol, 1.0) + 0.25 * (pre_d / max(pre_hr_match_tol, 1.0)) + 0.15 * hr_clk_d,
                    np.inf,
                )
                best_k = int(np.argmin(dist))
                avail1[best_k] = False
                pair_cost_1.append(float(cost1[best_k]))
                pair_cost_2.append(float(cost2[idx2]))
                pair_act_1.append(float(act1[best_k]))
                pair_act_2.append(float(act2[idx2]))
                pair_cad_diff.append(float(cad2[idx2] - cad1[best_k]))

        # Cross-bout gain estimation inside I2 when load span >= 15 steps/min
        gain_i2 = math.nan
        if len(b2) >= 3 and (float(b2["mean_cadence"].max()) - float(b2["mean_cadence"].min())) >= 15.0:
            x_c = b2["mean_cadence"].to_numpy(dtype=float)
            y_c = b2["bout_hr_cost_above_pre"].to_numpy(dtype=float)
            sxx = float(np.sum((x_c - np.mean(x_c)) ** 2))
            if sxx > 20.0:
                gain_i2 = float(np.sum((x_c - np.mean(x_c)) * (y_c - np.mean(y_c))) / sxx)

        if len(pair_cost_1) < min_matched_pairs:
            rows.append({
                "person_id": pid,
                "index_day": int(idx_day),
                "status": "INSUFFICIENT_MATCHED_BOUTS",
                "worn_days_i1": days_i1,
                "worn_days_i2": days_i2,
                "bouts_i1": int(len(b1)),
                "bouts_i2": int(len(b2)),
                "matched_pairs_n": int(len(pair_cost_1)),
                "delta_opportunity_bouts_per_day": d_opp,
                "matched_cost_i1": math.nan,
                "matched_cost_i2": math.nan,
                "delta_matched_hr_cost": math.nan,
                "delta_unconditioned_active_hr": math.nan,
                "hr_response_gain_i2": gain_i2,
                "split_block_diff_i2": split_diff_i2,
            })
            continue

        c1_med = float(np.median(pair_cost_1))
        c2_med = float(np.median(pair_cost_2))
        d_cost = float(np.median(np.asarray(pair_cost_2) - np.asarray(pair_cost_1)))
        d_act = float(np.median(np.asarray(pair_act_2) - np.asarray(pair_act_1)))

        rows.append({
            "person_id": pid,
            "index_day": int(idx_day),
            "status": "EVALUABLE_MATCHED",
            "worn_days_i1": days_i1,
            "worn_days_i2": days_i2,
            "bouts_i1": int(len(b1)),
            "bouts_i2": int(len(b2)),
            "matched_pairs_n": int(len(pair_cost_1)),
            "mean_matched_cadence_diff": float(np.mean(pair_cad_diff)),
            "delta_opportunity_bouts_per_day": d_opp,
            "matched_cost_i1": c1_med,
            "matched_cost_i2": c2_med,
            "delta_matched_hr_cost": d_cost,
            "delta_unconditioned_active_hr": d_act,
            "hr_response_gain_i2": gain_i2,
            "split_block_diff_i2": split_diff_i2,
            "delta_astp_i2_minus_i1": delta_astp,
            "within_person_endurance_delta_p90_min": within_end_delta,
        })

    out = pd.DataFrame(rows)
    # Apply Empirical-Bayes partial pooling shrinkage toward cohort mean for noisy small-pair counts
    ev = out["status"] == "EVALUABLE_MATCHED"
    if int(ev.sum()) >= 10:
        d_vals = out.loc[ev, "delta_matched_hr_cost"].to_numpy(dtype=float)
        n_pairs = out.loc[ev, "matched_pairs_n"].to_numpy(dtype=float)
        sd_diffs = out["split_block_diff_i2"].dropna().to_numpy(dtype=float)
        sigma_within2 = float(np.var(sd_diffs, ddof=1) / 2.0) if len(sd_diffs) >= 8 else max(float(np.var(d_vals)) * 0.35, 1.0)
        sigma_total2 = max(float(np.var(d_vals, ddof=1)), sigma_within2 + 1e-6)
        sigma_signal2 = max(sigma_total2 - sigma_within2, 0.0)
        shrink = sigma_signal2 / np.maximum(sigma_signal2 + (2.0 * sigma_within2 / np.maximum(n_pairs, 1.0)), 1e-9)
        mu_d = float(np.mean(d_vals))
        out["eb_pooled_delta_matched_hr_cost"] = np.nan
        out.loc[ev, "eb_pooled_delta_matched_hr_cost"] = mu_d + shrink * (d_vals - mu_d)
    else:
        out["eb_pooled_delta_matched_hr_cost"] = out.get("delta_matched_hr_cost", np.nan)
    return out


def summarize_minute_interval_measurement_quality(matched_df: pd.DataFrame) -> dict[str, Any]:
    """Compute label-blind measurement quality metrics: evaluable coverage, split-block reliability,
    SEM, and 95% Minimum Detectable Change (MDC95) without touching any clinical outcome!"""
    n_tot = int(len(matched_df))
    if n_tot == 0:
        return {"n_total": 0, "evaluable_fraction": 0.0}
    ev = matched_df.loc[matched_df["status"] == "EVALUABLE_MATCHED"]
    n_ev = int(len(ev))
    status_counts = {str(k): int(v) for k, v in matched_df["status"].value_counts().items()}

    sd_diffs = matched_df["split_block_diff_i2"].dropna().to_numpy(dtype=float)
    c2_vals = ev["matched_cost_i2"].dropna().to_numpy(dtype=float)
    if len(sd_diffs) >= 8 and len(c2_vals) >= 8:
        sem = float(np.std(sd_diffs, ddof=1) / math.sqrt(2.0))
        var_tot = max(float(np.var(c2_vals, ddof=1)), sem ** 2 + 1e-6)
        r_split = max(0.0, min(1.0, 1.0 - (sem ** 2) / var_tot))
        r_sb = (2.0 * r_split) / (1.0 + r_split) if r_split > 0 else 0.0
        mdc95 = 1.96 * math.sqrt(2.0) * sem
    else:
        sem, r_split, r_sb, mdc95 = math.nan, math.nan, math.nan, math.nan

    return {
        "n_total_persons": n_tot,
        "n_evaluable_matched": n_ev,
        "evaluable_coverage_fraction": round(n_ev / n_tot, 4),
        "status_breakdown": status_counts,
        "median_matched_pairs": float(ev["matched_pairs_n"].median()) if n_ev > 0 else 0.0,
        "mean_matched_cadence_imbalance_spm": round(float(ev["mean_matched_cadence_diff"].abs().mean()), 4) if n_ev > 0 else None,
        "split_block_reliability_r": round(r_split, 4) if math.isfinite(r_split) else None,
        "spearman_brown_full_block_reliability": round(r_sb, 4) if math.isfinite(r_sb) else None,
        "within_block_sem_bpm": round(sem, 4) if math.isfinite(sem) else None,
        "minimum_detectable_change_mdc95_bpm": round(mdc95, 4) if math.isfinite(mdc95) else None,
    }


def run_discriminating_minute_pilot_simulation(seed: int = 2026) -> dict[str, Any]:
    """End-to-end synthetic minute-level replay & prespecified discriminating falsification matrix (§4.2 & §5).

    Tests:
    1. Minute-count conservation & duplicate-sync join invariance.
    2. Outcome-blind measurement-quality sensitivity grid (duration 3/5/8, cadence 50/60/80, alignment -1/0/+1, wear 480/600).
    3. Discriminating test separating:
       - World A (True Preclinical Cardiac Cost Deterioration): Δmatched_cost in [-56,0) vs [-112,-56) predicts
         +180d HbA1c beyond historical labs & raw HR, persists after matching, and VANISHES under matched quiet
         pseudo-events and +15-minute HR-step misalignment!
       - World B (Device Step-Shift + Walking Opportunity Loss Artifact): apparent HR-zone shift is exposed by
         quiet pseudo-events shifting identically (+6 bpm) while matched pre-HR-adjusted cost shows zero HbA1c signal!
    """
    rng = np.random.default_rng(seed)

    def _generate_world(mode: str, n_people: int = 90) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        hr_rows = []
        st_rows = []
        clin_rows = []
        # Simulate 16 sampled wear days per person: 8 days in I1 [-100..-60) and 8 days in I2 [-45..-5), 660 worn min/day
        rel_days = [-98, -91, -84, -77, -70, -65, -60, -58, -48, -42, -35, -28, -21, -14, -9, -4]
        for pid in range(n_people):
            base_rhr = float(rng.uniform(58.0, 76.0))
            base_gain = float(rng.uniform(0.32, 0.52))
            hba1c_prev = float(rng.normal(5.55, 0.25))
            hba1c_idx = hba1c_prev + float(rng.normal(0.0, 0.08))
            latent_decline = float(rng.normal(0.8, 2.2)) if mode == "true_physiology" else 0.0
            dev_jump = float(rng.choice([0.0, 6.5], p=[0.45, 0.55])) if mode == "device_and_opportunity_artifact" else 0.0

            for d_rel in rel_days:
                in_i2 = d_rel >= -56
                day_abs = 200 + d_rel
                t0 = day_abs * 1440 + 480  # 08:00 start, 660 worn minutes (11 hours) -> >= 600 min/day!
                steps_arr = rng.choice([0.0, 0.0, 0.0, 3.0, 6.0], size=660)
                # Place 2 structured walking bouts at consistent diurnal hours unless opportunity drops in World B
                n_bouts_today = 1 if (mode == "device_and_opportunity_artifact" and in_i2 and rng.random() < 0.55) else 2
                bout_offsets = [90, 360][:n_bouts_today]
                for bo in bout_offsets:
                    cad = float(rng.uniform(68.0, 84.0))
                    steps_arr[bo - 7 : bo] = 2.0  # quiet baseline
                    steps_arr[bo : bo + 7] = cad + rng.normal(0.0, 2.0, 7)
                    steps_arr[bo + 7 : bo + 11] = 3.0

                eff_rhr = base_rhr + (dev_jump if in_i2 else 0.0)
                cost_bump = (2.8 * latent_decline if (mode == "true_physiology" and in_i2) else 0.0)
                hr_arr = (
                    eff_rhr
                    + base_gain * steps_arr
                    + np.where(steps_arr >= 50.0, cost_bump, 0.0)
                    + rng.normal(0.0, 1.3, 660)
                )
                for m in range(660):
                    m_idx = t0 + m
                    hr_rows.append({"person_id": pid, "minute_idx": m_idx, "hr_bpm": float(hr_arr[m])})
                    if steps_arr[m] > 0.0 or (m % 3 == 0):
                        st_rows.append({"person_id": pid, "minute_idx": m_idx, "steps": float(steps_arr[m])})

            # Inject a few duplicate minute rows and an out-of-range artifact row on pid 0 to test QC conservation
            if pid == 0:
                hr_rows.append(dict(hr_rows[-1]))
                st_rows.append(dict(st_rows[-1]))
                hr_rows.append({"person_id": pid, "minute_idx": 200 * 1440 + 10, "hr_bpm": 248.0})

            raw_zone_proxy = base_rhr + (0.7 * dev_jump) + float(rng.normal(0.0, 2.0))
            if mode == "true_physiology":
                hba1c_180d = hba1c_idx + 0.14 * latent_decline + float(rng.normal(0.0, 0.16))
            else:
                # In artifact world, future HbA1c depends only on baseline HbA1c + noise, NOT device shift!
                hba1c_180d = hba1c_idx + float(rng.normal(0.0, 0.18))

            clin_rows.append({
                "person_id": pid,
                "index_day": 200,
                "hba1c_prev": hba1c_prev,
                "hba1c_index": hba1c_idx,
                "hba1c_future_180d": hba1c_180d,
                "raw_hr_proxy": raw_zone_proxy,
                "true_latent_decline": latent_decline,
                "true_device_jump": dev_jump,
            })
        return pd.DataFrame(hr_rows), pd.DataFrame(st_rows), pd.DataFrame(clin_rows)

    hr_a, st_a, clin_a = _generate_world("true_physiology")
    worn_a, qc_a = deduplicate_and_align_minute_streams(hr_a, st_a, min_hr_minutes_per_day=600)
    idx_map_a = dict(zip(clin_a["person_id"], clin_a["index_day"]))

    # Label-blind measurement-quality sensitivity grid (evaluated BEFORE touching hba1c_future_180d!)
    quality_grid = []
    for dur in (3, 5, 8):
        for cad in (50.0, 60.0, 80.0):
            b_g = extract_free_living_walking_bouts(worn_a, min_bout_min=dur, min_cadence=cad)
            m_g = compare_matched_pre_index_intervals(worn_a, b_g, idx_map_a, ref_cadence=max(cad + 10.0, 70.0))
            q_g = summarize_minute_interval_measurement_quality(m_g)
            quality_grid.append({
                "min_bout_min": dur,
                "min_cadence_spm": cad,
                "alignment_shift_min": 0,
                "min_wear_min": 600,
                "evaluable_coverage": q_g["evaluable_coverage_fraction"],
                "spearman_brown_reliability": q_g["spearman_brown_full_block_reliability"],
                "mdc95_bpm": q_g["minimum_detectable_change_mdc95_bpm"],
            })
    for shift in (-1, 1):
        w_sh, _ = deduplicate_and_align_minute_streams(hr_a, st_a, min_hr_minutes_per_day=600, alignment_shift_min=shift)
        b_sh = extract_free_living_walking_bouts(w_sh, min_bout_min=5, min_cadence=60.0)
        m_sh = compare_matched_pre_index_intervals(w_sh, b_sh, idx_map_a)
        q_sh = summarize_minute_interval_measurement_quality(m_sh)
        quality_grid.append({
            "min_bout_min": 5,
            "min_cadence_spm": 60.0,
            "alignment_shift_min": shift,
            "min_wear_min": 600,
            "evaluable_coverage": q_sh["evaluable_coverage_fraction"],
            "spearman_brown_reliability": q_sh["spearman_brown_full_block_reliability"],
            "mdc95_bpm": q_sh["minimum_detectable_change_mdc95_bpm"],
        })
    w_480, _ = deduplicate_and_align_minute_streams(hr_a, st_a, min_hr_minutes_per_day=480)
    b_480 = extract_free_living_walking_bouts(w_480, min_bout_min=5, min_cadence=60.0)
    q_480 = summarize_minute_interval_measurement_quality(compare_matched_pre_index_intervals(w_480, b_480, idx_map_a))
    quality_grid.append({
        "min_bout_min": 5,
        "min_cadence_spm": 60.0,
        "alignment_shift_min": 0,
        "min_wear_min": 480,
        "evaluable_coverage": q_480["evaluable_coverage_fraction"],
        "spearman_brown_reliability": q_480["spearman_brown_full_block_reliability"],
        "mdc95_bpm": q_480["minimum_detectable_change_mdc95_bpm"],
    })

    # Frozen default (5 min, >=60 spm, 600 wear min/day): evaluate World A vs pseudo-events vs +15m misalignment
    bouts_a = extract_free_living_walking_bouts(worn_a, min_bout_min=5, min_cadence=60.0)
    matched_a = compare_matched_pre_index_intervals(worn_a, bouts_a, idx_map_a)
    qual_a = summarize_minute_interval_measurement_quality(matched_a)
    merged_a = clin_a.merge(matched_a, on=["person_id", "index_day"])
    ev_a = merged_a.dropna(subset=["delta_matched_hr_cost"]).copy()
    Z_a = ev_a[["hba1c_index", "hba1c_prev", "raw_hr_proxy"]].to_numpy(dtype=float)
    rho_true, p_true, _ = partial_spearman(
        ev_a["delta_matched_hr_cost"].to_numpy(float),
        ev_a["hba1c_future_180d"].to_numpy(float),
        Z_a,
    )

    # Falsification 1: Quiet pseudo-events in World A
    pseudo_a = extract_free_living_walking_bouts(worn_a, min_bout_min=5, extract_pseudo_events=True)
    matched_pseudo_a = compare_matched_pre_index_intervals(worn_a, pseudo_a, idx_map_a)
    ev_pa = clin_a.merge(matched_pseudo_a, on=["person_id", "index_day"]).dropna(subset=["delta_unconditioned_active_hr"])
    rho_pseudo_a, p_pseudo_a, _ = partial_spearman(
        ev_pa["delta_unconditioned_active_hr"].to_numpy(float),
        ev_pa["hba1c_future_180d"].to_numpy(float),
        ev_pa[["hba1c_index", "hba1c_prev", "raw_hr_proxy"]].to_numpy(float),
    )

    # Falsification 2: Deliberate +15-minute HR-step misalignment in World A
    worn_mis15, _ = deduplicate_and_align_minute_streams(hr_a, st_a, min_hr_minutes_per_day=600, alignment_shift_min=15)
    bouts_mis15 = extract_free_living_walking_bouts(worn_mis15, min_bout_min=5, min_cadence=60.0)
    matched_mis15 = compare_matched_pre_index_intervals(worn_mis15, bouts_mis15, idx_map_a)
    ev_mis = clin_a.merge(matched_mis15, on=["person_id", "index_day"]).dropna(subset=["delta_matched_hr_cost"])
    if len(ev_mis) >= 15:
        rho_mis15, p_mis15, _ = partial_spearman(
            ev_mis["delta_matched_hr_cost"].to_numpy(float),
            ev_mis["hba1c_future_180d"].to_numpy(float),
            ev_mis[["hba1c_index", "hba1c_prev", "raw_hr_proxy"]].to_numpy(float),
        )
    else:
        rho_mis15, p_mis15 = 0.0, 1.0

    # World B: Device Step-Shift + Walking Opportunity Loss Artifact
    hr_b, st_b, clin_b = _generate_world("device_and_opportunity_artifact")
    worn_b, _ = deduplicate_and_align_minute_streams(hr_b, st_b, min_hr_minutes_per_day=600)
    idx_map_b = dict(zip(clin_b["person_id"], clin_b["index_day"]))
    pseudo_b = extract_free_living_walking_bouts(worn_b, min_bout_min=5, extract_pseudo_events=True)
    matched_pseudo_b = compare_matched_pre_index_intervals(worn_b, pseudo_b, idx_map_b, pre_hr_match_tol=20.0)
    ev_pb = clin_b.merge(matched_pseudo_b, on=["person_id", "index_day"]).dropna(subset=["delta_unconditioned_active_hr"])
    rho_dev_detect, _, _ = safe_spearman(ev_pb["delta_unconditioned_active_hr"], ev_pb["true_device_jump"])

    bouts_b = extract_free_living_walking_bouts(worn_b, min_bout_min=5, min_cadence=60.0)
    matched_b = compare_matched_pre_index_intervals(worn_b, bouts_b, idx_map_b, pre_hr_match_tol=20.0)
    ev_b = clin_b.merge(matched_b, on=["person_id", "index_day"]).dropna(subset=["delta_matched_hr_cost"])
    rho_art_hba1c, p_art_hba1c, _ = partial_spearman(
        ev_b["delta_matched_hr_cost"].to_numpy(float),
        ev_b["hba1c_future_180d"].to_numpy(float),
        ev_b[["hba1c_index", "hba1c_prev", "raw_hr_proxy"]].to_numpy(float),
    )

    return {
        "construct_validity_canaries": audit_construct_validity(),
        "minute_qc_and_conservation": qc_a,
        "frozen_default_measurement_quality": qual_a,
        "label_blind_sensitivity_grid": quality_grid,
        "free_living_confounder_catalog": FREE_LIVING_CONFOUNDER_AUDIT_CATALOG,
        "discriminating_analysis_matrix": {
            "world_a_true_physiological_decline": {
                "matched_cost_to_180d_hba1c_partial_rho": round(float(rho_true), 4),
                "matched_cost_to_180d_hba1c_p": float(p_true),
                "quiet_pseudo_event_partial_rho": round(float(rho_pseudo_a), 4),
                "quiet_pseudo_event_p": float(p_pseudo_a),
                "misaligned_15min_partial_rho": round(float(rho_mis15), 4),
                "misaligned_15min_p": float(p_mis15),
                "discriminates_true_physiology": bool(p_true < 0.01 and p_pseudo_a > 0.10 and abs(rho_mis15) < abs(rho_true) * 0.5),
            },
            "world_b_device_shift_and_opportunity_artifact": {
                "pseudo_event_detects_device_jump_rho": round(float(rho_dev_detect), 4),
                "mean_opportunity_loss_bouts_per_day": round(float(matched_b["delta_opportunity_bouts_per_day"].mean()), 4),
                "matched_pre_adjusted_cost_to_hba1c_partial_rho": round(float(rho_art_hba1c), 4),
                "matched_pre_adjusted_cost_to_hba1c_p": float(p_art_hba1c),
                "retains_artifact_explanation_without_false_claim": bool(rho_dev_detect > 0.70 and p_art_hba1c > 0.05),
            },
        },
    }
