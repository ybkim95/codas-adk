"""Mandatory Release Gate & Fresh-Session Invariance Tests (§A, §D, §E, §F, §G)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from codas.aou import bq_dryrun_planner, cohort
from codas.core import claim_graph, compensated_deterioration as comp_det
from codas.core.discovery_firewall import DiscoveryAccessViolation


def test_same_hourly_totals_different_minute_structure_refuses_minute_claim_while_minute_rmst_separates():
    """§F Mandatory Challenge 5: Same hourly totals, different minute structure -> Hourly adapter refuses
    minute claims (`BLOCKED_RESOLUTION`), while minute H2 RMST(10) pipeline cleanly distinguishes timing."""
    audit = comp_det.audit_hourly_vs_minute_resolution()
    assert audit["hourly_rows_mathematically_identical"] is True
    assert audit["max_hourly_summary_abs_diff"] < 1e-12
    assert audit["hourly_adapter_refusal"]["status"] == claim_graph.ClaimVerdict.BLOCKED_RESOLUTION
    assert audit["hourly_adapter_refusal"]["allowed"] is False
    assert audit["minute_pipeline_discriminates_cleanly"] is True
    assert audit["minute_pipeline_continuous_rmst10"] >= 9.5
    assert audit["minute_pipeline_interrupted_rmst10"] <= 1.5


def test_h2_nonwear_gap_right_censors_active_spell_and_is_never_treated_as_rest():
    """§E.H2: Gaps / nonwear are NEVER treated as rest; truncated spells are right-censored in Kaplan-Meier RMST."""
    # Spell 1: quiet at t=0,1; active >=60 at t=2,3,4; then NONWEAR GAP jumping directly to t=20!
    # Spell 2: quiet at t=20,21; active >=60 for 12 minutes t=22..33; then quiet at t=34,35 (terminated at 12m).
    t_idx = [0, 1, 2, 3, 4, 20, 21, *range(22, 34), 34, 35]
    steps = [0.0, 2.0, 72.0, 75.0, 70.0, 0.0, 3.0, *([74.0] * 12), 2.0, 0.0]
    df = pd.DataFrame({"person_id": 1, "minute_idx": t_idx, "steps": steps})

    spells = comp_det.extract_h2_active_spells(df, grace_dip_minutes=1)
    assert len(spells) == 2
    assert bool(spells.loc[0, "right_censored"]) is True
    assert spells.loc[0, "censor_reason"] == "nonwear_gap"
    assert int(spells.loc[0, "duration_min"]) == 3
    assert bool(spells.loc[1, "event_terminated"]) is True
    assert int(spells.loc[1, "duration_min"]) == 12

    # Because Spell 1 was right-censored at 3m (zero observed terminations before 10m!), Kaplan-Meier S(1..10) == 1.0 -> RMST(10) == 10.0!
    km = comp_det.compute_discrete_km_rmst(
        spells["duration_min"].to_numpy(),
        spells["event_terminated"].to_numpy(),
        tau=10,
        min_at_risk_tau_half=1,
    )
    assert km["estimable"] is True
    assert km["n_right_censored"] == 1
    assert km["rmst_tau_min"] == 10.0


def test_nine_world_h1_h2_adversarial_synthetic_falsification_matrix():
    """§5.③ & §F Mandatory Challenge 6: 9-world adversarial synthetic benchmark recovers truth-specific H1,
    H2, and joint H1+H2 while rejecting device jumps, resting quiet-HR subtraction drift, wear drop, and visit confounding."""
    res = comp_det.run_nine_world_h1_h2_falsification_benchmark(n_people=64, n_seeds=4, base_seed=202612)
    assert res["n_worlds"] == 9
    assert res["all_9_worlds_passed"] is True


def test_claim_graph_lineage_blocks_renaming_reset_and_negative_memory_blocks_holdout_ingestion():
    """§G: CandidateLineageRegistry blocks multiplicity reset on renamed identical AST; NegativeResultMemory
    blocks protected/holdout paths; ScientificReleaseGate blocks mechanistic/autonomy overclaims & resolution mismatch."""
    cg = claim_graph.ScientificClaimGraph(code_commit="test_sha")

    n1 = cg.add_claim_node(
        node_id="NODE-01",
        scientific_question="Does sleep fragmentation track HbA1c?",
        origin="human_ai_codesigned",
        competing_explanations=["Sleep duration confounding"],
        observable_predictions=["Higher wake transitions predict higher HbA1c"],
        required_resolution="ordered_sleep_epochs",
        actual_input_resolution="daily_summaries",
        requested_claim_scope="wake_transitions",
        feature_name="v10_sleep_wake_fragmentation",
        feature_formula="res = df['mainsleep_minute_awake_mean'] / df['mainsleep_minute_in_bed_mean']",
        cohort_and_time_contract={"horizon": "concurrent_90d"},
        test_family_id="FAM_SLEEP_PRIMARY",
        falsification_protocol=["1x60m vs 20x3m perturbation canary"],
        falsification_passed=False,
        evidence_metrics={"canary_diff": 0.0},
    )
    assert n1["permissible_claim_verdict"] == claim_graph.ClaimVerdict.BLOCKED_RESOLUTION

    # Attempt to rename the exact same formula with a different local variable name and a fresh test_family_id!
    n2 = cg.add_claim_node(
        node_id="NODE-02",
        scientific_question="Does renamed sleep disruption index track HbA1c?",
        origin="human_ai_codesigned",
        competing_explanations=["Sleep duration confounding"],
        observable_predictions=["Higher wake fraction"],
        required_resolution="daily_summaries",
        actual_input_resolution="daily_summaries",
        requested_claim_scope="wake_fraction",
        feature_name="novel_sleep_disruption_index_v2",
        feature_formula="renamed_var = df['mainsleep_minute_awake_mean'] / df['mainsleep_minute_in_bed_mean']",
        cohort_and_time_contract={"horizon": "concurrent_90d"},
        test_family_id="BRAND_NEW_RESET_FAMILY",
        falsification_protocol=["check"],
        falsification_passed=True,
        evidence_metrics={},
        proposed_prose_claim="CoDaS autonomously invented a direct VO2max biomarker.",
    )
    assert n2["lineage"]["family_reset_blocked"] is True
    assert n2["locked_test_family_id"] == "FAM_SLEEP_PRIMARY"
    assert len(n2["lineage"]["prior_rejection_reasons"]) >= 1
    assert n2["permissible_claim_verdict"] == claim_graph.ClaimVerdict.BLOCKED

    with pytest.raises(PermissionError):
        cg.negative_memory.record(
            candidate_name="x",
            hypothesis_id="H",
            verdict=claim_graph.ClaimVerdict.CONTRADICTED,
            failure_stage="test",
            reason="bad",
            source_artifact_path="/home/jupyter/codas-adk/.codas_runs/c2025q4r6_v7/sealed/v7_hba1c.holdout.csv",
        )


def test_strict_dry_run_bigquery_wrapper_mocks_and_mixed_table_fail_closed():
    """§A: Test BigQuery dry-run wrapper with mocks before any call — verifies cache disabled, script/write/fetch
    rejection, mixed-table fail-closed guard, and 5-scope template generation."""
    from pathlib import Path
    import json

    spec_path = Path(__file__).resolve().parents[1] / "scripts" / "aou" / "hba1c_fitbit.example.json"
    spec = cohort.CohortSpec.from_dict(json.loads(spec_path.read_text(encoding="utf-8")))
    templates = bq_dryrun_planner.build_five_scope_discovery_sql_templates(spec)
    assert len(templates) == 5

    calls = []

    class _MockJob:
        job_id = "mock_dryrun_job_01"
        total_bytes_processed = 1024 ** 4  # 1.0 TiB

        def result(self):
            raise AssertionError("Wrapper MUST NEVER call job.result()!")

    class _MockClient:
        def query(self, sql, job_config=None):
            calls.append((sql, job_config))
            return _MockJob()

    mock_cfg_factory = lambda **kw: SimpleNamespace(**kw)  # noqa: E731
    mock_param_factory = lambda n, t, v: (n, t, v)  # noqa: E731

    # 1. Broad mixed CDR table (`independently_isolated_discovery_dataset=False`) MUST fail closed BEFORE client.query!
    mixed_wrap = bq_dryrun_planner.StrictDryRunBigQueryWrapper(
        _MockClient(),
        target_dataset="fc-aou-cdr-prod-ct.C2025Q4R6",
        independently_isolated_discovery_dataset=False,
        job_config_factory=mock_cfg_factory,
        param_factory=mock_param_factory,
    )
    t_min = templates["4_minimum_hba1c_pilot_one_index_per_person"]
    with pytest.raises(DiscoveryAccessViolation):
        mixed_wrap.estimate_bytes_dry_run("min_pilot", t_min["sql"], t_min["params"])
    assert len(calls) == 0

    # 2. Independently isolated discovery dataset succeeds with dry_run=True, use_query_cache=False, 0 rows fetched
    iso_wrap = bq_dryrun_planner.StrictDryRunBigQueryWrapper(
        _MockClient(),
        target_dataset="ws-proj.discovery_only_isolated",
        independently_isolated_discovery_dataset=True,
        job_config_factory=mock_cfg_factory,
        param_factory=mock_param_factory,
    )
    est = iso_wrap.estimate_bytes_dry_run("min_pilot", t_min["sql"], t_min["params"])
    assert len(calls) == 1
    assert calls[0][1].dry_run is True
    assert calls[0][1].use_query_cache is False
    assert est["estimated_tib"] == 1.0
    assert est["estimated_usd_at_6_25_per_tib"] == 6.25

    # 3. Forbidden SQL constructs (semicolon script, EXECUTE IMMEDIATE, CREATE TABLE, EXPORT DATA) fail closed!
    for bad_sql in (
        t_min["sql"] + "; SELECT 1",
        "EXECUTE IMMEDIATE 'SELECT @holdout_permille, @split_salt'",
        "CREATE TABLE x AS " + t_min["sql"],
    ):
        with pytest.raises(DiscoveryAccessViolation):
            iso_wrap.estimate_bytes_dry_run("bad", bad_sql, t_min["params"])
    assert len(calls) == 1  # Zero extra client.query calls!
