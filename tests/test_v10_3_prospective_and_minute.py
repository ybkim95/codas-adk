"""V10.3 Regression & Invariance Tests: Chronology, Duplicate-Cluster Invariance, Fold Isolation,
All-Zero/Missing-Wear Controls, 6-Regime Trajectory Alerts, and Minute-Level Pilot (§4 & §5)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from codas.aou import cohort, minute_pilot
from codas.core import construct_validity, temporal_grammar, transition_engine
from codas.core.discovery_firewall import DiscoveryAccessViolation, DiscoveryInputManifest, DiscoveryOnlyPolicy
from codas.core.statistics import partial_spearman


def _make_panel_fixture(seed: int = 123, n_people: int = 90) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for pid in range(n_people):
        age = float(rng.uniform(38.0, 72.0))
        female = float(rng.integers(0, 2))
        bmi = float(rng.normal(28.5, 4.5))
        base_hb = float(rng.normal(5.75, 0.45))
        base_steps = float(rng.normal(7200.0, 1600.0))
        for k, day in enumerate((0.0, 100.0, 280.0, 460.0)):
            steps = max(400.0, base_steps + float(rng.normal(0.0, 500.0)))
            va = max(0.0, 18.0 + 0.002 * (steps - 7000.0) + float(rng.normal(0.0, 4.0)))
            fa = max(0.0, 22.0 + float(rng.normal(0.0, 5.0)))
            la = max(20.0, 190.0 + float(rng.normal(0.0, 25.0)))
            sed = max(300.0, 680.0 - 0.02 * steps + float(rng.normal(0.0, 35.0)))
            slp = max(240.0, 420.0 + float(rng.normal(0.0, 30.0)))
            rhr = 67.0 - 0.0006 * (steps - 7000.0) + float(rng.normal(0.0, 2.2))
            fb = max(0.0, 35.0 + 0.004 * steps + float(rng.normal(0.0, 8.0)))
            cd = max(0.0, 6.0 + 0.001 * steps + float(rng.normal(0.0, 2.5)))
            hb = base_hb + 0.03 * k + float(rng.normal(0.0, 0.14))
            rows.append({
                "person_index": pid,
                "days_from_start": day,
                "age": age,
                "female": female,
                "bmi": bmi,
                "act_steps_mean": steps,
                "act_very_active_minutes_mean": va,
                "act_fairly_active_minutes_mean": fa,
                "act_lightly_active_minutes_mean": la,
                "act_sedentary_minutes_mean": sed,
                "sleep_asleep_minutes_mean": slp,
                "hr_mean_mean": rhr,
                "hr_min_mean": rhr - 11.0,
                "hr_max_mean": rhr + 38.0,
                "hr_mean_sd": 4.2,
                "hrfatburn_minute_in_zone_mean": fb,
                "hrcardio_minute_in_zone_mean": cd,
                "act_days": 78.0,
                "hr_days": 76.0,
                "sleep_days": 72.0,
                "hba1c": hb,
            })
    return pd.DataFrame(rows)


def test_perturbing_future_features_or_visit_dates_cannot_change_index_eligibility_or_predictions():
    """§5 Invariance 1: Perturbing future wearable features or future visit dates NEVER alters index
    eligibility or any index-time predictor/prediction."""
    base_panel = _make_panel_fixture(seed=42, n_people=80)
    ep_base, flow_base = transition_engine.build_fixed_horizon_prospective_episodes(
        base_panel, target="hba1c", planned_horizon_days=180.0, horizon_tol_days=30.0
    )

    # Perturb ALL wearable features at future visits (days >= 280) to NaN or extreme values + shift future dates within 180+-30
    pert_panel = base_panel.copy()
    fut_mask = pert_panel["days_from_start"] >= 270.0
    for col in ("act_steps_mean", "hr_mean_mean", "hrfatburn_minute_in_zone_mean", "hrcardio_minute_in_zone_mean"):
        pert_panel.loc[fut_mask, col] = np.nan
    # Shift t = 280 -> t = 294 (still inside 180 +- 30 from t_index = 100!)
    pert_panel.loc[pert_panel["days_from_start"] == 280.0, "days_from_start"] = 294.0

    ep_pert, flow_pert = transition_engine.build_fixed_horizon_prospective_episodes(
        pert_panel, target="hba1c", planned_horizon_days=180.0, horizon_tol_days=30.0
    )
    assert flow_base["n_eligible_clinical_index_visits"] == flow_pert["n_eligible_clinical_index_visits"]

    # Compare index episodes at t_index == 100.0: every pre-index feature AND full tournament prediction is 100% IDENTICAL!
    e1 = ep_base.loc[ep_base["t_index"] == 100.0].reset_index(drop=True)
    e2 = ep_pert.loc[ep_pert["t_index"] == 100.0].reset_index(drop=True)
    assert len(e1) == len(e2) == 80
    check_cols = [c for c in e1.columns if not c.startswith("_diag_") and c not in ("t_future_observed", "ipcw_weight", "horizon_obs_prob")]
    pd.testing.assert_frame_equal(e1[check_cols], e2[check_cols], check_exact=False, rtol=1e-12, atol=1e-12)

    # Even shifting ALL future visit dates to +900d (outside 180+-30) leaves n_eligible_clinical_index_visits invariant!
    far_panel = base_panel.copy()
    far_panel.loc[far_panel["days_from_start"] >= 270.0, "days_from_start"] += 600.0
    _, flow_far = transition_engine.build_fixed_horizon_prospective_episodes(
        far_panel, target="hba1c", planned_horizon_days=180.0, horizon_tol_days=30.0
    )
    assert flow_far["n_eligible_clinical_index_visits"] == flow_base["n_eligible_clinical_index_visits"]

    # Run tournament on t_index == 100 episodes before vs after realized future-date shift (280 -> 294):
    # because realized dt_future_days is BANNED from M0/M1/Mraw/M2, tournament R² and MAE match to 1e-12!
    p_sub_1 = base_panel.loc[base_panel["days_from_start"] <= 280.0].copy()
    p_sub_2 = pert_panel.loc[pert_panel["days_from_start"] <= 295.0].copy()
    t1 = transition_engine.run_prospective_prediction_tournament(p_sub_1, target="hba1c", n_boot=100, n_repeats_nested=1)
    t2 = transition_engine.run_prospective_prediction_tournament(p_sub_2, target="hba1c", n_boot=100, n_repeats_nested=1)
    assert t1["models"]["M0"]["r2_future_level"] == t2["models"]["M0"]["r2_future_level"]
    assert t1["models"]["M2"]["r2_future_level"] == t2["models"]["M2"]["r2_future_level"]


def test_duplicate_person_rows_cannot_create_extra_independent_evidence():
    """§5 Invariance 2: Duplicating participant rows cannot inflate clustered score statistics or shrink p-values."""
    rng = np.random.default_rng(77)
    n_p = 55
    x = rng.normal(0.0, 1.0, n_p)
    z = rng.normal(0.0, 1.0, (n_p, 2))
    y = 0.23 * x + 0.4 * z[:, 0] + rng.normal(0.0, 1.0, n_p)
    g = np.arange(n_p)

    _, p_naive_1x, _ = partial_spearman(x, y, z)
    res_1x = transition_engine.clustered_partial_spearman(x, y, z, g)

    # Replicate every participant's row 6x: naive row-independent partial_spearman falsely collapses p -> ~1e-8!
    x_6x = np.tile(x, 6)
    y_6x = np.tile(y, 6)
    z_6x = np.tile(z, (6, 1))
    g_6x = np.tile(g, 6)
    _, p_naive_6x, _ = partial_spearman(x_6x, y_6x, z_6x)
    res_6x = transition_engine.clustered_partial_spearman(x_6x, y_6x, z_6x, g_6x)

    assert p_naive_6x < p_naive_1x * 0.01  # Naive p-value falsely shrinks >100x
    assert abs(res_6x["rho"] - res_1x["rho"]) < 1e-12
    assert abs(res_6x["p_clustered"] - res_1x["p_clustered"]) < 1e-12  # Cluster-DOF scaling is 100% duplication-invariant!

    # Asymmetric duplication: duplicate ONLY the first 12 participants 8 times!
    # Equal-person weighted clustered partial Spearman remains 100% INVARIANT to 1e-12!
    idx_asym = np.concatenate([np.arange(n_p), np.tile(np.arange(12), 7)])
    res_asym = transition_engine.clustered_partial_spearman(
        x[idx_asym], y[idx_asym], z[idx_asym], g[idx_asym], equal_person_weights=True
    )
    assert abs(res_asym["rho_equal_person"] - res_1x["rho_equal_person"]) < 1e-12
    assert abs(res_asym["p_equal_person"] - res_1x["p_equal_person"]) < 1e-6


def test_validation_fold_distribution_changes_cannot_change_training_transforms_and_all_zero_missing_wear_controls():
    """§5 Invariance 3 & Controls: Validation distribution shifts never alter training transforms; all-zero
    candidates and missing wear trigger M0 fallback and simpler-model preference."""
    panel = _make_panel_fixture(seed=99, n_people=85)
    ep, _ = transition_engine.build_fixed_horizon_prospective_episodes(panel, target="hba1c")
    tr = ep.iloc[:50].copy()
    val_a = ep.iloc[50:].copy()
    val_b = val_a.copy()
    val_b["act_steps_mean"] += 95000.0
    val_b["hrfatburn_minute_in_zone_mean"] += 400.0

    tf_a = transition_engine.fit_training_only_candidate_transforms(tr)
    out_tr_a = transition_engine.apply_training_only_candidate_transforms(tr, tf_a)
    # Re-applying with wildly shifted validation distribution leaves training transform & values identical
    _ = transition_engine.apply_training_only_candidate_transforms(val_b, tf_a)
    out_tr_b = transition_engine.apply_training_only_candidate_transforms(tr, tf_a)
    np.testing.assert_allclose(
        out_tr_a["frozen_candidate_cost_idx"].to_numpy(float),
        out_tr_b["frozen_candidate_cost_idx"].to_numpy(float),
        rtol=0.0,
        atol=1e-15,
    )

    # Inject all-zero precomputed candidate + 25% missing sensor wear at index:
    panel_ctrl = panel.copy()
    panel_ctrl["zero_candidate"] = 0.0
    miss_pids = set(range(0, 20))
    panel_ctrl.loc[panel_ctrl["person_index"].isin(miss_pids), ["act_steps_mean", "hr_mean_mean"]] = np.nan

    t_res = transition_engine.run_prospective_prediction_tournament(
        panel_ctrl,
        target="hba1c",
        precomputed_candidate_col="zero_candidate",
        n_boot=150,
        n_repeats_nested=2,
    )
    assert t_res["status"] == "OK"
    assert t_res["tournament_decision"]["passes_prespecified_confirmation_recommendation_gate"] is False
    assert t_res["tournament_decision"]["favored_simpler_or_winning_model"] != "M2"
    assert t_res["full_population_with_m0_fallback"]["sensor_coverage_fraction"] < 0.85
    assert t_res["full_population_with_m0_fallback"]["n_full_labeled_episodes"] > t_res["flow"]["sensor_complete_episodes_n"]


def test_six_regime_trajectory_benchmark_and_rtm_shared_error_simulation():
    """§4.1 bullets 2 & 5: Verify 6-regime trajectory & rolling-origin alert benchmark + RTM ANCOVA guard."""
    sim6 = transition_engine.run_six_regime_trajectory_and_alert_benchmark(seed=2026, n_sims=80)
    assert sim6["regimes"]["flat"]["no_change_rate"] >= 0.84
    assert sim6["regimes"]["flat"]["outlier_filtered_changepoint_rate"] <= 0.06
    assert sim6["regimes"]["drift"]["raw_changepoint_rate"] <= 0.12
    # Single-visit acute illness spikes are filtered out by leave-one-out outlier hinge stability!
    assert sim6["regimes"]["intermittent_illness"]["outlier_filtered_changepoint_rate"] <= 0.10
    assert sim6["regimes"]["sudden_shift"]["raw_changepoint_rate"] >= 0.85
    assert sim6["rolling_origin_prospective_alerts"]["null_false_alerts_per_person_year"] < 0.15
    assert sim6["rolling_origin_prospective_alerts"]["sudden_shift_pre_onset_detection_rate"] >= 0.50

    rtm = transition_engine.simulate_rtm_and_shared_index_error(seed=2026)
    assert -0.58 <= rtm["naive_prior_change_to_future_change_r_under_pure_noise"] <= -0.42
    assert rtm["ancova_repeated_baseline_null_biomarker_p"] > 0.05


def test_minute_pilot_sql_firewall_and_discriminating_falsification(tmp_path):
    """§4.2: Parameterized server-side discovery SQL, paid-query firewall block, minute conservation,
    and discriminating World A (true physiology) vs World B (device/opportunity artifact) replay."""
    spec_path = Path(__file__).resolve().parents[1] / "scripts" / "aou" / "hba1c_fitbit.example.json"
    spec = cohort.CohortSpec.from_dict(json.loads(spec_path.read_text(encoding="utf-8")))
    sql, params = minute_pilot.build_minute_pilot_discovery_sql(spec, "wb-test.C2025Q4R6")
    assert "@holdout_permille" in sql
    assert "@split_salt" in sql
    assert sql.count("MOD(") >= 9  # discovery_condition enforced across measurement, HR, and steps CTEs!
    assert dict((k, v) for k, _, v in params)["min_hr_minutes_per_day"] == 600

    manifest = DiscoveryInputManifest(
        run_id="test_min_pilot",
        output_root=str(tmp_path / "out"),
        audit_log_path=str(tmp_path / "out" / "access_audit.jsonl"),
        approved_code_dirs=(str(Path(__file__).resolve().parents[1]),),
        approved_bigquery_tables=("wb-test.C2025Q4R6.measurement", "wb-test.C2025Q4R6.heart_rate_minute_level", "wb-test.C2025Q4R6.steps_intraday"),
        allow_paid_bigquery=False,
    )
    pol = DiscoveryOnlyPolicy(manifest)
    # Free dry_run=True succeeds; paid execution fails closed!
    pol.check_bigquery_sql(sql, dry_run=True)
    with pytest.raises(DiscoveryAccessViolation):
        pol.check_bigquery_sql(sql, dry_run=False)

    sim = minute_pilot.run_discriminating_minute_pilot_simulation(seed=2026)
    assert sim["minute_qc_and_conservation"]["minute_count_conserved"] is True
    assert sim["minute_qc_and_conservation"]["duplicate_hr_rows_collapsed"] >= 1
    assert sim["minute_qc_and_conservation"]["implausible_hr_rows_dropped"] >= 1
    assert sim["discriminating_analysis_matrix"]["world_a_true_physiological_decline"]["discriminates_true_physiology"] is True
    assert sim["discriminating_analysis_matrix"]["world_b_device_shift_and_opportunity_artifact"]["retains_artifact_explanation_without_false_claim"] is True


def test_discovery_audit_cli_e2e_smoke_never_touches_protected_siblings(tmp_path, monkeypatch):
    """End-to-end smoke test of scripts/aou/run_v10_1_and_v10_3_discovery_audit.py on 6 synthetic discovery
    panels with unapproved protected sibling files sitting in the same directory."""
    import importlib.util

    data_dir = tmp_path / "c2025q4r6_v7_sim"
    out_dir = tmp_path / "v10_audit_out"
    data_dir.mkdir(parents=True)

    # Plant forbidden canaries right next to discovery panels: runner MUST NOT even stat() them!
    (data_dir / "holdout_ledger.jsonl").write_text('{"secret": 1}\n', encoding="utf-8")
    (data_dir / "v7_hba1c_state.json").write_text('{"secret": 1}\n', encoding="utf-8")
    (data_dir / "v10_reassessment_summary.json").write_text('{"secret": 1}\n', encoding="utf-8")
    (data_dir / "sealed").mkdir()
    (data_dir / "sealed" / "v7_hba1c.panel.csv").write_text("x\n1\n", encoding="utf-8")

    base_df = _make_panel_fixture(seed=321, n_people=65).drop(columns=["hr_mean_sd"])
    base_df["mainsleep_minute_asleep_mean"] = base_df["sleep_asleep_minutes_mean"]
    base_df["mainsleep_minute_in_bed_mean"] = base_df["sleep_asleep_minutes_mean"] + 42.0
    base_df["mainsleep_minute_awake_mean"] = 38.0 + (base_df["person_index"] % 7) * 2.0
    base_df["act_steps_sd"] = 1800.0 + (base_df["person_index"] % 9) * 110.0
    base_df["act_lightly_active_minutes_sd"] = 35.0 + (base_df["person_index"] % 5) * 3.0

    for stem, target in (
        ("v7_hba1c", "hba1c"),
        ("v7_hdl", "hdl"),
        ("v7_leukocytes", "leukocytes"),
        ("v7_triglycerides", "triglycerides"),
        ("v9_dbp", "dbp"),
        ("v9_glucose", "glucose"),
    ):
        df_ep = base_df.copy()
        if target != "hba1c":
            df_ep[target] = df_ep["hba1c"] * 12.0
        df_ep.to_csv(data_dir / f"{stem}.panel.csv", index=False)
        (data_dir / f"{stem}.qc.json").write_text(
            json.dumps({"reliability": {"act_steps_mean": {"split_half_rho": 0.78, "reliability": 0.876}}}),
            encoding="utf-8",
        )

    runner_path = Path(__file__).resolve().parents[1] / "scripts" / "aou" / "run_v10_1_and_v10_3_discovery_audit.py"
    spec_mod = importlib.util.spec_from_file_location("run_v10_1_and_v10_3_discovery_audit", runner_path)
    assert spec_mod and spec_mod.loader
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)

    monkeypatch.setattr(
        "sys.argv",
        [
            str(runner_path),
            "--data-dir", str(data_dir),
            "--out-dir", str(out_dir),
            "--hba1c-boot", "60",
            "--rel-boot", "25",
            "--n-repeats-nested", "1",
        ],
    )
    rc = mod.main()
    assert rc == 0
    rm = json.loads((out_dir / "RUN_MANIFEST.json").read_text(encoding="utf-8"))
    assert rm["access_audit_summary"]["denied_events"] == 0
    v10_1 = json.loads((out_dir / "v10_1_72row_reanalysis.json").read_text(encoding="utf-8"))
    assert v10_1["n_combinations"] == 72
    cv_audit = json.loads((out_dir / "v10_construct_validity_and_intraday_audit.json").read_text(encoding="utf-8"))
    assert cv_audit["construct_validity_canaries"]["sleep_fragmentation_canary"]["legacy_construct_valid"] is False
    assert cv_audit["construct_validity_canaries"]["activity_endurance_canary"]["legacy_construct_valid"] is False
    master = json.loads((out_dir / "master_candidate_evidence_table.json").read_text(encoding="utf-8"))
    assert master["consistency_errors"] == []


def test_construct_validity_gate_exposes_wake_fraction_and_mvpa_share_while_temporal_metrics_discriminate():
    """Forensic Issues 5.1 & 5.2: Prove legacy wake_fraction (1x60m vs 20x3m wake) and mvpa_share (1x60m vs
    30x2m MVPA) fail temporal construct validity (diff == 0.0), while temporal state-transition metrics cleanly
    separate both canaries and vectorized .days/.hours extractors achieve high split-half reliability."""
    can = construct_validity.audit_construct_validity()
    slp = can["sleep_fragmentation_canary"]
    act = can["activity_endurance_canary"]

    assert slp["legacy_wake_fraction_abs_diff"] == 0.0
    assert slp["legacy_construct_valid"] is False
    assert slp["temporal_metrics_discriminate_cleanly"] is True

    assert act["identical_total_steps_verified"] is True
    assert act["legacy_mvpa_share_abs_diff"] == 0.0
    assert act["legacy_construct_valid"] is False
    assert act["temporal_metrics_discriminate_cleanly"] is True

    # Verify vectorized .days and .hours extractors
    rng = np.random.default_rng(2026)
    days_rows = []
    hours_rows = []
    for r_id in range(45):
        frag_trait = 1.0 + 0.25 * (r_id % 10)
        cost_trait = 14.0 + 1.1 * (r_id % 12)
        for d in range(-60, 0):
            days_rows.append({
                "row": r_id,
                "day": d,
                "sleepseg_wake_bouts": max(1.0, frag_trait * 4.0 + float(rng.normal(0.0, 0.7))),
                "sleepseg_asleep": 420.0 + float(rng.normal(0.0, 15.0)),
                "mainsleep_minute_awake": 42.0 + float(rng.normal(0.0, 5.0)),
                "mainsleep_minute_in_bed": 465.0 + float(rng.normal(0.0, 15.0)),
            })
        for half in (1, 2):
            for wk in (0, 1):
                for hr in (9, 11, 13, 15, 17, 19):
                    is_quiet = hr in (11, 19)
                    cad = 1.2 if is_quiet else (14.0 + float(rng.normal(0.0, 0.8)))
                    afrac = 0.08 if is_quiet else (0.55 - 0.02 * (r_id % 8))
                    base_q = 65.0
                    hr_val = base_q if is_quiet else (base_q + cost_trait + float(rng.normal(0.0, 1.2)))
                    hours_rows.append({
                        "row": r_id,
                        "half": half,
                        "is_weekend": wk,
                        "hour": hr,
                        "stepsday_steps_mean": cad,
                        "stepsday_steps_sd": cad * 0.8,
                        "stepsday_active_frac": afrac,
                        "stepsday_minutes": 60.0,
                        "hr10h_hr_mean": hr_val,
                        "hr10h_hr_min": base_q - 4.0,
                        "hr10h_minutes": 60.0,
                    })

    d_agg, d_meta = construct_validity.summarize_nightly_sleep_architecture_from_days(pd.DataFrame(days_rows))
    assert d_meta["evaluable"] is True
    assert len(d_agg) == 45
    assert d_meta["split_half_reliability"]["days_sleep_to_wake_prob"]["spearman_brown_reliability"] > 0.80

    h_agg, h_meta = construct_validity.summarize_hourly_matched_cadence_and_continuity(pd.DataFrame(hours_rows))
    assert h_meta["evaluable"] is True
    assert len(h_agg) == 45
    assert h_meta["split_half_reliability"]["hours_matched_cadence_hr_cost"]["spearman_brown_reliability"] > 0.80


def test_missing_prior_activity_is_nan_and_never_contaminates_stable_activity_subgroup():
    """Forensic Issue 5.5: Missing prior wearable values MUST remain NaN (never 0.0) and MUST be excluded from
    stable_habitual_activity_subgroup across both triplet and fixed-horizon evaluators."""
    panel = _make_panel_fixture(seed=505, n_people=70)
    # Wipe prior act_steps_mean on day == 0.0 for the first 25 participants!
    panel.loc[(panel["person_index"] < 25) & (panel["days_from_start"] == 0.0), "act_steps_mean"] = np.nan

    trip = transition_engine.build_longitudinal_transition_triplets(
        panel, feature="hr_mean_mean", target="hba1c", m1_wearable_cols=["act_steps_mean"]
    )
    idx_100_missing = trip.loc[(trip["person_index"] < 25) & (trip["t_index"] == 100.0)]
    assert len(idx_100_missing) == 25
    assert idx_100_missing["prev_act_steps_mean"].isna().all()
    assert idx_100_missing["delta_act_steps_mean"].isna().all()  # NEVER 0.0!

    rep = transition_engine.evaluate_preclinical_transition(
        panel, feature="hr_mean_mean", target="hba1c", m1_wearable_cols=["act_steps_mean"], n_boot=80
    )
    assert rep["stable_habitual_activity_subgroup"]["n_missing_prior_activity_excluded"] == 25

    ep_all, _ = transition_engine.build_fixed_horizon_prospective_episodes(panel, target="hba1c")
    ep_100_missing = ep_all.loc[(ep_all["person_index"] < 25) & (ep_all["t_index"] == 100.0)]
    assert len(ep_100_missing) == 25
    assert ep_100_missing["delta_act_steps_mean"].isna().all()
    assert (ep_100_missing["sensor_evaluable_at_index"] == 0).all()

    tourn = transition_engine.run_prospective_prediction_tournament(
        panel, target="hba1c", n_boot=80, n_repeats_nested=1
    )
    assert tourn["subgroup_performance"]["stable_habitual_activity_le20pct"]["n_missing_prior_activity_excluded"] == 25


def test_evaluate_preclinical_transition_fold_isolated_orthogonalization_no_future_wearable_drop_and_identical_m0_m1_mraw_m2():
    """Forensic Issues 5.3, 5.4, 5.6, 5.7, 5.8, & 5.9 on evaluate_preclinical_transition:
    - Future wearable missingness drops 0 triplets (5.4).
    - Shifting future dates inside [45, 540]d leaves predictions invariant because dt_future_days is excluded (5.3).
    - Fold-isolated orthogonalization is active for v10_activity_conditioned_hr_zone_burden (5.6).
    - M0, M1, Mraw, and M2 share identical participants, indices, and splits (5.9)."""
    panel = _make_panel_fixture(seed=606, n_people=75)
    hr_z = panel["hrfatburn_minute_in_zone_mean"] + panel["hrcardio_minute_in_zone_mean"]
    panel["v10_activity_conditioned_hr_zone_burden"] = temporal_grammar.orthogonalize_volume(
        np.log1p(hr_z),
        panel["act_steps_mean"],
        panel["act_very_active_minutes_mean"],
        panel["act_fairly_active_minutes_mean"],
        panel["act_lightly_active_minutes_mean"],
        degree=2,
    )

    # Restrict to 3 occasions (0, 100, 280) so t=280 is strictly future-only!
    p3_base = panel.loc[panel["days_from_start"] <= 280.0].copy()
    p3_pert = p3_base.copy()
    fut_only = p3_pert["days_from_start"] == 280.0
    # Wipe ALL wearables at future occasion t=280 AND shift future lab date from 280 -> 340!
    for wcol in ("v10_activity_conditioned_hr_zone_burden", "act_steps_mean", "hrfatburn_minute_in_zone_mean", "hrcardio_minute_in_zone_mean", "hr_mean_mean"):
        p3_pert.loc[fut_only, wcol] = np.nan
    p3_pert.loc[fut_only, "days_from_start"] = 340.0

    r_base = transition_engine.evaluate_preclinical_transition(
        p3_base, feature="v10_activity_conditioned_hr_zone_burden", target="hba1c", n_boot=80, seed=42
    )
    r_pert = transition_engine.evaluate_preclinical_transition(
        p3_pert, feature="v10_activity_conditioned_hr_zone_burden", target="hba1c", n_boot=80, seed=42
    )

    assert r_base["n_triplets"] == r_pert["n_triplets"] == 75
    assert r_base["n_persons"] == r_pert["n_persons"] == 75
    assert r_base["fold_isolated_residualization"] is True
    assert r_base["identical_sample_across_m0_m1_mraw_m2"] is True
    assert "r2_mraw_nested" in r_base and "delta_r2_over_mraw" in r_base
    assert r_base["r2_m0_clinical_and_prior_lab"] == r_pert["r2_m0_clinical_and_prior_lab"]
    assert r_base["r2_mraw_nested"] == r_pert["r2_mraw_nested"]
    assert r_base["r2_m2_nested"] == r_pert["r2_m2_nested"]


