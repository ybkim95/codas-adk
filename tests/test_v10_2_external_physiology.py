"""Comprehensive Unit & Integration Tests for V10.2 External Physiology Engine (§3.1-§3.4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from codas.core import external_physiology as ext_phys, reserve_engine as re_eng


def test_feature_dictionary_load_support_no_extrapolation_and_training_only_recovery_conditioning():
    """Verifies explicit separation of hr_at_ref_load, matched_load_hr_cost, hr_cost_above_ramp_intercept,
    and hr_response_gain, strict exclusion of extrapolated ref_load, and training-only recovery conditioning."""
    assert {
        "hr_at_ref_load",
        "matched_load_hr_cost",
        "hr_cost_above_ramp_intercept",
        "hr_response_gain",
        "post_activity_recovery",
        "end_hr_conditioned_recovery",
    } <= set(re_eng.PHYSIOLOGY_FEATURE_DICTIONARY.keys())

    # Test 1 peaks at 7.0 km/h (< ref_load=8.0) -> MUST NOT extrapolate hr_at_ref_load or matched_load_hr_cost!
    # Test 2 spans 4.0..11.0 km/h and has NO post-termination recovery samples -> D2 MUST be NaN (no carry-forward)!
    rows = []
    for ts in range(0, 300, 10):
        sp1 = 4.0 + 3.0 * min(ts / 200.0, 1.0) if ts <= 200 else 0.0
        rows.append({"ID_test": "low_peak", "time": float(ts), "Speed": sp1, "HR": 70.0 + 8.0 * max(sp1 - 4.0, 0.0)})
    for ts in range(0, 220, 10):  # terminates at 210s, zero observations at 210+120s!
        sp2 = 4.0 + 7.0 * (ts / 210.0)
        rows.append({"ID_test": "no_rec", "time": float(ts), "Speed": sp2, "HR": 65.0 + 7.0 * (sp2 - 4.0)})

    scored = re_eng.score_exercise_test_stream(pd.DataFrame(rows), ref_load=8.0, require_load_support=True, condition_recovery_in_place=False)
    by_id = scored.set_index("ID_test")

    assert bool(by_id.loc["low_peak", "supported_at_ref_load"]) is False
    assert np.isnan(by_id.loc["low_peak", "hr_at_ref_load"])
    assert np.isnan(by_id.loc["low_peak", "matched_load_hr_cost"])
    assert np.isfinite(by_id.loc["low_peak", "hr_response_gain"])

    assert bool(by_id.loc["no_rec", "supported_at_ref_load"]) is True
    assert np.isfinite(by_id.loc["no_rec", "hr_at_ref_load"])
    assert np.isfinite(by_id.loc["no_rec", "matched_load_hr_cost"])
    # Measured pre-HR (~65) != ramp intercept (~65 - 7*4 = 37), so matched_load_hr_cost != hr_cost_above_ramp_intercept!
    assert abs(by_id.loc["no_rec", "matched_load_hr_cost"] - by_id.loc["no_rec", "hr_cost_above_ramp_intercept"]) > 15.0
    assert np.isnan(by_id.loc["no_rec", "post_activity_recovery"])

    # Training-only recovery conditioning invariance: changing validation-fold values cannot alter training fit!
    rng = np.random.default_rng(55)
    tr_df = pd.DataFrame({
        "post_activity_recovery": rng.normal(25, 6, 40),
        "hr_end_mean": rng.normal(165, 12, 40),
        "hr_pre_mean": rng.normal(72, 8, 40),
    })
    val_a = pd.DataFrame({"post_activity_recovery": [22.0, 28.0], "hr_end_mean": [160.0, 175.0], "hr_pre_mean": [70.0, 74.0]})
    val_b = val_a.copy()
    val_b.loc[1, "post_activity_recovery"] = 999.0  # wild perturbation on validation row 1!

    mod = re_eng.fit_conditioned_recovery_model(tr_df)
    res_a = re_eng.apply_conditioned_recovery_model(val_a, mod)
    res_b = re_eng.apply_conditioned_recovery_model(val_b, mod)
    # Row 0's conditioned score is 100% invariant to Row 1's validation shift!
    assert res_a.loc[0, "end_hr_conditioned_recovery"] == pytest.approx(res_b.loc[0, "end_hr_conditioned_recovery"], abs=1e-12)


def test_extended_19_scenario_simulation_suite_passes_over_seeds():
    """All 19 physiology & sensor-artifact falsification scenarios pass across multiple seeds (§3.2)."""
    res = re_eng.run_extended_19_scenario_simulation_suite(seeds=(2026, 2027))
    assert res["n_scenarios_total"] == 19
    assert res["all_19_passed"] is True
    assert len(res["extended_10_scenarios"]) == 10
    # Scenario 16 proves additive +10 bpm hardware offset biases hr_at_ref_load by +10 bpm while matched_load_hr_cost stays ~0!
    s16 = res["extended_10_scenarios"]["16_additive_device_offset_10bpm"]
    assert abs(s16["unadjusted_hr_at_ref_bias_bpm_mean"] - 10.0) < 0.8
    assert abs(s16["matched_cost_bias_bpm_mean"]) < 0.8
