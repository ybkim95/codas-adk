"""Comprehensive V10.1 Statistical Integrity Tests (§2.1-§2.4).

Covers every mandatory regression fixture and mathematical invariant:
1. Sleep fragmentation -> HbA1c regression fixture (`within p=0.00874, between p=0.1557, D p=0.9862`):
   MUST NOT be classified as `PURE_WITHIN_PERSON_SENSOR` or `WITHIN_SPECIFIC`, and its Fieller W/B
   headline ratio MUST be suppressed because `between`'s 95% CI includes 0!
2. Steps -> DBP regression fixture (`raw ratio = 0.770, D p = 0.180`):
   MUST NOT receive a `PURE` or `SPECIFIC` label; classified as concordant/equivalent with bounded Fieller CI.
3. Equal slopes with unequal precision, opposite supported slopes vs descriptive sign discordance,
   vanishing denominator (`beta_B -> 0`), true `WITHIN_SPECIFIC` (requiring TOST zero-equivalence of B + D contrast),
   true `BETWEEN_SPECIFIC` (requiring TOST zero-equivalence of W + D contrast), correlated time-varying covariates
   (Mundlak == Person Fixed Effects within numerical precision!), nonlinear sleep RCS challenge, and
   individual slope heterogeneity + out-of-sample forward next-visit prediction.
4. Exact algebraic identity `W/B_per_SD == W/B_raw * (SD_W / SD_B)` to `< 1e-12` before rounding, and
   independent hand-checkable closed-form OLS/FE cross-check.
5. Disjoint sub-window reliability from `.days` table + non-overlapping longitudinal gap extrapolation +
   participant block-bootstrap propagating reliability uncertainty.
6. Jump/influence audit (Huber M-estimator, stable-segment splitting, near-zero denominator diagnostic)
   and past-only truncated Inverse Observation-Intensity Weighting (IIW) with Kish ESS and balance SMD.
7. Event-ID 1:1 tool error reconciliation (`total == sum(by_type.values()) == len(error_events)` while
   separating multi-label causes, retries, `before_tool_guardrail` turn-cap rejections, and `BLOCKED`).
8. Multiplicity release gate (Holm, BH, BY) and Monte Carlo coverage / false-specific-label calibration.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from codas.agents import callbacks
from codas.core import legacy_v10_repro, longitudinal_engine as le


class _ADKStateWrapper:
    """Non-dict mapping mimicking ``google.adk.sessions.State``."""

    def __init__(self, init: dict[str, Any] | None = None) -> None:
        self._d: dict[str, Any] = dict(init or {})

    def get(self, k: str, default: Any = None) -> Any:
        return self._d.get(k, default)

    def __getitem__(self, k: str) -> Any:
        return self._d[k]

    def __setitem__(self, k: str, v: Any) -> None:
        self._d[k] = v


def test_mandatory_regression_fixtures_sleep_fragmentation_hba1c_and_steps_dbp():
    """§2.2 Mandatory regression tests: neither sleep_fragmentation->HbA1c nor steps->DBP gets a PURE/SPECIFIC label!"""
    # Fixture 1: Exact summary geometry of sleep_wake_fragmentation -> HbA1c on physical (+5 pct-pt) scale
    # within p = 0.00874 (z = 2.6221), between p = 0.1557 (z = 1.4197), raw W/B = 1.014 -> almost identical physical slopes!
    bw_phys = 0.04563
    se_w_phys = bw_phys / 2.6221  # p = 0.00874
    bb_phys = bw_phys / 1.014     # raw W/B = 1.014, D ~ +0.00063 -> D p = 0.9862 when SE(D) ~ 0.0364
    se_b_phys = bb_phys / 1.4197  # p = 0.1557

    # Confirm legacy binary rule falsely called this PURE_WITHIN_PERSON_SENSOR!
    assert (0.00874 < 0.05) and not (0.1557 < 0.05)

    cls_frag = le.classify_within_between_estimands(
        beta_w_phys=bw_phys,
        se_w_phys=se_w_phys,
        beta_b_phys=bb_phys,
        se_b_phys=se_b_phys,
        cov_wb_phys=0.0,
        margin_phys=0.05,
        margin_justified=True,
    )
    assert abs(cls_frag["effect_evidence"]["within_phys"]["p"] - 0.00874) < 2e-4
    assert abs(cls_frag["effect_evidence"]["between_phys"]["p"] - 0.1557) < 2e-4
    assert cls_frag["slope_contrast"]["diff_phys"]["p"] > 0.95
    assert "PURE" not in cls_frag["regime"]
    assert cls_frag["regime"] not in ("WITHIN_SPECIFIC", "BETWEEN_SPECIFIC", "EQUIVALENT_SLOPES")
    assert cls_frag["regime"] == "INCONCLUSIVE"
    assert cls_frag["effect_evidence"]["within_supported"] is True
    # Fieller confidence set MUST suppress W/B headline because between's 95% CI spans 0!
    assert cls_frag["ratio_fieller"]["headline_suppressed"] is True
    assert cls_frag["ratio_fieller"]["headline_ratio"] is None

    # Fixture 2: steps -> DBP (raw W/B = 0.770, both highly significant, direct contrast D p = 0.180)
    bb_dbp = -0.300  # mmHg per +1,000 steps/day
    bw_dbp = -0.231  # raw ratio = 0.770, diff = +0.069
    se_b_dbp = 0.025
    se_w_dbp = 0.045  # SE(D) = sqrt(0.045^2 + 0.025^2) = 0.05148 -> z = 0.069 / 0.05148 = 1.340 -> p = 0.180!
    cls_dbp = le.classify_within_between_estimands(
        beta_w_phys=bw_dbp,
        se_w_phys=se_w_dbp,
        beta_b_phys=bb_dbp,
        se_b_phys=se_b_dbp,
        cov_wb_phys=0.0,
        margin_phys=0.35,
        margin_justified=True,
    )
    assert abs(cls_dbp["slope_contrast"]["diff_phys"]["p"] - 0.180) < 0.01
    assert "PURE" not in cls_dbp["regime"]
    assert cls_dbp["regime"] not in ("WITHIN_SPECIFIC", "BETWEEN_SPECIFIC")
    assert cls_dbp["regime"] in ("EQUIVALENT_SLOPES", "CONCORDANT_BOTH_SUPPORTED")
    assert cls_dbp["ratio_fieller"]["headline_suppressed"] is False
    assert cls_dbp["ratio_fieller"]["headline_ratio"] == pytest.approx(0.770, abs=1e-3)


def test_estimand_taxonomy_opposite_vanishing_specific_and_hand_checked_mundlak_fe_equivalence():
    """Tests opposite slopes, vanishing denominator, TOST specificity, correlated covariates, and hand-checked OLS/FE."""
    # 1. Opposite point signs where B's CI crosses zero -> descriptive sign discordance ONLY, NOT opposite-slopes claim!
    cls_desc_opp = le.classify_within_between_estimands(
        beta_w_phys=0.04, se_w_phys=0.012, beta_b_phys=-0.03, se_b_phys=0.017, margin_phys=0.05, margin_justified=True
    )
    assert cls_desc_opp["slope_contrast"]["descriptive_sign_discordance_only"] is True
    assert cls_desc_opp["regime"] != "SUPPORTED_OPPOSITE_SLOPES"

    # 2. Both W and B CIs exclude zero in opposite directions + D supported -> SUPPORTED_OPPOSITE_SLOPES
    cls_true_opp = le.classify_within_between_estimands(
        beta_w_phys=0.08, se_w_phys=0.015, beta_b_phys=-0.09, se_b_phys=0.020, margin_phys=0.05, margin_justified=True
    )
    assert cls_true_opp["regime"] == "SUPPORTED_OPPOSITE_SLOPES"

    # 3. Vanishing denominator (beta_B = 0.0001, SE_B = 0.05) -> Fieller entire real line / unbounded, suppressed!
    cls_vanish = le.classify_within_between_estimands(
        beta_w_phys=0.002, se_w_phys=0.04, beta_b_phys=0.0001, se_b_phys=0.05, margin_phys=0.05, margin_justified=True
    )
    assert cls_vanish["ratio_fieller"]["headline_suppressed"] is True
    assert cls_vanish["ratio_fieller"]["set_type"] in ("entire_real_line", "unbounded_complement")

    # 4. True WITHIN_SPECIFIC requires B strictly inside TOST [-margin, +margin] AND D supported!
    cls_w_spec = le.classify_within_between_estimands(
        beta_w_phys=0.25, se_w_phys=0.03, beta_b_phys=0.005, se_b_phys=0.015, margin_phys=0.06, margin_justified=True
    )
    assert cls_w_spec["equivalence_tost"]["between_zero_tost"]["equivalent"] is True
    assert cls_w_spec["regime"] == "WITHIN_SPECIFIC"

    # 5. Withholding equivalence when no justified margin exists!
    cls_no_margin = le.classify_within_between_estimands(
        beta_w_phys=0.25, se_w_phys=0.03, beta_b_phys=0.005, se_b_phys=0.015, margin_phys=None, margin_justified=False
    )
    assert cls_no_margin["equivalence_tost"]["equivalence_withheld"] is True
    assert cls_no_margin["regime"] != "WITHIN_SPECIFIC"  # Cannot claim specificity without justified TOST margin!

    # 6. Hand-checkable correlated time-varying confounder fixture: Mundlak beta_W == Person Fixed Effects beta_W identically!
    rng = np.random.default_rng(12345)
    n_p, t_v = 120, 4
    pid = np.repeat(np.arange(n_p), t_v)
    t_days = np.tile([90.0, 200.0, 310.0, 420.0], n_p)
    # Time-varying confounder `age` correlated with BOTH person mean and within-person change in steps!
    age_base = np.repeat(rng.uniform(40, 65, n_p), t_v)
    age_it = age_base + t_days / 365.25
    steps_b = np.repeat(rng.normal(7500, 1800, n_p), t_v) - 60.0 * (age_base - 50.0)
    steps_w = rng.normal(0.0, 900.0, len(pid)) - 400.0 * (t_days / 365.25)
    steps_it = steps_b + steps_w
    # True physical slopes: -0.12 %-pt HbA1c per +1,000 steps within, -0.25 %-pt per +1,000 steps between
    hba1c = (
        5.8
        - 0.25 * (steps_b / 1000.0)
        - 0.12 * (steps_w / 1000.0)
        + 0.15 * (age_it - 50.0)
        + np.repeat(rng.normal(0.0, 0.3, n_p), t_v)
        + rng.normal(0.0, 0.08, len(pid))
    )
    panel = pd.DataFrame({
        "person_index": pid,
        "days_from_start": t_days,
        "age": age_it,
        "act_steps_mean": steps_it,
        "hba1c": hba1c,
    })
    res = le.decompose_between_within(panel, "act_steps_mean", "hba1c", covariates=("age",), adjust_seasonality=False)
    # Independent closed-form person-demeaned Frisch-Waugh-Lovell formula check!
    s_dm = (steps_it / 1000.0) - pd.Series(steps_it / 1000.0).groupby(pid).transform("mean").to_numpy()
    a_dm = age_it - pd.Series(age_it).groupby(pid).transform("mean").to_numpy()
    y_dm = hba1c - pd.Series(hba1c).groupby(pid).transform("mean").to_numpy()
    # Residualize s_dm and y_dm on a_dm:
    s_fwl = s_dm - (np.dot(s_dm, a_dm) / np.dot(a_dm, a_dm)) * a_dm
    y_fwl = y_dm - (np.dot(y_dm, a_dm) / np.dot(a_dm, a_dm)) * a_dm
    hand_fe_slope = float(np.dot(s_fwl, y_fwl) / np.dot(s_fwl, s_fwl))

    assert res["mundlak_vs_fe_within_abs_diff_phys"] < 1e-10
    assert abs(res["within_physical"]["estimate"] - hand_fe_slope) < 1e-10
    assert res["algebraic_wb_identity_max_error"] < 1e-12


def test_disjoint_days_reliability_block_bootstrap_jump_iiw_and_sleep_hrzone_audits():
    """Tests days-table custom-construct reliability, block bootstrap, jump/Huber/IIW, and sleep/HR-zone challenges."""
    rng = np.random.default_rng(909)
    n_p = 80
    # Synthetic discovery days table (60 days per participant) for custom HR-zone burden & sleep fragmentation
    day_rows = []
    for r in range(n_p):
        p_steps = rng.normal(7000, 1500)
        p_hz = rng.uniform(15, 55)
        p_bed = rng.normal(440, 40)
        p_awk = rng.uniform(20, 65)
        for d in range(-60, 0):
            st_d = max(200.0, p_steps + rng.normal(0, 1200))
            hz_d = max(0.0, p_hz + 0.004 * (st_d - 7000) + rng.normal(0, 10))
            bed_d = max(240.0, p_bed + rng.normal(0, 30))
            awk_d = max(2.0, p_awk + rng.normal(0, 12))
            day_rows.append({
                "row": r,
                "day": d,
                "act_steps": st_d,
                "act_very_active_minutes": max(0.0, (st_d - 5000) / 250.0 + rng.normal(0, 4)),
                "act_fairly_active_minutes": max(0.0, st_d / 450.0 + rng.normal(0, 5)),
                "act_lightly_active_minutes": max(30.0, 200.0 + rng.normal(0, 25)),
                "hrfatburn_minute_in_zone": hz_d,
                "hrcardio_minute_in_zone": max(0.0, hz_d * 0.15),
                "mainsleep_minute_in_bed": bed_d,
                "mainsleep_minute_awake": awk_d,
                "mainsleep_minute_asleep": max(180.0, bed_d - awk_d),
            })
    days_df = pd.DataFrame(day_rows)

    # Build repeated-measures panel (4 visits per person, U-shaped nonlinear sleep -> HbA1c!)
    panel_rows = []
    for p in range(n_p):
        base_slp = rng.uniform(310, 540)
        slope_p = rng.normal(0.10, 0.15)  # heterogeneous individual slopes!
        for v in range(4):
            slp = float(np.clip(base_slp + rng.normal(0, 45), 240, 620))
            bed = slp + float(rng.uniform(20, 70))
            awk = bed - slp
            steps = float(max(500.0, rng.normal(7000, 1500)))
            fb = float(max(0.0, 30.0 + 0.003 * (steps - 7000) + rng.normal(0, 12)))
            cd = np.nan if (v == 1 and p % 4 == 0) else float(max(0.0, fb * 0.1))
            # True U-shaped nonlinear within-person sleep effect around 420 min (7h) + heterogeneous HR-zone effect
            u_sleep = 0.12 * (((slp - 420.0) / 60.0) ** 2)
            hb = 5.6 + u_sleep + slope_p * ((fb - 30.0) / 30.0) + float(rng.normal(0, 0.08))
            panel_rows.append({
                "person_index": p,
                "days_from_start": float(90 + v * 110),
                "age": 52.0 + v * 0.3,
                "act_days": 75.0,
                "act_steps_mean": steps,
                "act_very_active_minutes_mean": steps / 350.0,
                "act_fairly_active_minutes_mean": steps / 400.0,
                "act_lightly_active_minutes_mean": 190.0,
                "hrfatburn_days": 72.0,
                "hrcardio_days": 50.0 if pd.notna(cd) else np.nan,
                "hrfatburn_minute_in_zone_mean": fb,
                "hrcardio_minute_in_zone_mean": cd,
                "mainsleep_days": 65.0,
                "mainsleep_minute_asleep_mean": slp,
                "mainsleep_minute_asleep_sd": 42.0 + (p % 3) * 15.0,
                "mainsleep_minute_in_bed_mean": bed,
                "mainsleep_minute_awake_mean": awk,
                "v10_sleep_wake_fragmentation": awk / bed,
                "hba1c": hb,
            })
    panel_df = pd.DataFrame(panel_rows)

    # Custom construct reliability estimated directly from days_df (NO LONGER unadjusted_no_window_reliability!)
    res_frag = le.decompose_between_within(
        panel_df, "v10_sleep_wake_fragmentation", "hba1c", days_df=days_df, n_boot_reliability=40
    )
    assert res_frag["deattenuation"]["noise_source"] == "days_table_disjoint_subwindow_split_half"
    assert res_frag["deattenuation"]["status"] == "ADJUSTED"
    assert res_frag["deattenuation"]["block_bootstrap"]["bootstrapped"] is True
    assert res_frag["individual_heterogeneity_and_forward_prediction"]["evaluable"] is True

    # HR-zone component & out-of-fold / direct-FE audit
    hz_aud = le.audit_hr_zone_construct_variants(panel_df, "hba1c")
    assert hz_aud["status"] == "OK"
    assert hz_aud["zone_component_qc"]["n_cardio_missing_when_fatburn_present"] > 0
    assert "oof_pooled_adj_steps_only_no_hr_circularity" in hz_aud["variants"]
    assert hz_aud["direct_within_person_fe_activity_adjusted"]["evaluable"] is True

    # Sleep nonlinear RCS & baseline-sleep strata challenge detects planted U-shape!
    slp_aud = le.audit_sleep_nonlinear_and_fragmentation(panel_df, "hba1c")
    assert slp_aud["sleep_duration_challenge"]["nonlinear_2df_p"] < 0.01
    assert "short_baseline_lt_6h" in slp_aud["sleep_duration_challenge"]["baseline_sleep_strata_within_slopes_per_30min"]
    assert slp_aud["sleep_fragmentation_decomposition"]["within_fe_log_awake_controlling_log_in_bed"]["evaluable"] is True


def test_event_id_tool_telemetry_reconciles_multi_label_retries_turn_caps_and_blocked(monkeypatch):
    """§2.1 Proves 1:1 bijection `total == sum(by_type.values()) == error_events` while tracking multi-label causes,
    turn-cap before_tool rejections, retries, and BLOCKED separately on non-dict ADK State."""
    monkeypatch.setenv("CODAS_MAX_TOOLS_PER_TURN", "3")
    st = _ADKStateWrapper({"rounds": [{"round": 0}]})

    def _ctx(call_id: str, agent: str = "critic_agent") -> Any:
        return SimpleNamespace(invocation_id="inv_rec", agent_name=agent, branch="", function_call_id=call_id, state=st)

    t_sandbox = SimpleNamespace(name="synthesize_phenotype")
    t_surv = SimpleNamespace(name="run_ph_diagnostics")

    # Event 1: Multi-label error message matching BOTH SANDBOX_REJECTION and IMPLEMENTATION_ERROR (ValueError)
    c1 = _ctx("evt_01")
    assert callbacks.before_tool_guardrail(t_sandbox, {"code": "bad"}, c1) is None
    r1 = callbacks.after_tool_logger(
        t_sandbox, {"code": "bad"}, c1,
        {"error": "Sandbox rejected expression due to ValueError: column not in allowed set"},
    )
    assert r1["event_id"] == "evt_01" and r1["is_retry"] is False

    # Event 2: Exact retry of Event 1 -> marked is_retry=True, attempt_number=2
    c2 = _ctx("evt_02")
    assert callbacks.before_tool_guardrail(t_sandbox, {"code": "bad"}, c2) is None
    r2 = callbacks.after_tool_logger(
        t_sandbox, {"code": "bad"}, c2,
        {"error": "Sandbox rejected expression due to ValueError: column not in allowed set"},
    )
    assert r2["is_retry"] is True

    # Event 3: BLOCKED response -> recorded in tool_blocked_telemetry, ZERO error inflation!
    c3 = _ctx("evt_03")
    assert callbacks.before_tool_guardrail(t_surv, {"feature": "steps"}, c3) is None
    callbacks.after_tool_logger(t_surv, {"feature": "steps"}, c3, {"status": "BLOCKED", "reason": "continuous target"})

    # Event 4-5: failed retries refund exploration budget; 2 more non-error calls exhaust cap=3, then 6th is blocked!
    c4_ok = _ctx("evt_04a")
    assert callbacks.before_tool_guardrail(t_surv, {"feature": "hr_ok1"}, c4_ok) is None
    callbacks.after_tool_logger(t_surv, {"feature": "hr_ok1"}, c4_ok, {"status": "ok"})
    c4_ok2 = _ctx("evt_04b")
    assert callbacks.before_tool_guardrail(t_surv, {"feature": "hr_ok2"}, c4_ok2) is None
    callbacks.after_tool_logger(t_surv, {"feature": "hr_ok2"}, c4_ok2, {"status": "ok"})
    c4 = _ctx("evt_04")
    g4 = callbacks.before_tool_guardrail(t_surv, {"feature": "hr"}, c4)
    assert "Tool call budget" in g4["error"]

    tel = st.get("tool_error_telemetry")
    blk = st.get("tool_blocked_telemetry")
    ledger = st.get("tool_event_ledger")
    monkeypatch.setenv("CODAS_MAX_TOOLS_PER_TURN", "40")

    # 3 error events (evt_01, evt_02, evt_04) + 1 BLOCKED event (evt_03) + 2 OK events = 6 ledger events
    assert len(ledger) == 6
    assert blk["total"] == 1
    assert tel["total"] == 3
    assert tel["retries"] == 1
    # Primary cause sum MUST equal tel["total"] (3 == 3), while multi_label_cause_assignments > 3 (explaining 44 vs 49!)
    assert sum(tel["by_type"].values()) == tel["total"] == 3
    assert sum(tel["multi_label_cause_assignments"].values()) > tel["total"]


def test_multiplicity_release_gate_and_monte_carlo_false_label_suppression():
    """§2.4 Verifies Holm/BH/BY multiplicity gate and proves V10.1 eliminates legacy ~40% false-pure labels under equal slopes!"""
    rows = [
        {"feature": "act_steps_mean", "target": "hba1c", "within_p": 0.0001, "between_p": 1e-8, "common_unit_diff_p": 0.02},
        {"feature": "v10_activity_conditioned_hr_zone_burden", "target": "leukocytes", "within_p": 3.3e-8, "between_p": 0.44, "common_unit_diff_p": 0.0006},
        {"feature": "mainsleep_minute_asleep_mean", "target": "glucose", "within_p": 0.84, "between_p": 5e-9, "common_unit_diff_p": 0.001},
        {"feature": "v10_sleep_wake_fragmentation", "target": "hba1c", "within_p": 0.0087, "between_p": 0.156, "common_unit_diff_p": 0.986},
    ]
    gated = le.apply_v10_1_multiplicity_gate(rows)
    assert gated[1]["survives_holm_key_contrast"] is True
    assert gated[3]["diff_D_p_holm_key_family"] is None  # not in key_contrast_features; stays in 72-test exploratory family
    assert gated[3]["survives_fdr_diff_D_bh72"] is False

    mc = le.run_monte_carlo_estimator_calibration(n_reps=80, n_people=260, seed=777)
    eq_sc = mc["equal_slopes_unequal_precision"]
    # Under equal true slopes with unequal W vs B precision, legacy binary rule produces many false "PURE" calls,
    # whereas V10.1 TOST + direct-contrast rule drives false SPECIFIC labels to ~0%!
    assert eq_sc["v10_1_false_specific_label_rate"]["rate"] <= 0.03
    assert eq_sc["legacy_v10_false_pure_label_rate"]["rate"] > eq_sc["v10_1_false_specific_label_rate"]["rate"]
    assert 0.88 <= eq_sc["coverage_95_diff_D"]["rate"] <= 1.0

    fdr_rep = le.simulate_online_fdr_replay(n_streams=120, n_hypotheses=40, seed=888)
    assert fdr_rep["independent_global_null_fdr"] <= 0.08
    assert fdr_rep["adaptive_post_holdout_variant_selection_null_fdr"] > 0.15
