"""Comprehensive CoDaS v10 Tests: P0 Reliability & 8-Axis Grading, Provenance Ledger, V10-A, V10-B, and V10-C."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from codas.agents import callbacks, tools, verifiers
from codas.core import (
    claim_adjudicator,
    feature_sandbox,
    longitudinal_engine,
    provenance,
    reserve_engine,
    transition_engine,
)
from codas.core.claim_adjudicator import ClaimTier, EvidenceGrade


class _FakeADKState:
    """Mimics ``google.adk.sessions.State`` (mapping-like ``get``/``__getitem__``/``__setitem__``, NOT ``dict``)."""

    def __init__(self, initial: dict[str, Any] | None = None):
        self._data: dict[str, Any] = dict(initial or {})

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._data[key] = value

    def __contains__(self, key: str) -> bool:
        return key in self._data


def test_v10_p0_zero_preventable_errors_turn_budget_and_blocked_caching(tmp_path, monkeypatch):
    """Eliminates all 5 forensic V9 preventable error classes (ADK State turn cap, BLOCKED panel/survival tools,
    Series-returning num(df,'col') + positive(lower=...), and expanded CodeAct AST/dict budgets)."""
    assert not isinstance(_FakeADKState(), dict)

    # 1. ADK State turn-cap resets cleanly across discovery rounds & debate candidates, and emits _budget_notice!
    monkeypatch.setenv("CODAS_MAX_TOOLS_PER_TURN", "6")
    st = _FakeADKState({"rounds": [{"round": 0}]})
    ctx_r1 = SimpleNamespace(invocation_id="inv_v10", agent_name="statistical_interpreter", branch="", state=st)
    dummy_tool = SimpleNamespace(name="run_dose_response")

    for i in range(6):
        guard = callbacks.before_tool_guardrail(dummy_tool, {}, ctx_r1)
        assert guard is None
        logged = callbacks.after_tool_logger(dummy_tool, {}, ctx_r1, {"ok": True})
        if i >= 1:
            assert "_budget_notice" in (logged or {})

    # 7th call in Round 1 hits cap
    assert "Tool call budget" in (callbacks.before_tool_guardrail(dummy_tool, {}, ctx_r1) or {}).get("error", "")

    # Advancing to Round 2 resets the budget cleanly even under the SAME invocation_id and non-dict ADK State!
    st["rounds"] = [{"round": 0}, {"round": 1}]
    assert callbacks.before_tool_guardrail(dummy_tool, {}, ctx_r1) is None
    monkeypatch.setenv("CODAS_MAX_TOOLS_PER_TURN", "40")

    # 2. Continuous outcome + period panel missing intraday column -> returns & caches BLOCKED (0 tool errors!)
    rng = np.random.default_rng(10)
    n = 120
    cohort_csv = tmp_path / "cont.csv"
    panel_csv = tmp_path / "cont.panel.csv"
    pd.DataFrame({
        "age": rng.uniform(40, 70, n),
        "female": rng.integers(0, 2, n),
        "act_steps_mean": rng.normal(7000, 1500, n),
        "hr10h_resting_hr": rng.normal(66, 8, n),
        "glucose": rng.normal(98, 14, n),
    }).to_csv(cohort_csv, index=False)
    pd.DataFrame({
        "person_index": np.repeat(np.arange(40), 3),
        "days_from_start": np.tile([0, 120, 240], 40),
        "age": np.repeat(rng.uniform(40, 70, 40), 3),
        "act_steps_mean": rng.normal(7000, 1500, 120),
        "glucose": rng.normal(98, 14, 120),
    }).to_csv(panel_csv, index=False)

    st_anl = _FakeADKState({
        "csv_path": str(cohort_csv),
        "panel_csv_path": str(panel_csv),
        "target_column": "glucose",
        "confounder_columns": ["age", "female"],
        "rounds": [{"round": 0}],
    })
    ctx_anl = SimpleNamespace(invocation_id="inv_anl", agent_name="defender_agent", branch="", state=st_anl)

    wb_res = tools.run_within_between_decomposition("hr10h_resting_hr", ctx_anl)
    assert wb_res["status"] == "BLOCKED"
    assert "error" not in wb_res
    assert wb_res["analysis_id"] == "ANL-0001"
    assert len(wb_res["result_sha256"]) == 16
    callbacks.after_tool_logger(SimpleNamespace(name="run_within_between_decomposition"), {}, ctx_anl, wb_res)
    assert st_anl.get("tool_error_telemetry") is None  # Zero errors counted!

    # Calling again hits _earlier() cache without re-running!
    wb_again = tools.run_within_between_decomposition("hr10h_resting_hr", ctx_anl)
    assert wb_again["status"] == "BLOCKED" and "Already run" in wb_again["note"]

    traj_res = tools.run_trajectory_analysis("act_steps_mean", ctx_anl)
    assert traj_res["status"] == "BLOCKED" and "error" not in traj_res
    ph_res = tools.run_ph_diagnostics("act_steps_mean", ctx_anl)
    assert ph_res["status"] == "BLOCKED" and "error" not in ph_res

    # 3. Series-returning num(df, 'col') supports .notna(), .where(), .reindex() AND positive(s, lower=0.0)
    period_code = (
        "def compute(df):\n"
        "    s = num(df, 'act_steps_mean')\n"
        "    clean = s.where(s.notna(), 0.0).reindex(df.index)\n"
        "    return np.log1p(positive(clean, lower=1.0))\n"
    )
    ser = feature_sandbox.execute_period(period_code, pd.read_csv(cohort_csv), use_subprocess=False)
    assert len(ser) == n and ser.notna().all()

    # 4. CodeAct supports 45-key aggregate dict without hitting the old 30-key ceiling
    many_keys_code = (
        "def analyze(df):\n"
        "    s = num(df, 'act_steps_mean')\n"
        "    return {f'q_{i}': float(s.quantile(i / 50.0)) for i in range(1, 46)}\n"
    )
    ca_out = tools.run_codeact_analysis("quantiles_45", "check 45 scalar keys", many_keys_code, ctx_anl)
    assert "error" not in ca_out and len(ca_out["metrics"]) == 45


def test_v10_p0_eight_axis_deterministic_evidence_matrix_and_overclaim_blocker():
    """Enforces 8-axis PASS/FAIL/INCONCLUSIVE/BLOCKED grading and blocks v7_gerd / v9_dbp overclaims."""
    # Case A: v7_gerd failure mode (replicated, but ΔC-index 95% CI spans 0 AND failed dose-response) -> TIER_3!
    gerd_like = {
        "feature": "syn_episodic_wake_surge_v2_a50cacb5",
        "role": "novel",
        "replicated": True,
        "robust": False,
        "falsification_failed": ["dose-response"],
        "novelty_classification": {"status": "POTENTIALLY_NOVEL"},
        "effect_sizes": {"prediction": {"gain_beyond_strong": 0.0041, "gain_beyond_strong_ci95": [-0.0030, 0.0112]}},
    }
    adj_gerd = claim_adjudicator.adjudicate_claim(gerd_like)
    em_gerd = adj_gerd["evidence_matrix"]
    assert set(em_gerd.keys()) == set(claim_adjudicator.EVIDENCE_AXES)
    assert all(v in ("PASS", "FAIL", "INCONCLUSIVE", "BLOCKED") for v in em_gerd.values())
    assert em_gerd["association"] == EvidenceGrade.PASS
    assert em_gerd["incremental_prediction"] != EvidenceGrade.PASS
    assert adj_gerd["permitted_claim_tier"] == ClaimTier.TIER_3_REPLICATED_EXTENSION_OR_REDUNDANT

    # Case B: v9_dbp hr10h_sedentary_hr failure mode (sign flip + ΔR² CI spans 0 + standard intraday summary)
    dbp_like = {
        "feature": "hr10h_sedentary_hr",
        "role": "novel",
        "replicated": True,
        "robust": True,
        "discovery_rho": 0.1633,
        "discovery_adj_rho": -0.0153,
        "effect_sizes": {"prediction": {"gain_beyond_strong": 0.00102, "gain_beyond_strong_ci95": [-0.00049, 0.00261]}},
    }
    adj_dbp = claim_adjudicator.adjudicate_claim(dbp_like)
    assert adj_dbp["incremental_value"] == "COLLINEAR_OR_SIGN_UNSTABLE"
    assert adj_dbp["evidence_matrix"]["incremental_prediction"] == EvidenceGrade.FAIL
    assert adj_dbp["evidence_matrix"]["mechanistic_evidence"] == EvidenceGrade.BLOCKED
    assert "validated_mechanistic_biomarker" in adj_dbp["forbidden_prose_claims"]
    assert adj_dbp["permitted_claim_tier"] == ClaimTier.TIER_3_REPLICATED_EXTENSION_OR_REDUNDANT

    # Verifier deterministically flags Defender prose calling it a "primary validated mechanistic biomarker"
    bad_prose = (
        "In 8500 participants adjusted for confounders with 95% CI, multivariable benchmark shows "
        "hr10h_sedentary_hr is our primary validated mechanistic biomarker despite observational limitation "
        "requiring external cohort validation."
    )
    audit = verifiers.verify_report(bad_prose, {"fact_sheet": {}, "analyses": [{"result": {"n": 8500, "ci": 95}}]})
    assert any("mechanistic" in fl for fl in audit["overclaim_flags"])


def test_v10_p0_cryptographic_hypothesis_provenance_ledger():
    """Tracks human vs co-designed vs AI-autonomous origin, AST SHA-256, failed variants, and holdout events."""
    f1 = "def compute(df):\n    # comment A\n    return df['a'] / df['b']\n"
    f2 = "def compute(df):\n    # different comment & spacing!\n    return (df['a']   /   df['b'])\n"
    assert provenance.canonical_ast_sha256(f1) == provenance.canonical_ast_sha256(f2)

    ledger = provenance.record_provenance_entry(
        None,
        feature="act_steps_mean",
        origin=provenance.ProvenanceOrigin.HUMAN_SEEDED,
        data_access_scope="outcome_blind_phase_a",
        expected_direction=-1,
    )
    ledger = provenance.record_provenance_entry(
        ledger,
        feature="syn_cardiac_recovery_ab12cd34",
        origin=provenance.ProvenanceOrigin.AI_AUTONOMOUS,
        data_access_scope="outcome_blind_phase_a",
        formula=f1,
        panel="hour",
        author_agent="hypotheses_agent",
    )
    ledger = provenance.record_failed_variant(
        ledger,
        name="broken_min_hr",
        formula="def compute(h): return h['x'].notna()",
        failure_reason="low coverage < 20%",
        data_access_scope="discovery_round_1",
    )
    ledger = provenance.record_holdout_event(
        ledger,
        features=["syn_cardiac_recovery_ab12cd34"],
        event="evaluated_once",
        prereg_sha256="deadbeef1234",
    )
    ledger = provenance.record_external_validation(
        ledger,
        feature="syn_cardiac_recovery_ab12cd34",
        cohort="Malaga_CPET",
        status="PASS",
        metrics={"delta_r2": 0.08},
    )
    s = ledger["summary"]
    assert s["total_registered_constructs"] == 2
    assert s["by_origin"] == {"human_seeded": 1, "ai_autonomous": 1}
    assert s["outcome_blind_originated"] == 2
    assert s["failed_variants_logged"] == 1
    rec = ledger["entries"]["syn_cardiac_recovery_ab12cd34"]
    assert [e["event"] for e in rec["holdout_access_history"]] == ["unopened", "evaluated_once"]
    assert rec["external_validation"][0]["cohort"] == "Malaga_CPET"


def test_v10_a_six_regime_within_between_reassessment_benchmark():
    """Verifies all 6 V10-A synthetic longitudinal regimes separate SD-scaling & regression dilution from biology."""
    pytest.importorskip("statsmodels")
    res = longitudinal_engine.run_synthetic_longitudinal_benchmark(seed=2026)

    # 1. Equal true raw slopes: naive per-SD ratio is ~0.27 due to sd_w/sd_b, while common-unit raw ratio is ~1.0!
    r_eq = res["equal_within_between"]
    assert r_eq["per_sd_within_to_between_ratio"] < 0.45
    assert 0.85 <= r_eq["raw_within_to_between_slope_ratio"] <= 1.15
    assert r_eq["common_unit_slope_diff"]["p"] > 0.05

    # 2. True biological attenuation: even after de-attenuation, within slope is <45% of between slope (p < 0.001)
    r_att = res["true_within_attenuation"]
    assert r_att["deattenuation"]["deattenuated_within_to_between_ratio"] < 0.45
    assert r_att["deattenuation"]["deattenuated_slope_diff"]["p"] < 1e-4

    # 3. Pure measurement error: naive per-SD ~0.18, raw ~0.48, Griliches-Hausman de-attenuated recovers ~1.0!
    r_me = res["pure_measurement_error"]
    assert r_me["per_sd_within_to_between_ratio"] < 0.30
    assert r_me["raw_within_to_between_slope_ratio"] < 0.65
    assert 0.78 <= r_me["deattenuation"]["deattenuated_within_to_between_ratio"] <= 1.22

    # 4-6. Informative visits, device replacement step-shift, and seasonal confounding
    assert res["informative_visit_frequency"]["bias_diagnostics"]["informative_visit_bias_flag"] is True
    assert res["device_replacement_shift"]["bias_diagnostics"]["device_shift_sensitive"] is True
    assert res["seasonal_activity_confounding"]["within"]["p"] > 0.05


def test_v10_b_physiological_reserve_nine_sensor_falsifications():
    """All 9 sensor-artifact & peak-intensity coupling falsification experiments pass."""
    bat = reserve_engine.run_sensor_falsification_battery(seed=2026)
    assert bat["all_passed"] is True
    c5 = bat["checks"]["5_intensity_only_invariance"]
    assert abs(c5["naive_d2_load_rho"]) > 0.85
    assert abs(c5["conditioned_d2_load_rho"]) < 0.15
    assert bat["checks"]["8_wear_off_non_interpolation"]["false_bouts_extracted"] == 0


def test_v10_c_preclinical_transition_and_unbiased_changepoint_selection():
    """Unbiased 3-model trajectory selection & prospective preclinical ΔR_i -> future ΔHbA1c transition."""
    bench = transition_engine.run_synthetic_transition_benchmark(seed=2026)
    assert bench["stationary_specificity"] >= 0.90
    assert bench["gradual_drift_accuracy"] >= 0.90
    assert bench["changepoint_sensitivity"] >= 0.90
    assert bench["preclinical_reserve_transition"]["status"] == "PASS"
    assert bench["preclinical_reserve_transition"]["delta_r2_ci95"][0] > 0.0
    assert bench["habitual_steps_placebo_transition"]["status"] == "FAIL"


def test_v10_core_modules_remain_100_percent_domain_agnostic():
    """Every module under codas/core/ has zero codas.aou imports."""
    core_dir = Path(__file__).resolve().parents[1] / "codas" / "core"
    for py in sorted(core_dir.glob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("codas.aou"), f"{py.name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("codas.aou"), f"{py.name} imports from {mod}"
