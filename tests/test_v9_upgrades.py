"""Comprehensive CoDaS v9 Architecture, Statistical Rigor, & 4-World Discovery Benchmark Tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from codas.aou import confirm, manifest
from codas.core import (
    analyses,
    claim_adjudicator,
    cross_outcome,
    feature_sandbox,
    literature,
    longitudinal_engine,
    outcome_semantics,
    statistics,
    temporal_grammar,
    world_model,
)
from codas.core.claim_adjudicator import ClaimTier


def test_outcome_semantics_and_polarity_aligned_cross_outcome_synthesis():
    """HDL (+) and TG/HbA1c/WBC (-) unite as ONE protective principle; mean/mean vs mean/sd stay distinct."""
    sem_hdl = outcome_semantics.get_semantics("v7_hdl")
    sem_tg = outcome_semantics.get_semantics("v7_triglycerides")
    sem_k = outcome_semantics.get_semantics("v9_potassium")
    assert sem_hdl.adverse_direction == -1
    assert sem_tg.adverse_direction == 1
    assert sem_k.adverse_direction == 0

    states = {
        "v7_hdl": {
            "confirmation": {"hypotheses": [
                {"feature": "act_very_active_minutes_mean", "rho": 0.082, "p_one_sided": 1e-5, "p": 2e-5,
                 "role": "novel", "replicated": True, "robust": True},
                {"feature": "act_steps_mean_over_act_lightly_active_minutes_mean",
                 "definition": {"op": "ratio", "a": "act_steps_mean", "b": "act_lightly_active_minutes_mean"},
                 "rho": 0.075, "p_one_sided": 2e-5, "p": 4e-5, "role": "novel", "replicated": True},
            ]},
        },
        "v7_triglycerides": {
            "confirmation": {"hypotheses": [
                {"feature": "act_very_active_minutes_mean", "rho": -0.079, "p_one_sided": 1e-5, "p": 2e-5,
                 "role": "novel", "replicated": True, "robust": True},
                {"feature": "act_steps_mean_over_act_lightly_active_minutes_sd",
                 "definition": {"op": "ratio", "a": "act_steps_mean", "b": "act_lightly_active_minutes_sd"},
                 "rho": -0.090, "p_one_sided": 1e-10, "p": 2e-10, "role": "novel", "replicated": True},
            ]},
        },
        "v7_hba1c": {
            "confirmation": {"hypotheses": [
                {"feature": "act_very_active_minutes_mean", "rho": -0.080, "p_one_sided": 4e-6, "p": 8e-6,
                 "role": "novel", "replicated": True, "robust": True},
            ]},
        },
    }
    rep = cross_outcome.synthesize_outcomes(states)
    assert rep["directional_conflicts"] == []
    shared = {s["construct"]: s for s in rep["shared_principles"]}
    assert "act_very_active_minutes_mean" in shared
    assert shared["act_very_active_minutes_mean"]["adverse_risk_direction"] == -1
    assert len(shared["act_very_active_minutes_mean"]["outcomes_nominal"]) == 3

    # Ratio constructs with _mean vs _sd denominators must NEVER be merged into one construct!
    assert "act_steps_mean__ratio__act_lightly_active_minutes_mean" in rep["effect_matrix"]
    assert "act_steps_mean__ratio__act_lightly_active_minutes_sd" in rep["effect_matrix"]


def test_scientific_claim_adjudicator_and_ast_formula_auditor():
    """Catches comment-vs-AST quantile mismatches, _hr_min bias, and redundant ΔR²≈0 replications."""
    buggy_code = (
        "def compute(hours):\n"
        "    # Nocturnal basal HR Q10 minus active peak Q90\n"
        "    q_low = hours.groupby('row')['hr10h_hr_min'].quantile(0.25)\n"
        "    wk = hours[hours['is_weekend'] == 1].groupby('row')['hr10h_hr_mean'].quantile(0.90)\n"
        "    return wk - q_low\n"
    )
    audit = claim_adjudicator.audit_synthesized_code(buggy_code, "Q10 nocturnal minimum heart rate")
    w_joined = " | ".join(audit["warnings"])
    assert "comment_code_quantile_mismatch" in w_joined
    assert "extreme_value_observation_count_sensitivity" in w_joined
    assert "calendar_weekday_dependence" in w_joined

    clean_code = (
        "def compute(hours):\n"
        "    # Activity-adjusted HR slope across 24h profile\n"
        "    return hour_activity_adjusted_hr_slope(hours)\n"
    )
    clean_audit = claim_adjudicator.audit_synthesized_code(clean_code, "Activity-adjusted HR slope")
    assert clean_audit["warnings"] == []

    # Case 1: Replicated novel construct with negligible ΔR² over strong baseline -> TIER_3!
    redundant_row = {
        "feature": "syn_fragmentation_proxy_1234abcd",
        "role": "novel",
        "replicated": True,
        "robust": True,
        "novelty_classification": {"status": "POTENTIALLY_NOVEL"},
        "effect_sizes": {"prediction": {"gain_beyond_strong": 0.0004, "gain_beyond_strong_ci95": [-0.0012, 0.0019]}},
        "within_person": {"within": {"estimate": 0.04, "p": 0.01}, "same_direction": True},
    }
    adj_red = claim_adjudicator.adjudicate_claim(redundant_row, synthesized_record={"code": clean_code, "reliability_icc": 0.85})
    assert adj_red["incremental_value"] == "NEGLIGIBLE_INCREMENTAL"
    assert adj_red["permitted_claim_tier"] == ClaimTier.TIER_3_REPLICATED_EXTENSION_OR_REDUNDANT

    # Case 2: Replicated + incremental + longitudinal, but literature UNASSESSED -> TIER_2 (never TIER_1!)
    unassessed_row = {
        **redundant_row,
        "novelty_classification": {"status": "UNASSESSED"},
        "effect_sizes": {"prediction": {"gain_beyond_strong": 0.0075, "gain_beyond_strong_ci95": [0.0028, 0.0124]}},
    }
    adj_un = claim_adjudicator.adjudicate_claim(unassessed_row, synthesized_record={"code": clean_code, "reliability_icc": 0.88})
    assert adj_un["permitted_claim_tier"] == ClaimTier.TIER_2_INCREMENTAL_CANDIDATE

    # Case 3: Replicated + robust + incremental + within-person + assessed novel + clean AST -> TIER_1!
    tier1_row = {
        **unassessed_row,
        "novelty_classification": {"status": "NOVEL_CANDIDATE"},
    }
    adj_t1 = claim_adjudicator.adjudicate_claim(tier1_row, synthesized_record={"code": clean_code, "reliability_icc": 0.88})
    assert adj_t1["permitted_claim_tier"] == ClaimTier.TIER_1_VALIDATED_NOVEL_DISCOVERY


def test_longitudinal_engine_and_period_phenotype_within_person_tracking(tmp_path):
    """Track C: decomposes within- vs between-person tracking and replays panel='period' constructs on panel.csv."""
    pytest.importorskip("statsmodels")
    rng = np.random.default_rng(2029)
    n_people, visits = 240, 4
    pid = np.repeat(np.arange(n_people), visits)
    person_steps_base = np.repeat(rng.uniform(4000, 10000, n_people), visits)
    occasion_steps = np.clip(person_steps_base + rng.normal(0, 900, len(pid)), 1000, 20000)

    # Allometric dispersion varies systematically WITHIN each person across visits and drives longitudinal y!
    person_disp_trait = np.repeat(rng.normal(0, 0.25, n_people), visits)
    within_disp_shock = rng.normal(0, 0.35, len(pid))
    true_disp = person_disp_trait + within_disp_shock
    steps_sd = np.expm1(np.clip(0.65 * np.log1p(occasion_steps) + true_disp, 1.0, 10.0))

    # Stable trait varies ONLY between people (0 within-person effect on y)
    chronic_trait = np.repeat(rng.normal(60, 8, n_people), visits) + rng.normal(0, 0.8, len(pid))

    y_panel = (
        100.0
        + np.repeat(rng.normal(0, 4.0, n_people), visits)
        + 4.5 * within_disp_shock
        + 4.0 * person_disp_trait
        + 0.35 * (chronic_trait - 60.0) * 0.0  # wait: give chronic_trait between-only effect!
    )
    person_trait_mean = pd.Series(chronic_trait).groupby(pid).transform("mean").to_numpy()
    y_panel = y_panel + 0.45 * (person_trait_mean - 60.0) + rng.normal(0, 2.0, len(pid))

    panel_df = pd.DataFrame({
        "person_index": pid,
        "days_from_start": np.tile([90, 210, 330, 450], n_people),
        "age": np.repeat(rng.uniform(35, 72, n_people), visits),
        "act_steps_mean": occasion_steps,
        "act_steps_sd": steps_sd,
        "hr_trait_mean": chronic_trait,
        "glucose": y_panel,
    })

    # 1. Chronic trait -> never legacy binary STABLE_TRAIT_BETWEEN_ONLY; when D p=0.065, V10.1 honestly marks INCONCLUSIVE
    res_trait = longitudinal_engine.decompose_between_within(panel_df, "hr_trait_mean", "glucose")
    assert res_trait["between"]["p"] < 1e-4
    assert res_trait["within"]["p"] > 0.05
    assert res_trait["tracks_individual_change"] is False
    assert res_trait["estimand_classification"]["effect_evidence"]["between_supported"] is True
    assert res_trait["tracking_regime"] in ("BETWEEN_SPECIFIC", "SUPPORTED_SLOPE_DIVERGENCE", "INCONCLUSIVE")

    # 2. Custom panel='period' construct using allometric_dispersion -> replays on baseline AND panel!
    period_code = (
        "def compute(df):\n"
        "    return allometric_dispersion(df['act_steps_sd'], df['act_steps_mean'], power=0.65)\n"
    )
    base_df = panel_df.groupby("person_index", as_index=False).first()
    ser, meta = feature_sandbox.verify_and_compute_period(
        "allometric_step_disp", period_code, base_df,
        allowed_columns=["act_steps_mean", "act_steps_sd"], panel_df=panel_df,
    )
    assert len(ser) == n_people
    assert meta["reliability_icc"] is not None and meta["reliability_icc"] > 0.25

    defn = {"synthesized": {**meta, "panel": "period"}}
    rebuilt = analyses.rebuild_feature(panel_df, meta["column"], defn)
    assert rebuilt is not None and len(rebuilt) == len(panel_df)

    res_disp = longitudinal_engine.decompose_between_within(
        panel_df, meta["column"], "glucose", definition=defn, direction=1,
    )
    assert res_disp["within"]["p"] < 1e-10
    assert res_disp["tracks_individual_change"] is True
    assert res_disp["tracking_regime"] in ("EQUIVALENT_SLOPES", "CONCORDANT_BOTH_SUPPORTED")
    assert res_disp["same_direction"] is True


def test_track_a_24h_cardiac_adaptation_and_track_b_orthogonal_organization():
    """Track A 24h profile invariance + activity-adjusted HR slope; Track B volume orthogonalization."""
    rng = np.random.default_rng(77)
    n_people = 90
    true_slope = rng.uniform(0.6, 2.4, n_people)
    rows = []
    for r in range(n_people):
        basal_hr = rng.uniform(56, 72)
        for half in (1, 2):
            for wk in (0, 1):
                for hr_clk in range(24):
                    active = 8 <= hr_clk <= 20
                    steps_m = float(rng.uniform(4.0, 16.0) if active else rng.uniform(0.0, 0.8))
                    act_frac = float(np.clip(steps_m / 20.0, 0.0, 0.95))
                    mins = float(rng.integers(25, 58))
                    hr_m = basal_hr + true_slope[r] * steps_m + float(rng.normal(0, 0.9))
                    rows.append({
                        "row": r, "half": half, "is_weekend": wk, "hour": hr_clk,
                        "hr10h_hr_mean": hr_m, "hr10h_hr_sd": 4.0, "hr10h_hr_min": hr_m - 6.0,
                        "hr10h_minutes": mins, "stepsday_steps_mean": steps_m,
                        "stepsday_steps_sd": 3.0, "stepsday_active_frac": act_frac, "stepsday_minutes": mins,
                    })
    hours_df = pd.DataFrame(rows)

    # 1. Flipping is_weekend labels (simulating arbitrary date shift!) leaves 24h primitives 100% IDENTICAL!
    hours_flipped = hours_df.copy()
    hours_flipped["is_weekend"] = 1 - hours_flipped["is_weekend"]

    s_orig = temporal_grammar.hour_activity_adjusted_hr_slope(hours_df)
    s_flip = temporal_grammar.hour_activity_adjusted_hr_slope(hours_flipped)
    assert np.allclose(s_orig.to_numpy(), s_flip.to_numpy(), atol=1e-10)

    # Recovers planted individual cardiovascular reactivity slope accurately (rho > 0.95) & high split-half ICC!
    rho_slope, _, _ = statistics.safe_spearman(s_orig.to_numpy(), true_slope)
    assert rho_slope > 0.95
    icc = feature_sandbox.split_half_reliability(
        "def compute(hours):\n    return hour_activity_adjusted_hr_slope(hours)\n",
        hours_df, use_subprocess=False,
    )
    assert icc is not None and icc > 0.85

    exc = temporal_grammar.hour_matched_load_hr_excursion(hours_df, ref_steps=8.0)
    rec = temporal_grammar.hour_post_peak_cardiac_recovery(hours_df)
    nonex = temporal_grammar.hour_nonexertional_hr_load(hours_df)
    assert exc.notna().sum() == n_people and rec.notna().sum() == n_people and nonex.notna().sum() == n_people

    # 2. Track B: orthogonalize_volume eliminates step-volume collinearity (|rho| < 0.05)!
    steps_vol = pd.Series(rng.uniform(2000, 14000, 400))
    pure_org = pd.Series(rng.normal(0, 1, 400))
    confounded_frag = -0.90 * ((steps_vol - steps_vol.mean()) / steps_vol.std()) + 0.35 * pure_org
    orth = temporal_grammar.orthogonalize_volume(confounded_frag, steps_vol, degree=2)
    rho_vol, _, _ = statistics.safe_spearman(orth.to_numpy(), steps_vol.to_numpy())
    rho_pure, _, _ = statistics.safe_spearman(orth.to_numpy(), pure_org.to_numpy())
    assert abs(rho_vol) < 0.05
    assert rho_pure > 0.90


def test_literature_http429_cascade_codeact_num_and_run_manifest_adjudicate(tmp_path, monkeypatch):
    """3-tier bibliographic HTTP-429 cascade, CodeAct num(df, 'col'), and zero-holdout-retest RunManifest adjudication."""
    monkeypatch.setattr(literature, "_sleep", lambda s: None)
    monkeypatch.setattr(literature, "_EUROPE_PMC_UNREACHABLE", False)

    def rate_limited_opener(url, timeout):
        if "ebi.ac.uk" in url or "openalex.org" in url:
            return 429, b'{"error": "rate limited"}'
        # Crossref answers cleanly!
        return 200, json.dumps({
            "message": {
                "total-results": 4,
                "items": [{"DOI": "10.1038/s41591-026-00001-x", "title": ["Activity-matched heart rate and HDL"],
                           "container-title": ["Nature Medicine"], "published": {"date-parts": [[2026]]},
                           "type": "journal-article", "is-referenced-by-count": 12}],
            }
        }).encode()

    ev = literature.evidence("chronotropic reserve", [], ["HDL cholesterol"], opener=rate_limited_opener)
    assert ev["novelty"] == "emerging" and ev["source"] == "Crossref" and ev["papers"] == 4
    assert literature._EUROPE_PMC_UNREACHABLE is False  # Never permanently poisoned by HTTP 429!

    # CodeAct `num(df, 'col')` handles string-contaminated numeric columns cleanly
    messy_df = pd.DataFrame({"x": ["1.0", "2.5", "NA", "4.0", "5.5"] * 12, "y": [2.0, 4.1, 0.0, 8.2, 11.0] * 12})
    ca_res = feature_sandbox.execute_analysis_code(
        "def analyze(df):\n"
        "    r, p, n = safe_spearman(num(df, 'x'), num(df, 'y'))\n"
        "    return {'rho': r, 'p': p, 'n': n}\n",
        messy_df, use_subprocess=False,
    )
    assert ca_res["n"] == 48 and ca_res["rho"] > 0.95

    # RunManifest & Retroactive Adjudication leave holdout_ledger.jsonl 100% untouched
    ledger_p = tmp_path / "holdout_ledger.jsonl"
    ledger_p.write_text('{"stem":"v7_triglycerides","feature":"stepsday_fragmentation","role":"novel"}\n', encoding="utf-8")
    sha_before = hashlib.sha256(ledger_p.read_bytes()).hexdigest()

    saved_state = {
        "analyses": [{"tool": "incumbent_benchmark", "args": {"feature": "stepsday_fragmentation"}}],
        "codeact_ledger": [{"name": "check1", "status": "ok"}],
        "candidate_debates": [{"feature": "stepsday_fragmentation", "verdict": "concede", "reason": "collinear with steps"}],
        "confirmation": {
            "hypotheses": [{
                "feature": "stepsday_fragmentation",
                "role": "novel",
                "replicated": True,
                "robust": True,
                "rho": 0.0887,
                "p_one_sided": 1.02e-9,
                "novelty_classification": {"status": "POTENTIALLY_NOVEL"},
                "effect_sizes": {"prediction": {"gain_beyond_strong": 0.000, "gain_beyond_strong_ci95": [-0.001, 0.001]}},
            }],
        },
    }
    (tmp_path / "v7_triglycerides_state.json").write_text(json.dumps(saved_state), encoding="utf-8")
    man = manifest.build_run_manifest("v7_triglycerides", "triglycerides", tmp_path, saved_state, cdr="test.C2025Q4R6")
    assert man["harness_version"] == "9.0.0" and man["holdout_firewall"]["verified"] is True

    adj_sum = manifest.adjudicate_saved_outcomes(tmp_path)
    assert adj_sum["holdout_ledger_unchanged"] is True
    assert hashlib.sha256(ledger_p.read_bytes()).hexdigest() == sha_before
    assert adj_sum["total_claim_tiers"].get(ClaimTier.TIER_3_REPLICATED_EXTENSION_OR_REDUNDANT) == 1

    # World model now carries FailureMemory teaching future runs NOT to repeat raw volume-proxy fragmentation!
    wm_brief = world_model.summarize_for_prompt(tmp_path, exclude_stem="v9_glucose")
    assert "replicated_but_redundant_with_incumbent" in wm_brief


def test_v9_four_world_discovery_benchmark(tmp_path):
    """World D Benchmark: Volume-Proxy Redundancy Trap vs True Incremental Volume-Orthogonal Discovery."""
    pytest.importorskip("statsmodels")
    rng = np.random.default_rng(2030)

    def _make_split(n: int) -> pd.DataFrame:
        age = rng.uniform(35, 75, n)
        female = rng.integers(0, 2, n).astype(float)
        steps_z = rng.normal(0, 1, n)
        true_org_z = rng.normal(0, 1, n)
        act_steps_mean = 7000.0 + 2200.0 * steps_z
        # Raw fragmentation is heavily collinear with total step volume (|rho| > 0.90, ΔR² ≈ 0 over steps!)
        raw_frag = -0.93 * steps_z + 0.04 * true_org_z + rng.normal(0, 0.25, n)
        # Underlying physiological input for orthogonal organization construct
        sustained_mvpa_share = 0.55 * steps_z + 0.80 * true_org_z + rng.normal(0, 0.15, n)
        y = 95.0 + 0.18 * (age - 55.0) - 4.2 * steps_z - 3.6 * true_org_z + rng.normal(0, 7.5, n)
        return pd.DataFrame({
            "age": age, "female": female, "act_steps_mean": act_steps_mean,
            "stepsday_fragmentation": raw_frag,
            "act_mvpa_share_mean": sustained_mvpa_share,
            "glucose": y,
        })

    disc_df = _make_split(900)
    hold_df = _make_split(900)

    orth_code = (
        "def compute(df):\n"
        "    # Volume-orthogonalized active persistence share\n"
        "    return orthogonalize_volume(df['act_mvpa_share_mean'], df['act_steps_mean'], degree=2)\n"
    )
    orth_ser, orth_meta = feature_sandbox.verify_and_compute_period(
        "orthogonal_persistence", orth_code, disc_df,
        allowed_columns=["act_mvpa_share_mean", "act_steps_mean"],
    )
    col_orth = orth_meta["column"]
    disc_df[col_orth] = orth_ser

    # Build sealed repeated-measures panel for holdout within-person verification!
    p_n, p_v = 220, 4
    pid = np.repeat(np.arange(p_n), p_v)
    p_steps_z = np.repeat(rng.normal(0, 0.8, p_n), p_v) + rng.normal(0, 0.5, p_n * p_v)
    p_org_base = np.repeat(rng.normal(0, 0.6, p_n), p_v)
    p_org_within = rng.normal(0, 0.7, p_n * p_v)
    p_org_z = p_org_base + p_org_within
    panel_hold = pd.DataFrame({
        "person_index": pid,
        "days_from_start": np.tile([90, 180, 270, 360], p_n),
        "age": np.repeat(rng.uniform(40, 70, p_n), p_v),
        "act_steps_mean": 7000.0 + 2200.0 * p_steps_z,
        "stepsday_fragmentation": -0.93 * p_steps_z + rng.normal(0, 0.25, p_n * p_v),
        "act_mvpa_share_mean": 0.55 * p_steps_z + 0.80 * p_org_z + rng.normal(0, 0.15, p_n * p_v),
        "glucose": 95.0 - 4.0 * p_steps_z - 3.8 * p_org_z + np.repeat(rng.normal(0, 3.0, p_n), p_v) + rng.normal(0, 3.5, p_n * p_v),
    })

    d_csv = tmp_path / "world_d.csv"
    h_csv = tmp_path / "world_d.holdout.csv"
    ph_csv = tmp_path / "world_d.panel.holdout.csv"
    disc_df.to_csv(d_csv, index=False)
    hold_df.to_csv(h_csv, index=False)
    panel_hold.to_csv(ph_csv, index=False)

    state = {
        "target_column": "glucose",
        "confounder_columns": ["age", "female"],
        "excluded_columns": [],
        "synthesized_phenotypes": [{**orth_meta, "panel": "period", "rationale": "Volume-orthogonalized persistence", "reliability_icc": 0.84}],
        "a_priori_hypotheses": [
            {"feature": "act_steps_mean", "direction": -1, "knownness": "established", "declared_knownness": "established"},
            {"feature": "stepsday_fragmentation", "direction": 1, "knownness": "unexplored", "incumbent": "act_steps_mean"},
            {"feature": col_orth, "direction": -1, "knownness": "unexplored", "incumbent": "act_steps_mean"},
        ],
        "latest_report": {"candidates": []},
    }
    pr = confirm.preregister(state, tmp_path, "world_d", discovery_csv=d_csv, gate_discovery_null=True, allocated_alpha=0.005)
    res = confirm.confirm(pr, h_csv, tmp_path, ledger_key="world_d_ledger", panel_csv=ph_csv)
    by_feat = {r["feature"]: r for r in res["hypotheses"]}

    # Both novel hypotheses replicate statistically on the sealed holdout...
    assert by_feat["stepsday_fragmentation"]["replicated"] is True
    assert by_feat[col_orth]["replicated"] is True

    # ...HOWEVER, ScientificClaimAdjudicator cleanly separates the volume proxy (TIER_3) from the true incremental discovery (TIER_1)!
    assert by_feat["act_steps_mean"]["claim_adjudication"]["permitted_claim_tier"] == ClaimTier.TIER_4_POSITIVE_CONTROL_REPRODUCTION
    assert by_feat["stepsday_fragmentation"]["claim_adjudication"]["permitted_claim_tier"] == ClaimTier.TIER_3_REPLICATED_EXTENSION_OR_REDUNDANT
    assert by_feat[col_orth]["claim_adjudication"]["permitted_claim_tier"] == ClaimTier.TIER_1_VALIDATED_NOVEL_DISCOVERY
    assert by_feat[col_orth]["within_person"]["tracks_individual_change"] is True
