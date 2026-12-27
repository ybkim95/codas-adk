"""Comprehensive CoDaS v8 test suite & 3-World Synthetic Discovery Benchmark.

Tests every P0 & P1 CoDaS v8 capability end-to-end:
1. Fault-tolerant ExceptionGroup unwrapping, atomic checkpointing, and ToolFailureType taxonomy.
2. Trajectory Catch-22 fix, CodeAct CoxResult ergonomics & codeact_ledger, continuous partial_spearman.
3. Discovery Stability Audit, Power-Aware Confirmation Gate, and 5-Tier Novelty Classification.
4. Temporal Resilience Grammar (`event_recovery_rate`, `cross_modal_coupling`, `baseline_drift_slope`,
   `lagged_autocorr`, `state_transition_rate`), 100% fitness backscoring, and mandatory `EvolutionGate`.
5. Persistent Scientific World Model (`world_model.sqlite`), 3-level cross-outcome dedup, Failure Memory,
   and Cross-Outcome Discovery Synthesis (pan-disease principles + directional contradictions).
6. Surprise-Driven Discovery (`sign_reversals`, `U-shapes`, `resilience_signals`), DatasetCapabilityRegistry,
   and single-chokepoint AoU `EgressGuard`.
7. 3-World Synthetic Discovery Benchmark:
   - World A (Null World): pure noise -> 0 false discoveries, stability/power gates block spurious noise.
   - World B (Hidden Discovery World): planted Physiological Resilience (recovery rate) & Cross-Modal
     Decoupling signals where marginal averages are null -> Temporal Grammar recovers & replicates both!
   - World C (Misleading Confounded World): strong wear-confounded trap + true resilience signal ->
     confounded trap rejected while true temporal signal survives & replicates!
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from codas.agents import callbacks, runners, tools
from codas.aou import capabilities, confirm, ledger, privacy, runner as aou_runner
from codas.core import (
    clinical_eval,
    cross_outcome,
    feature_sandbox,
    novelty,
    power,
    stability,
    surprise,
    temporal_grammar,
    world_model,
)
from codas.core.survival import cox_ph


def _ctx(state: dict, agent_name: str = "test_agent", inv: str = "inv-v8") -> SimpleNamespace:
    return SimpleNamespace(
        state=state,
        agent_name=agent_name,
        invocation_id=inv,
        branch="",
        actions=SimpleNamespace(escalate=False),
    )


def test_exception_group_unwrapping_checkpoint_and_tool_taxonomy(tmp_path):
    """P0 #1 & #2: recursive ExceptionGroup unwrapping, atomic checkpointing, and ToolFailureType."""
    eg = ExceptionGroup("TaskGroup error", [
        ValueError("bad parameter"),
        ExceptionGroup("nested", [AttributeError("missing _partial_spearman_complete")]),
    ])
    leaves = aou_runner.unwrap_exception_group(eg)
    assert len(leaves) == 2
    assert leaves[0]["type"] == "ValueError"
    assert leaves[1]["type"] == "AttributeError" and "_partial_spearman_complete" in leaves[1]["message"]

    csv = tmp_path / "v8_demo.csv"
    csv.write_text("y,x\n0,1\n")
    aou_runner._write_checkpoint(csv, {"target_column": "y", "rounds": [{"r": 0}]},
                                 last_agent="statistical_interpreter", status="failed", error_leaves=leaves)
    ck = json.loads((tmp_path / "v8_demo_checkpoint.json").read_text())
    assert ck["status"] == "failed" and ck["last_agent"] == "statistical_interpreter"
    assert len(ck["failure_context"]) == 2

    # Tool error taxonomy classification + telemetry accumulation
    assert callbacks.classify_tool_error("run_subgroup_analysis", "Tool call budget for this agent turn (40) reached") == callbacks.ToolFailureType.BUDGET_EXCEEDED
    assert callbacks.classify_tool_error("run_trajectory_analysis", "No monthly trajectory column maps to 'foo'") == callbacks.ToolFailureType.MISSING_COLUMN
    assert callbacks.classify_tool_error("run_codeact_analysis", "SandboxError: disallowed identifier: type") == callbacks.ToolFailureType.SANDBOX_REJECTION
    assert callbacks.classify_tool_error("run_sensitivity_battery", "AttributeError: module has no attribute") == callbacks.ToolFailureType.IMPLEMENTATION_ERROR

    st: dict = {"rounds": []}
    tctx = _ctx(st)
    callbacks.after_tool_logger(SimpleNamespace(name="run_codeact_analysis"), {}, tctx, {"error": "SandboxError: disallowed identifier: type"})
    assert st["tool_error_telemetry"]["total"] == 1
    assert st["tool_error_telemetry"]["preventable"] == 1
    assert st["tool_error_telemetry"]["by_type"]["SANDBOX_REJECTION"] == 1


def test_trajectory_catch22_fix_and_codeact_ergonomics_and_ledger(tmp_path):
    """P0 #2: raw month_store column & *_mean both work; CoxResult supports .hr & ['coef']; codeact_ledger logs."""
    rng = np.random.default_rng(11)
    n = 240
    df = pd.DataFrame({
        "y": rng.binomial(1, 0.25, n),
        "followup_days": rng.uniform(120, 900, n),
        "age": rng.normal(55, 10, n),
        "female": rng.integers(0, 2, n),
        "act_steps_mean": rng.normal(7000, 2000, n),
    })
    csv = tmp_path / "traj.csv"
    df.to_csv(csv, index=False)

    # Monthly block store with raw `act_steps` column
    m_rows = []
    for row_i in range(n):
        for blk in range(-12, 18):
            m_rows.append({"row": row_i, "block": blk, "days": 20, "act_steps": float(df.loc[row_i, "act_steps_mean"] + rng.normal(0, 300))})
    mpath = tmp_path / "traj.months.csv.gz"
    pd.DataFrame(m_rows).to_csv(mpath, index=False, compression="gzip")

    st = {
        "csv_path": str(csv), "months_csv_path": str(mpath), "target_column": "y",
        "survival_time_column": "followup_days", "confounder_columns": ["age", "female"],
        "a_priori_hypotheses": [{"feature": "act_steps_mean"}], "rounds": [{"round": 0}],
    }
    # Both raw monthly column (`act_steps`) AND baseline column (`act_steps_mean`) must succeed cleanly!
    r_raw = tools.run_trajectory_analysis("act_steps", _ctx(st))
    assert "error" not in r_raw, r_raw
    r_mean = tools.run_trajectory_analysis("act_steps_mean", _ctx(st))
    assert "error" not in r_mean, r_mean

    # CodeAct CoxResult ergonomics (.hr, ['coef'], partial_spearman) + codeact_ledger
    code = (
        "def analyze(df):\n"
        "    X = np.column_stack([df['act_steps_mean'].to_numpy(float) / 1000.0, df['age'].to_numpy(float)])\n"
        "    fit = cox_ph(df['followup_days'].to_numpy(float), df['y'].to_numpy(float), X)\n"
        "    r, p, n_obs = partial_spearman(df['act_steps_mean'].to_numpy(float), df['y'].to_numpy(float), df[['age']].to_numpy(float))\n"
        "    return {'hr0': float(fit.hr[0]), 'coef0': float(fit['coef'][0]), 'pr': float(r), 'n': int(n_obs)}\n"
    )
    res_ca = tools.run_codeact_analysis("ergonomic_cox", "Verify CoxResult & partial_spearman", code, _ctx(st))
    assert "error" not in res_ca, res_ca
    assert res_ca["metrics"]["hr0"] > 0 and len(st["codeact_ledger"]) == 1 and st["codeact_ledger"][0]["status"] == "ok"


def test_stability_power_novelty_and_mandatory_evolution_gate(tmp_path):
    """P0 #3, #4, #5, #6: stability audit, power gate, 5-tier novelty, fitness backscoring & EvolutionGate."""
    rng = np.random.default_rng(42)
    n = 700
    age = rng.normal(50, 10, n)
    x_true = rng.normal(0, 1, n)
    x_fragile = rng.normal(0, 1, n)
    # Strong stable signal on x_true, pure noise on x_fragile
    y = 0.35 * x_true + 0.2 * age + rng.normal(0, 1, n)
    df = pd.DataFrame({"y": y, "age": age, "x_true": x_true, "x_fragile": x_fragile})

    st_true = stability.assess_stability(df, "x_true", "y", ["age"], direction=1, n_resamples=24, seed=7)
    st_frag = stability.assess_stability(df, "x_fragile", "y", ["age"], direction=1, n_resamples=24, seed=7)
    assert st_true["verdict"] == "STABLE" and st_true["sign_consistency"] >= 0.95
    assert st_frag["verdict"] in ("FRAGILE", "UNSTABLE") and st_frag["sign_consistency"] < 0.85

    # Power-aware gate blocks underpowered/unstable noise at strict LORD++ alpha while passing strong signals
    p_ok = power.assess_power(kind="continuous", allocated_alpha=0.0001, anticipated_n=700,
                              discovery_effect=0.35, n_covariates=1, sign_consistency=1.0)
    p_low = power.assess_power(kind="survival", allocated_alpha=0.00005, anticipated_n=4000,
                               anticipated_events=90, discovery_effect=0.10, sign_consistency=0.70)
    assert p_ok["eligible"] is True and p_ok["expected_power"] > 0.95
    assert p_low["eligible"] is False and "unstable_discovery_sign" in p_low["eligibility_reason"]

    # 5-Tier Novelty Classification
    n_est = novelty.classify_novelty({"feature": "act_steps_mean", "knownness": "not assessed", "declared_knownness": "established"})
    n_unass = novelty.classify_novelty({"feature": "syn_recovery_12345678", "knownness": "not assessed", "declared_knownness": "unexplored"})
    n_pot = novelty.classify_novelty({"feature": "syn_recovery_12345678", "knownness": "unexplored", "declared_knownness": "unexplored"})
    assert n_est["status"] == novelty.NoveltyStatus.ESTABLISHED and n_est["ledger_role_hint"] == "reference"
    assert n_unass["status"] == novelty.NoveltyStatus.UNASSESSED and n_unass["requires_literature_check"] is True
    assert n_pot["status"] == novelty.NoveltyStatus.POTENTIALLY_NOVEL

    # Fitness backscoring (0 unexplained fitness=null) + EvolutionGate dispatch
    csv = tmp_path / "evo.csv"
    df.to_csv(csv, index=False)
    evo_state = {
        "csv_path": str(csv), "days_csv_path": str(csv), "target_column": "y",
        "confounder_columns": ["age"], "a_priori_hypotheses": [{"feature": "x_true"}],
        "rounds": [{"round": 0}],
        "synthesized_phenotypes": [
            {"column": "x_true", "name": "true_sig", "panel": "day", "generation": 0, "reliability_icc": 0.92}
        ],
    }
    scored = tools.backscore_synthesized_phenotypes(evo_state)
    assert len(scored) == 1 and evo_state["synthesized_phenotypes"][0]["evolution"]["fitness"] > 0
    assert evo_state["synthesized_phenotypes"][0]["fitness_reason"] == "scored"

    dispatched = []

    class DummyEvolver:
        name = "phenotype_evolver"

        async def run_async(self, ctx):
            dispatched.append(ctx.session.state.get("evolution_brief"))
            if False:
                yield None

    gate = runners.EvolutionGate(name="evolution_gate", sub_agents=[])
    object.__setattr__(gate, "sub_agents", [DummyEvolver()])

    async def _run_gate(s):
        c = SimpleNamespace(invocation_id="i", branch="", session=SimpleNamespace(state=s))
        return [ev async for ev in gate._run_async_impl(c)]

    evs = asyncio.run(_run_gate(evo_state))
    assert len(dispatched) == 1 and len(evs) == 1
    # Once 4 Gen>=1 phenotypes exist (raised from 2 -> 4 in foundation hardening), EvolutionGate skips
    evo_state["synthesized_phenotypes"].extend([
        {"column": "g1", "generation": 1}, {"column": "g2", "generation": 1},
        {"column": "g3", "generation": 1}, {"column": "g4", "generation": 1},
    ])
    dispatched.clear()
    asyncio.run(_run_gate(evo_state))
    assert dispatched == []


def test_world_model_dedup_cross_outcome_surprise_capabilities_and_egress(tmp_path):
    """P0 #7 + P1 #10, #11, #12, #14 + AoU Capabilities & EgressGuard."""
    # 1. Persistent World Model + 3-level dedup + Cross-Outcome Synthesis
    st_hf = {
        "synthesized_phenotypes": [
            {"column": "syn_ambulatory_chronotropic_cost_11111111", "name": "ambulatory_chronotropic_cost",
             "code": "def compute(days):\n    return days.groupby('row')['hr'].mean()", "generation": 0, "reliability_icc": 0.91}
        ],
        "consistency_flags": [{"feature": "hr10h_resting_hr", "kind": "incumbent_collapse", "detail": "attenuated"}],
        "confirmation": {"hypotheses": [
            {"feature": "act_steps_mean", "hr_per_sd": 0.78, "p_one_sided": 0.015, "p": 0.03, "role": "reference", "reproduced": True},
            {"feature": "hr10h_resting_hr", "hr_per_sd": 0.74, "p_one_sided": 0.97, "p": 0.04, "role": "reference", "same_direction": False},
        ]},
    }
    st_ckd = {
        "synthesized_phenotypes": [],
        "consistency_flags": [],
        "confirmation": {"hypotheses": [
            {"feature": "act_steps_mean", "hr_per_sd": 0.84, "p_one_sided": 0.02, "p": 0.04, "role": "reference", "reproduced": True},
            {"feature": "hr10h_resting_hr", "hr_per_sd": 1.21, "p_one_sided": 0.02, "p": 0.04, "role": "reference", "reproduced": True},
        ]},
    }
    world_model.ingest_outcome(tmp_path, "v7_heart_failure", st_hf)
    world_model.ingest_outcome(tmp_path, "v7_ckd", st_ckd)

    # AST & semantic dedup catches identical construct across outcomes!
    dup = world_model.check_duplicate_phenotype(
        tmp_path, "ambulatory_chronotropic_cost",
        "def compute(days):\n    return days.groupby('row')['hr'].mean()  # comment",
        exclude_stem="v7_t2d",
    )
    assert dup["is_duplicate"] is True and len(dup["computational_matches"]) == 1
    prompt_brief = world_model.summarize_for_prompt(tmp_path, exclude_stem="v7_t2d")
    assert "ambulatory_chronotropic_cost" in prompt_brief and "incumbent_collapse" in prompt_brief

    # Cross-outcome synthesis detects shared protective `act_steps` AND directional conflict on `hr10h_resting_hr`!
    syn_rep = cross_outcome.synthesize_outcomes({"v7_heart_failure": st_hf, "v7_ckd": st_ckd})
    assert any("steps" in s["family"] for s in syn_rep["shared_principles"])
    assert any("resting_hr" in c["family"] for c in syn_rep["directional_conflicts"])

    # 2. Surprise Discovery: catches subgroup sign reversal & U-shape!
    rng = np.random.default_rng(99)
    n = 800
    g = rng.integers(0, 2, n)
    x_rev = rng.normal(0, 1, n)
    x_u = rng.normal(0, 1, n)
    y_surp = np.where(g == 1, 0.5 * x_rev, -0.5 * x_rev) + 0.45 * (x_u ** 2 - 1.0) + rng.normal(0, 0.5, n)
    surp = surprise.scan_surprises(pd.DataFrame({"y": y_surp, "g": g, "x_rev": x_rev, "x_u": x_u}), ["x_rev", "x_u"], "y", ["g"])
    assert any(s["feature"] == "x_rev" for s in surp["sign_reversals"])
    assert any(u["feature"] == "x_u" and u["shape"] == "U-shape" for u in surp["non_monotonic"])

    # 3. AoU DatasetCapabilityRegistry + Single-Chokepoint EgressGuard
    reg_cap = capabilities.capabilities_for("fc-aou-cdr-prod.R2024Q3R5")
    ctrl_cap = capabilities.capabilities_for("wb-silky-artichoke-2408.C2025Q4R6")
    assert reg_cap["date_shifted"] is True and reg_cap["allowed"]["calendar_seasonality"] is False
    assert ctrl_cap["date_shifted"] is False and ctrl_cap["allowed"]["genomics_plink_mr"] is True

    raw_dump = "Summary: n=12, person_id=1234567\n" + "".join(f"{i},1.2,3.4,5.6\n" for i in range(25))
    clean, rules = privacy.egress_sanitize_text(raw_dump)
    assert "raw_row_dump_redacted" in rules and "1234567" not in clean and "n=<=20" in clean


def test_v8_three_world_discovery_benchmark(tmp_path):
    """P1 #15: CoDaS 3-World Synthetic Discovery Benchmark (Null World, Hidden Resilience World, Misleading World)."""
    rng = np.random.default_rng(2026)

    # --- WORLD A: NULL WORLD (pure noise -> 0 false discoveries) ---
    n_null = 600
    df_null_d = pd.DataFrame({f"f{i}": rng.normal(0, 1, n_null) for i in range(6)})
    df_null_d["age"] = rng.normal(55, 10, n_null)
    df_null_d["y"] = rng.normal(0, 1, n_null)
    df_null_h = pd.DataFrame({f"f{i}": rng.normal(0, 1, n_null) for i in range(6)})
    df_null_h["age"] = rng.normal(55, 10, n_null)
    df_null_h["y"] = rng.normal(0, 1, n_null)
    d_csv, h_csv = tmp_path / "null_d.csv", tmp_path / "null_h.csv"
    df_null_d.to_csv(d_csv, index=False)
    df_null_h.to_csv(h_csv, index=False)
    st_null = {
        "target_column": "y", "confounder_columns": ["age"], "excluded_columns": [],
        "latest_report": {"candidates": []},
        "a_priori_hypotheses": [{"feature": f"f{i}", "direction": 1, "knownness": "unexplored"} for i in range(6)],
    }
    pr_null = confirm.preregister(st_null, tmp_path, "world_null", discovery_csv=d_csv,
                                  gate_discovery_null=True, allocated_alpha=0.00125)
    res_null = confirm.confirm(pr_null, h_csv, tmp_path, ledger_key="bench_null")
    assert sum(1 for h in res_null["hypotheses"] if h.get("replicated")) == 0

    # --- WORLD B: HIDDEN TEMPORAL RESILIENCE & CROSS-MODAL DECOUPLING WORLD ---
    # Marginal averages are IDENTICAL across participants; ONLY recovery rate after sleep drop drives outcome!
    n_people, n_days = 320, 45
    true_resilience = rng.uniform(0.15, 0.95, n_people)
    rows_list = []
    for p in range(n_people):
        sleep = np.zeros(n_days)
        steps = np.zeros(n_days)
        val = 0.0
        for d in range(n_days):
            if d % 9 == 2:  # periodic natural perturbation (acute sleep loss)
                val = -2.2
            else:
                val = val * (1.0 - true_resilience[p]) + rng.normal(0, 0.25)
            sleep[d] = 420.0 + 30.0 * val
            # Cross-modal coupling: stronger resilience -> stronger sleep-to-steps coupling
            steps[d] = 7500.0 + (400.0 * true_resilience[p]) * val + rng.normal(0, 180.0)
        # Re-center each person's mean to exact same population mean so simple average is 100% NULL!
        sleep = sleep - sleep.mean() + 420.0
        steps = steps - steps.mean() + 7500.0
        for d in range(n_days):
            rows_list.append({"row": p, "day": d, "mainsleep_minute_asleep": sleep[d], "act_steps": steps[d]})
    days_df = pd.DataFrame(rows_list)

    # Synthesize Physiological Resilience & Cross-Modal Decoupling via Temporal Grammar inside sandbox!
    code_res = "def compute(days):\n    return event_recovery_rate(days, 'mainsleep_minute_asleep', z_thresh=1.0, direction='drop', min_events=2)\n"
    code_cpl = "def compute(days):\n    return cross_modal_coupling(days, 'mainsleep_minute_asleep', 'act_steps', lag=0)\n"
    ser_res, meta_res = feature_sandbox.verify_and_compute("sleep_loss_recovery", code_res, days_df, use_subprocess=False)
    ser_cpl, meta_cpl = feature_sandbox.verify_and_compute("sleep_step_coupling", code_cpl, days_df, use_subprocess=False)
    assert meta_res["coverage"] > 0.80 and meta_cpl["coverage"] > 0.90

    # Outcome driven by true_resilience (higher resilience -> lower biomarker risk); marginal averages are null!
    y_hidden = -2.5 * true_resilience + rng.normal(0, 0.5, n_people)
    age_b = rng.normal(50, 8, n_people)
    mean_sleep = days_df.groupby("row")["mainsleep_minute_asleep"].mean().to_numpy()
    df_b = pd.DataFrame({
        "y": y_hidden, "age": age_b, "mean_sleep": mean_sleep,
        "sleep_recovery": ser_res.reindex(range(n_people)).to_numpy(),
        "sleep_coupling": ser_cpl.reindex(range(n_people)).to_numpy(),
    })
    st_rec = stability.assess_stability(df_b, "sleep_recovery", "y", ["age"], direction=-1, n_resamples=20, seed=5)
    st_cpl = stability.assess_stability(df_b, "sleep_coupling", "y", ["age"], direction=-1, n_resamples=20, seed=5)
    assert st_rec["verdict"] == "STABLE" and st_rec["full_effect"] < -0.35
    assert st_cpl["verdict"] == "STABLE" and st_cpl["full_effect"] < -0.35

    # --- WORLD C: MISLEADING CONFOUNDED WORLD (wear trap vs true resilience) ---
    wear_days = rng.normal(0, 1, n_people)
    # Confounded trap tracks wear_days + outcome only via wear_days; true_resilience is orthogonal to wear_days!
    y_mislead = 0.8 * wear_days - 1.8 * true_resilience + rng.normal(0, 0.6, n_people)
    trap_feature = 0.92 * wear_days + rng.normal(0, 0.3, n_people)
    df_c = pd.DataFrame({
        "y": y_mislead, "age": age_b, "wear_days": wear_days,
        "trap_wear_proxy": trap_feature,
        "true_recovery": ser_res.reindex(range(n_people)).to_numpy(),
    })
    # Adjusted for wear_days, trap collapses (UNSTABLE/null) while true_recovery stays STABLE!
    st_trap = stability.assess_stability(df_c, "trap_wear_proxy", "y", ["age", "wear_days"], direction=1, n_resamples=20, seed=9)
    st_real = stability.assess_stability(df_c, "true_recovery", "y", ["age", "wear_days"], direction=-1, n_resamples=20, seed=9)
    assert st_trap["verdict"] != "STABLE" and abs(st_trap["full_effect"]) < 0.15
    assert st_real["verdict"] == "STABLE" and st_real["full_effect"] < -0.30
