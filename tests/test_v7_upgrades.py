"""CoDaS v7 rigorous unit, mathematical, adversarial, and end-to-end verification tests:
1. O(N log N) Fine-Gray IPCW competing-risk math + Aalen-Johansen CIF + OMOP `death` SQL + ledger/verifier.
2. 48-bin (x 2 halves) Hour-Profile Store SQL, zero-ID split, exact split-half ICC, and sealed holdout replay.
3. Tier-2 citation polarity & Semantic NLI verifier (deterministic + pluggable NLI batching).
4. Early-Exit Fast-Fail + DeepResearchGate scalable routing on null vs positive runs.
5. AoU CDR Pre-Flight CLI (dry-run zero-paid-scan verification + execute-mode small-cell masking).
6. Strict domain-agnostic boundary verification for codas/core/.
"""

from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from codas.agents import agent as agent_module
from codas.agents import evidence_ledger, tools, verifiers
from codas.aou import cohort, hourstore, preflight
from codas.aou.cohort import CohortSpec, OutcomeSpec, WearableSource
from codas.aou.phenotypes import PhenotypeSource
from codas.core import clinical_eval, feature_sandbox


def _ctx(state: dict) -> SimpleNamespace:
    return SimpleNamespace(
        state=state,
        actions=SimpleNamespace(escalate=False),
        agent_name="test_agent",
    )


def test_fine_gray_competing_risk_math_detects_competing_mortality_bias_and_omop_death_sql(tmp_path):
    """Verify: (a) with zero competing events Fine-Gray sHR matches cause-specific Cox HR;
    (b) when exposure strongly drives competing mortality, Fine-Gray sHR attenuates sharply below
    cause-specific HR and flags `competing_risk_bias`; (c) OMOP `death` SQL is opt-in and clean;
    (d) run_competing_risk_analysis -> evidence_ledger -> verifiers enforces local-window disclosure."""
    rng = np.random.default_rng(2026)
    n = 1200
    age = rng.normal(68, 8, n)
    x = rng.normal(0, 1, n)

    # Case A: zero competing events -> Fine-Gray sHR == cause-specific HR
    rate_a = 0.0005 * np.exp(0.55 * x + 0.02 * (age - 68))
    t_ev_a = rng.exponential(1.0 / rate_a)
    t_c_a = rng.uniform(400.0, 1400.0, n)
    df_a = pd.DataFrame({
        "age": age, "marker": x,
        "event": (t_ev_a <= t_c_a).astype(int),
        "competing_death": np.zeros(n, dtype=int),
        "followup_days": np.minimum(t_ev_a, t_c_a),
    })
    res_a = clinical_eval.competing_risk_analysis(
        df_a, "marker", "event", "followup_days", competing_col="competing_death", confounders=["age"],
    )
    assert "error" not in res_a, res_a
    cs_hr_a = res_a["cause_specific_cox"]["hr_per_sd"]
    fg_shr_a = res_a["fine_gray_subdistribution"]["shr_per_sd"]
    assert abs(cs_hr_a - fg_shr_a) < 1e-3
    assert cs_hr_a > 1.4
    assert res_a["competing_risk_bias_flag"] is False

    # Case B: strong competing mortality driven by high x (beta_death = +1.4, beta_primary = +0.35)
    # High-x subjects die quickly before primary outcome -> Fine-Gray sHR attenuates sharply / flips!
    rate_p = 0.00035 * np.exp(0.35 * x + 0.015 * (age - 68))
    rate_d = 0.0018 * np.exp(1.40 * x + 0.03 * (age - 68))
    t_p = rng.exponential(1.0 / rate_p)
    t_d = rng.exponential(1.0 / rate_d)
    t_c = rng.uniform(500.0, 1500.0, n)
    t_obs = np.minimum(np.minimum(t_p, t_d), t_c)
    y_p = ((t_p <= t_d) & (t_p <= t_c)).astype(int)
    y_d = ((t_d < t_p) & (t_d <= t_c)).astype(int)
    df_b = pd.DataFrame({
        "age": age, "marker": x, "event": y_p, "competing_death": y_d, "followup_days": t_obs,
    })
    res_b = clinical_eval.competing_risk_analysis(
        df_b, "marker", "event", "followup_days", competing_col="competing_death", confounders=["age"],
    )
    assert "error" not in res_b, res_b
    cs_hr_b = res_b["cause_specific_cox"]["hr_per_sd"]
    fg_shr_b = res_b["fine_gray_subdistribution"]["shr_per_sd"]
    assert cs_hr_b > 1.2
    assert fg_shr_b < cs_hr_b
    assert res_b["shr_log_attenuation"] >= 0.25
    assert res_b["competing_risk_bias_flag"] is True
    assert res_b["competing_event_cox"]["hr_per_sd"] > 2.5
    # Verify Aalen-Johansen CIF values are valid probabilities & monotone non-decreasing
    cif_hi = list(res_b["aalen_johansen_cif"]["high_exposure"].values())
    assert all(0.0 <= v <= 1.0 for v in cif_hi)
    assert cif_hi == sorted(cif_hi)

    # Case C: OMOP `death` SQL opt-in vs default backward compatibility
    base_spec = CohortSpec(
        name="hf_cr", design="incident", window_days=90, lag_days=90,
        outcome=OutcomeSpec(name="hf", kind="condition", concept_ids=[316139]),
        wearables=[WearableSource(table="activity_summary", date_column="date", prefix="act", columns=["steps"])],
    )
    sql_no, _ = cohort.build_cohort_sql(base_spec, "proj.cdr")
    assert "death_events" not in sql_no
    assert cohort.COMPETING_EVENT_COLUMN not in cohort.output_columns(base_spec)

    cr_spec = CohortSpec(
        name="hf_cr", design="incident", window_days=90, lag_days=90, competing_death=True,
        outcome=OutcomeSpec(name="hf", kind="condition", concept_ids=[316139]),
        wearables=[WearableSource(table="activity_summary", date_column="date", prefix="act", columns=["steps"])],
    )
    sql_cr, _ = cohort.build_cohort_sql(cr_spec, "proj.cdr")
    assert "death_events AS (" in sql_cr
    assert "`proj.cdr.death`" in sql_cr
    assert cohort.COMPETING_EVENT_COLUMN in cohort.output_columns(cr_spec)

    # Case D: tool -> evidence_ledger -> verifiers local-window disclosure
    csv_b = tmp_path / "cr.csv"
    df_b.to_csv(csv_b, index=False)
    st = {
        "csv_path": str(csv_b),
        "target_column": "event",
        "survival_time_column": "followup_days",
        "competing_event_column": "competing_death",
        "confounder_columns": ["age"],
        "context_columns": ["followup_days", "competing_death"],
        "rounds": [{"passing_candidates": [{"feature": "marker", "verdict": "validated", "rho": 0.15, "q": 0.001}]}],
    }
    tool_out = tools.run_competing_risk_analysis("marker", _ctx(st))
    assert tool_out["competing_risk_bias_flag"] is True
    ledger, flags, _ = evidence_ledger.build_ledger(st)
    assert any(f["kind"] == "competing_risk_bias" and f["feature"] == "marker" for f in flags)
    # Report omitting competing-risk caveat fails verifier; report disclosing it passes!
    bad_rep = (
        f"In this prospective exploratory cohort of participants adjusted for age confounders, "
        f"marker showed HR {cs_hr_b} (95% CI {res_b['cause_specific_cox']['ci95'][0]}-{res_b['cause_specific_cox']['ci95'][1]}) "
        f"and multivariable incremental value, though observational limitations remain and external validation is needed."
    )
    audit_bad = verifiers.verify_report(bad_rep, st)
    assert any(u["kind"] == "competing_risk_bias" for u in audit_bad["undisclosed_flags"])
    good_rep = bad_rep + (
        f" However, Fine-Gray competing mortality analysis for marker showed sHR {fg_shr_b} due to death competing risk."
    )
    audit_good = verifiers.verify_report(good_rep, st)
    assert not any(u["kind"] == "competing_risk_bias" for u in audit_good["undisclosed_flags"])


def test_hourstore_48bin_sql_split_sandbox_icc_and_sealed_holdout_replay(tmp_path):
    """Verify 96-bin (half x is_weekend x hour) Hour-Profile Store SQL generation, zero-ID split,
    sandboxed intraday phenotype synthesis with exact half-1 vs half-2 ICC, and sealed holdout replay."""
    spec = CohortSpec(
        name="circadian_v7", design="incident", window_days=180, lag_days=90, holdout_fraction=0.5,
        outcome=OutcomeSpec(name="afib", kind="condition", concept_ids=[313217]),
        wearables=[WearableSource(table="activity_summary", date_column="date", prefix="act", columns=["steps"])],
        phenotypes=[
            PhenotypeSource(kind="minute_activity", table="steps_intraday", prefix="stepmin",
                            columns={"time": ["datetime"], "value": ["steps"]}),
            PhenotypeSource(kind="minute_heart_rate", table="heart_rate_minute_level", prefix="hrmin",
                            columns={"time": ["datetime"], "value": ["heart_rate_value"]}),
        ],
        hour_store={"from": ["stepmin", "hrmin"]},
    )
    spec.validate()
    hourstore.validate(spec)
    sql, params = hourstore.build_hourstore_sql(spec, "proj.cdr")
    assert "EXTRACT(HOUR FROM" in sql
    assert "is_weekend" in sql and "half" in sql
    assert "stepmin_steps_mean" in sql and "hrmin_hr_mean" in sql
    assert any(p[0] == "half_days" for p in params)

    # Synthesize realistic 96-bin hour-profile store for 240 participants (120 discovery + 120 sealed)
    rng = np.random.default_rng(42)
    n_tot = 240
    pids = np.arange(1000, 1000 + n_tot)
    person_dip = rng.normal(0.18, 0.06, n_tot)  # true stable nocturnal HR dip per person
    rows_list = []
    for idx, pid in enumerate(pids):
        base_day_hr = 75.0 + rng.normal(0, 4.0)
        dip = person_dip[idx]
        for half in (1, 2):
            for wk in (0, 1):
                for hr in range(24):
                    is_night = 0 <= hr <= 5
                    hr_val = base_day_hr * (1.0 - dip) if is_night else base_day_hr
                    hr_val += rng.normal(0, 1.2)
                    steps_val = max(0.0, (2.0 if is_night else 18.0 + 4.0 * wk) + rng.normal(0, 2.0))
                    rows_list.append({
                        "person_id": int(pid), "half": half, "is_weekend": wk, "hour": hr,
                        "hrmin_hr_mean": hr_val, "stepmin_steps_mean": steps_val,
                    })
    hours_df = pd.DataFrame(rows_list)

    disc_csv = tmp_path / "circadian.csv"
    sealed_csv = cohort.holdout_path(disc_csv)
    sealed_csv.parent.mkdir(parents=True, exist_ok=True)
    disc_people = pd.Series(pids[:120])
    sealed_people = pd.Series(pids[120:])

    # Discovery & sealed cohort tables (target correlated with true nocturnal HR dip)
    for csv_p, sl in ((disc_csv, slice(0, 120)), (sealed_csv, slice(120, 240))):
        pd.DataFrame({
            "afib": (person_dip[sl] + rng.normal(0, 0.04, 120) < 0.16).astype(int),
            "followup_days": rng.uniform(200, 900, 120),
            "age": rng.normal(60, 10, 120),
            "female": rng.integers(0, 2, 120),
            "act_days": rng.integers(60, 180, 120),
            "act_steps_mean": rng.normal(7000, 1500, 120),
        }).to_csv(csv_p, index=False)

    disc_h_path = hourstore.split(hours_df, disc_people, sealed_people, disc_csv)
    disc_h_df = hourstore.read_hours(disc_h_path)
    assert "person_id" not in disc_h_df.columns
    assert set(["row", "half", "is_weekend", "hour", "hrmin_hr_mean"]).issubset(disc_h_df.columns)

    # Synthesize nocturnal HR dip phenotype in sandbox using panel="hour"
    code = (
        "def compute(days):\n"
        "    night = days[days['hour'].between(0, 5)].groupby('row')['hrmin_hr_mean'].mean()\n"
        "    day = days[days['hour'].between(10, 19)].groupby('row')['hrmin_hr_mean'].mean()\n"
        "    return 1.0 - (night / day)\n"
    )
    st = {
        "csv_path": str(disc_csv),
        "hours_path": str(disc_h_path),
        "target_column": "afib",
        "survival_time_column": "followup_days",
        "confounder_columns": ["age", "female"],
        "availability_columns": ["act_days"],
        "a_priori_hypotheses": [{"feature": "act_steps_mean"}],  # registration closed
    }
    syn = tools.synthesize_phenotype("nocturnal_hr_dip", code, "Circadian nocturnal autonomic dipping",
                                     _ctx(st), panel="hour")
    assert "error" not in syn, syn
    assert syn["panel"] == "hour"
    assert syn["reliability_icc"] is not None and syn["reliability_icc"] > 0.75
    col = syn["column"]
    assert col in pd.read_csv(disc_csv).columns

    # Deterministic replay onto sealed holdout using panel="hour" (and verify panel="day" skips it!)
    sealed_h_df = hourstore.read_hours(hourstore.holdout_hours_path(disc_csv))
    added_day = feature_sandbox.add_columns(st["synthesized_phenotypes"], sealed_h_df, sealed_csv, panel="day")
    assert added_day == []
    added_hour = feature_sandbox.add_columns(st["synthesized_phenotypes"], sealed_h_df, sealed_csv, panel="hour")
    assert added_hour == [col]
    sealed_replayed = pd.read_csv(sealed_csv)[col]
    assert sealed_replayed.notna().all()
    # Replayed sealed values correlate > 0.90 with true underlying person_dip!
    assert float(np.corrcoef(sealed_replayed.to_numpy(), person_dip[120:])[0, 1]) > 0.90


def test_tier2_citation_polarity_verifier_catches_deterministic_and_semantic_nli_inversions():
    """Verify Tier-2 citation polarity audit catches: (a) deterministic null-paper cited as positive,
    (b) protective paper cited as harmful, (c) explicit contrast phrasing is NOT falsely flagged,
    and (d) semantic NLI catches subtle polarity inversions and blocks report passage."""
    store = {
        "PMID:11111111": {
            "title": "Resting heart rate and atrial fibrillation in community adults",
            "abstract": "In 12,000 adults followed for 5 years, resting heart rate showed no significant association with incident atrial fibrillation (HR 1.01, p=0.82).",
        },
        "PMID:22222222": {
            "title": "Daily step count and incident heart failure",
            "abstract": "Higher daily step count was protective and strongly associated with lower risk of incident heart failure across age strata.",
        },
        "PMID:33333333": {
            "title": "Sleep regularity and metabolic health in older women",
            "abstract": "Irregular sleep midpoint predicted diabetes exclusively in women aged over 65, with no association observed in younger men.",
        },
    }
    base_state = {
        "literature_store": store,
        "fact_sheet": {"n_rows": 500},
        "rounds": [{"passing_candidates": [{"feature": "hr_rest", "verdict": "validated", "rho": 0.21, "q": 0.001}]}],
    }

    # 1. Deterministic null-paper cited as positive -> CONTRADICTS
    rep_null_inv = (
        "In this observational prospective cohort adjusted for confounders, hr_rest showed rho 0.21 (q=0.001) "
        "with multivariable benchmark limitations requiring external validation. "
        "Prior evidence confirms that resting heart rate significantly increases risk of atrial fibrillation [PMID:11111111]."
    )
    a1 = verifiers.verify_report(rep_null_inv, base_state)
    assert a1["passed"] is False
    assert any(w["citation"] == "PMID:11111111" and w["verdict"] == "CONTRADICTS" for w in a1["citation_polarity_warnings"])
    fb = verifiers.format_repair_feedback(a1)
    assert "PMID:11111111" in fb and "CONTRADICTS" in fb

    # 2. Deterministic protective paper cited as increasing risk -> CONTRADICTS
    rep_prot_inv = (
        "In this observational cohort adjusted for confounders, daily step count increases risk of incident heart failure [PMID:22222222]."
    )
    w2 = verifiers.audit_citation_polarity(rep_prot_inv, store)
    assert any(w["citation"] == "PMID:22222222" and w["verdict"] == "CONTRADICTS" for w in w2)

    # 3. Legitimate explicit contrast citation -> NOT falsely flagged!
    rep_contrast = (
        "In contrast to [PMID:11111111], which found no association between resting heart rate and atrial fibrillation, "
        "our exploratory analysis observed a modest signal."
    )
    w3 = verifiers.audit_citation_polarity(rep_contrast, store)
    assert w3 == []

    # 4. Semantic NLI catches subtle subgroup/polarity inversion missed by regex rules
    rep_subtle = (
        "In this observational prospective cohort adjusted for confounders, sleep irregularity predicts diabetes "
        "primarily in younger men [PMID:33333333], with multivariable sensitivity limitations requiring external validation."
    )
    assert verifiers.audit_citation_polarity(rep_subtle, store) == []  # lexical rules alone don't catch subgroup flip

    def fake_nli(pairs):
        assert len(pairs) == 1 and pairs[0]["citation"] == "PMID:33333333"
        return [{"idx": 0, "verdict": "CONTRADICTS", "reason": "Abstract reports effect only in women >65, null in younger men"}]

    a4 = verifiers.verify_report(rep_subtle, base_state, nli_fn=fake_nli)
    assert a4["passed"] is False
    assert a4["epistemic_classification"]["tier2_citation_polarity_issues"] == 1
    assert a4["citation_polarity_warnings"][0]["method"] == "semantic_nli"


def test_fast_fail_early_exit_and_deep_research_gate_skips_literature_on_null_outcome(tmp_path, monkeypatch):
    """End-to-end scalability check: on a pure null/confounded outcome WITHOUT round_limit,
    SupervisorMonitor sets fast_fail_null=True after adjustment/falsification, GapCheckRunner exits
    early without wasting remaining rounds, and DeepResearchGate skips mechanism_agent & novelty_agent."""
    from codas.aou import runner

    tests_dir = str(Path(__file__).resolve().parent)
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    import test_aou_e2e as e2e_mod

    for key in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CODAS_AOU_MODE", "1")
    monkeypatch.setenv("CODAS_FAST_FAIL", "1")
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "TRUE")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "aou-workspace-test")
    monkeypatch.setenv("CODAS_AOU_LITERATURE_SEARCH", "0")
    monkeypatch.setattr(tools, "_ROUND_RESAMPLES", 30)

    rng = np.random.default_rng(101)
    n = 600
    age = rng.normal(55, 10, n)
    female = rng.integers(0, 2, n).astype(float)
    act_days = np.clip(rng.normal(60, 15, n), 15, 90)
    # Pure noise wearables (zero physiological signal)
    hr_rest_mean = rng.normal(68, 6, n)
    act_steps_mean = rng.normal(7000, 1800, n)
    t_ev = rng.exponential(1.0 / (0.0005 * np.exp(0.02 * (age - 55))))
    t_c = rng.uniform(500, 1200, n)
    df = pd.DataFrame({
        "age": age, "female": female, "act_days": act_days,
        "hr_rest_mean": hr_rest_mean, "act_steps_mean": act_steps_mean,
        "condition": (t_ev <= t_c).astype(int), "followup_days": np.minimum(t_ev, t_c),
    })
    out = tmp_path / "v7_fast_fail"
    out.mkdir(parents=True, exist_ok=True)
    csv = out / "pure_null.csv"
    df.iloc[:300].to_csv(csv, index=False)
    hold_p = cohort.holdout_path(csv)
    hold_p.parent.mkdir(parents=True, exist_ok=True)
    df.iloc[300:].to_csv(hold_p, index=False)

    spec = CohortSpec(
        name="pure_null", design="incident", window_days=90, lag_days=90, holdout_fraction=0.5,
        outcome=OutcomeSpec(name="condition", kind="condition", concept_ids=[999998]),
        wearables=[
            WearableSource(table="activity_summary", date_column="date", prefix="act", columns=["steps"]),
            WearableSource(table="heart_rate_summary", date_column="date", prefix="hr", columns=["rest"]),
        ],
    )

    called_agents: list[str] = []
    custom_scripts = dict(e2e_mod.SCRIPTS)
    custom_scripts.update({
        "scout_agent": [e2e_mod._call("profile_dataset"),
                        e2e_mod._call("set_target", target_column="condition", confounder_columns_csv="age,female")],
        "data_analyst_agent": [e2e_mod._call("record_data_memo", memo_json=json.dumps({
            "summary": "Pure null test cohort.",
            "claims": [{"statement": "hr_rest_mean present", "fields": ["features.hr_rest_mean"], "implication": "screen"}],
        }))],
        "hypotheses_agent": [e2e_mod._call("register_hypotheses", hypotheses_json=json.dumps([{
            "feature": "hr_rest_mean", "direction": "positive", "construct": "resting HR",
            "incumbent": "act_steps_mean", "shape": "monotone",
            "magnitude": {"measure": "hr_per_sd", "low": 1.05, "high": 1.4, "source": "analogy"},
            "mechanism": ["autonomic tone"], "alternatives": ["wear"], "predictions": [],
            "citation": "", "knownness": "emerging", "relevance": "test",
        }]))],
        "hypothesis_reviewer": [e2e_mod._call("record_hypothesis_review", reviews_json=json.dumps([
            {"feature": "hr_rest_mean", "specificity": 4, "falsifiability": 4, "plausibility": 4,
             "novelty": 3, "testability": 4, "artefact_risk": 4, "comment": "ok"},
        ]))],
        "statistical_interpreter": [e2e_mod._call("run_dose_response", feature="hr_rest_mean")],
        "ml_interpreter": [],
        "critic_agent": [e2e_mod._call("run_sensitivity_battery", feature="hr_rest_mean")],
        "defender_agent": [e2e_mod._call(
            "update_working_hypothesis", feature="hr_rest_mean", new_status="FALSIFIED",
            rationale="Null across screen, dose-response, and sensitivity battery.",
            evidence_ref="sensitivity_battery:hr_rest_mean", confidence=0.05,
        )],
    })
    monkeypatch.setattr(e2e_mod, "SCRIPTS", custom_scripts)

    class TrackingScriptedLlm(e2e_mod.ScriptedLlm):
        async def generate_content_async(self, llm_request, stream=False):
            called_agents.append(self.agent_name)
            async for resp in super().generate_content_async(llm_request, stream=stream):
                yield resp

    originals = {}
    for a in e2e_mod._llm_agents(agent_module.root_agent):
        originals[a.name] = a.model
        a.model = TrackingScriptedLlm(model="scripted", agent_name=a.name)
    try:
        # Note: NO round_limit passed — fast_fail_null must stop the loop after round 1!
        summary = runner.run_spec(spec, "synthetic.pure_null", label="Pure Null", out_dir=out, csv=csv,
                                  check_schema=False)
    finally:
        for a in e2e_mod._llm_agents(agent_module.root_agent):
            a.model = originals[a.name]

    st = json.loads(Path(summary["files"]["state"]).read_text())
    assert st["fast_fail_null"] is True
    assert len(st["rounds"]) == 1  # Exited cleanly after round 1 instead of wasting MAX_DISCOVERY_ROUNDS!
    assert "mechanism_agent" not in called_agents
    assert "novelty_agent" not in called_agents
    assert "Skipped deep literature sweep" in st["mechanisms"]
    assert st["confirmation"]["replicated"] == 0


def test_aou_preflight_dry_run_zero_cost_and_execute_mode_masked(tmp_path, monkeypatch):
    """Verify AoU Pre-Flight CLI: (a) dry-run performs ZERO paid data queries while reporting exact
    BigQuery GB/USD estimates, OMOP death detection, and minute-HR table discovery; (b) execute mode
    masks small counts 1-20 in both JSON and Markdown reports."""
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "TRUE")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "wb-radiant-beet-2604")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    monkeypatch.setenv("CODAS_AOU_MODE", "1")
    monkeypatch.setenv("CODAS_AOU_CDR", "wb-silky.C2025Q4R6")

    schema_df = pd.DataFrame([
        ("activity_summary", "person_id", "INT64"),
        ("activity_summary", "date", "DATE"),
        ("activity_summary", "steps", "INT64"),
        ("heart_rate_minute_level", "person_id", "INT64"),
        ("heart_rate_minute_level", "datetime", "DATETIME"),
        ("heart_rate_minute_level", "heart_rate_value", "FLOAT64"),
        ("person", "person_id", "INT64"),
        ("person", "year_of_birth", "INT64"),
        ("person", "sex_at_birth_concept_id", "INT64"),
        ("concept", "concept_id", "INT64"),
        ("concept", "concept_name", "STRING"),
        ("concept_ancestor", "ancestor_concept_id", "INT64"),
        ("concept_ancestor", "descendant_concept_id", "INT64"),
        ("condition_occurrence", "person_id", "INT64"),
        ("condition_occurrence", "condition_concept_id", "INT64"),
        ("condition_occurrence", "condition_start_date", "DATE"),
        ("visit_occurrence", "person_id", "INT64"),
        ("visit_occurrence", "visit_start_date", "DATE"),
        ("death", "person_id", "INT64"),
        ("death", "death_date", "DATE"),
    ], columns=["table_name", "column_name", "data_type"])

    paid_queries: list[str] = []
    dry_runs: list[str] = []

    class FakeJob:
        def __init__(self, df: pd.DataFrame, n_bytes: int):
            self._df = df
            self.total_bytes_processed = n_bytes
            self.total_bytes_billed = n_bytes

        def result(self):
            return self

        def to_dataframe(self):
            return self._df

    class FakeBQClient:
        def query(self, sql: str, job_config=None):
            if getattr(job_config, "dry_run", False):
                dry_runs.append(sql)
                return FakeJob(pd.DataFrame(), 50_000_000_000)  # 50 GB estimate
            if "INFORMATION_SCHEMA.COLUMNS" in sql:
                return FakeJob(schema_df, 0)
            paid_queries.append(sql)
            if "UNION ALL" in sql and "wearable_participants" in sql:
                return FakeJob(pd.DataFrame([
                    {"table_name": "person", "participants": 410000, "wearable_participants": 32000},
                    {"table_name": "death", "participants": 14, "wearable_participants": 7},  # small counts -> MUST mask!
                ]), 1_000_000)
            return FakeJob(pd.DataFrame(), 1_000_000)

    spec = CohortSpec(
        name="hf_preflight", design="incident", window_days=180, lag_days=90, holdout_fraction=0.5,
        outcome=OutcomeSpec(name="hf", kind="condition", concept_ids=[316139]),
        wearables=[WearableSource(table="activity_summary", date_column="date", prefix="act", columns=["steps"])],
    )

    # 1. Dry-run mode -> ZERO paid data scans!
    res_dry = preflight.run_preflight("wb-silky.C2025Q4R6", spec, tmp_path / "dry", client=FakeBQClient(), execute=False)
    assert paid_queries == []
    assert len(dry_runs) >= 3
    assert res_dry["launch_ready"] is True
    assert res_dry["schema"]["has_omop_death_table"] is True
    assert len(res_dry["schema"]["minute_heart_rate_tables"]) == 1
    assert any("competing_death" in r for r in res_dry["recommendations"])
    assert any("hour_store" in r for r in res_dry["recommendations"])
    assert res_dry["bigquery_estimated_total_gb"] > 0
    assert Path(res_dry["files"]["markdown"]).exists()

    # 2. Execute mode -> runs inventory and masks counts 1-20 ("<=20")
    res_exec = preflight.run_preflight("wb-silky.C2025Q4R6", spec, tmp_path / "exec", client=FakeBQClient(), execute=True)
    death_row = next(r for r in res_exec["inventory_highlights"] if r["table_name"] == "death")
    assert death_row["participants"] == "<=20"
    assert death_row["wearable_participants"] == "<=20"
    md_text = Path(res_exec["files"]["markdown"]).read_text(encoding="utf-8")
    assert "| `death` | <=20 | <=20 |" in md_text


def test_v7_domain_agnostic_core_boundary():
    """Ensure all v7 core additions (Fine-Gray competing-risks, hour-panel sandbox) keep codas/core/
    strictly domain-agnostic with ZERO imports from codas.aou."""
    core_dir = Path(__file__).resolve().parents[1] / "codas" / "core"
    for py_file in sorted(core_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("codas.aou"):
                raise AssertionError(f"Domain leak: {py_file.name} imports {node.module}")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("codas.aou"):
                        raise AssertionError(f"Domain leak: {py_file.name} imports {alias.name}")
