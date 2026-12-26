"""No real data, remote models, or protected inputs required."""
from types import SimpleNamespace
import pandas as pd
import pytest
from codas.aou.minute_pilot import deduplicate_and_align_minute_streams
from codas.core.transition_engine import build_fixed_horizon_prospective_episodes
from codas.core.compensated_deterioration import extract_h2_active_spells
from codas.core.claim_graph import ScientificClaimGraph
from codas.agents.hypothesis_lifecycle import update_belief


def _episode(days, value):
    frame = pd.DataFrame(dict(person_index=1, days_from_start=days, hba1c=[5,5.1,6,6.1],
        act_steps_mean=5000, hr_mean_mean=70, hrfatburn_minute_in_zone_mean=[10,None,value,20]))
    return build_fixed_horizon_prospective_episodes(frame, target="hba1c", episode_mode="one_per_person")


def test_no_splicing_or_switching_index_after_followup():
    for value in (30,90):
        e,_ = _episode([0,180,360,540], value)
        assert e.t_index.tolist() == [180]
        assert e.hrfatburn_minute_in_zone_mean.isna().all()
    e,flow = _episode([0,180,270,450],30)
    assert e.empty and flow["n_sensor_eligible_before_followup"] == 1


@pytest.mark.parametrize("hr_continues", [True, False])
def test_missing_steps_do_not_terminate_walk(hr_continues):
    steps = pd.DataFrame(dict(person_id=1,minute_idx=range(10),steps=[0,0,80,80,80,80,80,80,0,0]))
    hr = steps[["person_id","minute_idx"]].assign(hr_bpm=85)
    if not hr_continues:
        hr = hr.drop(index=[5,6])
    worn,qc = deduplicate_and_align_minute_streams(hr,steps.drop(index=[5,6]),min_hr_minutes_per_day=1)
    assert qc["unknown_steps_with_hr"] == (2 if hr_continues else 0)
    assert qc["worn_confirmed_zero_step_minutes"] == 4
    sp = extract_h2_active_spells(worn)
    assert sp.duration_min.tolist() == [3] and sp.right_censored.all()


def _gate(data):
    return ScientificClaimGraph("unit-test").add_claim_node(
        node_id="audit",scientific_question="Synthetic test",origin="human_ai_codesigned",
        competing_explanations=["device"],observable_predictions=["higher cost"],
        required_resolution="aligned_minute_steps_and_hr",actual_input_resolution="aligned_minute_steps_and_hr",
        requested_claim_scope="cadence_matched_hr_response",feature_name="matched_walking_cardiac_cost_c",
        feature_formula="hr_walk - hr_quiet",cohort_and_time_contract={"outcome":"hba1c"},
        test_family_id="audit",falsification_protocol=["placebo"],falsification_passed=True,
        beats_m0_and_mraw_with_ci=True,evidence_metrics=data)["release_gate"]["promotion_permitted"]


def test_evidence_is_mandatory_and_margin_enforced():
    assert not _gate({})
    data = {"run_id":"r", "independent_lab_timeline":True, "calibration_acceptable":True,
            "checks":{k:dict(status="PASS",artifact_id=k,run_id="r",estimate=0.0) for k in ("device","placebo")}}
    for key in ("m2_vs_m0","m2_vs_mraw","m2_vs_conventional"):
        data[key] = dict(delta_r2_future_level_ci95_conditional_oof=[.008,.03],delta_r2_future_level=.02,
                         delta_mae_improvement=.01)
    assert _gate(data)
    data["m2_vs_conventional"]["delta_mae_improvement"] = .00999
    assert not _gate(data)
    data["m2_vs_conventional"]["delta_mae_improvement"] = .02
    data["checks"]["device"]["run_id"] = "unrelated"
    assert not _gate(data)


def test_hypotheses_require_fresh_linked_evidence_for_reversal():
    state = {"a_priori_hypotheses":[{"feature":"hr"}], "analyses":[]}
    def change(status,ref="ANL-1"):
        return update_belief(state,feature="hr",new_status=status,rationale="test",evidence_ref=ref,next_test="test two")
    assert "error" in change("SUPPORTED")
    record = dict(analysis_id="ANL-1",tool="dose_response",args={"feature":"hr_sd"},result={"p":.8})
    state["analyses"].append(record)
    assert "error" in change("FALSIFIED")
    record["args"]["feature"]="hr"
    record["result"]["status"]="BLOCKED"
    assert "error" in change("FALSIFIED")
    del record["result"]["status"]
    assert "updated" in change("FALSIFIED")
    assert "error" in change("CHALLENGED")
    state["analyses"].append(dict(record, analysis_id="ANL-2",tool="sensitivity_battery",result={"p":.001}))
    assert "updated" in change("CHALLENGED","ANL-2")
    assert "error" in change("SUPPORTED","ANL-2")


def test_unresolved_prior_gets_one_followup():
    from codas.agents.tools import check_convergence
    ctx = SimpleNamespace(actions=SimpleNamespace(escalate=False),
        state={"working_hypotheses":[dict(origin="a_priori",status="CHALLENGED")],
               "rounds":[dict(validated_count=0,ml_above_chance=False)]})
    assert not check_convergence(ctx)["converged"]
    ctx.state["round_limit"] = 1
    assert check_convergence(ctx)["converged"]


def test_isolated_plan_requires_units_and_clinical_history():
    import json
    from pathlib import Path
    from codas.aou import cohort, discovery_timeline
    spec = cohort.CohortSpec.from_dict(json.loads(
        (Path(__file__).resolve().parents[1]/"scripts/aou/hba1c_fitbit.example.json").read_text()))
    opts = dict(isolated=True,percent_unit_ids=[777],code_map={code:900 for c in spec.covariates for code in c.codes})
    with pytest.raises(PermissionError):
        discovery_timeline.plan(spec,"synthetic.C2025Q4R6",**opts)
    with pytest.raises(ValueError):
        discovery_timeline.plan(spec,"synthetic.discovery",**dict(opts,code_map={}))
    sql,params = discovery_timeline.plan(spec,"synthetic.discovery",**opts)
    assert "r.drug_exposure_start_date < o.occasion" in sql
    assert "r.visit_start_date < o.occasion" in sql and "r.measurement_date < o.occasion" in sql
    assert "LEFT JOIN v0" in sql and "WHERE NOT sp." in sql and "@outcome_units" in sql
    assert all(name in sql for name in discovery_timeline.CLINICAL)
    import sqlglot
    sqlglot.parse_one(sql,read="bigquery")


def test_old_cdr_cannot_enter_confirmation_or_reextract():
    from codas.aou.runner import _guard_historical_partition
    spec=SimpleNamespace(discovery_share="A",holdout_fraction=.5,split_salt=0)
    for confirmation,extract in [(True,False),(False,True)]:
        with pytest.raises(PermissionError):
            _guard_historical_partition("synthetic.C2025Q4R6",spec,test_holdout=confirmation,fresh_extract=extract)
    _guard_historical_partition("synthetic.C2025Q4R6",spec,test_holdout=False,fresh_extract=False)
