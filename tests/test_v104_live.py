import numpy as np
import pandas as pd
import pytest
from scripts.aou import v104_live as live, v104_panel as panel, v104_minutes as minutes, v104_measure as measure
from codas.core.compensated_deterioration import extract_h2_active_spells

def test_cost_limit_and_partition():
    assert live.cap_for(5476*2**30,live.LIMIT)<live.LIMIT
    with pytest.raises(PermissionError):
        live.cap_for(5476*2**30,live.LIMIT-live.cap_for(5476*2**30,live.LIMIT))
    for build in [live.qa,panel.panel,minutes.minutes]:
        q=build("demo.C2025Q4R6")
        tables=[t for t in live.TABLES if t not in ('concept','concept_ancestor')]
        assert q.count("WHERE "+live.SPLIT)==sum(q.count("demo.C2025Q4R6."+t+"`") for t in tables)
    q=minutes.minutes("demo.C2025Q4R6")
    assert q.count("heart_rate_intraday")==q.count("steps_intraday")==1
    assert "DATE(m.datetime)<idx" in q and "210 DAY" not in q and "150 DAY" not in q
    assert "WHEN 45878463 THEN 1 WHEN 45880669" in panel.panel("demo.C2025Q4R6")

def test_decode_sparse_no_wrap():
    m,v=minutes.decode(bytes([0,0,0,5,159,255]),1)
    assert list(m)==[0,1439] and list(v)==[0,255]
    with pytest.raises(ValueError):
        minutes.decode(bytes([5,160,0]),1)
    with pytest.raises(ValueError):
        minutes.decode(bytes([0,1,0,0,1,0]),1)

def test_eligible_consistency():
    p=pd.DataFrame(dict(person_index=[1]*4,days_from_start=[90,200,240,420],locked_day=200,
        index_wear_ok=1,hrfatburn_days=21))
    assert not panel.eligibility(p).label.iloc[0]
    with pytest.raises(ValueError):
        panel.eligibility(p.assign(locked_day=240))

def test_measured_h1_and_h2_independent():
    s=np.zeros((112,1440),np.uint8)
    h=np.full_like(s,70)
    for t in range(60,1300,120):
        s[:,t:t+5]=90
        h[:,t:t+5]=98
        h[56:,t:t+5]=110
    a=measure.person(h,s,np.zeros(112))
    assert a["H1"]==12 and a["H2"]==0 and a['H1lag15']==0 and a['H1quiet']==0
    h[:]=255
    for t in range(60,1300,120):
        s[56:,t+2:t+5]=0
    b=measure.person(h,s,np.zeros(112))
    assert np.isnan(b["H1"]) and b["H2"]==3 and np.isnan(b["H2joint"])
    s[56:,:]=255
    assert np.isnan(measure.person(h,s,np.zeros(112))["H2"])

def test_spells_nonwear_censors_and_day_ends():
    s=np.full((2,1440),255,np.uint8)
    s[0,-4:]=[0,0,65,65]
    s[1,:8]=[70,0,0,80,0,85,0,0]
    day,d,e,d0,e0=measure.spells(s)
    assert list(d)==[2,3] and list(e)==[False,True] and list(d0)==[2,1]
    assert np.isnan(measure.rmst(np.repeat(3,20),np.zeros(20,bool)))

def test_short_spells_match_reference():
    rng=np.random.default_rng(444)
    s=rng.choice([0,15,67,80,255],size=(8,1440),p=[.45,.15,.15,.15,.1]).astype(np.uint8)
    for row in s:
        frame=pd.DataFrame(dict(person_id=1,minute_idx=np.arange(1440),steps=row.astype(float)))
        frame.loc[row==255,'steps']=np.nan
        day,d,e,*_=measure.spells(row[None,:])
        ref=extract_h2_active_spells(frame)
        assert np.all(d==np.minimum(ref.duration_min,10))
        assert np.all(e[d<9]==ref.event_terminated.to_numpy()[d<9])

def test_score_gate_stays_closed_when_not_measurable():
    from scripts.aou import v104_score as score
    assert score.holm({'H1':.03,'H2':1})=={'H1':.06,'H2':1}
    q={'H1':dict(passed=False),'discordance':None}
    bad=score.verdict('H1',dict(n=40,primary=None),q,1.)
    assert 'RELIABILITY_OR_SUPPORT' in bad and 'ESTIMATE_UNAVAILABLE' in bad

def test_adjustment_and_prediction_do_not_use_future_metadata():
    from scripts.aou import v104_score as score
    rng=np.random.default_rng(8029)
    f=pd.DataFrame(rng.normal(size=(155,len(score.RAW))),columns=score.RAW)
    f['H2']=rng.normal(size=len(f))
    f['future_target']=f.target_at_index*.7+f.H2*.15+rng.normal(0,.1,len(f))
    f['obs_w']=1.
    a=score.predict(f,'H2')
    b=score.predict(f.assign(t_future_observed=f.future_target, label=f.future_target),'H2')
    assert np.array_equal(a,b)
    assert score.hc3(f,'H2')['beta']>0
    assert score.compare(f,'H2')['vs']['raw']['ci'][0]>0
    with pytest.raises(ValueError):
        score.predict(pd.concat([f,f]),'H2')

def test_schema_and_cost_reference():
    from codas.aou import bq_dryrun_planner,cohort,discovery_timeline
    import json
    from pathlib import Path
    spec=cohort.CohortSpec.from_dict(json.loads((Path(__file__).parents[1]/'scripts/aou/hba1c_fitbit.example.json').read_text()))
    plan=bq_dryrun_planner.build_deduplicated_minute_pilot_cost_and_feasibility_plan(spec)
    assert plan['analytical_byte_and_cost_estimates']['historical_scan_reference']['v104a_reference_usd']==33.42
    assert discovery_timeline.availability({'table_name':['steps_intraday','heart_rate_intraday']})['minute_pair']=={'heart_rate_intraday':True,'steps_intraday':True}

def test_record_failed_evidence_without_claiming_absent_effect():
    from scripts.aou.v104_receipt import graph_for_run
    d={'tournament_decision':dict(passes_prespecified_confirmation_recommendation_gate=False,
        development_verdict='STOP_FAVOR_CLINICAL_M0'),'paired_contrasts':{}}
    q={k:dict(passed=False) for k in ['H1','H2']}
    s={k:dict(blocked_by=['RELIABILITY_OR_SUPPORT'],primary=None,holm=1) for k in q}
    g=graph_for_run(d,q,dict(s,promotion=False),'demo')
    assert len(g['negative_result_memory'])==3
    assert all(not n['release_gate']['promotion_permitted'] for n in g['nodes'])
    with pytest.raises(ValueError):
        graph_for_run(d,q,dict(s,promotion=True),'demo')

def test_subgroup_bootstrap_with_singleton_nuisance():
    from scripts.aou.v104_robustness import bootstrap,RAW
    rng=np.random.default_rng(8029)
    f=pd.DataFrame(rng.normal(size=(145,len(RAW))),columns=RAW)
    f['H2']=rng.normal(size=len(f))
    f['future_target']=.5*f.H2
    f['beta_blocker_use']=0
    f.loc[0,'beta_blocker_use']=1
    assert np.allclose(bootstrap(f,'H2',20),.5*f.H2.std(ddof=0))
