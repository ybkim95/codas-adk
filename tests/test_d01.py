import numpy as np
import pandas as pd
import pytest
from scripts.aou import d01_run as d
def test_frozen():
    reg=d.specs()
    assert len(reg)==23 and len({s['id'] for s in reg})==23
    assert d.holm32({'a':.0001,'b':.05})=={'a':.0032,'b':1.}
    with pytest.raises(ValueError): d.holm32({'bad':float('nan')})
def test_scope():
    ids=np.arange(200)
    m=d.split(ids)
    assert m.sum()==140 and not set(ids[m])&set(ids[~m])
    with pytest.raises(ValueError): d.split([1,1])
    with pytest.raises(ValueError): d.split([2,1])
def test_daily():
    h=np.full((112,1440),70,dtype='uint8')
    s=np.zeros_like(h)
    s[:,1000:1030]=100
    h[:,600:960]=78
    s[0,:360]=255
    h[1,1080:]=255
    x,n=d.daily(h,s)
    assert all(np.isnan(v[:2]).all() for v in x.values())
    assert x['brisk'][2]==1 and x['peak'][2]==100
    assert x['volume'][2]==3000 and x['dip'][2]==8 and np.isnan(x['strain']).all()
    s[:]=255
    assert all(np.isnan(v).all() for v in d.daily(h,s)[0].values())
def test_aggregates():
    x=np.array([np.arange(112,dtype=float)])
    z=dict(a=x,b=-x)
    sp=dict(a='a',b='b',op='coupling')
    assert np.isclose(d.aggregate(z,sp,True,14)[0],-1)
    assert np.isclose(d.aggregate(z,dict(a='a',op='change'),True,14)[0],56)
    x[0,:43]=np.nan
    assert np.isnan(d.aggregate(z,sp,True,14)[0])
def test_finish_and_overlap():
    rng=np.random.default_rng(2)
    sp=d.specs()[0]
    cov=d.covariates(sp)
    f=pd.DataFrame(rng.normal(size=(350,len(cov))),columns=cov)
    f['clean']=True
    f['beta_blocker_use']=0
    f['D01']=f['D01strict']=rng.normal(size=len(f))
    f['future_target']=6-f.D01+rng.normal(0,.1,len(f))
    out=d.assess(f.iloc[:220],sp)
    assert out['direction'] and out['perf']['passed'] and all(out['sensitivity'].values())
    assert d.assess(f.iloc[220:],sp,f.iloc[:220])['perf']['passed']
    with pytest.raises(ValueError): d.assess(f.iloc[:200],sp,f.iloc[:180])
    f['D25']=f.med_floor
    assert d.assess(f,next(x for x in d.specs() if x['id']=='D25'))['reason']=='identical_to_comparator'

def test_distribution_is_proxy():
    from codas.core.claim_graph import ClaimVerdict,check_data_resolution_gate
    name='observed_steps_pulse_distribution_proxy'
    assert check_data_resolution_gate('aligned_minute_steps_and_hr',name)['verdict']==ClaimVerdict.PROXY_ONLY
    assert not check_data_resolution_gate('hourly_totals',name)['allowed']

def test_discovery_review_blocks_unreviewed_claims():
    from scripts.aou.discovery_review import gate
    s=dict(expression='a',direction=1)
    r=dict(expression='a',source_verified=True,endpoint_verified=True,prose_direction=1,
        temporal_order='predictor_before_target',new_relative_to_baseline=True,falsifier_logic_verified=True)
    assert gate(s,r)=='eligible_for_lock'
    for k in r:
        assert gate(s,{q:v for q,v in r.items() if q!=k})!='eligible_for_lock'
    assert gate(s,dict(r,prose_direction=-1))=='direction_conflict'
