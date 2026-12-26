import pytest
from scripts.aou.d08_extract import sql,validate,budget,TIB,LIMIT
from scripts.aou.v104_live import SPLIT
def test_isolated_source():
    d='demo.C2025Q4R6'
    text=sql(d)
    assert len(validate(text,d))==4 and text.count('WHERE '+SPLIT)==3
    assert 'BETWEEN 1 AND 120' in text and 'BETWEEN 70 AND 365' in text
    assert 'anchors.person_id' in text and 'min(dt)' in text
    with pytest.raises(ValueError):validate(text.replace(SPLIT,'1=1',1),d)
def test_common_ledger():
    cost={'panel':dict(cap=LIMIT-30000000)}
    with pytest.raises(ValueError):budget(30000001,cost,'events08')
    with pytest.raises(ValueError):budget(TIB,{},'events08')
    with pytest.raises(ValueError):budget(10000,{'events08':dict(cap=100000)},'events08')
import numpy as np
import json
from scripts.aou import d08_eval as d
def test_quality():
    one=dict(lagday=1,st=0,nz=4,wear=1200,dup=1,copies=1,z=25)
    assert d.parse(json.dumps([one]))[0,0]==0
    for k,v in [('nz',3),('wear',899),('dup',2),('copies',2)]:
        assert np.isnan(d.parse(json.dumps([{**one,k:v}]))).all()
    with pytest.raises(ValueError):d.parse(json.dumps([one,one]))
def test_contrasts():
    rng=np.random.default_rng(7)
    a=rng.normal(size=(600,2,120,3))*.12
    a[...,2]=1300
    a[:,0,:3,0]-=.15
    a[:,0,:3,1]-=.12
    b=np.zeros(4)
    x=d.evaluate(a,b,800,['R','L'],True)
    assert x['R']['passed'] and x['L']['passed']
    assert x['R']['main'][1][0]==pytest.approx((a[:,0,:3,0]-a[:,0,28:31,0]-a[:,1,:3,0]+a[:,1,28:31,0]).mean(),abs=1e-6)
    assert not d.evaluate(a[:,::-1],b,800,['R'],True)['R']['passed']
    a[:150,0,:3]=np.nan
    r=d.evaluate(a,b,800,['R'],True)
    assert r['R']['main'][0]==450 and not r['R']['passed'] and 'L' not in r
    a[:,0,28:31]=np.nan
    assert not d.evaluate(a,b,800,['R'],True)['R']['passed']
def test_reconstructed_match():
    from scripts.aou.d08_audit import reconstruct,influence
    rng=np.random.default_rng(700)
    rows=[]
    true=[]
    for i in range(110):
        x=rng.integers(0,19000,size=(2,120))
        for flag in (0,1):
            obs=[dict(lagday=j+1,st=int(v),z=7,wear=int(rng.integers(901,1300)),copies=1,nz=4,dup=1) for j,v in enumerate(x[flag]) if j!=0 or flag==0]
            rows.append([i,flag,json.dumps(obs[::-1])])
        a=np.log1p(x)
        true.append((a[1,1:3]-a[1,29:31]-a[0,1:3]+a[0,29:31]).mean())
    a,low=reconstruct(rows)
    assert np.allclose(a[:,0],true)
    assert influence(a[:,0],np.zeros(110,bool),.05)['low_mass'] is None
def test_power_and_no_promotion():
    from codas.core.design_preflight import PairedPlan,feasibility
    review=dict(measurement_review=True,ascertainment_review=True,variance_source='external_pilot')
    x=PairedPlan(550,1.38,.05,.1,2)
    r=feasibility(x,**review)
    assert not r['ready_for_design_review'] and 7200<r['n_required']<7400
    y=PairedPlan(r['n_required'],1.38,.05,.1,2)
    a=feasibility(y,**review)
    assert a['ready_for_design_review'] and not a['claim_permitted'] and a['approximate_power']>=.8
    assert not feasibility(y,**{**review,'measurement_review':'yes'})['ready_for_design_review']
    with pytest.raises(ValueError):PairedPlan(550,1,.05,.05,2).assess()

def test_null_vs_rejected():
    from scripts.aou.d08_close import assess
    r=dict(main=[550,[-.08,-.2,.04]],net=[-.08,-.2,.04],placebo=[0,-.1,.1],op=[0,-.1,.1],ed=[-.08,-.1,-.06],
        strict=[250,[-.1,-.2,-.05]],skip=[250,[-.1,-.2,-.05]],full=[250,[-.1,-.2,-.05]],passed=False)
    assert not assess(r,'R',.01)['primary']
    with pytest.raises(ValueError):assess(dict(r,passed=True),'R',.01)
