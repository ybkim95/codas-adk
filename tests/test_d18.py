import numpy as np
import pandas as pd
import pytest
from scripts.aou import d18_extract as e,d18_support as s
def test_mapping_and_scope():
    d='x.C2025Q4R6'
    sql=e.sql(d)
    assert e.q.validate(sql,d,e.q.ALLOW)
    assert 'BETWEEN 15 AND 42' in sql and 'BETWEEN 60 AND 300' in sql
    assert 'WHEN 1332917 THEN 1 WHEN 1332906 THEN 2' in sql
    assert 'answer,' not in sql and 'answer_concept_id' in sql
    with pytest.raises(ValueError):e.q.validate(sql.replace(e.q.SPLIT,'TRUE',1),d,e.q.ALLOW)
def fake(n=900):
    r=np.random.default_rng(18)
    rows=[]
    for j in [0,1]:
        a=r.normal([6000,100,40,1300,420,500],[500,4,5,10,35,10],(n,28,6))
        a[:,:,4]=420+(a[:,:,4]-420)*r.uniform(.5,2,(n,1))
        p=pd.DataFrame(dict(pid=np.arange(n),age=45+80*j/365.25,gap=j*80,mo=5+3*j,yr=2020,female=np.arange(n)%2))
        rows.append((a,p))
    return rows
def test_timeline():
    data=fake()
    data[1][0][:100]=np.nan
    q=s.support(data,dict(total=6000,both=5000))
    assert q['first']['ready'] and q['change']['ready'] and q['change']['n']==800
    x,z,_=s.design(s.align(data,'main'))
    np.testing.assert_allclose(z[:,0],np.std(data[1][0][100:,:,4],1,ddof=1)-x[:,-1])
    data[1][1].loc[200,'age']=47
    with pytest.raises(ValueError):s.align(data,'dense')

from scripts.aou import d18_eval as v
def test_diagnostic_is_not_success():
    data=fake()
    r=np.random.default_rng(18)
    ys=[pd.Series(r.integers(0,7,900)) for _ in range(2)]
    assert not v.first(data[:1],ys[:1],.49)['passed']
    assert not v.diagnostic(data,ys,.1)['passed']
    with pytest.raises(ValueError):v.labels('reserved',data,{})
def test_strong_and_null():
    r=np.random.default_rng(11)
    x=r.normal(size=(900,4))
    z=r.normal(size=900)
    y=2*z+r.normal(size=900)
    assert v.effect(x,y,z)[1]>.8
    assert v.predict(x,y,z)['gain']>.7
    assert v.predict(x,y,z,(x,y,z))['gain_low']>.7
    with pytest.raises(ValueError):v.effect(x,y,x[:,0])

def test_reject_invalid_review(monkeypatch,tmp_path):
    from codas.core import d18_review as r
    for k in ('C0','C1'):(tmp_path/(k+'.json')).touch()
    monkeypatch.setattr(r,'get',lambda root,k,*args:dict(probe='reverse',rival='stable_trait',rejects_if='earlier_also_associated',rejects_claim='time_specificity' if k=='C1' else 'within_person_tracking'))
    out=r.formal(tmp_path)
    assert out['C1']['consistent'] and not out['C0']['consistent']

def test_reserve_block():
    from scripts.aou.d18_internal import approved
    a=dict(first=dict(passed=False),change=dict(passed=False))
    assert not approved(a)
    d=dict(effect=[.1,.04,.16],rho=.55,stress=dict(q=.05),pred=dict(gain=.01,signs=True,mae=[1,.98],gain_low=-.01))
    assert not v.gates(d)['precision']

def test_differencing_noise():
    from scripts.aou.d18_measure import stats
    r=np.random.default_rng(1)
    trait=r.normal(0,3,(2000,1))
    a=trait+r.normal(size=(2000,3))
    b=trait+r.normal(size=(2000,3))
    rho=stats(np.stack([a,b,b-a]))
    assert min(rho[:2])>.8 and abs(rho[2])<.1

def test_raw_before_format():
    from scripts.aou.d18_measure import measures,stats
    pairs=s.align(fake(),'main')
    m=measures(pairs)
    z=s.design(pairs)[1]
    np.testing.assert_array_equal(m[2],z)
    assert stats(m)[2]==pytest.approx(s.spearmanr(*z[:,1:].T)[0],abs=1e-12)
    assert round(.0988349,5)!=round(round(.0988349,6),5)
