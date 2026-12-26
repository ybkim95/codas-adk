import pandas as pd
import numpy as np
import json,pytest
from scripts.aou import d21_support as a,d21_extract as e
def fixture(n=500):
    rng=np.random.default_rng(11)
    data=[]
    for i in range(n):
        rows=[]
        for t in range(-35,8):
            start,finish=rng.normal([-60,420],30)
            if t==0 and i%2:finish-=80
            bed=finish-start
            sl=bed-rng.uniform(10,60)
            rows.append(dict(rel=t,sl=sl,bed=bed,xs=sl,xb=bed,onset=start,finish=finish,st=5000,coverage=1100))
        data.append(dict(age=rng.uniform(40,75),female=i//2%2,yr=2020+i//4%4,mo=1+i%12,colon=i%2,near=0,both=0,days_json=json.dumps(rows)))
    return pd.DataFrame(data)
def test_support():
    p=a.build(fixture())
    assert a.qc(p)['ready']
    assert np.allclose(p.mW-p.mP00,p.mR11)
    assert (p[p.colon==1].mW.mean()-p[p.colon==0].mW.mean())<-70
    assert not a.qc(p.head(80))['ready']
def test_misses():
    p=fixture(7)
    for i in p.index:
        d=json.loads(p.days_json[i])
        for j in [[35],[7,14],[28],range(28),[],[33],[]][i]:d[j]['xs']=None
        if i==4:d[34]['coverage']=None
        if i==5:d[35]['finish']+=120
        if i==6:d[35]['sl']=None
        p.loc[i,'days_json']=json.dumps(d)
    v=a.build(p)
    assert v.main.tolist()==[False,False,True,False,True,False,True]
    assert not v.pl[2] and not v.strict[4] and not v.dualcheck[6] and v['hist'][0]
def test_sql():
    q=e.q
    d='test.C2025Q4R6'
    assert len(q.validate(e.sql(d),d,q.ALLOW))==7
    with pytest.raises(ValueError):q.validate(e.sql(d).replace(q.SPLIT,'true',1),d,q.ALLOW)
    assert len(q.PREV)==12 and 'mood18' in q.PREV
from scripts.aou import d21b as b
def test_observation():
    p=fixture(600)
    for i in p.index:
        d=json.loads(p.days_json[i])
        if i%4==1:d[35]['xs']=None
        if i%8==1:d[34]['coverage']=0
        if i%16==1:d[35]['sl']=None
        p.loc[i,'days_json']=json.dumps(d)
    data,masks=b.construct(p)
    assert len(data['V'])==300 and b.plan(masks,'dev')['ready']
    for k,t in zip(b.KEYS,[50,25,12.66667]):
        r=b.analyze(k,data[k],masks)
        assert r['passed'] and r['main'][0]==t
        data[k][:,32]=data[k][:,35]
        assert not b.analyze(k,data[k],masks)['passed']
    assert not b.plan([np.ones(90),np.ones(90)],'reserved')['ready']
    with pytest.raises(ValueError):b.paired(data['V'],1)
def test_no_wear():
    p=fixture(6)
    p['days_json']=p.days_json.apply(lambda j:json.dumps([dict(r,coverage=None,xs=None) for r in json.loads(j)]))
    d,m=b.construct(p)
    assert not len(d['V']) and not b.plan(m,'dev')['ready']
def test_family_ties():
    from codas.core.family_gate import resolve
    def decision(row):return dict(effect=row['point']>=(10 if row['name']=='V' else 5))
    def classify(v,w):
        r={k:dict(name=k,point=x) for k,x in [('V',v),('W',w)]}
        for t in r.values():
            t['checks']=decision(t)
            t['passed']=t['checks']['effect']
        return resolve(r,primary='V',keys=['W','V'],checks=['effect'],judge=decision)
    assert classify(7,7)['W']==dict(own=True,necessary=False,same_summary_as='V',contributes=False)
    assert not classify(6,8)['W']['contributes']
    assert not classify(11,11)['W']['contributes']
    assert classify(11,8)['W']['contributes']
def test_quality():
    from scripts.aou.d21_diag import reason
    assert reason(dict(xs=200,xb=210,onset=710,finish=920))=='late'
    assert reason(dict(xs=400,xb=450,onset=-20,finish=430))=='valid'
    assert reason(dict(xs=None,xb=450,onset=-20,finish=430))=='missing'
def test_granularity():
    from codas.core.sleep_units import validate_sleep_fields,main_quality
    from scripts.aou.d21_diag import reason
    with pytest.raises(ValueError):validate_sleep_fields('total_minute_asleep','total_time_in_bed',unit='daily',compare_clock=True)
    with pytest.raises(ValueError):validate_sleep_fields('minute_asleep','total_time_in_bed',unit='main_log',compare_clock=False)
    r=dict(xs=460,xb=540,sl=360,bed=410,onset=-10,finish=400)
    assert reason(r)=='length' and main_quality(r)=='valid'
    assert main_quality(dict(r,bed=None))=='missing'
