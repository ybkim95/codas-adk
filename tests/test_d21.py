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
