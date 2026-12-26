import pytest
from scripts.aou.d02_plan import sql
from scripts.aou.d02_cost import LIMIT,TIB,SPLIT,budget,validate
def test_d02():
    d='test.C2025Q4R6'
    assert len(validate(sql(d),d))==4
    with pytest.raises(ValueError): validate(sql(d).replace(SPLIT,'TRUE',1),d)
    with pytest.raises(ValueError): validate(sql(d).replace('measurement`','other`'),d)
    assert budget(28*2**30,{},'screen')*6.25/TIB<.25
    with pytest.raises(ValueError): budget(TIB,{},'screen')
    with pytest.raises(ValueError): budget(1000,{'screen':{'cap':100}},'screen')
    with pytest.raises(ValueError): budget(1000,{'a':{'cap':LIMIT-20}},'panel')

def test_panel():
    from scripts.aou.d04_panel import sql,parse_days
    import numpy as np
    import json
    d='test.C2025Q4R6'
    query=sql(d)
    validate(query,d)
    assert 'LEFT JOIN target' in query and 'date_diff(idx,day0,DAY) BETWEEN 1 AND 112' in query
    entry=dict(lagday=1,st=200,sl=None,eff=None)
    a=parse_days(json.dumps([entry]))
    assert np.isnan(a[1]).all() and a[0,-1]==200
    with pytest.raises(ValueError): parse_days(json.dumps([entry,entry]))

def test_d04():
    from scripts.aou import d04_eval as e
    import numpy as np,pandas as pd,json
    rng=np.random.default_rng(100)
    raw=json.dumps([dict(lagday=i,st=i*80,sl=410-i,eff=.86) for i in range(1,113)])
    x=e.features(raw)
    assert x['njoint']==112 and np.isclose(x['coupled'],-1) and x['sleep_drop']==-56
    assert e.features(None)=={}
    f=pd.DataFrame(rng.normal(size=(360,3)),columns=['current_val','prior_val','m'])
    f['y']=f.current_val+3*f.m+rng.normal(size=len(f))
    c=['current_val','prior_val']
    out=e.forecasts(f,'m',c,c)
    assert out['performance']
    with pytest.raises(ValueError): e.forecasts(f,'m',c,c,f)
    assert len(e.registry())==12
    z={j:dict(p=.0001 if j==5 else 1.,measured=True) for j in range(1,13)}
    assert e.decide(z) is None and z[5]['holm']==1
    a,b=e.transform(np.arange(10.).reshape(-1,1),np.array([[100.]]))
    assert a.max()==b.max()
