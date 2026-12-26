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
