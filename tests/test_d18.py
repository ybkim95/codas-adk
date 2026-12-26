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
