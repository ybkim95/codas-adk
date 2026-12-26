from scripts.aou.d16_support import *
import pytest
def fixture(n=400):
    r=np.random.default_rng(1616)
    a=r.uniform(1,70,(n,2,2,14,6))
    a[...,0]*=100
    a[...,3]+=1220
    p=pd.DataFrame(dict(h0=r.normal(130,12,n),h1=r.normal(130,14,n),age=r.integers(18,88,n),
        female=r.integers(0,2,n),gap=r.integers(90,540,n),acute=0,beta=0,ambiguous=0))
    return a,p
def test_d16_support():
    a,p=fixture()
    assert support(a,p)['ready']
    p.loc[2,'ambiguous']=1
    a[1,1,0,:7]=np.nan
    a[0,1,1,:7,3]=1100
    m=masks(a,p)
    assert m['main'].sum()==398 and m['strict'].sum()==397
def test_d16_days():
    d=dict(idx=1,lagday=14,st=4020,lt=34,mv=2,wear=1210,burn=20,upper_m=2)
    assert parse(json.dumps([d]))[1,0,13,4]==20
    for rows in [[d,d],[dict(d,lagday=0)],[dict(d,lagday=15)],[dict(d,idx=2)],[dict(d,person_id=1)]]:
        with pytest.raises(ValueError):parse(json.dumps(rows))
def test_d16_query():
    from scripts.aou.d16_extract import sql,validate
    d='example.C2025Q4R6'
    s=sql(d)
    assert len(validate(s,d))==10
    assert 'BETWEEN 90 AND 540' in s and 'BETWEEN 1 AND 42' in s
