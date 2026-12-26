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

def test_d16_effect():
    from scripts.aou.d16_eval import design,screen,parts
    a,p=fixture(850)
    rng=np.random.default_rng(899)
    a[rng.random(a.shape[:4])<.07]=np.nan
    x,h,z=design(a,p)
    assert x.shape[1]==28
    idx=masks(a,p)['main']
    p.loc[idx,'h1']=h[:,0]-7*(z[:,1,0,0]-z[:,0,0,0])+rng.normal(0,1,len(x))
    out=screen(a,p)
    assert out['results']['P10']['passed']
    with pytest.raises(ValueError):screen(a,p,['P10'])
    p.loc[idx,'h1']=h[:,0]-7*(z[:,1,1,0]-z[:,0,1,0])+rng.normal(0,1,len(x))
    assert not screen(a,p)['results']['P10']['passed']
def test_d16_hc3():
    from scripts.aou.d16_eval import robust
    r=np.random.default_rng(170)
    x=np.column_stack([np.ones(250),r.normal(size=250)])
    z=r.normal(size=250)
    y=r.normal(size=250)-.5*z
    c,b,l,h=robust(x,y,z)
    assert l<b<h<0 and c<0
    with pytest.raises(ValueError):robust(x,y,x[:,1])

def test_redundancy():
    from codas.core.signal_overlap import precheck,summarize
    r=np.random.default_rng(616)
    v,w,a=r.normal(size=(3,220))
    m=precheck(['A','B','C'],np.column_stack([v+2*a,-v+a,w]),a[:,None])
    assert m['overlap']==[['A','B',-1.]] and not m['multiplicity_reduction']
    with pytest.raises(ValueError):precheck(['A'],a[:,None],a[:,None])
    with pytest.raises(ValueError):summarize(['a','b'],[[1,2],[2,1]],n=100)
    with pytest.raises(ValueError):summarize(['a','a'],np.eye(2),n=100)
def test_rebuild():
    from scripts.aou.d16_eval import screen
    from scripts.aou.d16_audit import audit
    from codas.core.signal_overlap import precheck
    from scripts.aou.d16_eval import design
    a,p=fixture(550)
    rng=np.random.default_rng(6160)
    a[rng.random(a.shape[:4])<.05]=np.nan
    x,h,z=design(a,p)
    pre=precheck(['P10','P11','P12'],z[:,1,0]-z[:,0,0],x)
    p['pid']=np.arange(len(p))
    def raw(v):
        return json.dumps([dict(idx=i,lagday=28*j+t+1,st=s,lt=l,mv=m,wear=w,burn=b,upper_m=u)
              for i in range(2) for j in range(2) for t,(s,l,m,w,b,u) in enumerate(v[i,j]) if np.isfinite(s)])
    p['days_json']=[raw(v) for v in a]
    assert pre['participation']==audit(p,screen(a,p))['participation']
