import pytest
from scripts.aou.d15_eval import *
def sample(n=1000):
    rng=np.random.default_rng(1423)
    a=rng.uniform(10,80,(n,84,4))
    a[:,:,0]*=np.exp(rng.normal(4,1,n))[:,None]
    a[:,:,3]+=1200
    p=pd.DataFrame(dict(age=rng.integers(19,80,n),female=rng.integers(0,2,n),yr=rng.integers(2017,2024,n),
        bmi=rng.uniform(17,30,n),mo=rng.integers(1,13,n),rx=3,vis=5,recent=2,hosp=1,edays=0,gap=7,
        late=rng.integers(0,2,n),contact=rng.integers(0,2,n)))
    p.loc[0,'bmi']=np.nan
    p['y']=p['lagged']=p['broad']=(np.log(a[:,:,0]).mean(1)+rng.normal(0,.7,n)<7.2).astype(int)
    return a,p
def test_decoder():
    assert decode("{'person_id': 17, 'bmi': 25.2}")==25.2
    assert np.isnan(decode(None))
    for q in ["{'person_id': 17}","{'bmi': 22, 'other': 2}",'0']:
        with pytest.raises(ValueError):decode(q)
def test_shape():
    row=dict(st=500,lt=45,mv=5,wear=1000)
    for seq in [range(60),[0]*84,range(85)]:
        with pytest.raises(ValueError):parse(json.dumps([dict(row,t=i) for i in seq]))
    a,p=sample()
    a[3,:14,3]=1199
    assert design(a,p)[1].all() and not design(a,p,True)[1][3]
    np.testing.assert_equal(design(a,p)[0],design(a,p.assign(y=0,late=0,broad=0,contact=0,lagged=0))[0])
def test_prediction():
    a,p=sample()
    v=compare(a,p,boot=50,perm=3)
    assert v['advance'] and v['gain'][1]>0
    x=design(a,p)[0]
    y=p.y.to_numpy().copy()
    f=np.arange(len(p))%5
    z=oof(x,y,f)[0]
    y[f==0]=0
    np.testing.assert_equal(oof(x,y,f)[0][f==0],z[f==0])
def test_sql():
    from scripts.aou.d15_extract import sql,validate
    d='sample.C2025Q4R6'
    assert len(validate(sql(d),d))==7
    assert 'QUALIFY row_number()' in sql(d)
    assert 'countif(ip AND r BETWEEN -13 AND 0)=0' in sql(d)

def test_dry_schema():
    from scripts.aou.discovery_schema import require_scalar_fields
    from types import SimpleNamespace as Obj
    f=Obj(name='bmi',mode='NULLABLE',field_type='FLOAT',fields=())
    contract={'bmi':{'FLOAT','FLOAT64'}}
    assert require_scalar_fields(Obj(schema=[f]),contract)
    for fields in [[],[f,f],[Obj(name='bmi',mode='NULLABLE',field_type='RECORD',fields=(f,))]]:
        with pytest.raises(ValueError):require_scalar_fields(Obj(schema=fields),contract)
