from scripts.aou.d14_base import *
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import pytest

def fixture(n=350):
    rng=np.random.default_rng(144)
    a=rng.uniform(10,60,(n,3,7,5))
    a[...,0]*=100
    a[...,4]+=1200
    return a,rng.integers(1,20,n)
def test_time():
    a,d=fixture()
    assert np.all(design(a,d)['keep'])
    with pytest.raises(ValueError):design(np.tile(a,(1,2,1,1)),d)
    a[:,0,:4]=np.nan
    a[0,0,0]=[300,10,1,11,1300]
    assert design(a,d)['keep'].sum()==1
    row=dict(rel=1,copies=1,nz=4,dup=1,st=1000,mv=12,lt=150,wear=1200)
    old=json.dumps([row])
    new=json.dumps([row,dict(row,rel=35,st=42000)])
    np.testing.assert_equal(period(old),period(new))
    assert np.isnan(period(old,True)).all()
def test_ridge():
    a,d=fixture()
    m=design(a,d)
    w=np.arange(len(d))%3
    x,y=m['R'],m['P']
    z=StandardScaler().fit(x,sample_weight=w).transform(x)
    r=Ridge(alpha=.02*w.sum()).fit(z,y,sample_weight=w)
    assert np.allclose(predict(x,fit(x,y,w)),r.predict(z))
    assert pilot(m)['sd']>0
def test_fold():
    a,d=fixture()
    m=design(a,d)
    x,y=m['H'],m['F'].copy()
    fold=m['fold']
    v=oof(x,y,fold,np.ones(len(y)))
    y[fold==1]+=1000
    assert np.allclose(v[fold==1],oof(x,y,fold,np.ones(len(y)))[fold==1])
