import json
import numpy as np
import pandas as pd
import pytest
from scripts.aou.d11_qc import read,masks,audit,inputs,OFFSETS
from scripts.aou.d11_extract import sql,validate,budget,LIMIT
def test_cost():
    d='x.C2025Q4R6'
    assert len(validate(sql(d),d))==6
    with pytest.raises(ValueError):validate(sql(d).replace(' WHERE MOD',' WHERE xxxMOD'),d) if ' WHERE MOD' in sql(d) else validate(sql(d)+';',d)
    with pytest.raises(ValueError):budget(1024,{'earlier':{'cap':LIMIT}},'rx11')
    assert 0<budget(2**26,{},'rx11')<LIMIT
def test_read():
    r=dict(st=2500,wear=1200,hi=0,nz=4,dup=1,copies=1)
    rows=[dict(r,rel=o+i) for o in OFFSETS for i in range(14)]
    x=read(json.dumps(rows))
    assert x.shape==(3,28,3) and np.isfinite(x).sum()==126
    for bad in (dict(r,rel=0),rows[0]):
        with pytest.raises(ValueError):read(json.dumps(rows+[bad]))
    for k,v in [('dup',2),('nz',3),('st',99),('wear',899)]:
        assert np.isnan(read(json.dumps([dict(rows[0],**{k:v})]))).all()
    with pytest.raises(ValueError):inputs('reserved')
def test_outcome_blind():
    p=pd.DataFrame(dict(arm=np.repeat([1,0],500),history=1,mixed=0,acute=0))
    a=np.ones((1000,3,28,3))
    a[:,:,:,2]=1345
    a[::5]=np.nan
    a[:,:,0,1]=0
    a[::5]=np.nan
    a[1::5,1,:,1]=2
    base=audit(p,a)
    a[:,2,:,1]*=6
    assert audit(p,a)==base and base['1']['n']['main']==400
    assert masks(p,a)['stable'].sum()==800
    assert base['0']['n']['strict'] is None

def test_contrasts():
    from scripts.aou.d11_eval import ci,evaluate
    from scipy.stats import ttest_ind
    rng=np.random.default_rng(104)
    x,y=rng.normal(size=75),rng.normal(1,2,size=250)
    assert np.allclose(ci(x,y)[1:],ttest_ind(x,y,equal_var=False).confidence_interval(),atol=1e-6)
    p=pd.DataFrame(dict(arm=np.repeat([1,0],300),history=1,mixed=0,acute=0))
    a=rng.normal(2,.1,size=(600,3,28,3))
    a[:,:,:,2]=1270
    a[:300,2,:,1]-=.4
    assert evaluate(p,a)['passed']
    assert not evaluate(p,a[:,::-1])['passed']
    assert not evaluate(p.assign(arm=1-p.arm),a)['passed']
    a[:300,0,:,1]+=.4
    assert not evaluate(p,a)['checks']['timing']
    with pytest.raises(ValueError):ci(x[:49],y)

def test_replay_periods():
    from scripts.aou.d11_verify import extract
    days=[dict(rel=o+i,hi=k,st=999,wear=1200,copies=1,nz=4,dup=1) for k,o in enumerate(OFFSETS) for i in range(14)]
    assert extract(days,900)[0]==pytest.approx(np.log(3/2))
    assert extract(days,1200)[1]==pytest.approx(np.log(2))
    assert extract(days[:-1],900) is None
