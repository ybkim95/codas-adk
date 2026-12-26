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
