import numpy as np
from scripts.aou.m03 import split_values,correlations,batch,order
def test_m03():
    a=np.random.default_rng(6).integers(10,100,(550,2,112)).astype(float)
    a[0,0,:44]=np.nan
    a[1,0,:25]=np.nan
    x,v=split_values(a,7)
    assert len(v)==549 and np.array_equal(np.isnan(x[:,0]),np.isnan(x[:,1]))
    assert len(split_values(a,21)[1])==548
    assert np.allclose(correlations(v),batch(v[None])[0])
    assert len(order(x)['rank'])==2
