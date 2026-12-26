from scripts.aou import d09
import numpy as np
import json
def test_gap_and_privacy():
    h=np.full((1,1440),60,dtype='uint8')
    s=np.zeros_like(h)
    s[:,901:]=255
    s[:,0]=7
    assert d09.minute(h,s).tolist()==[[1440,901,7]]
    m=np.ones((100,80),bool)
    assert d09.rate(m,np.arange(100)[:,None]<49) is None
    assert d09.rate(m,np.arange(100)[:,None]<50)==.5
def test_attached():
    r=dict(dup=1,st=0,mv=1,lt=10,copies=1,wear=900,nz=4,z=52)
    a=d09.read_day(json.dumps([dict(r,lagday=x) for x in range(1,68)]))
    assert np.array_equal(a[0],[0,900,52,11]) and np.isnan(a[1:]).all()
