import numpy as np
import pytest
from scripts.aou import d19_support as s
def fake():
    h=np.full((112,1440),70,dtype='uint8')
    a=np.zeros_like(h)
    a[:,500:530]=100
    a[:,1100:1110]=80
    return h,a,np.full(112,3800.)
def test_masks():
    h,a,t=fake()
    x,c,m,q,d=s.prepare(h,a,t)
    assert m.sum()==216 and not m[:,[54,55,110,111]].any()
    np.testing.assert_allclose(x[0],np.log1p([3800,40,30,800]))
    assert s.eligible(m).all()
    a[3]=0
    a[4,60:300]=255
    t[11]=np.nan
    h[56]=255
    _,_,m,_,_=s.prepare(h,a,t)
    assert not m[:,[1,2,3,4,9,10,11,56]].any()
    assert m[:,[0,5,8,12,53,57]].all()
def test_bin_support():
    k=np.ones((3,112),bool)
    k[0,56:]=False
    k[1,:56].reshape(8,7)[1::2]=False
    assert s.eligible(k).tolist()==[False,False,True]
def test_partition():
    with pytest.raises(ValueError):s.read('holdout')
