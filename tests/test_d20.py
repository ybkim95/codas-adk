import numpy as np
import pandas as pd
from scripts.aou import d20_support as a
def fake():
    h=np.full((112,1440),70,dtype='uint8')
    steps=np.zeros_like(h)
    steps[:,700:715]=105
    h[:,700:715]=105
    return h,steps,steps.sum(1).astype(float)
def test_masks():
    h,v,t=fake()
    h[0,60:300]=255
    v[1,681]=255
    v[2]=0
    z=a.prepare(h,v,t)
    k,u,w=a.mask(z,'P11')
    assert not u[0] and u[1] and not u[2] and k[1].sum()==12
    l,b,_=a.mask(z,'P12')
    assert b[0] and l[1].sum()==14
    assert not a.mask(z,'P10')[1].any()
    assert a.enough(u)
def test_quarantine():
    m=np.zeros(112,bool)
    m[:14]=True
    assert a.enough(m)
    m[11:14]=False;m[14:17]=True
    assert a.enough(m)
    m[10]=False;m[17]=True
    assert not a.enough(m)
