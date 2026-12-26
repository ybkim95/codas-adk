from scripts.aou import d07 as u,d07_design as v
import numpy as np
import json
def test_days():
    a=[dict(lagday=i,st=100,sl=250) for i in range(1,113)]
    assert u.sensor(json.dumps(a))==[112,112,112,100,250]
    assert u.sensor(json.dumps(a[49:])) is None
    assert u.sensor(json.dumps(a[42:])) is not None
    assert u.sensor(json.dumps(a[::7])) is None
def test_probability():
    assert u.present('')==0 and u.present('NA')==0 and u.present('0.0')==u.present('9.03')==1
    assert v.scenario(120,.4,0,11,300)['joint']==0
    assert v.scenario(1500,.4,.08,11,300)['joint']>.98
    x=np.arange(24.).reshape(12,2)
    z,a=u.fold(x[:10],x[10:])
    assert np.allclose(z.mean(0),0) and a.max()>z.max()
