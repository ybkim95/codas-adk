from scripts.aou import d05 as v
import numpy as np
from scipy.special import expit
def test_clock_and_missing():
    h=np.full((112,1440),60,np.uint8)
    s=np.zeros_like(h)
    s[:,360:1320]=5
    h[32,60:300]=71
    s[31,360:1320]=3
    a=v.features(h,s)
    assert len(a)==84 and a[4,v.SIGNAL]==11 and not a[3,v.TARGET]
    s[32,360:1320]=0
    h[32,300:]=125
    b=v.features(h,s)
    assert np.array_equal(a[4,:v.VALID],b[4,:v.VALID],equal_nan=True)
    assert b[4,v.TARGET] and b[4,v.STRICT]
    s[32,360:1320]=255
    c=v.features(h,s)
    assert not c[4,v.VALID] and not c[4,v.TARGET]
    s[29,60:300]=255
    assert set(a[:,v.DAY])-set(v.features(h,s)[:,v.DAY])=={29,36}
def synth(mode,seed):
    rng=np.random.default_rng(seed)
    n=5000
    a=rng.normal(size=(n,v.WIDTH))
    g=np.repeat(np.arange(n//10),10)
    u=a[:,v.SIGNAL]
    w=a[:,v.LAG]
    y=rng.random(n)<expit(-1+dict(signal=u,lag=w,missing=.8*u,null=0)[mode])
    a[:,v.TARGET]=y
    a[:,v.STABLE]=rng.random(n)<.8
    a[:,v.VALID]=rng.random(n)>expit(-1+(2*u if mode=='missing' else 0))
    a[:,v.STRICT]=a[:,v.VALID]*(rng.random(n)<.7)
    return a,g
def test_falsifiers():
    a,m=v.evaluate(*synth('signal',65),300)
    assert a['passed']
    b,_=v.evaluate(*synth('signal',68),120,m)
    assert b['passed']
    for k in ['lag','null','missing']:
        x,_=v.evaluate(*synth(k,79),300)
        assert not x['passed']
    assert x['unavailable']['gain'][0]>x['activity']['gain'][0]
def test_cluster_and_support():
    a,g=synth('signal',7)
    assert np.allclose(v.mean_ci(a[:,0],g),v.mean_ci(np.tile(a[:,0],3),np.tile(g,3)))
    assert not v.evaluate(a,g,501)[0]['passed']
