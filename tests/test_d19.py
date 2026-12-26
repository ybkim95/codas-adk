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
from scripts.aou import d19_eval as v
def sample(n=400):
    g=np.random.default_rng(191)
    x=g.normal(size=(n,112,4))
    m=np.ones((n,112),bool)
    c=g.normal(size=(n,112,5))
    offset=g.normal(size=(n,1))*(s.D>=56)
    x[:,:,0]+=offset
    p=60+g.normal(size=(n,112))-offset+.6*(x[:,:,0]-offset)
    y=np.stack([np.roll(p,k,axis=1) for k in (1,0,-1)],axis=-1)
    return x,c,m,y
def test_time_directions():
    z=sample()
    a,b,d=v.estimate(z,0)
    assert a[0,1]>.4 and min(a[1:3,1])>.4 and a[3,2]<-.8 and max(d)<-.8
    assert v.candidate(z,z,0)['passed']
    assert not v.candidate(z,z,1)['passed']
    assert v.short((z[0],z[1],z[2],z[3][:,:,[1,0,2]]),0,'main')[0][1,0]<0
def test_pair():
    z=sample(101)
    b=v.reliability(z,100)
    assert min(b['change'])>.7
    m=z[2]
    m[:,0]=False
    g=v.halves(m,z[0])
    np.testing.assert_allclose(g[:,1,:,1],z[0][:,56:].reshape(101,4,2,7,4)[:,:,1].mean((1,2))-z[0][:,:56].reshape(101,4,2,7,4)[:,:,1].mean((1,2)))

def test_internal_check():
    from scripts.aou.d19_internal import independent
    a=sample(100)
    ref=v.reliability(a,0)
    independent(a,ref)
    ref['change'][0]=0
    with pytest.raises(ValueError):independent(a,ref)

def test_time_reallocation():
    from scripts.aou.d19_audit import switches,order
    n=np.zeros((112,3))
    w=np.zeros((112,3))
    w[8]=[9000,4000,900];w[1]=[9000,4000,300];n[8]=[1,2,3]
    w[9]=[9000,8000,900];w[2]=[9000,4000,300]
    z=switches(np.ones(112,bool),w,n)
    np.testing.assert_array_equal(z,[[1,2,3,1,-1,0,0,600]])
    assert order(sample(120))['rank']==[1,1]
def test_alternative_projection():
    from scripts.aou.d19_audit import independent
    a=sample(110)
    ref={}
    for k,j in zip(v.KEYS,range(4)):
        m,r,_=v.estimate(a,j)
        ref[k]=dict(timing=list(r),interval=m)
    assert independent(a,ref)

def test_hypothesis_inconsistency():
    from codas.core.d19_loop import check,digest
    p=dict(expression='late60',direction=1,short='higher',slow='lower',rival='volume',falsifier='stricter_recording_fails')
    r=dict(decision='accept',digest=digest(p),formula=True,timing=True,source=True,falsifier=True,comparison=True,prose_direction=1,slow='lower')
    with pytest.raises(ValueError):check({'P':p},{'P':r})
    p['falsifier']='adjustment_erases'
    assert not check({'P':p},{'P':r})['offers']
    r['digest']=digest(p)
    assert set(check({'P':p},{'P':r})['offers'])=={'P'}
