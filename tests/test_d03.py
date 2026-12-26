from scripts.aou import d03_run as u
import numpy as np
def test_direction_and_control():
    rng=np.random.default_rng(21)
    def sim(post,lag):
        groups=[]
        for i in range(240):
            z=rng.normal(size=(112,5))
            x=z[:,0]
            phase=rng.normal(size=7)
            t=np.arange(112)
            p=65+phase[t%7]+rng.normal(size=112)+post*np.roll(x,1)+lag*np.roll(x,8)
            groups.append(u.design(z,np.ones(112,bool),p,rng.uniform(150,230,len(t))))
        return u.fit(groups,200)
    a=sim(.8,0)
    assert u.gate(a) and abs(a['delta'][0]-.8)<.06 and abs(a['week'][0])<.06
    b=sim(0,.8)
    assert not u.gate(b) and b['week'][1]>.6
    assert not u.gate(sim(0,0))
def test_no_wrap_and_missing():
    s=np.zeros((112,1440),dtype='uint8')
    s[:,1100:1120]=100
    h=np.full_like(s,65)
    s[5,60:300]=255
    z,v,p,n=u.days(h,s,False)
    assert np.isnan(p[5]) and p[6]==65 and z[0,0]==2 and n[5]==0
    assert u.design(z,v,p,n) is None
    z[::2,0]=0
    a=u.design(z,v,p,n)
    assert not v[5]  # t=12 loses its t-7 reference
    assert len(a)==103 and np.allclose(a.sum(0),0)
    assert not u.fit([a],300)['support']

def test_development_audit():
    from scripts.aou.d03_audit import check,paired
    rng=np.random.default_rng(201)
    s=np.zeros((112,1440),dtype='uint8')
    s[::2,1100:1120]=100
    s[1::2,1000:1020]=100
    h=np.full_like(s,65)
    a,b=paired(h,s)
    assert a.shape==(104,15) and b.shape==(104,13)
    groups=[rng.normal(size=(30,15)) for _ in range(80)]
    r=u.fit(groups,50)
    assert check(groups,r)['delta']==np.round(r['delta'],5).tolist()
    assert len(check(groups,None)['leave_one_person_out'])==2
