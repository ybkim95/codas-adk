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
from scripts.aou import d20_eval as e
def test_centers_and_reference():
    h,s,t=fake()
    u,r=e.days(h,s,t,['P11'])['P11']
    assert u.all()
    np.testing.assert_equal(r[:,:4],np.tile([105,70,70,70],(112,1)))
def test_active_control():
    rng=np.random.default_rng(20)
    x=rng.normal(size=(500,13))
    b=rng.integers(0,2,500)
    resting=70+2*x[:,1]+rng.normal(size=len(x))-4*b
    for compressed in (False,True):
        net=20+rng.normal(size=len(x))-7*b*compressed
        y=np.c_[net,net,resting+net,resting,np.zeros((len(x),2))]
        d=(None,x,b,y,np.stack([net,net],axis=-1))
        assert e.preflight(d)['ready']
        assert e.assess(d,d)['passed']==compressed
def test_lag_identity():
    r=dict(ci=[[-5,-8,-2],[-.9,-2,.2]],offset=[-4.4,-3.8],stress={'test':[-5,-1]})
    assert not e.gates(r)['net']
def test_blanket_measurement_failure():
    b=np.r_[np.zeros(100),np.ones(100)]
    x=np.column_stack([b,b])
    z=np.c_[b,b]
    assert not e.preflight((None,x,b,None,z))['ready']

def test_live_trace(monkeypatch,tmp_path):
    import json
    h,step,t=fake()
    n=160
    z=np.zeros((n,2,112,1440),dtype=np.uint8)
    z[:,0]=h; z[:,1]=step
    r=np.random.default_rng(20)
    diff=r.normal(size=n)
    group=np.arange(n)%2
    z[:,0,:,700:715]=(100+np.round(3*diff-7*group)).astype('uint8')[:,None,None]
    p=pd.DataFrame(dict(age=r.uniform(20,75,n),female=r.integers(0,2,n),ehr_visits=3,bmi_cov=25,
        statin_use=1,glucose_lowering_use=1,beta_blocker_use=group))
    monkeypatch.setattr(a,'OUT',tmp_path)
    monkeypatch.setattr(a,'read',lambda stage:(z,np.arange(n),np.tile(t,(n,1)),p))
    monkeypatch.setattr(e,'verify',lambda:None)
    monkeypatch.setattr(a,'SPECS',{'V':a.SPECS['V']})
    (tmp_path/'support.json').write_text(json.dumps(dict(a.build('dev',a.SPECS),elapsed=0)))
    v=e.score('dev',['V'])
    assert v['results']['V']['passed'] and v['log']==a.s.sha(tmp_path/'dev_v2_events.jsonl')
    import pytest
    with pytest.raises(FileExistsError):e.score('dev',['V'])
def test_realistic_partial_masks():
    h,s,t=fake()
    t[:69]=np.nan
    u,r=e.days(h,s,t,['P11'])['P11']
    assert u[0].sum()==43 and np.isnan(r[:69]).all()
    np.testing.assert_equal(r[69:,:4],np.tile([105,70,70,70],(43,1)))
    t[:]=np.nan
    assert np.isnan(e.days(h,s,t,['P11'])['P11'][1]).all()
def test_no_advanced_recovery(monkeypatch,tmp_path):
    import pytest
    monkeypatch.setattr(a,'OUT',tmp_path)
    monkeypatch.setattr(e,'verify',lambda:None)
    (tmp_path/'dev_events.jsonl').write_text('other')
    with pytest.raises(ValueError,match='advanced'):e.score('dev',tuple(a.SPECS))

def test_independent_partial():
    from scripts.aou.d20_audit import partial
    rng=np.random.default_rng(2001)
    n=180
    x=np.c_[rng.normal(size=(n,11)),np.ones(n)]
    b=rng.integers(0,2,n)
    y=rng.normal(size=(n,5))
    np.testing.assert_allclose(partial(x,b,y,e.Z),e.fit(x,b,y),atol=1e-10)

def test_incomplete_family_rejected(tmp_path):
    from codas.core.stage_receipt import route,read_receipt
    from hashlib import sha256
    import pytest
    for text in ['{"passed":true,"passed":false}','{"x":1e999}']:
        f=tmp_path/'record'
        f.write_text(text)
        with pytest.raises(ValueError):read_receipt(f,sha256(f.read_bytes()).hexdigest())
    def check(rows):return route(rows,locked_keys=('X','Y'),declared_checks=('a',),recalculate=lambda r:dict(a=r['v']>0))
    row=dict(v=-1,checks={'a':False},passed=False)
    good=dict(v=1,checks={'a':True},passed=True)
    assert [d.eligible for d in check(dict(X=row,Y=good))]==[False,True]
    for rows in [dict(Y=good),dict(X=dict(row,passed=True),Y=good),dict(X=row,Y=dict(good,checks={'a':1}))]:
        with pytest.raises(ValueError):check(rows)

def test_closed_internal_rejects_predicate():
    import pytest
    with pytest.raises(ValueError,match='closed'):e.score('internal',('V',),lambda:('V',))
