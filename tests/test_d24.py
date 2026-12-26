from scripts.aou import d24_extract as q
import pytest,json
def test_pair():
    d='proj.C2025Q4R6'
    s=q.sql(d)
    assert len(q.PREV)==16 and len(q.validate(s,d,q.ALLOW))==7
    assert s.count(q.SPLIT)==6 and 'rn=1' in s and 'NOT b AND NOT a2' in s
    assert 'IF(prod=207,28,21)' in s and '0001A' in s
    with pytest.raises(ValueError):q.validate(s.replace(q.SPLIT,'true',1),d,q.ALLOW)
def test_partition(tmp_path,monkeypatch):
    monkeypatch.setattr(q,'OUT',tmp_path)
    (tmp_path/'events24.sql').write_text('fixture')
    class Rows(list):
        total_rows=2
    r=Rows(dict(pid=i,prod=207,gap=28,cpt=1,cvx=0,female=1,age=33.,yr=2021,mo=2,
             days_json=json.dumps([dict(ep=k,rel=j) for k in [0,1] for j in [-6,-3,1,4,8,11]])) for i in [-1,2])
    r[0]['gap']=21
    with pytest.raises(ValueError):q.consume(r)
    r[0]['gap']=28
    q.consume(r)
    assert (tmp_path/'events24/dev.csv').read_text().splitlines()[1].startswith('2,')
    assert (tmp_path/'events24/reserved.csv').read_text().splitlines()[1].startswith('-1,')
from scripts.aou import d24_support as a
def test_masks():
    import pandas as pd
    row=[dict(ep=i,rel=j,ak=1,st=1000+100*i+j,mv=5,light=60,hk=1,span=1210,sk=1,sl=430,bed=480)
         for i in (0,1) for j in (-6,-3,1,4,8,11)]
    p=pd.DataFrame(dict(days_json=[json.dumps(row)]*500,prod=207,cpt=1,cvx=0))
    t=a.arrays(p)
    assert t['st'][0].tolist()==[[[994,1001,1008],[997,1004,1011]],[[1094,1101,1108],[1097,1104,1111]]]
    assert a.support(p,t)['individual']
    t['ak'][0,1,1,2]=2
    t['sk'][1,1,1,2]=2
    t['span'][2,1,1,1]=960
    z=a.support(p,t)
    assert z['group'] and not z['individual']
    assert a.masks(t)['main'][2].all() and not a.masks(t)['strict'][2].all()
    assert not a.masks(t)['sleep'][1].all()
from scripts.aou import d24_eval as e
import numpy as np
import pandas as pd
def test_influence():
    rng=np.random.default_rng(1)
    c=np.c_[np.ones(700),rng.normal(size=700)]
    x=rng.normal(size=700)+c[:,1]
    y=rng.normal(size=700)+x
    r=e.corr(x,y,c)
    assert .6<r.mean()<.8
    z=np.c_[x,y];res=z-c@np.linalg.pinv(c)@z
    assert abs(np.corrcoef(res.T)[0,1]-r.mean())<1e-8
    m=np.arange(700)!=0
    assert abs((r.mean()-e.corr(x[m],y[m],c[m]).mean())*699-(r[0]-r.mean()))<.01
def test_gates():
    rng=np.random.default_rng(11)
    n=800
    p=pd.DataFrame(dict(prod=207,cvx=1,cpt=0,yr=2021,age=34,mo=2,female=1),index=range(n))
    x={k:np.full((n,2,2,3),float(m)) for k,m in zip(a.COLS,[1,8000,100,25,1,1300,1,460,650])}
    v=rng.normal(0,.1,(n,2,2))
    loss=rng.normal(0,.1,n)
    v[:,1,0]+=.35+v[:,0,0]+loss
    x['st'][...,1]=8500*np.exp(-v)-500
    x['sl'][:,:,1,1]+=rng.normal(0,25,(n,2))
    x['sl'][:,0,0,1]-=loss*250
    out=e.evaluate(p,x,'dev',e.KEYS)
    assert all(r['passed'] for r in out.values())
    x={k:v[:,:,::-1] for k,v in x.items()}
    assert not any(r['passed'] for r in e.evaluate(p,x,'dev',e.KEYS).values())
    x['ak'][:]=2
    assert not any(r['ready'] for r in e.evaluate(p,x,'dev',e.KEYS).values())
from scripts.aou.d24_route import decide
def test_conditional():
    def r(k,ready):
        x=dict(name=k,ready=ready)
        if ready:x.update(ref=dict(main=[.2,.01,.4],net=[.2,.01,.4]),raw=.1,stress=[[.18,.02],[.22,0.]])
        x['checks']=e.checks(x)
        x['passed']=all(x['checks'].values())
        return x
    rows={'G':r('G',False),'V':r('V',True)}
    assert not decide(rows,('G','V'))['V']['eligible']
    rows['V']['passed']=False
    with pytest.raises(ValueError):decide(rows,('G','V'))
from scripts.aou.d24_audit import residual
def test_delta():
    rng=np.random.default_rng(6)
    x,y,c=rng.normal(size=(3,100))
    c=np.c_[np.ones(len(c)),c]
    r,u=residual(x,y,c)
    assert np.allclose(r+u,e.corr(x,y,c))
