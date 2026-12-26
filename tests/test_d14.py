from scripts.aou.d14_base import *
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import pytest

def fixture(n=350):
    rng=np.random.default_rng(144)
    a=rng.uniform(10,60,(n,3,7,5))
    a[...,0]*=100
    a[...,4]+=1200
    return a,rng.integers(1,20,n)
def test_time():
    a,d=fixture()
    assert np.all(design(a,d)['keep'])
    with pytest.raises(ValueError):design(np.tile(a,(1,2,1,1)),d)
    a[:,0,:4]=np.nan
    a[0,0,0]=[300,10,1,11,1300]
    assert design(a,d)['keep'].sum()==1
    row=dict(rel=1,copies=1,nz=4,dup=1,st=1000,mv=12,lt=150,wear=1200)
    old=json.dumps([row])
    new=json.dumps([row,dict(row,rel=35,st=42000)])
    np.testing.assert_equal(period(old),period(new))
    assert np.isnan(period(old,True)).all()
def test_ridge():
    a,d=fixture()
    m=design(a,d)
    w=np.arange(len(d))%3
    x,y=m['R'],m['P']
    z=StandardScaler().fit(x,sample_weight=w).transform(x)
    r=Ridge(alpha=.02*w.sum()).fit(z,y,sample_weight=w)
    assert np.allclose(predict(x,fit(x,y,w)),r.predict(z))
    assert pilot(m)['sd']>0
def test_fold():
    a,d=fixture()
    m=design(a,d)
    x,y=m['H'],m['F'].copy()
    fold=m['fold']
    v=oof(x,y,fold,np.ones(len(y)))
    y[fold==1]+=1000
    assert np.allclose(v[fold==1],oof(x,y,fold,np.ones(len(y)))[fold==1])

def test_full():
    from scripts.aou.d14_eval import estimate
    a,d=fixture(550)
    m=design(a,d)
    rng=np.random.default_rng(123)
    y=m['F']*.7+m['P']*.3+rng.normal(0,.1,len(a))
    t={k:y.copy() for k in ('main','strict','expanded')}
    t['main'][::4]=np.nan
    dev,c=estimate(m,t,boot=39)
    assert dev['passed'] and dev['gain'][1]>.02
    assert estimate(m,t,c,boot=39)[0]['passed']
    t['strict'][:]=np.nan
    assert not estimate(m,t,c,boot=39)[0]['passed']
    t['main']=-y
    assert not estimate(m,t,boot=39)[0]['checks']['direction']
def test_dates_and_gaps():
    from scripts.aou.d14_eval import target,ipw,metrics
    a,d=fixture(100)
    w=a[:,2].copy()
    w[:,:4,0]=0
    assert np.isnan(target(w)).all() and np.isfinite(target(w,floor=0)).all()
    m=design(a,d)
    assert np.all(ipw(m,np.ones(100,bool))==1)
    assert metrics(np.arange(4.),np.zeros(4),np.arange(4.),np.ones(4))[0]>0
def test_no_label_filtering():
    from scripts.aou.d14_eval import estimate
    a,d=fixture(300)
    m=design(a,d)
    t=dict(main=m['F'].copy())
    t['main'][0]=np.nan
    assert not estimate(m,t)[0]['eligible']

def test_alternate():
    from scripts.aou.d14_internal import alternate,fitall,verify,e
    a,d=fixture()
    rng=np.random.default_rng(123)
    v=np.concatenate([a,a[:,2:]+rng.random((len(d),1,7,5))],axis=1)
    v[0,3,:4,0]=0
    v[1,0,:5,0]=0
    raw=[json.dumps([dict(rel=o+i,copies=1,nz=4,dup=1,st=u[0],lt=u[1],mv=u[2],wear=u[4])
         for j,o in enumerate(s.PERIODS) for i,u in enumerate(x[j])]) for x in v]
    p=pd.DataFrame(dict(days_json=raw,duration=d))
    alt=alternate(p)
    m=forecast(p)
    t=e.target(v[m.pop('keep'),3])
    targets=dict(main=t,strict=t,expanded=t)
    out,c=e.estimate(m,targets,boot=19)
    fixed=fitall(alt,c)
    assert 'S' in verify(alt,out)
    check,_=e.estimate(m,targets,c,boot=19)
    assert verify(alt,check,fixed)['H']['r2']==check['H']['r2']
    out['R']['r2']+=.1
    with pytest.raises(ValueError):verify(alt,out)

def test_semantic_gate():
    from codas.core.reviewed_tournament import prepare,digest,schedule,decide
    models=['a','b']
    p={k:dict(direction=1,expression=k,mechanism='higher') for k in ['u','v','w','x']}
    p['z']=dict(p['x'],direction=-1)
    q={k:dict(digest=digest(v),decision='accept',prose_direction=1,formula=True,
          source=True,timing=True,comparison=True,falsifier=True) for k,v in p.items()}
    q['u']['prose_direction']=-1
    t=prepare(p,q)
    assert t['excluded']=={'x':'opposing_signs','z':'opposing_signs','u':'direction_conflict'}
    ballots=[dict(x,best='v',failure='small n',test='permutation') for x in schedule(t,models)]
    assert decide(t,models,ballots)['winner']=='v'
    ballots[0]['best']='w'
    ballots[1]['best']='w'
    assert decide(t,models,ballots)['abstained']
    ballots[1]['best']='u'
    with pytest.raises(ValueError):decide(t,models,ballots)
    p['w']['mechanism']='changed'
    t2=prepare(p,q)
    assert not t2['can_rank'] and t2['excluded']['w']=='stale_review'
    with pytest.raises(ValueError):decide(t2,models,ballots)
