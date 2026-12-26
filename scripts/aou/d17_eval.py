"""D17 paired inference on two reports. Precheck signal overlap before labels."""
import json,time,os
import numpy as np
from scipy.stats import norm,rankdata
from sklearn.linear_model import LinearRegression
from pathlib import Path
if __package__:from . import d17_support as s
else:import d17_support as s
SUPPORT='b444f0b4584855c87ef5c42a27b5b6d1b9687797a2384798be9c4a03dfe72a93'
def load(stage):
    a,p,m=s.load(stage)
    if stage=='dev':q=s.qc(a,p,m)
    else:
        k,x,z,u,v=s.design(a,p)
        flags=s.precheck(s.KEYS,z,x)
        q=dict(ready=k.sum()>=500 and not flags['overlap'] and all(s.mask(a,p,t)[0].sum()>=200 for t in ('dense','strict')),
               split=[round(float(s.spearmanr(b,c)[0]),5) for b,c in zip(u.T,v.T)])
    if stage=='dev':
        old=json.loads((s.ROOT/'support.json').read_text())
        old.pop('elapsed')
        if old!=q:raise ValueError('support')
    if not q['ready']:raise ValueError('support floor')
    f=s.ROOT/(stage+'y.csv')
    if s.sha(f)!=m[stage+'y']:raise ValueError('receipt')
    v=s.pd.read_csv(f).sort_values('pid').reset_index(drop=True)
    if not v.pid.equals(p.pid) or not v[['fatigue','limitation']].isin(range(5)).all().all():raise ValueError('alignment')
    return a,p,v[['fatigue','limitation']].to_numpy(dtype=float),q['split']
def center(y):
    sd=np.std(y,axis=0)
    if np.min(sd)<1e-8:raise ValueError('scale')
    return (y-y.mean(0))/sd
def residual(x,y):
    x=np.column_stack([np.ones(len(x)),x])
    return y-x@np.linalg.lstsq(x,y,rcond=None)[0]
def effect(x,y,z):
    u=center(residual(x,z))
    w=center(y)
    v=residual(x,w)
    prod=u[:,None]*v
    b=prod.mean(0)
    # Includes uncertainty in both marginal response SDs and in the residual marker SD.
    infl=prod-b*(u[:,None]**2+w*w)/2
    return np.r_[b,b[0]-b[1]],np.column_stack([infl,infl[:,0]-infl[:,1]])
def intervals(x,y,z):
    b,inf=effect(x,y,z)
    spread=norm.ppf(1-.05/12)*inf.std(0,ddof=1)/np.sqrt(len(y))
    return np.column_stack([b,b-spread,b+spread])
def pair(x,y,z):return effect(x,y,z)[0][[0,2]]
def loss(x,y,z,training=None):
    fold=np.random.default_rng(1705).permutation(len(y))%5
    err=np.zeros(2)
    signs=[]
    for j in (range(5) if training is None else [0]):
        if training is None:
            te=fold==j
            tx,ty,tz=x[~te],y[~te],z[~te]
        else:
            te=np.ones(len(y),bool)
            tx,ty,tz=training
        for i,(m,n) in enumerate([(tx,x[te]),(np.column_stack([tx,tz]),np.column_stack([x[te],z[te]]))]):
            fit=LinearRegression().fit(m,ty)
            if i:signs.append(fit.coef_[-1]>0)
            v=fit.predict(n)
            # Independent least squares recomputation.
            d=np.column_stack([np.ones(len(m)),m])
            e=np.column_stack([np.ones(len(n)),n])
            if not np.allclose(v,e@np.linalg.lstsq(d,ty,rcond=None)[0],atol=1e-7,rtol=1e-7):
                raise ValueError('forecast mismatch')
            err[i]+=np.sum((y[te]-v)**2)
    return [(float(1-r/np.sum((y-y.mean())**2))) for r in err],all(signs)
def checks(v):
    b,lo,_=v['ci'][0]
    d,low,_=v['ci'][2]
    return dict(target=b>=.05 and lo>0,contrast=d>=.03 and low>0,repeat=v['rho']>=.5,
        stress=v['other']>0 and min(min(t) for t in v['stress'].values())>0,
        gain=v['r2'][1]-v['r2'][0]>=.002 and v['signs'])
def screen(data,keys=s.KEYS,training=None):
    if training is None and tuple(keys)!=s.KEYS:raise ValueError('missing candidate')
    a,p,y,rho=data
    k,x,z,_,_=s.design(a,p)
    y0=y[k]
    binary=(y0>=np.array([2,1])).astype(float)
    if min(np.minimum(binary.sum(0),len(x)-binary.sum(0)))<100:return dict(ready=False)
    extra=np.nanmean(a[k,:,1:3],axis=1)
    results={}
    for name in keys:
        j=s.KEYS.index(name)
        v=z[:,j]
        stress={}
        for probe in ('strict','dense'):
            keep,xx,zz,_,_=s.design(a,p,probe)
            stress[probe]=pair(xx,y[keep],zz[:,j])
        stress['rank']=pair(x,rankdata(y0,axis=0),v)
        stress['binary']=pair(x,binary,v)
        stress['activity']=pair(np.column_stack([x,extra]),y0,v)
        other=effect(np.column_stack([x,y0[:,1]]),y0,v)[0][0]
        tr=None
        if training is not None:
            ta,tp,ty,_=training
            tk,tx,tz,_,_=s.design(ta,tp)
            tr=tx,ty[tk,0],tz[:,j]
        r2,sg=loss(x,y0[:,0],v,tr)
        d=dict(ci=intervals(x,y0,v).round(7).tolist(),other=round(float(other),7),
             stress={nm:vals.round(7).tolist() for nm,vals in stress.items()},rho=rho[j],r2=np.round(r2,7).tolist(),signs=sg)
        d['checks']=checks(d)
        d['passed']=all(d['checks'].values())
        results[name]=d
    return dict(ready=True,n=s.band(len(x)),results=results,prediction_parity=True)
def start():
    os.umask(0o077)
    if (s.sha(Path(s.__file__))!='5c4c2d75a5b2817e82c3485187a9dab0e0a882ce03083e8b78f204cb9e8399a8' or
        s.sha(Path(__file__).with_name('signal_overlap.py'))!='23b96208d002013803fbe9cc07e229056dd278d717c14e66ceb2933ace3c70eb'
        or s.sha(s.ROOT/'support.json')!=SUPPORT):raise ValueError('quality receipt')
if __name__=='__main__':
    t=time.monotonic()
    start()
    if (s.ROOT/'dev.json').exists():raise ValueError('no repeat')
    s.emit(dict(screen(load('dev')),elapsed=round(time.monotonic()-t,3),internal=None),'dev')
