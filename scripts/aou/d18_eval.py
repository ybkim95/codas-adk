"""One transfer estimate and one measurement-failed diagnostic. No reserved calls here."""
import os,time,json
from pathlib import Path
from scipy.stats import rankdata,norm
import numpy as np
if __package__:from . import d18_support as s
else:import d18_support as s
SUPPORT='10b7b90a148fb1378af1d7d63ce41186af98b782dd8c080912fee7cc8a88df3a'
def check():
    for name,h in [('d18_support.py','5f567783ee6bf3daf6b78f9e260db70046da0a765e61dcdce2bd4c96f1ece272'),
                   ('d17_support.py','5c4c2d75a5b2817e82c3485187a9dab0e0a882ce03083e8b78f204cb9e8399a8'),
                   ('design_preflight.py','3e9de3ffb4581501ac1fbcfc40e61e841dec3cc82ba0f5ee701025bf16cbc511')]:
        if s.sha(Path(__file__).with_name(name))!=h:raise ValueError('source')
    if s.sha(s.ROOT/'support.json')!=SUPPORT:raise ValueError('support')
def residual(x,y):
    u=np.column_stack([np.ones(len(x)),x])
    return y-u@np.linalg.lstsq(u,y,rcond=1e-10)[0]
def effect(x,y,z):
    u=residual(x,z)
    if min(u.std(),y.std())<1e-7:raise ValueError('degenerate')
    scale=y.std()/u.std()
    u=u/u.std()
    w=(y-y.mean())/y.std()
    prod=u*residual(x,w)
    b=prod.mean()
    inf=prod-b*(u*u+w*w)/2
    half=norm.ppf(1-.05/16)*inf.std(ddof=1)/np.sqrt(len(w))
    # Direct joint regression including intercept as cross-check.
    slope=np.linalg.lstsq(np.column_stack([np.ones(len(x)),x,z]),y,rcond=1e-10)[0][-1]
    if abs(slope-b*scale)>1e-7:raise ValueError('slope mismatch')
    return np.round([b,b-half,b+half,slope*30],7).tolist()
def predict(x,y,z,train=None):
    n=len(y)
    fold=np.random.default_rng(1805).permutation(n)%5
    preds=np.full((2,n),np.nan)
    signs=[]
    for j in (range(5) if train is None else [0]):
        te=fold==j if train is None else np.ones(n,bool)
        a,b,c=(x[~te],y[~te],z[~te]) if train is None else train
        for i,(f,g) in enumerate(((a,x[te]),(np.c_[a,c],np.c_[x[te],z[te]]))):
            m=np.c_[np.ones(len(f)),f]
            t=np.c_[np.ones(len(g)),g]
            w=np.linalg.lstsq(m,b,rcond=1e-10)[0]
            if i:signs.append(w[-1]>0)
            preds[i,te]=t@w
            if not np.allclose(t@w,t@(np.linalg.pinv(m,rcond=1e-10)@b),atol=1e-7):raise ValueError('prediction parity')
    err=preds-y
    if not np.isfinite(err).all():raise ValueError('predictions')
    r2=1-(err**2).mean(1)/y.var()
    gain=(err[0]**2-err[1]**2).mean()/y.var()
    d=dict(r2=r2.round(7).tolist(),gain=round(float(gain),7),mae=np.abs(err).mean(1).round(7).tolist(),signs=bool(all(signs)))
    if train is not None:
        loss=(err[0]**2-err[1]**2)
        influence=(loss-gain*(y-y.mean())**2)/y.var()
        d['gain_low']=round(float(gain-norm.ppf(1-.05/16)*influence.std(ddof=1)/np.sqrt(n)),7)
    return d
def labels(stage,data,m):
    if stage=='reserved' and len(data)!=1:raise ValueError('no second visit')
    rows=[]
    for visit,(_,p) in zip('ab',data):
        y=s.read(stage,visit,'y',m)
        if not p[['pid','gap']].equals(y[['pid','gap']]) or not y.score.isin(range(7)).all():raise ValueError('label alignment')
        rows.append(y.set_index('pid').score)
    return rows
def inputs(data,ys,probe='main'):
    pairs=s.align(data,probe)
    x,z,extra=s.design(pairs)
    target=ys[-1].loc[pairs[0][1].index].to_numpy(float)
    return x,target,z[:,0],extra,pairs
def gates(v):
    b,lo=v['effect'][:2]
    a=v['pred']
    return dict(association=b>=.05 and lo>0,reliability=v['rho']>=.5,
                sensitivity=min(v['stress'].values())>0,gain=a['gain']>=.002 and a['signs'] and a['mae'][1]<a['mae'][0],
                precision=a.get('gain_low',1)>0)
def first(data,ys,rho,train=None):
    x,y,z,extra,pairs=inputs(data,ys)
    q=(y>=3).astype(float)
    if min(q.sum(),len(q)-q.sum())<50:return dict(eligible=False,passed=False)
    stress={}
    for probe in ('strict','dense'):
        xx,yy,zz,_,_=inputs(data,ys,probe)
        stress[probe]=effect(xx,yy,zz)[0]
    sl=pairs[0][0][:,:,4]
    mad=np.nanmedian(abs(sl-np.nanmedian(sl,1)[:,None]),1)
    stress.update(activity=effect(np.c_[x,extra],y,z)[0],rank=effect(x,rankdata(y),z)[0],
                  binary=effect(x,q,z)[0],mad=effect(x,y,mad)[0])
    v=dict(eligible=True,n=s.band(len(x)),rho=rho,effect=effect(x,y,z),pred=predict(x,y,z,train),stress=stress)
    v['checks']=gates(v)
    v['passed']=all(v['checks'].values())
    return v
def diagnostic(data,ys,rho):
    if rho>=.5:raise ValueError('diagnostic only')
    x,y,z,extra,pairs=inputs(data,ys)
    prev=ys[0].loc[pairs[0][1].index].to_numpy(float)
    z0=x[:,-1]
    z1=z0+z
    u=x[:,:-1]
    base=np.c_[x,prev,prev**2]
    # Reverse-time test uses symmetrical covariates, never a deployable feature.
    return dict(n=s.band(len(y)),rho=rho,lagged=effect(base,y,z),pred=predict(base,y,z),
        raw_change=effect(u,y-prev,z),earlier=effect(u,prev,z0),future=effect(u,prev,z1),
        future_conditional=effect(x,prev,z1),across=round(float(s.spearmanr(z0,z1)[0]),5),
        passed=False,reason='measurement')
def development():
    check()
    data,m=s.load('dev',True)
    q=s.support(data,m)
    old=json.loads((s.ROOT/'support.json').read_text())
    old.pop('elapsed')
    if old!=q or not all(q[k]['ready'] for k in ('first','change')):raise ValueError('preflight')
    ys=labels('dev',data,m)
    return dict(first=first(data[:1],ys[:1],q['first']['rho']),change=diagnostic(data,ys,q['change']['rho']))
if __name__=='__main__':
    os.umask(0o077)
    t=time.monotonic()
    if (s.ROOT/'dev.json').exists():raise ValueError('no repeat')
    s.emit(dict(development(),elapsed=round(time.monotonic()-t,3)),'dev')
