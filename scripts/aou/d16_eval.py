"""Locked paired tracking. No holdout or reserved scoring from this entry point."""
import numpy as np
from scipy.stats import t,rankdata
from pathlib import Path
import time,os,json
if __package__:from . import d16_support as s
else:import d16_support as s
SRC='d8883f9630844e630b192ab0f0c14b6adaebfc7d99cfc3f2b99df692e917b6b3'
SUPPORT='82c3bbc835de36fa8c03d9145b3ad7e659fb419c52b8bfc13c8e111db75cfc0c'
def design(a,p,probe='main'):
    k=s.masks(a,p)[probe]
    a=a[k].copy()
    if probe=='strict':a[a[...,3]<1200]=np.nan
    p=p.loc[k]
    if min(np.isfinite(a[...,0]).sum(3).ravel())<8:raise ValueError('availability')
    logs=np.log1p(a[...,:3])
    x=np.column_stack([np.ones(len(p)),p.age,p.female,np.log(p.gap),
          np.nanmean(logs,3).reshape(len(p),12),np.nanquantile(logs[...,0],.75,3).reshape(len(p),4),
          np.nanmean(a[...,3],3).reshape(len(p),4),np.isfinite(a[...,0]).sum(3).reshape(len(p),4)])
    h=p[['h0','h1']].to_numpy()
    z=np.nanquantile(s.signals(a),.75,axis=3)
    if not all(np.isfinite(v).all() for v in [x,h,z]) or x.shape[1]!=28:raise ValueError('covariates')
    return x,h,z
def residual(x,v):return v-x@np.linalg.lstsq(x,v,rcond=None)[0]
def corr(x,y,z):
    r=residual(x,np.column_stack([y,z]))
    if r.std(0).min()<1e-8:raise ValueError('degenerate')
    return np.corrcoef(r.T)[0,1]
def robust(x,y,z):
    m=np.column_stack([x,z])
    q,r=np.linalg.qr(m,mode='reduced')
    if np.linalg.matrix_rank(m)!=m.shape[1]:raise ValueError('rank')
    pinv=np.linalg.solve(r,q.T)
    b=pinv@y
    e=(y-m@b)/(1-(q*q).sum(1))
    se=np.linalg.norm(pinv[-1]*e)
    # Independent FWL residual fit and SVD hat matrix.
    u=residual(x,z)
    v=residual(x,y)
    slope=(u@v)/(u@u)
    leverage=np.square(np.linalg.svd(m,full_matrices=False)[0]).sum(1)
    err=np.sqrt(np.sum(((v-u*slope)*u/(1-leverage))**2))/(u@u)
    if not np.allclose([slope,err],[b[-1],se],rtol=1e-7,atol=1e-9):raise ValueError('HC3 parity')
    w=t.ppf(1-.05/12,len(x)-m.shape[1])*se
    return [corr(x,y,z),slope,slope-w,slope+w]
def fit_pair(x,y,z,train):
    return [np.linalg.lstsq(m[train],y[train],rcond=None)[0] for m in [x,np.column_stack([x,z])]]
def predict(x,y,z,models,mask):
    return np.array([np.square(y[mask]-m[mask]@b).sum() for m,b in zip([x,np.column_stack([x,z])],models)])
def skill(x,y,z,frozen=None):
    if frozen is not None:
        err=predict(x,y,z,frozen,np.ones(len(y),bool))
        signs=frozen[1][-1]<0
    else:
        fold=np.random.default_rng(1616).permutation(len(x))%5
        err=np.zeros(2)
        signs=True
        for j in range(5):
            b=fit_pair(x,y,z,fold!=j)
            err+=predict(x,y,z,b,fold==j)
            signs=signs and b[1][-1]<0
    return (err[0]-err[1])/np.sum((y-y.mean())**2),bool(signs)
def gates(d):
    m,c=d['near'],d['conditional']
    return dict(association=m[0]<=-.08 and m[3]<0,timing=c[3]<0 and abs(m[0])>abs(d['far']),
         rivals=max(d['stress'].values())<0,gain=d['gain']>0 and d['negative'])
def parts(des,j):
    x,h,z=des
    y=h[:,1]-h[:,0]
    near,far=(z[:,1,:,j]-z[:,0,:,j]).T
    ctx=np.column_stack([x,h[:,0],z[:,0,0,j]])
    return x,y,near,far,ctx
def screen(a,p,keys=('P10','P11','P12'),training=None):
    dev=training is None
    if dev and tuple(keys)!=('P10','P11','P12'):raise ValueError('family')
    masks=s.masks(a,p)
    if masks['main'].sum()<(500 if dev else 200) or min(v.sum() for v in masks.values())<(150 if dev else 75):
        return dict(eligible=False)
    designs={k:design(a,p,k) for k in masks}
    results={}
    for key in keys:
        j=['P10','P11','P12'].index(key)
        x,y,near,far,ctx=parts(designs['main'],j)
        stress={}
        for probe in ('strict','no_beta','no_acute'):
            xx,yy,zz,_,_=parts(designs[probe],j)
            stress[probe]=corr(xx,yy,zz)
        stress.update(baseline=corr(ctx,y,near),rank=corr(x,rankdata(y),rankdata(near)))
        fixed=None
        if not dev:
            _,yt,nt,_,ct=parts(training,j)
            fixed=fit_pair(ct,yt,nt,np.ones(len(yt),bool))
        gain,negative=skill(ctx,y,near,fixed)
        d=dict(near=robust(x,y,near),conditional=robust(np.column_stack([x,far]),y,near),
               far=corr(x,y,far),stress=stress,gain=gain,negative=negative)
        d['checks']={k:bool(v) for k,v in gates(d).items()}
        d['passed']=all(d['checks'].values())
        def compact(x):
            if isinstance(x,dict):return {k:compact(v) for k,v in x.items()}
            if isinstance(x,list):return [compact(v) for v in x]
            return x if type(x) is bool else round(float(x),7)
        results[key]=compact(d)
        if gates(results[key])!=d['checks']:raise ValueError('rounding changes result')
    return dict(eligible=True,n=s.band(masks['main'].sum()),results=results,parity=True)
def start():
    os.umask(0o077)
    if s.sha(Path(s.__file__))!=SRC or s.sha(s.ROOT/'support.json')!=SUPPORT:raise ValueError('inputs')
if __name__=='__main__':
    start()
    t0=time.monotonic()
    dest=s.ROOT/'dev.json'
    if dest.exists():raise ValueError('already scored')
    a,p=s.load('dev')
    qc=json.loads((s.ROOT/'support.json').read_text())
    qc.pop('elapsed')
    if s.support(a,p)!=qc or not qc['ready']:raise ValueError('drift')
    s.emit(dict(screen(a,p),internal=None,elapsed=round(time.monotonic()-t0,3)),dest)
