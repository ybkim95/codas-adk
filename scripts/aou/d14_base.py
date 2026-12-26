"""Day 7 design matrix from the first three windows only. No labels in pilot."""
from pathlib import Path
import json,os,time
import numpy as np
import pandas as pd
if __package__:
    from . import d13_support as s
else:
    import d13_support as s
ROOT=s.ROOT
def records(stage):
    if stage not in ('dev','reserved'):raise ValueError('partition')
    if s.sha(Path(s.__file__))!='d7abb326f31d2045625d41a2efa54fdd83dd0cf80c89626c011eea94af472b31':raise ValueError('parser')
    f=ROOT/(stage+'.csv')
    q=json.loads((ROOT/'qc.json').read_text())
    if s.sha(f)!=q[stage] or s.sha(ROOT.parent/'stay13.sql')!=q['source']:raise ValueError('panel')
    p=pd.read_csv(f,usecols=['pid','duration','days_json']).sort_values('pid')
    if not p.pid.is_unique or not (p.pid.mod(10).lt(7)==(stage=='dev')).all() or not p.duration.between(1,30).all():
        raise ValueError('key')
    return p
def period(raw,later=False):
    rows=[r for r in json.loads(raw) if r['rel'] is not None and ((r['rel']>7)==later)]
    x=s.parse(json.dumps(rows))
    return x[3] if later else x[:3]
def design(a,duration):
    if a.shape!=(len(duration),3,7,5):raise ValueError('past only')
    u=a[:,:,:,0]>=100
    keep=(u.sum(2)>=4).all(1)
    x=a[keep]
    u=u[keep]
    n=u.sum(2)
    def avg(v):return np.where(u,v,0).sum(2)/n
    def logs(j):return np.where(u,np.log1p(x[:,:,:,j]),np.nan)
    st,lt,mv=map(logs,range(3))
    coverage=np.column_stack([n,avg(x[:,:,:,4]),avg(np.arange(7))])
    ld=np.log1p(duration[keep])
    means=np.column_stack([avg(z)[:,:2] for z in (st,lt,mv)])
    sd=np.column_stack([np.nanstd(z[:,:2,:],axis=(1,2)) for z in (st,lt,mv)])
    h=np.column_stack([ld,means,sd,coverage])
    post=avg(st)[:,2]
    r=np.column_stack([h,post])
    raw=np.column_stack([r,avg(lt)[:,2],avg(mv)[:,2],
          *[np.nanstd(z[:,2],axis=1) for z in (st,lt,mv)],
          np.nanmin(st[:,2],1),np.nanmax(st[:,2],1),np.log1p(avg(x[:,:,:,0])[:,2])])
    if not np.isfinite(raw).all():raise ValueError('nonfinite')
    fold=np.arange(len(raw))%5
    fold=np.random.default_rng(14071).permutation(fold)
    return dict(H=h,R=r,U=raw,pre=np.nanmean(st[:,:2],axis=(1,2)),F=post,
        pilot=np.column_stack([ld,means[:,0],coverage]),P=means[:,1],fold=fold,keep=keep)
def forecast(p):
    return design(np.stack([period(v) for v in p.days_json]),p.duration.to_numpy())
def fit(x,y,w):
    total=w.sum()
    if total<=0:raise ValueError('empty training set')
    norm=w/total
    ybar=norm@y
    xb=norm@x
    z=x-xb
    scale=np.sqrt(norm@(z*z))
    scale[scale<1e-9]=1.
    z/=scale
    coeff=np.linalg.solve((z.T*norm)@z+.02*np.eye(z.shape[1]),(z.T*norm)@(y-ybar))/scale
    return np.r_[ybar-xb@coeff,coeff]
def predict(x,coef):return coef[0]+x@coef[1:]
def oof(x,y,fold,w):
    pred=np.empty(len(y))
    for k in range(5):
        test=fold==k
        pred[test]=predict(x[test],fit(x[~test],y[~test],w[~test]))
    return pred
def pilot(d):
    x,y=d['pilot'],d['F']
    preds=[oof(z,y,d['fold'],np.ones(len(y))) for z in (x,np.column_stack([x,d['P']]))]
    spread=np.std((preds[0]-y)**2-(preds[1]-y)**2,ddof=1)/np.var(y)
    if not spread>0 or not np.isfinite(spread):raise ValueError('pilot')
    return dict(sd=float(np.ceil(spread*1e4)/1e4))
if __name__=='__main__':
    os.umask(0o077)
    t=time.monotonic()
    q=pilot(forecast(records('dev')))
    s.emit(dict(q,elapsed=round(time.monotonic()-t,3)),ROOT/'pilot14.json')
