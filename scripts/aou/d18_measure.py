"""Development sensors only. Descriptive after results. No outcome or reserve."""
import os,time,json
import numpy as np
if __package__:from . import d18_support as s
else:import d18_support as s
from scipy.stats import rankdata
def measures(pairs):
    parts=[]
    for a,p in pairs:
        t=a[:,:,4]
        alt=np.arange(28)//7%2==0
        parts.append(np.stack([np.nanstd(w,axis=1,ddof=1) for w in (t,t[:,alt],t[:,~alt])],axis=1))
    first,next_=parts
    return np.array([first,next_,next_-first,(first+next_)/2])
def stats(m):
    a=rankdata(m[:,:,1:],axis=1)
    a-=a.mean(axis=1,keepdims=True)
    a/=np.linalg.norm(a,axis=1,keepdims=True)
    return np.sum(a[:,:,0]*a[:,:,1],axis=1)
def summarize(m):
    n=m.shape[1]
    if n<200:raise ValueError('support')
    r=np.random.default_rng(187)
    rho=stats(m)
    boots=np.stack([stats(m[:,r.integers(0,n,n),:]) for _ in range(2000)])
    diff=(boots[:,0]+boots[:,1])/2-boots[:,2]
    return dict(n=s.band(n),rho=rho.round(6).tolist(),ci=np.quantile(boots,[.025,.975],axis=0).round(6).tolist(),
        gap_ci=np.quantile(diff,[.025,.975]).round(6).tolist(),
        median_abs_mismatch=np.median(abs(m[:,:,1]-m[:,:,2]),axis=1).round(4).tolist(),
        median_abs_change=round(float(np.median(abs(m[2,:,0]))),4))
if __name__=='__main__':
    os.umask(0o077)
    t=time.monotonic()
    data,_=s.load('dev',True)
    pairs=s.align(data,'main')
    z=s.design(pairs)[1]
    m=measures(pairs)
    x=float(stats(m)[2])
    y=float(s.spearmanr(*z[:,1:].T)[0])
    print('PARITY',repr(x),repr(y),round(round(x,6),5),np.array_equal(z,m[2]),flush=True)
    if not np.array_equal(z,m[2]) or abs(x-y)>1e-12 or round(y,5)!=.09883:raise ValueError('unrounded contrast')
    o={k:summarize(measures(s.align(data,k))) for k in ('main','dense','strict')}
    if o['main']['rho'][2]!=round(x,6):raise ValueError('format')
    s.emit(dict(o,elapsed=round(time.monotonic()-t,3)),'audit')
