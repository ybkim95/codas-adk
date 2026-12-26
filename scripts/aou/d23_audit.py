"""Development only. Independently refit joint weighted equations and audit attrition."""
import numpy as np
import pandas as pd
import os,time
if __package__:from .d23_route import decisions,e
else:from d23_route import decisions,e
a=e.a

def check(m,k,plus=False):
    d,y,c,idx,w=m
    ci,lag,_=e.fit(m,k,plus)
    x=np.column_stack([e.pair(d,k,w),c])
    if plus:x=np.column_stack([x,e.pair(d,'V',w)])
    # SVD full design rather than projecting covariates. Hold normalizations fixed.
    x=x*np.sqrt(w[:,None])
    z=y[:,0]*np.sqrt(w)
    inv=np.linalg.pinv(x)
    beta=inv@z
    resid=z-x@beta
    groups=np.unique(idx)
    scores=pd.DataFrame((inv[:2]*resid).T).groupby(idx).sum().to_numpy()
    cov=scores.T@scores*len(groups)/(len(groups)-1)
    for v,old in [(np.array([1.,0]),ci),(np.array([1.,-1]),lag)]:
        h=e.CRIT*np.sqrt(v@cov@v)
        if not np.allclose(v@beta[:2]+np.array([0,-h,h]),old,rtol=0,atol=1e-8):
            raise ValueError('disagreement')
    # Exact leave-person-out influence with normalization frozen.
    if np.any(np.diff(idx)<0):raise ValueError('order')
    b=np.r_[0,np.cumsum(np.bincount(idx))]
    delta=[]
    for i,j in zip(b[:-1],b[1:]):
        adj=np.linalg.solve(np.eye(j-i)-x[i:j]@inv[:,i:j],resid[i:j])
        delta.append(inv[0,i:j]@adj)
    return round(float(np.max(np.abs(delta))),5)

def band(x):
    return int(x)//25*25 if x>=50 else None

def audit():
    os.umask(0o077)
    t=time.monotonic()
    if any(r.eligible for r in decisions()):raise ValueError('unexpected')
    p=a.read('dev','x')
    main,sets=a.cohorts(p)
    y=e.labels(p,'dev')
    d=sets['main']
    # Mutually exclusive sequential exclusions. No small cells.
    ok=p.units.ne('other')
    pair=ok&p.exact.ge(0)
    valid=p.valid.eq(1)
    joint=main.valid.eq(1).sum()
    n=[len(p),ok.sum(),pair.sum(),valid.sum(),joint,len(d)]
    losses=[band(i-j) for i,j in zip(n,n[1:])]
    un=p.groupby('pid').size()
    obs=d.groupby('pid').size()
    counts=[band(len(un)),band((un>=2).sum()),band(len(obs)),band((obs==2).sum())]
    # Single and combined exclusions for recorded exposure competitors
    probes=[]
    for mask in [(d.acute+d.prior)==0,d.steroid==0]:
        tmp=d.loc[mask].copy()
        tmp=tmp.loc[tmp.groupby('pid').pid.transform('size')>=2]
        probes.append(dict(people=band(tmp.pid.nunique()),
            level=[round(e.fit(e.matrix(tmp,y),k)[0][0],5) for k in e.KEYS]))
    m=e.matrix(d,y)
    changes=[check(m,k) for k in e.KEYS]
    aug=[check(m,k,True) for k in e.KEYS[1:]]
    a.save('audit',dict(parity=True,loss=losses,people=counts,probes=probes,shift=changes,
            augmented=aug,elapsed=round(time.monotonic()-t,4)))
if __name__=='__main__':audit()
