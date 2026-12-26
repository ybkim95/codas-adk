"""M01. Sensor-only diagnostics, no clinical outcomes or query clients."""
import os, json
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from scripts.aou.v104_measure import spells, digest, ROOT

# Each row and its complement have identical rank agreement.
PART = np.array([[i in (0,)+k for i in range(8)]
                 for k in combinations(range(1,8),3)], dtype=int)

def pool(s):
    """Return [allocation, week parity, level/change/volume change] and full eligibility."""
    if s.shape!=(112,1440) or s.dtype!=np.uint8:
        raise ValueError("expected uint8, absent=255")
    vol=np.where(s==255,0,s).sum(axis=1).astype(float)
    ok=((s<255).sum(axis=1)>=600)&(vol>=100)&(vol<=45000)
    day,d,e,*_=spells(s)
    keep=ok[day]
    w=day[keep]//7
    durations=d[keep]
    hist=np.zeros((16,11),int)
    deaths=hist.copy()
    np.add.at(hist,(w,durations),1)
    np.add.at(deaths,(w,durations),e[keep].astype(int))
    risk=hist[:,::-1].cumsum(axis=1)[:,::-1]
    weekly=np.column_stack([ok.reshape(16,7).sum(1),(ok*vol).reshape(16,7).sum(1),
                            risk[:,1:],deaths[:,1:10]])
    groups=np.stack([PART,1-PART],axis=1)
    blocks=np.einsum('agw,wpc->agpc',groups,weekly.reshape(8,2,-1))
    def stats(v,n):
        days=v[...,0]
        volume=v[...,1]/np.maximum(1,days)
        r=v[...,2:12]
        deaths=v[...,12:]
        surv=np.cumprod(1-deaths/np.maximum(1,r[...,:9]),axis=-1)
        valid=(days>=n)&(r[...,0]>=n)&((r[...,9]>0)|(surv[...,8]==0))
        return np.where(valid,1+surv.sum(axis=-1),np.nan),volume
    full,_=stats(blocks[0].sum(axis=1),14)
    m,v=stats(blocks,7)
    scores=np.stack([m.mean(axis=1),m[:,0]-m[:,1],v[:,0]-v[:,1]],axis=-1)
    return scores,full[0]-full[1]

def corr(x):
    # people x ... x 2 x metric
    q=rankdata(x,axis=0)
    q-=q.mean(axis=0)
    with np.errstate(invalid='ignore',divide='ignore'):
        q/=np.sqrt((q*q).sum(axis=0))
    return (q[...,0,:]*q[...,1,:]).sum(axis=0)

def paired(x):
    def contrasts(y):
        l,d,v=corr(y)
        return [l,d,v,l-d,v-d]
    rng=np.random.default_rng(104401)
    b=np.array([contrasts(x[rng.integers(len(x),size=len(x))]) for _ in range(2000)])
    ci=np.nanquantile(b,[.025,.975],axis=0)
    return {k:np.round([a,*c],5).tolist() if np.isfinite(a) and good>=.99 else None
            for k,a,c,good in zip(['level','duration','volume','level-duration','volume-duration'],
                                    contrasts(x),ci.T,np.isfinite(b).mean(axis=0))}

def summarize(scores,minimum=100):
    n=len(scores)
    out={'n_floor25':n//25*25} if minimum>=100 else {'n':n}
    if n<minimum:
        return out
    out['chrono']=paired(scores[:,0])
    common=scores[np.isfinite(scores).all(axis=(1,2,3))]
    m=len(common)
    if m<minimum:
        return out
    out['common_floor25' if minimum>=100 else 'common']=m//25*25 if minimum>=100 else m
    out['matched']=paired(common[:,0])
    r=corr(common)
    for j,k in [(1,'duration'),(2,'volume')]:
        if np.isfinite(r[:,j]).all():
            out[k]=dict(chrono=round(float(r[0,j]),5),
                other_min_median_max=np.round(np.quantile(r[1:,j],[0,.5,1]),5).tolist(),
                rank_desc=1+int((r[1:,j]>r[0,j]).sum()))
    return out

def workbench():
    import pandas as pd
    os.umask(0o077)
    dst=ROOT/'posthoc_order.json'
    if dst.exists():
        raise FileExistsError(dst.name)
    a=json.loads((ROOT/'minutes_ok.json').read_text())
    q=json.loads((ROOT/'quality.json').read_text())
    for name,expected in [('signals.npy',a['sha']),('keys.npz',a['key_sha']),('features.csv',q['sha'])]:
        if digest(ROOT/name)!=expected:
            raise ValueError('input mismatch')
    z=pd.read_csv(ROOT/'features.csv',usecols=['person_index','H2','H2a','H2b']).set_index('person_index')
    data=np.load(ROOT/'signals.npy',mmap_mode='r')
    if not z.index.is_unique or not np.array_equal(np.load(ROOT/'keys.npz')['ids'],z.index) or len(data)!=len(z):
        raise ValueError('order mismatch')
    rows=[]
    for (s,ref) in zip(data[:,1],z[['H2','H2a','H2b']].to_numpy()):
        x,f=pool(s)
        if not np.allclose([f,*x[0,:,1]],ref,equal_nan=True,atol=1e-10,rtol=0):
            raise ValueError('primary parity check failed')
        if np.isfinite(f) and np.isfinite(x[0]).all():
            rows.append(x)
    result=summarize(np.array(rows))
    result['script']=digest(Path(__file__))
    with dst.open('x') as fp:
        json.dump(result,fp,allow_nan=False)
    print(json.dumps(result,allow_nan=False),flush=True)

if __name__=='__main__':
    workbench()
