"""Post hoc robustness only. Immutable primary result. No network queries."""
import os,json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
if __package__:
    from .v104_diagnostics import ROOT,write,band,rnd,vec,load,episodes,RAW,read_panel,eligibility,spells,rmst,digest
else:
    from v104_diagnostics import ROOT,write,band,rnd,vec,load,episodes,RAW,read_panel,eligibility,spells,rmst,digest

def secondary(day_s):
    day,d,e,*_=spells(day_s)
    total=np.where(day_s==255,0,day_s).sum(axis=1)
    ok=((day_s<255).sum(axis=1)>=600)&(total>=100)&(total<=45000)
    out=[]
    for pattern in ('10101010','11001100','11110000','10011001'):
        week=np.array([int(i) for i in pattern*2])
        v=[]
        for half in (0,1):
            for part in (0,1):
                good=(np.arange(112)//56==half)&(week[np.arange(112)//7]==part)&ok
                m=good[day]
                v.append(rmst(d[m],e[m],7) if good.sum()>=7 else np.nan)
        out.extend([(v[0]+v[2])/2,(v[1]+v[3])/2,v[0]-v[2],v[1]-v[3]])
    return out

def bootstrap(f,k,n=2000):
    # Case bootstrap of a fixed full covariate set with rank-deficient nuisance projection.
    a=f[RAW+[k,'future_target']].copy()
    a=a.dropna(subset=[k,'future_target'])
    if len(a)<100:
        return None
    X=a[RAW].to_numpy(float)
    z=a[k].to_numpy(float)
    z=(z-z.mean())/z.std()
    y=a.future_target.to_numpy(float)
    def fit(ix):
        x=X[ix].copy()
        keep=np.isfinite(x).any(axis=0)
        x=x[:,keep]
        r,c=np.where(~np.isfinite(x))
        x[r,c]=np.nanmedian(x,axis=0)[c]
        x=(x-x.mean(axis=0))/np.maximum(x.std(axis=0),1e-8)
        x=np.column_stack([np.ones(len(ix)),x])
        u=z[ix]-x@np.linalg.lstsq(x,z[ix],rcond=1e-10)[0]
        return u@y[ix]/(u@u) if u@u>1e-6 else np.nan
    rng=np.random.default_rng(104871)
    b=np.array([fit(rng.integers(0,len(a),len(a))) for _ in range(n)])
    if np.isfinite(b).mean()<.99:
        return None
    return [fit(np.arange(len(a))),*np.nanquantile(b,[.025,.975])]

def run():
    os.umask(0o077)
    assert digest(ROOT/'signals.npy')==load('minutes_ok')['sha']
    data=np.load(ROOT/'signals.npy',mmap_mode='r')
    z=pd.read_csv(ROOT/'features.csv').set_index('person_index')
    assert np.array_equal(np.load(ROOT/'keys.npz')['ids'],z.index)
    xx=np.array([secondary(row[1]) for row in data])
    valid=np.isfinite(xx).all(axis=1)&z.H2.notna().to_numpy()
    xx=xx[valid]
    results={}
    if len(xx)>=100:
        print('common across partitions',band(len(xx)),flush=True)
        for j,key in enumerate(('alternating','two_week','four_week','symmetric')):
            i=j*4
            a,b=[spearmanr(xx[:,t],xx[:,t+1])[0] for t in (i,i+2)]
            results[key]=[a,b,a-b]
            print(key,vec(results[key]),flush=True)
    p=read_panel()
    e=eligibility(p)
    a,_=episodes(p,target='hba1c',episode_mode='one_per_person')
    f=a[a.sensor_evaluable_at_index==1].set_index('person_index').join(z).join(e['sleep_variability'])
    f=f[f.H2.notna()]
    for name,subset in [('all',f),('stable',f[(f['first']>=2000)&(abs(f.dSteps)<=.1*f['first'])])]:
        v=bootstrap(subset,'H2')
        if v:
            results[name]=vec(v)
            print(name,vec(v),flush=True)
    write(ROOT/'posthoc_robustness.json',results)
    print('ROBUSTNESS_DONE')

if __name__=='__main__':
    run()
