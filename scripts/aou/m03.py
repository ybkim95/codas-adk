"""M03 read-only measurement contrast. Never imports clinical outcome columns."""
import sys,os,time,json
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
if __package__:
    from .d04_panel import OUT,parse_days
else:
    from d04_panel import OUT,parse_days
from scripts.aou.v104_summary import band
def split_values(a,n):
    obs=np.isfinite(a).all(1)
    week=np.arange(112)//7
    z=obs.reshape(len(a),2,4,2,7).sum((2,4))
    valid=z.min((1,2))>=n
    x=np.where(obs[valid,None,:],a[valid],np.nan)
    values=[]
    for j in [0,1]:
        arr=x[:,:,(week%2)==j]
        mu=np.nanmean(arr,2)
        diff=np.nanmean(arr[:,:,28:],2)-np.nanmean(arr[:,:,:28],2)
        values.append(np.column_stack([mu,diff]))
    values=np.stack(values,2)
    if len(x):
        blocks=x.reshape(len(x),2,2,4,2,7)
        sums=np.nansum(blocks,(3,5))
        count=np.isfinite(blocks).sum((3,5))
        other=np.concatenate([sums.sum(2)/count.sum(2),np.diff(sums/count,axis=2)[:,:,0]],1)
        if not np.allclose(values,other,atol=1e-9,rtol=0): raise ValueError('parity')
    return x,values
def correlations(v):
    return np.array([spearmanr(col[:,0],col[:,1])[0] for col in v.transpose(1,0,2)])
def batch(v):
    # v shape B x N x 4 x 2. pandas assigns average ranks including bootstrap ties.
    b,n=v.shape[:2]
    ranks=pd.DataFrame(v.transpose(1,0,2,3).reshape(n,-1)).rank().to_numpy().reshape(n,b,4,2)
    ranks-=(n+1)/2
    return (ranks[:,:,:,0]*ranks[:,:,:,1]).sum(0)/np.sqrt(np.square(ranks).sum(0).prod(-1))
def contrasts(r):
    return r[...,[0,1,2]]-r[...,[2,3,3]]
def order(x):
    x=x.reshape(len(x),2,16,7)
    x=x[(np.isfinite(x[:,0]).sum(2)>=3).all(1)]
    if len(x)<500: return dict(n=band(len(x)))
    tests=[]
    for z in combinations(range(1,8),3):
        early=np.isin(np.arange(8),[0,*z])
        diff=[]
        for j in range(2):
            a=x[:,:,j::2,:]
            diff.append(np.nanmean(a[:,:,~early],(2,3))-np.nanmean(a[:,:,early],(2,3)))
        tests.append(correlations(np.stack(diff,2)))
    r=np.array(tests)
    return dict(n=band(len(x)),chron=np.round(r[0],5).tolist(),rank=(1+(r>r[0]+1e-10).sum(0)).tolist(),
                others_median=np.round(np.median(r[1:],0),5).tolist())
def evaluate(a):
    x,v=split_values(a,7)
    _,strict=split_values(a,21)
    if len(v)<500: return dict(n=band(len(v)),passed=False)
    r=correlations(v)
    if not np.isfinite(r).all() or not np.allclose(r,batch(v[None])[0],atol=1e-10,rtol=0):
        raise ValueError('correlation parity')
    rng=np.random.default_rng(104710)
    boot=np.concatenate([batch(v[rng.integers(len(v),size=(40,len(v)))]) for _ in range(100)])
    bounds=np.quantile(contrasts(boot),[.05/6,1-.05/6],axis=0)
    if not np.isfinite(bounds).all(): raise ValueError('invalid bootstrap')
    strict_r=correlations(strict) if len(strict)>=500 else None
    return dict(n=band(len(v)),r=np.round(r,5).tolist(),diff=np.round(contrasts(r),5).tolist(),
            ci=np.round(bounds.T,5).tolist(),strict_n=band(len(strict)),
            strict_r=np.round(strict_r,5).tolist() if strict_r is not None else None,
            strict_ok=bool(strict_r is not None and (contrasts(strict_r)>0).all()),
            order=order(x),passed=bool((bounds[0]>np.array([.2,.2,.1])).all()))
def sample(name):
    p=pd.read_csv(OUT/'panel'/(name+'.csv'),usecols=['pid','trait','days_json'])
    if not (p.pid.mod(10).lt(7)==(name=='dev')).all(): raise ValueError('partition error')
    p=p.loc[p.trait=='BMI']
    if not p.pid.is_unique: raise ValueError('duplicate participants')
    return np.array([parse_days(r)[:2] for r in p.days_json])
def run():
    start=time.monotonic()
    os.umask(0o077)
    dest=OUT/'measurement03'
    dest.mkdir(exist_ok=False)
    train=evaluate(sample('dev'))
    (dest/'dev.json').open('x').write(json.dumps(train,allow_nan=False))
    ev=evaluate(sample('reserved')) if train['passed'] else None
    out=dict(dev=train,internal=ev,elapsed=round(time.monotonic()-start,2),
           passed=bool(ev and ev['passed'] and ev['strict_ok'] and train['strict_ok']),clinical=False)
    (dest/'report.json').open('x').write(json.dumps(out,allow_nan=False))
    print(json.dumps(out))
if __name__=='__main__':run()
