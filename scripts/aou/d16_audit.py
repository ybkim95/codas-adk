"""Reconstruct frozen estimands via direct indexing and covariance inverses."""
from pathlib import Path
import os,json,time,hashlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
ROOT=Path.home()/'codas_v104_31c5d5ef'/'discovery_d02'/'hb16'
DEV='5ecf20d821da6e1de409dc496441e5d4413f3c8f9998f55e6a653b66d6777308'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def rebuild(p):
    out=[]
    for r in p.sort_values('pid').itertuples():
        if pd.isna(r.h1) or r.female not in (0,1) or r.ambiguous:continue
        bins=[[] for _ in range(4)]
        for d in json.loads(r.days_json):
            lag=d['lagday']
            if 1<=lag<=14:b=0
            elif 29<=lag<=42:b=1
            else:raise ValueError('day')
            bins[2*d['idx']+b].append([d['st'],d['lt'],d['mv'],d['wear'],d['burn'],d['upper_m']])
        if min(map(len,bins))<8:continue
        row=[r.age,r.female,np.log(r.gap)]
        marks=[]
        for days in bins:
            st,lt,mv,total,mild,hard=np.array(days).T
            row.extend([np.log(v+1).mean() for v in (st,lt,mv)])
            row.extend([np.percentile(np.log(st+1),75),total.mean(),len(days)])
            marks.extend([np.percentile(np.log(v+1),75) for v in (mild+hard,mild,hard)])
        out.append(row+[r.h0,r.h1]+marks)
    mat=np.array(out)
    z=mat[:,29:].reshape(-1,4,3)
    return mat[:,:27],mat[:,28]-mat[:,27],mat[:,27],z
def partial(x,y,v):
    m=np.linalg.inv(np.cov(np.column_stack([x,y,v]).T))
    return [-m[-2,-1]/np.sqrt(m[-2,-2]*m[-1,-1]),-m[-2,-1]/m[-2,-2]]
def audit(p,dev):
    x,y,h,z=rebuild(p)
    if len(y)//25*25!=dev['n']:raise ValueError('counts')
    n=z[:,2]-z[:,0]
    f=z[:,3]-z[:,1]
    folds=np.random.default_rng(1616).permutation(len(y))%5
    for j,key in enumerate(['P10','P11','P12']):
        a=dev['results'][key]
        cur=n[:,j]
        prior=f[:,j]
        ctx=np.column_stack([x,h,z[:,0,j]])
        errors=[]
        for design in [ctx,np.column_stack([ctx,cur])]:
            v=np.zeros(len(y))
            for i in range(5):
                k=folds!=i
                v[~k]=LinearRegression().fit(design[k],y[k]).predict(design[~k])
            errors.append(np.mean((y-v)**2))
        gain=(errors[0]-errors[1])/y.var()
        calc=partial(x,y,cur)+partial(np.column_stack([x,prior]),y,cur)+[partial(x,y,prior)[0],gain]
        if not np.allclose(calc,a['near'][:2]+a['conditional'][:2]+[a['far'],a['gain']],atol=1e-7,rtol=0):
            raise ValueError('reproduction')
    markers=np.column_stack([n,f])
    c=np.corrcoef((markers-LinearRegression().fit(x,markers).predict(x)).T)
    r=c[:3,:3]
    return dict(parity=True,near_pairs=r[np.triu_indices(3,1)].round(6).tolist(),
        near_far=np.diag(c[:3,3:]).round(6).tolist(),
        participation=round(float(np.trace(r)**2/np.trace(r@r)),6))
if __name__=='__main__':
    os.umask(0o077)
    t=time.monotonic()
    f=ROOT/'dev.csv'
    g=ROOT/'dev.json'
    if sha(g)!=DEV or sha(f)!=json.loads((ROOT/'qc.json').read_text())['dev']:raise ValueError('receipt')
    p=pd.read_csv(f)
    if not p.pid.is_unique or not p.pid.mod(10).lt(7).all():raise ValueError('partition')
    obj=audit(p,json.loads(g.read_text()))
    s=json.dumps(dict(obj,elapsed=round(time.monotonic()-t,3)),allow_nan=False,separators=(',',':'))
    dest=ROOT/'audit.json'
    dest.open('x').write(s)
    print(s)
    print('D16_END',sha(dest))
