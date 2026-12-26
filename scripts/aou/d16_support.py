"""D16 within-bundle support diagnostics only. Do not export records or small counts."""
from pathlib import Path
import hashlib,json,time,os
import numpy as np
import pandas as pd
ROOT=Path.home()/'codas_v104_31c5d5ef'/'discovery_d02'/'hb16'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def band(n):return int(n)//25*25 if n>=50 else None
def parse(raw):
    a=np.full((2,2,14,6),np.nan)
    for row in json.loads(raw):
        if set(row)!={'idx','lagday','st','lt','mv','wear','burn','upper_m'}:raise ValueError('unexpected fields')
        i,j=row['idx'],row['lagday']
        s,l,m,w,b,u=[row[k] for k in ('st','lt','mv','wear','burn','upper_m')]
        if not (i in [0,1] and (1<=j<=14 or 29<=j<=42) and 100<=s<=45000 and min(l,m)>=0 and l+m<=1440
           and 900<=w<=1440 and min(b,u)>=0 and b+u<=w+.0001):raise ValueError('invalid day')
        key=(i,int(j>14),(j-1)%14)
        if not np.isnan(a[key][0]):raise ValueError('duplicate day')
        a[key]=[s,l,m,w,b,u]
    return a
def load(stage):
    if stage not in ('dev','reserved'):raise ValueError('partition')
    meta=json.loads((ROOT/'qc.json').read_text())
    f=ROOT/(stage+'.csv')
    if sha(f)!=meta[stage] or sha(ROOT.parent/'hb16.sql')!=meta['source'] or sha(Path(__file__).with_name('d16_extract.py'))!=meta['code']:
        raise ValueError('input provenance')
    p=pd.read_csv(f).sort_values('pid').reset_index(drop=True)
    if not (p.pid.is_unique and (p.pid.mod(10).lt(7)==(stage=='dev')).all() and p.checks.eq(1).all()
       and p.h0.between(40,220).all() and p.h1.dropna().between(40,220).all()
       and p.gap.isna().equals(p.h1.isna()) and p.gap.dropna().between(90,540).all() and p.age.between(18,88).all()):
        raise ValueError('invalid panel')
    a=np.stack([parse(r) for r in p.days_json])
    if np.isfinite(a[p.h1.isna(),1]).any():raise ValueError('time leakage')
    return a,p.drop(columns=['pid','days_json'])
def masks(a,p):
    cnt=(a[...,3]>=900).sum(-1)
    valid=(p.female.isin([0,1])&p.h1.notna()&p.ambiguous.eq(0)).to_numpy()
    main=valid&(cnt>=8).all((1,2))
    return dict(main=main,strict=main&((a[...,3]>=1200).sum(-1)>=8).all((1,2)),
                no_acute=main&p.acute.eq(0).to_numpy(),no_beta=main&p.beta.eq(0).to_numpy())
def signals(a):
    return np.log1p(np.stack([a[...,4]+a[...,5],a[...,4],a[...,5]],-1))
def support(a,p):
    m=masks(a,p)
    k=m['main']
    first=((a[:,0,:,:,3]>=900).sum(-1)>=8).all(1)
    paired=p.h1.notna().to_numpy()
    counts=np.array([len(p),first.sum(),(first&paired).sum(),k.sum()])
    if min(counts)<100:return dict(ready=False)
    safe=[band(x) if i==0 or counts[i-1]-x>=50 else None for i,x in enumerate(counts)]
    x=signals(a[k])
    diff=np.diff(np.nanquantile(x,.75,axis=3),axis=1)[:,0]
    cov=(a[k,...,3]>=900).mean((0,3))
    sd=diff.std(0,ddof=1)
    hb=p.loc[k,['h0','h1']].to_numpy()
    lab=bool(((np.median(hb,axis=0)>100)&(np.median(hb,axis=0)<180)).all() and np.diff(hb,axis=1).std()>1)
    ok=bool(lab and min(v.sum() for v in m.values())>=150 and sd.min()>.10 and cov.max()-cov.min()<=.10)
    return dict(flow=safe,coverage=np.round(cov,4).tolist(),minimum_stress_150=bool(min(v.sum() for v in m.values())>=150),
        sd=np.round(sd,4).tolist(),lab_range=lab,ready=ok)
def emit(obj,file):
    s=json.dumps(obj,allow_nan=False,separators=(',',':'))
    file.open('x').write(s)
    print(s)
    print('D16_END',sha(file))
if __name__=='__main__':
    t=time.monotonic()
    os.umask(0o077)
    a,p=load('dev')
    emit(dict(support(a,p),elapsed=round(time.monotonic()-t,3)),ROOT/'support.json')
