"""D13 design audit. Outcome summaries are limited to recording and pre-period SD."""
import json,hashlib,time,os
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path.home()/'codas_v104_31c5d5ef'/'discovery_d02'/'stay13'
PERIODS=(-63,-35,1,29)
VARS=['st','light','mv','active']
PROBES=['main','strict','thousand','all_steps','no_later','first_only']
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def band(n):return int(n)//25*25 if n>=50 else None
def rnd(x):return round(float(x),6)
def parse(raw):
    a=np.full((4,7,5),np.nan)
    seen=set()
    for r in json.loads(raw):
        k=r['rel']
        if k is None:continue
        if k in seen:raise ValueError('duplicate')
        seen.add(k)
        i,=[i for i,t in enumerate(PERIODS) if 0<=k-t<7]
        if r['copies']!=1 or r['nz']!=4 or r['dup']!=1:continue
        st,lt,mv,w=[r[t] for t in ('st','lt','mv','wear')]
        if None in (st,lt,mv,w):continue
        if 0<=st<=45000 and lt>=0 and mv>=0 and lt+mv<=1440 and 900<=w<=1440:
            a[i,k-PERIODS[i]]=[st,lt,mv,lt+mv,w]
    return a
def load(stage):
    if stage not in ('dev','reserved'):raise ValueError('stage')
    f=ROOT/(stage+'.csv')
    meta=json.loads((ROOT/'qc.json').read_text())
    if sha(f)!=meta[stage] or sha(ROOT.parent/'stay13.sql')!=meta['source']:raise ValueError('integrity')
    p=pd.read_csv(f)
    if (not p.pid.is_unique or not (p.pid.mod(10).lt(7)==(stage=='dev')).all()
        or not p.duration.between(1,30).all() or not p.again.isin([0,1]).all()):raise ValueError('cohort')
    return np.stack([parse(raw) for raw in p.days_json]),p.again.to_numpy()
def masks(a,again,probe):
    use=(a[...,0]>=dict(thousand=1000,all_steps=0).get(probe,100))&(a[...,4]>=(1200 if probe=='strict' else 900))
    keep=(use.sum(2)[:,:3 if probe=='first_only' else 4]>=4).all(1)
    if probe=='no_later':keep&=again==0
    return use,keep
def values(a,use):
    sums=np.where(use[...,None],np.log1p(a[...,:4]),0).sum(2)
    return sums/np.maximum(1,use.sum(2)[...,None])
def safe_ratio(yes,total):
    if min(yes,total-yes)<50:return None
    return rnd(yes/total)
def audit(a,again):
    u,k=masks(a,again,'main')
    prev=(u[:,:2].sum(2)>=4).all(1)
    if min(k.sum(),len(k)-k.sum(),prev.sum()-k.sum(),len(k)-prev.sum())<50:return dict(support=False)
    probe={}
    for t in PROBES[1:]:
        sel=masks(a,again,t)[1]
        probe[t]=band(sel.sum()) if min((k^sel).sum(),len(k)-sel.sum())>=50 else None
    z=values(a[k,:2],u[k,:2])
    positive={}
    for j,v in enumerate(VARS):
        obs=a[k,:2,:,j][u[k,:2]]
        positive[v]=bool((obs>0).mean()>=.15)
    sd={}
    for name,ix,iy in [('R',0,None),('L',*OPERANDS)]:
        if ix is None:continue
        diff=z[:,:,ix]-(0 if iy is None else z[:,:,iy])
        sd[name]=rnd(np.diff(diff,axis=1).std(ddof=1))
    low=(a[...,0]<100).any((1,2))
    return dict(anchors=band(len(k)),pre=band(prev.sum()),main=band(k.sum()),retained=safe_ratio(k.sum(),prev.sum()),
        available=[rnd(x) for x in u.mean((0,2))],low_day_people=safe_ratio(low.sum(),len(k)),probe=probe,
        stress_min75=bool(all(masks(a,again,t)[1].sum()>=75 for t in PROBES)),
        stress_min50=bool(all(masks(a,again,t)[1].sum()>=50 for t in PROBES)),positive=positive,sd=sd)
def emit(data,path):
    s=json.dumps(data,separators=(',',':'),allow_nan=False)
    with path.open('x') as fp:fp.write(s)
    print(s)
    print('D13_END',sha(path))
OPERANDS=(2,1)
if __name__=='__main__':
    os.umask(0o077)
    t=time.monotonic()
    result=audit(*load('dev'))
    emit(dict(result,elapsed=round(time.monotonic()-t,3)),ROOT/'support.json')
