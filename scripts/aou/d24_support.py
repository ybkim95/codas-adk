"""Pair support only. No response estimates."""
import json,os,time
from pathlib import Path
import numpy as np
import pandas as pd
if __package__:from . import d24_extract as q
else:import d24_extract as q
ROOT=q.OUT/'events24'
CODE='f98e9b7af1f314fbb6b50f748fedac95b0ce951daa12014f08c910b1656965b3'
COLS='ak st light mv hk span sk sl bed'.split()
def read(stage):
    if stage not in ('dev','reserved'):raise ValueError('stage')
    meta=json.loads((ROOT/'qc.json').read_text())
    f=ROOT/(stage+'.csv')
    if (q.digest(f)!=meta[stage] or meta['code']!=CODE or CODE!=q.digest(Path(q.__file__))
        or meta['source']!=q.digest(q.OUT/'events24.sql')):raise ValueError('source')
    p=pd.read_csv(f)
    if len(p) and (not (p.pid.mod(10).lt(7)==(stage=='dev')).all() or p.pid.duplicated().any()
        or not p['prod'].map({207:28,208:21}).eq(p.gap).all()):raise ValueError('partition')
    return p
def arrays(p):
    slots=[(ep,r) for ep in (0,1) for r in [-6,1,8,-3,4,11]]
    a=np.full((len(p),12,len(COLS)),np.nan)
    for i,j in enumerate(p.days_json):
        rows=json.loads(j)
        if len(rows)!=12 or {(r['ep'],r['rel']) for r in rows}!=set(slots):raise ValueError('order')
        for r in rows:
            if set(r)!=set(['ep','rel',*COLS]):raise ValueError('schema')
            a[i,slots.index((r['ep'],r['rel']))]=[r[c] for c in COLS]
    return dict(zip(COLS,a.reshape(len(p),2,2,3,-1).transpose(4,0,1,2,3))) if len(p) else {}
def masks(a):
    st,h=a['st'],a['span']
    ok=(a['ak']==1)&(st>=0)&(st<=60000)&(a['hk']==1)&(h>=960)&(h<=1440)
    strict=ok&(st>=100)&(h>=1200)
    act=ok&(a['light']>=0)&(a['mv']>=0)&(a['light']+a['mv']<=1440)
    sleep=ok&(a['sk']==1)&(a['sl']>=180)&(a['sl']<=960)&(a['bed']>=a['sl'])&(a['bed']<=1200)
    return dict(main=ok,strict=strict,activity=act,sleep=sleep,all=sleep&act)
def band(n):return int(n)//25*25 if n>=50 else None
def support(p,a):
    if len(p)<50:return dict(group=False,individual=False)
    z=masks(a)
    def pair(v):return v[:,:,0,:].all((1,2))
    def full(v):return v.all((1,2,3))
    m=z['main']
    n=full(m)
    return dict(group=bool(pair(m).sum()>=250),individual=bool(n.sum()>=500),
        count=band(len(p)),activity_any=band(np.isfinite(a['ak']).any((1,2,3)).sum()),
        paired={k:[band(pair(v).sum()),band(full(v).sum())] for k,v in z.items()},
        subsets=[band((n&m).sum()) for m in [p.cpt.eq(1),p.cvx.eq(1),p['prod'].eq(207),p['prod'].eq(208)]],
        errors=[band(v.sum()) for v in [a['ak']>1,a['hk']>1,a['sk']>1]],
        days=[band(v.sum()) for v in [np.isfinite(a['ak']),np.isfinite(a['hk']),np.isfinite(a['sk']),m]])
def save(name,r):
    f=ROOT/(name+'.json')
    s=json.dumps(r,allow_nan=False,separators=(',',':'))
    f.open('x').write(s)
    print(s)
    print('D24_END',q.digest(f))
if __name__=='__main__':
    os.umask(0o077)
    start=time.monotonic()
    p=read('dev')
    save('support',dict(qc=support(p,arrays(p)),elapsed=round(time.monotonic()-start,4)))
