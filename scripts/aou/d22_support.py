"""Development counts only. No zone-duration contrasts."""
import os,json,time
from pathlib import Path
import numpy as np
import pandas as pd
if __package__:from . import d22 as q
else:import d22 as q
OUT=q.OUT/'zones22'
SOURCE='ce5125084d0237c072e12cdd92cabc0b2a9491104f4f2582913e7bc4adf29b40'
def read(stage):
    if stage not in ('dev','reserved'):raise ValueError('partition')
    f=OUT/(stage+'.csv')
    m=json.loads((OUT/'qc.json').read_text())
    if m['code']!=SOURCE or q.digest(Path(q.__file__))!=SOURCE or q.digest(q.OUT/'zones22.sql')!=m['source'] or q.digest(f)!=m[stage]:
        raise ValueError('source')
    p=pd.read_csv(f)
    if p.empty or not p.pid.is_unique or not (p.pid.mod(10).lt(7)==(stage=='dev')).all():raise ValueError('partition')
    return p
def panel(p):
    m=len(p)
    fields='rel df dc dp gf gc gp span burn cardio peak st lt mv'.split()
    a=np.full((m,84,len(fields)-1),np.nan)
    for i,s in enumerate(p.days_json):
        rows=json.loads(s)
        ix=[r['rel']+42 for r in rows]
        if not (ix==sorted(set(ix)) and min(ix)>=0 and max(ix)<=83 and 41 in ix and 42 in ix and all(set(r)==set(fields) for r in rows)):
            raise ValueError('day grid')
        a[i,ix,:]=[[r[k] for k in fields[1:]] for r in rows]
    if not ((a[:,41,:3]==0).all() and np.isin(a[:,42,:3],[0,1]).all() and (a[:,42,:3].sum(1)>0).all()):
        raise ValueError('event')
    return a
def masks(a):
    transition=a[:,42,:3]
    pre=a[:,:,:3].copy()
    pre[:,42:,:]-=transition[:,None,:]
    goodgap=np.isin(a[:,:,3:6],[0,1]).all(2)
    consistent=(a[:,:,3:6]==a[:,41:42,3:6]).all(2)
    good=goodgap&consistent&(pre==0).all(2)
    span,b,c,p,s,l,m=np.moveaxis(a[:,:,6:],2,0)
    present=np.isfinite(span)
    stable=np.all(~present|good,axis=1)
    ok=good&(span>=960)&(span<=1440)&(s>=0)&(s<=60000)&(l>=0)&(m>=0)&(l+m<=1440)
    def pairs(x):
        # six blocks of 14, same relative seven-day phase within each pair
        return x.reshape(len(x),6,14)
    blocks=pairs(ok)
    main=blocks[:,2]&blocks[:,3]
    near=blocks[:,0]&blocks[:,1]
    late=blocks[:,4]&blocks[:,5]
    use=stable&(main.sum(1)>=8)&(near.sum(1)>=8)&(late.sum(1)>=8)
    full=pairs(ok&(span>=1200)&(s>=100))
    strict=full[:,2]&full[:,3]
    st=pairs(s)
    tight=main&(np.abs(st[:,2]-st[:,3])<=1500)
    return dict(stable=stable,main=main,near=near,late=late,use=use,strict=strict,tight=tight)
def qc(a,stage):
    u=masks(a)
    arm=a[:,42,0]==1
    def counts(mask):return [int((mask&t).sum()) for t in [arm,~arm]]
    flow=dict(anchors=counts(np.ones(len(arm),bool)),stable=counts(u['stable']),main=counts(u['use']),
        strict=counts(u['use']&(u['strict'].sum(1)>=6)),tight=counts(u['use']&(u['tight'].sum(1)>=3)))
    for k in [1,2]:flow['other'+str(k)]=counts(u['use']&(a[:,42,k]==1))
    ready=min(flow['main'])>=(300 if stage=='dev' else 125) and min(flow['strict']+flow['tight'])>=(100 if stage=='dev' else 60)
    return dict(ready=ready,flow={k:[v//25*25 if v>=50 else None for v in x] for k,x in flow.items() if not k.startswith('other')},
        upper_support=[min(counts(u['use']&(a[:,42,k]==v)))>=75 for k in [1,2] for v in [0,1]])
def save(name,r):
    f=OUT/(name+'.json')
    s=json.dumps(r,separators=(',',':'),allow_nan=False)
    f.open('x').write(s)
    print(s)
    print('D22_END',q.digest(f))
if __name__=='__main__':
    os.umask(0o077)
    start=time.monotonic()
    save('support',dict(qc(panel(read('dev')),'dev'),elapsed=round(time.monotonic()-start,4)))
