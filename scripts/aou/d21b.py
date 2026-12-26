"""D21b. No duration effects. Signed paired observation-failure contrasts."""
import os,time,hashlib,json
from pathlib import Path
import numpy as np
from statistics import NormalDist
if __package__:from . import d21_support as a
else:import d21_support as a
SUPPORT='28befe31ee3fbd91fea514bf0113b972a764c6d46815f8dc545a45905ec4d8be'
KEYS=('V','high','both')
CHECKS=('main','prior','placebos','robust')
def file_sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def construct(p):
    p=p.loc[p.colon.eq(1)&p.near.eq(0)&p.female.isin([0,1])].reset_index(drop=True)
    if p.empty:raise ValueError('cohort')
    d=a.pd.DataFrame(r for j in p.days_json for r in json.loads(j)).astype(float)
    if not np.array_equal(d.rel,np.tile(np.arange(-35,8),len(p))):raise ValueError('calendar')
    def mat(v):return v.to_numpy().reshape(len(p),43)
    miss=mat(d['xs'].isna())
    alt=mat(d.sl.isna())
    coverage=mat(d.coverage.between(960,1440))
    high=coverage&np.roll(coverage,1,axis=1)
    high[:,0]=False
    hist=(~miss[:,:21]).sum(1)
    use=hist>=12
    valid=mat(d['xs'].between(60,900)&d.xb.ge(d['xs'])&d.xb.le(960)&d.finish.between(60,840)
        &d.onset.between(-600,360)&(d.finish-d.onset-d.xb).abs().le(5))
    data=dict(V=miss,high=miss&high,both=miss&alt,quality=~valid&~miss,low=~high)
    return {k:v[use].astype(float)*100 for k,v in data.items()},(hist[use]>=18,p.both.eq(0).to_numpy()[use])
def plan(masks,stage):
    n=len(masks[0])
    need=a.PairedPlan(max(n,1),.55,0.,.20,8).assess()
    small=a.PairedPlan(max(n,1),.55,0.,.10,8).assess()
    ok=n>=(250 if stage=='dev' else 100) and min(map(sum,masks))>=(100 if stage=='dev' else 60)
    return dict(ready=bool(ok),n25=n//25*25 if n>=50 else None,n20=need['n_required'],n10=small['n_required'])
def paired(v,t):
    if t not in [0,-3,-1]:raise ValueError('phase')
    i=35+t
    return v[:,i]-(v[:,i-7]+v[:,i+7])/2
def interval(y,alpha=.05/8):
    m=float(y.mean())
    h=float(y.std(ddof=1)/np.sqrt(len(y)))*NormalDist().inv_cdf(1-alpha/2)
    return [round(x,5) for x in [m,m-h,m+h]]
def checks(row):
    cut=10 if row['name']=='V' else 5
    effect=row['main'][0]
    return dict(main=effect>=cut and row['main'][1]>0,prior=row['prior'][0]>=cut and row['prior'][1]>0,
        placebos=all(abs(v[0])<effect/2 for v in row['placebos']),
        robust=min(row['sensitivity'])>=effect/2)
def analyze(k,v,masks):
    y=paired(v,0)
    neg=[interval(paired(v,t),.10) for t in [-3,-1]]
    row=dict(name=k,main=interval(y),prior=interval(v[:,35]-v[:,28]),placebos=neg,
        equivalent=all(t[1]>-5 and t[2]<5 for t in neg),sensitivity=[round(float(y[m].mean()),5) for m in masks])
    row['checks']=checks(row)
    row['passed']=all(row['checks'].values())
    return row
def chain(stage,parent,q,rows):
    entries=[]
    def record(k,status,data):
        nonlocal parent
        text=json.dumps([parent,stage,k,status,data],separators=(',',':'),allow_nan=False)
        entries.append(text)
        parent=hashlib.sha256(text.encode()).hexdigest()
    record('study','preflight',q)
    for k,r in rows.items():record(k,'passed' if r['passed'] else 'challenged',r)
    return ''.join(line+'\n' for line in entries)
def run(stage,keys,parent):
    os.umask(0o077)
    start=time.monotonic()
    if file_sha(Path(a.__file__))!='2628a9e2af6ba786579bdaed5dd98f9856a0cf96c9636f6ca3a2da0b98fa3bea' or file_sha(a.OUT/'support.json')!=SUPPORT:raise ValueError('input')
    if stage=='dev':
        if keys!=KEYS or parent!=SUPPORT:raise ValueError('design')
    elif stage=='reserved':
        from d21b_route import eligible
        if (keys,parent)!=eligible():raise ValueError('advancement')
    else:raise ValueError('stage')
    path=a.OUT/('b_'+stage+'.jsonl')
    if path.exists():raise ValueError('closed')
    data,masks=construct(a.read(stage))
    q=plan(masks,stage)
    rows={k:analyze(k,data[k],masks) for k in keys} if q['ready'] else {}
    extra={k:round(float(paired(data[k],0).mean()),5) for k in ['quality','low']} if rows and stage=='dev' else {}
    path.open('x').write(chain(stage,parent,q,rows))
    a.save('b_'+stage,dict(q=q,results=rows,extra=extra,events=file_sha(path),elapsed=round(time.monotonic()-start,4)))
if __name__=='__main__':run('dev',KEYS,SUPPORT)
