"""D20. Existing verified 104a bundle, no lab values. Coverage uses masks, not pulse contrasts."""
import os,json,csv,time
from pathlib import Path
import numpy as np
import pandas as pd
if __package__:from . import d19_support as s,d10 as g
else:import d19_support as s,d10b as g
OUT=s.ROOT.parent/'d20'
SPECS={'V':(80,119,False,'day'),'P10':(60,79,True,'day'),'P11':(90,109,True,'night'),'P12':(100,119,False,'day')}
COLS='age female ehr_visits bmi_cov glucose_lowering_use beta_blocker_use antihypertensive_use statin_use'.split()
ALT=s.D//7%2==0
def verify():
    for mod,h in [(s,'c3eade65296bfadd423e4ccab0999e0b23a97ed38a71b570370442bb64f2a1a0'),
         (g,'14d5a76a7c424c85bb968c1df66a26c6194fa74224ec71c56e431f98ff65c800')]:
        if s.sha(Path(mod.__file__))!=h:raise ValueError('source')
def read(stage):
    verify()
    sig,ix,totals=s.read(stage)
    ids=np.load(s.ROOT/'keys.npz')['ids']
    f=s.ROOT/'v7_hba1c.timeline.csv'
    if s.sha(f)!=json.loads((s.ROOT/'verified_manifest.json').read_text())[f.name]:raise ValueError('timeline')
    keys=pd.read_csv(f,usecols=g.KEY)
    dev,_=g.select(keys,ids)
    if not np.array_equal(dev,np.random.default_rng(105401).permutation(len(ids))[:int(.7*len(ids))]):raise ValueError('key order')
    chosen=set(map(int,ids[ix]))
    values={}
    # Only parse the selected split's locked baseline covariates, never any lab values.
    with f.open() as fp:
        for row in csv.DictReader(fp):
            i=int(row['person_index'])
            if i not in chosen or row['days_from_start']!=row['locked_day']:continue
            if i in values:raise ValueError('duplicate')
            values[i]=[float(row[k] or 'nan') for k in COLS]
    if set(values)!=chosen:raise ValueError('covariates')
    p=pd.DataFrame([values[i] for i in ids[ix]],columns=COLS)
    if (not p[COLS[4:]].isin([0.,1.]).all().all() or not p.ehr_visits.ge(0).all()
        or (p.beta_blocker_use>p.antihypertensive_use).any()):raise ValueError('class mapping')
    ok=(p.age.between(18,88)&p.female.isin([0,1])&p.antihypertensive_use.eq(1)).to_numpy()
    return sig,ix[ok],totals[ok],p.loc[ok].reset_index(drop=True)
def prepare(h,steps,total):
    _,_,_,night,whole=s.prepare(h,steps,total)
    joint=(h!=255)&(steps!=255)
    day=joint[:,360:1320]
    coverage=day.reshape(112,4,240).sum(2).min(1)>=180
    whole&=coverage
    strict=whole&(joint.sum(1)>=1200)
    dawn=night.reshape(112,2,120).sum(2).min(1)>=60
    v=steps[:,360:1320]
    quiet=day&(v<=5)
    flags=dict(day=quiet.sum(1)>=120,night=dawn)
    valid=day.copy()
    for t in [-20,-1,1,20]:valid&=joint[:,360+t:1320+t]
    flank=(steps[:,359:1319]>=40)&(steps[:,361:1321]>=40)
    return whole,strict,quiet,night,v,valid,flank,flags
def mask(z,key):
    whole,strict,_,_,v,valid,flank,flags=z
    lo,hi,sustained,ref=SPECS[key]
    active=valid&(v>=lo)&(v<=hi)
    if sustained:active&=flank
    u=whole&flags[ref]&(active.sum(1)>=3)
    return active,u,u&strict
def enough(u):
    return (u.sum(-1)>=14)&(u[...,ALT].sum(-1)>=4)&(u[...,~ALT].sum(-1)>=4)
def count(p,w):
    b=p.beta_blocker_use.to_numpy()==1
    return [int((w&k).sum()) for k in (b,~b)]
def qc(p,cache,stage,keys):
    first=count(p,np.ones(len(p),bool))
    out=dict(base=list(map(s.band,first)),support={})
    for key in keys:
        a=np.array([r[key] for r in cache])
        c,d=[count(p,enough(a[:,i])) for i in (0,1)]
        def sub(x,prev):return [s.band(u) if v-u>=50 else None for u,v in zip(x,prev)]
        main=sub(c,first)
        stress=[s.band(z) if v-z>=50 and u-z>=50 else None for z,u,v in zip(d,c,first)]
        out['support'][key]=dict(main=main,strict=stress,ready=bool(min(c)>=(80 if stage=='dev' else 50) and min(d)>=50))
    return out
def build(stage,keys):
    sig,ix,tot,p=read(stage)
    cache=[]
    for i,t in zip(ix,tot):
        z=prepare(*sig[i],t)
        cache.append({k:np.stack(mask(z,k)[1:]) for k in keys})
    return qc(p,cache,stage,keys)
def emit(o,name):
    OUT.mkdir(mode=0o700,exist_ok=True)
    f=OUT/(name+'.json')
    txt=json.dumps(o,separators=(',',':'),allow_nan=False)
    f.open('x').write(txt)
    print(txt)
    print('D20_END',s.sha(f))
if __name__=='__main__':
    os.umask(0o077)
    t=time.monotonic()
    emit(dict(build('dev',SPECS),elapsed=round(time.monotonic()-t,3)),'support')
