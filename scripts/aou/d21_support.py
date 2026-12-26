"""No group outcome contrasts. Common pre-index denominator and placebo signal overlap."""
import os,json,time,sys,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
if __package__:
    from .d21_extract import q
    from codas.core.design_preflight import PairedPlan
    from codas.core.signal_overlap import precheck
else:
    from d21_extract import q
    from d21_plan import PairedPlan
    from d21_overlap import precheck
OUT=q.OUT/'endo21'
KEYS=('V','W','P00','R11')
def read(stage='dev'):
    if stage not in ['dev','reserved']:raise ValueError('stage')
    meta=json.loads((OUT/'qc.json').read_text())
    f=OUT/(stage+'.csv')
    if (q.digest(f)!=meta[stage] or meta['code']!='54d95754649d7be7dc65e5d4d06d71b9aa8ba77ec14b15ed38b56ea8596d27f9'
        or q.digest(q.OUT/'endo21.sql')!=meta['source'] or q.digest(Path(q.__file__))!='c6c901db09e7dd67c41a946ef3cc014d2dbff2e5b970f81dda5f2f07f2c93c41'):raise ValueError('source drift')
    p=pd.read_csv(f)
    if p.empty or p.pid.duplicated().any() or not (p.pid.mod(10).lt(7)==(stage=='dev')).all():raise ValueError('partition')
    return p
def build(p):
    p=p.copy().reset_index(drop=True)
    rows=[r for j in p.pop('days_json') for r in json.loads(j)]
    d=pd.DataFrame(rows).astype(float)
    if not np.array_equal(d.rel,np.tile(np.arange(-35,8),len(p))):raise ValueError('grid')
    d['ok']=(d['xs'].between(60,900)&d.xb.ge(d['xs'])&d.xb.le(960)&d.finish.between(60,840)
        &d.onset.between(-600,360)&(d.finish-d.onset-d.xb).abs().le(5))
    d['agree']=(d['xs']-d.sl).abs().le(2)&(d.xb-d.bed).abs().le(2)
    d['pulse']=d.coverage.between(960,1440)
    def mat(k):return d[k].to_numpy().reshape(len(p),43)
    ok=mat('ok')
    p['base_n']=ok[:,:28].sum(1)
    p['eligible']=p.female.isin([0,1])&p.near.eq(0)&p.base_n.ge(14)
    p['hist']=p.eligible & (ok[:,[7,14,21,28]].sum(1)>=3)
    p['main']=p['hist']&ok[:,35]
    p['dualcheck']=p.main&mat('agree')[:,35]
    p['strict']=p.main&mat('pulse')[:,34:36].all(1)
    p['isolated']=p.main&p.both.eq(0)
    p['activity']=np.log1p(pd.DataFrame(mat('st')[:,:28]).where(lambda a:(a>=0)&(a<=80000)).median(axis=1))
    p['activity']=p.activity.fillna(-1.)
    for k,x in zip(KEYS,['xs','finish','onset','xb']):
        v=pd.DataFrame(np.where(ok,mat(x),np.nan),columns=range(-35,8))
        p['b'+k]=v.loc[:,-35:-8].mean(axis=1)
        p['sd'+k]=v.loc[:,-35:-8].std(axis=1)
        base=v[[-7,-14,-21,-28]].mean(axis=1)
        p['m'+k]=v[0]-base
        p['pl'+k]=v[-7]-v[[-14,-21,-28]].mean(axis=1)
        neg=v[[-9,-16,-23,-30]]
        p['ng'+k]=(v[-2]-neg.mean(axis=1)).where(neg.count(axis=1)>=3)
        p['late'+k]=v[7]-base
    for tag in ['pl','ng','late']:p[tag]=p.main&p[tag+'V'].notna()
    return p
def counts(p,mask):
    return [int((mask&p.colon.eq(c)).sum()) for c in [1,0]]
def qc(p,stage='dev'):
    minarm=100 if stage=='dev' else 60
    n={k:counts(p,p[k]) for k in ['hist','main','pl','ng','late','dualcheck','strict','isolated']}
    if min(n['hist'])<minarm:return dict(ready=False,reason='history')
    a,b=n['main']
    if min(a,b)<minarm or any(min(n[k])<60 for k in list(n)[2:]):return dict(ready=False,reason='paired_or_controls',support={k:[v//25*25 if v>=50 else None for v in x] for k,x in n.items()})
    z=p.loc[p.pl]
    y=z[['pl'+k for k in KEYS]].to_numpy()
    ov=precheck(list(KEYS),y,z[['age','female','yr','activity','base_n']])
    plan=PairedPlan(a*b//(a+b),110.,0.,40.,8).assess()
    return dict(ready=bool(plan['adequate_for_primary'] or stage=='reserved'),
        support={k:[v//25*25 for v in x] for k,x in n.items()},
        overlap=ov,sd=np.round(y.std(0,ddof=1),1).tolist(),needed=plan['n_required'],
        powered=plan['adequate_for_primary'],agreement90=all(i>=.9*j for i,j in zip(n['dualcheck'],n['main'])))
def save(name,x):
    f=OUT/(name+'.json')
    s=json.dumps(x,separators=(',',':'),allow_nan=False)
    f.open('x').write(s)
    print(s)
    print('D21_END',q.digest(f))
if __name__=='__main__':
    os.umask(0o077)
    start=time.monotonic()
    x=qc(build(read()))
    save('support',dict(x,elapsed=round(time.monotonic()-start,4)))
