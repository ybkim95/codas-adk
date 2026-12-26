"""Repeated CBC preflight with activity and validity masks only."""
import time,json,os,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
if __package__:
    from . import d23_extract as q
    from codas.core.design_preflight import PairedPlan
    from codas.core.signal_overlap import precheck
else:
    import d23_extract as q
    from d23_plan import PairedPlan
    from d23_overlap import precheck
ROOT=q.OUT/'cbc23'
SPECS={'V':'signed_steps'}
for i,n in enumerate([7,3]):
    for j,k in enumerate(['steps','light','mv']):SPECS[f'P{i}{j}']=f'{k}_deficit_{n}_mean'
def read(stage,part):
    if stage not in ('dev','reserved') or part not in ('x','y'):raise ValueError('scope')
    meta=json.loads((ROOT/'qc.json').read_text())
    f=ROOT/(stage+part+'.csv')
    if (q.digest(f)!=meta[stage+part] or q.digest(ROOT.parent/'cbc23.sql')!=meta['source'] or
        meta['code']!=q.digest(Path(q.__file__)) or meta['code']!='d1bb36fa642b0586babc2807633e142fefb03d5b76f428ae9429ec8ad5561505'):
        raise ValueError('provenance')
    p=pd.read_csv(f)
    if (p.empty or p.pid.dtype.kind!='i' or not (p.pid.mod(10).lt(7)==(stage=='dev')).all()
        or p.groupby('pid').t.diff().lt(36).any()):raise ValueError('sequence')
    return p
def array(values):
    a=np.full((len(values),35,4),np.nan)
    for i,raw in enumerate(values):
        rows=json.loads(raw)
        days=[r['lagday'] for r in rows]
        if not days or max(days)>35 or min(days)<1 or len(set(days))!=len(days):raise ValueError('day')
        for r in rows:
            if set(r)!=set(['lagday','st','light','mv','span']):raise ValueError('fields')
            a[i,r['lagday']-1]=[r[k] for k in ['st','light','mv','span']]
    return a.reshape(len(a),5,7,4)
def measurements(a,strict=False):
    s,l,m,h=np.moveaxis(a,3,0)
    ok=(s>=int(strict)*100)&(s<=60000)&(l>=0)&(m>=0)&(l+m<=1440)&(h>=960+240*int(strict))&(h<=1440)
    mask=ok[:,0]&ok[:,1]&(ok[:,2:].sum(1)>=2)
    keep=(mask.sum(1)>=4)&(mask[:,:3].sum(1)>=2)
    a=a[keep];ok=ok[keep];mask=mask[keep]
    trans=np.where(ok[:,:,:,None],a,0).copy()
    trans[:,:,:,:3]=np.log(trans[:,:,:,:3]+[500,15,5])
    base=trans[:,2:].sum(1)/np.maximum(1,ok[:,2:].sum(1))[:,:,None]
    def avg(x,n=7):
        return np.where(mask[:,:n],x[:,:n],0).sum(1)/mask[:,:n].sum(1)
    f={'pairs':mask.sum(1),'pairs3':mask[:,:3].sum(1)}
    for j in range(4):
        f['b'+str(j)]=avg(base[:,:,j])
    for w,pre in enumerate(['a','d']):
        f[pre+'cov']=avg(trans[:,w,:,3])
        f[pre+'V']=avg(base[:,:,0]-trans[:,w,:,0])
        for i,n in enumerate([7,3]):
            for j in range(3):
                f[f'{pre}P{i}{j}']=avg(np.maximum(0,base[:,:,j]-trans[:,w,:,j]),n)
    return keep,pd.DataFrame(f)
def cohorts(p):
    a=array(p.days_json)
    def build(strict):
        keep,x=measurements(a,strict)
        return pd.concat([p.loc[keep].drop(columns=['days_json']).reset_index(drop=True),x],axis=1)
    main,strict=build(False),build(True)
    def repeated(z):
        z=z.loc[z.valid.eq(1)]
        return z.loc[z.groupby('pid').pid.transform('size')>=2].copy()
    return main,dict(main=repeated(main),strict=repeated(strict),
        routine=repeated(main.loc[(main.acute+main.prior+main.steroid)==0]),
        control=repeated(main.loc[main.control==1]),
        timed=repeated(main.loc[(main.slot!=0)&(main.exact==1)]))
def centered(d,cols):
    x=d[cols]
    return (x-x.groupby(d.pid).transform('mean')).to_numpy()
def design(d):
    basic=d[['pairs','pairs3','acov','dcov','b0','b1','b2','b3','yr','acute','prior','steroid']].astype(float).copy()
    for k in [1,2,3]:basic['slot'+str(k)]=(d.slot==k).astype(float)
    basic['sin']=np.sin(d.mo*np.pi/6)
    basic['cos']=np.cos(d.mo*np.pi/6)
    basic['time']=d.t/365.25
    return (basic-basic.groupby(d.pid).transform('mean')).to_numpy()
def qc(p,stage,main,z):
    def band(n):return int(n)//25*25 if n>=50 else None
    d=z['main']
    counts={k:band(v.pid.nunique()) for k,v in z.items()}
    flow=[band(len(t)) for t in [p,p[p.units.ne('other')],p[p.valid==1],main,d]]
    n=d.pid.nunique()
    need=PairedPlan(max(int(n),1),1.,0.,.12,21).assess()
    ready=(n>=(550 if stage=='dev' else 200) and min(z[k].pid.nunique() for k in ['strict','routine','control'])>=(250 if stage=='dev' else 100))
    out=dict(ready=bool(ready),flow=flow,people=counts,nneed=need['n_required'],powered=need['adequate_for_primary'])
    if not ready:return out
    cols=['a'+k for k in SPECS]
    ov=precheck(list(SPECS),centered(d,cols),design(d))
    out['overlap']=ov
    return out
def save(k,r):
    f=ROOT/(k+'.json')
    s=json.dumps(r,separators=(',',':'),allow_nan=False)
    f.open('x').write(s)
    print(s)
    print('D23_END',q.digest(f))
if __name__=='__main__':
    os.umask(0o077)
    t=time.monotonic()
    p=read('dev','x')
    save('support',dict(qc(p,'dev',*cohorts(p)),elapsed=round(time.monotonic()-t,4)))
