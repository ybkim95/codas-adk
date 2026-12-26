"""D24 behavioral response, matched phases, group vs participant reproducibility."""
import os,time,json,hashlib
from pathlib import Path
from statistics import NormalDist
import numpy as np
if __package__:from . import d24_support as a
else:import d24_support as a
SUPPORT='cdf6b78324bbb57d972e0e1f596e6cc610f18e257d92bbd172409780db08bb0b'
KEYS=('G','V','P10')
CRIT=NormalDist().inv_cdf(.9975)
def deficit(v):
    return .5*(v[...,0]+v[...,2])-v[...,1]
def ci(v):
    if len(v)<50 or not np.isfinite(v).all():raise ValueError('support')
    m=np.mean(v);h=CRIT*np.std(v,ddof=1)/np.sqrt(len(v))
    return [float(m),float(m-h),float(m+h)]
def corr(x,y,c):
    v=np.c_[x,y]
    if not np.isfinite(np.c_[v,c]).all():raise ValueError('input')
    z=v-c@np.linalg.lstsq(c,v,rcond=None)[0]
    sd=z.std(0)
    if np.min(sd)<1e-7 or np.max(np.abs(z.mean(0)))>1e-7:raise ValueError('identification')
    z=z/sd
    xy=z[:,0]*z[:,1]
    r=xy.mean()
    return r+xy-.5*r*(z*z).sum(1)
def contrast(t):
    return t[:,1,0]-t[:,0,0]-t[:,1,1]+t[:,0,1]
def group(t):
    return dict(first=round(float(t[:,0,0].mean()),6),second=ci(t[:,1,0]),
        diff=ci(t[:,1,0]-t[:,0,0]),net=ci(contrast(t)))
def assoc(p,s,c,l):
    out=[]
    for j in [0,1]:
        x=s[:,0,j];y=s[:,1,j]
        cov=c[:,0,j]
        adj=np.c_[np.ones(len(p)),p.age,p.female.fillna(0),p.female.isna(),p['prod']==207,
                  p.yr-2021,np.sin(p.mo*np.pi/6),np.cos(p.mo*np.pi/6),.5*(x[:,0]+x[:,2]),
                  cov.mean(1),deficit(cov)]
        predictor=deficit(x)
        if l is not None:
            lj=l[:,0,j]
            adj=np.c_[adj,predictor,.5*(lj[:,0]+lj[:,2])]
            predictor=deficit(lj)
        out.append(corr(predictor,deficit(y),adj))
    u,v=out
    return dict(main=ci(u),control=float(v.mean()),net=ci(u-v))
def checks(row):
    if not row['ready']:return dict(support=False)
    if row['name']=='G':
        b=row['ref']
        return dict(support=True,level=b['second'][1]>.05,diff=b['diff'][1]>.03,net=b['net'][1]>.03,
            missing=row['miss'][1]>-.10 and row['miss'][2]<.10,
            stress=all(z>=.5*b['net'][0] for z in row['stress']),raw=row['raw']>0,
            product=all(z is None or z>0 for z in row['products']))
    b=row['ref']
    return dict(support=True,level=b['main'][0]>=.15 and b['main'][1]>0,net=b['net'][1]>0,
            stress=all(r>=.5*b['main'][0] and r>v for r,v in row['stress']),raw=row['raw']>0)
def evaluate(p,x,stage,keys):
    if not keys or keys[0]!='G' or not set(keys)<=set(KEYS):raise ValueError('keys')
    z=a.masks(x)
    dev=stage=='dev'
    def full(v):return v.all((1,2,3))
    main=full(z['main'])
    def opt(idx,n):
        if idx.sum()<n:return None
        return float(contrast(deficit(np.log(x['st'][idx]+500))).mean())
    out={}
    for k in keys:
        m=full(z['sleep']) if k=='P10' else main
        strict=m&full(z['strict']);cvx=m&p.cvx.eq(1).to_numpy()
        ready=m.sum()>=((200 if dev else 100) if k=='P10' else (500 if dev else 200))
        r=dict(name=k,n=[a.band(idx.sum()) for idx in (m,strict,cvx)],
               ready=bool(ready and min(strict.sum(),cvx.sum())>=(100 if dev else 50)))
        if r['ready'] and k=='G':
            seen=np.isfinite(x['ak']).any((1,2,3))
            r.update(ref=group(deficit(np.log(x['st'][m]+500))),
                raw=float(contrast(deficit(x['st'][m])).mean()),stress=[opt(i,50) for i in (strict,cvx)],
                products=[opt(m&p['prod'].eq(j).to_numpy(),100) for j in [207,208]],
                cpt=opt(m&p.cpt.eq(1).to_numpy(),50),
                miss=ci(contrast(-deficit((~z['main'][seen]).astype(float)))))
        elif r['ready']:
            def fit(idx,raw=False):
                s=x['st'][idx]
                return assoc(p.loc[idx],s if raw else np.log(s+500),x['span'][idx],x['sl'][idx] if k=='P10' else None)
            sr=[fit(i) for i in (strict,cvx)]
            r.update(ref=fit(m),raw=fit(m,True)['main'][0],stress=[[v['main'][0],v['control']] for v in sr])
        r['checks']=checks(r)
        r['passed']=all(r['checks'].values())
        out[k]=r
    return out
def chain(parent,stage,qc,rows):
    lines=[]
    for k,r in [('support',qc),*rows.items()]:
        s=json.dumps([parent,stage,k,r],separators=(',',':'),allow_nan=False)
        lines.append(s)
        parent=hashlib.sha256(s.encode()).hexdigest()
    return ''.join(v+'\n' for v in lines)
def run(stage,keys,parent):
    os.umask(0o077)
    t=time.monotonic()
    if (a.q.digest(a.ROOT/'support.json')!=SUPPORT or
        a.q.digest(Path(a.__file__))!='25f211303aa43e51ae17d3098b89fbaff07920d8356722f38a7141b978d296a2'):raise ValueError('code')
    if stage=='dev':
        if (keys,parent)!=(KEYS,SUPPORT):raise ValueError('family')
    elif stage=='reserved':
        from d24_route import eligible
        if (keys,parent)!=eligible() or not keys:raise ValueError('ineligible')
    else:raise ValueError('stage')
    log=a.ROOT/(stage+'.jsonl')
    if log.exists() or log.with_suffix('.json').exists():raise ValueError('consumed')
    p=a.read(stage);x=a.arrays(p);qc=a.support(p,x)
    if stage=='dev' and qc!=json.loads((a.ROOT/'support.json').read_text())['qc']:raise ValueError('qc')
    out=evaluate(p,x,stage,keys) if len(p)>=50 else {}
    out=json.loads(json.dumps(out,allow_nan=False),parse_float=lambda v:round(float(v),6))
    if any(checks(r)!=r['checks'] for r in out.values()):raise ValueError('rounding')
    log.open('x').write(chain(parent,stage,qc,out))
    a.save(stage,dict(qc=qc,results=out,events=a.q.digest(log),elapsed=round(time.monotonic()-t,4)))
if __name__=='__main__':run('dev',KEYS,SUPPORT)
