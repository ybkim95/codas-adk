"""D11 support and baseline dispersion only. No post-index signal contrasts."""
from pathlib import Path
import hashlib,json,os,time
import numpy as np
import pandas as pd
ROOT=Path.home()/'codas_v104_31c5d5ef'/'discovery_d02'/'rx11'
OFFSETS=(-77,-35,7)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def band(n):return int(n)//25*25 if n>=50 else None
def read(raw):
    a=np.full((3,28,3),np.nan)
    seen=set()
    for r in json.loads(raw):
        k=r['rel']
        if k is None:continue
        if k in seen:raise ValueError('duplicate day')
        seen.add(k)
        i,= [j for j,x in enumerate(OFFSETS) if 0<=k-x<28]
        if r['copies']!=1 or r['dup']!=1 or r['nz']!=4:continue
        st,w,h=r['st'],r['wear'],r['hi']
        if 100<=st<=45000 and 900<=w<=1440 and 0<=h<=w:
            a[i,k-OFFSETS[i]]=[np.log1p(st),np.log1p(h),w]
    return a
def inputs(file='dev'):
    if file!='dev':raise ValueError('development only')
    f=ROOT/'dev.csv'
    q=json.loads((ROOT/'qc.json').read_text())
    if sha(f)!=q['dev'] or sha(ROOT.parent/'rx11.sql')!=q['source']:raise ValueError('receipt')
    p=pd.read_csv(f)
    if not p.pid.is_unique or not p.pid.mod(10).lt(7).all() or set(p.arm)!={0,1}:raise ValueError('people')
    return p,np.stack([read(x) for x in p.days_json])
def masks(p,a):
    n=np.isfinite(a[:,:,:,0]).sum(2)
    st=np.nansum(a[:,:,:,0],axis=2)/np.maximum(n,1)
    ok=(n>=14).all(1)
    return dict(main=ok,strict=((a[:,:,:,2]>=1200).sum(2)>=14).all(1),
        stable=ok&(abs(st[:,2]-st[:,1])<=.15),
        clean=ok&(p.history.eq(1)&p.acute.eq(0)&p.mixed.eq(0)).to_numpy())
def audit(p,a):
    m=masks(p,a)
    out={}
    for k in (1,0):
        g=p.arm.to_numpy()==k
        if min(g.sum(),(g&m['main']).sum(),(g&~m['main']).sum())<50: return {'support':False}
        valid=np.isfinite(a[g,:,:,0])
        availability=valid.mean((0,2))
        b=a[g&m['main'],:2,:,:2]
        x=np.nanmean(b[:,:,:,1]-b[:,:,:,0],axis=2)
        y=b[:,:,:,1]
        enough=min((y>0).any((1,2)).sum(),(y==0).any((1,2)).sum())>=50
        sizes={t:band((g&v).sum()) if t=='main' or (g&m['main']&~v).sum()>=50 else None for t,v in m.items()}
        out[str(k)]=dict(anchor=band(g.sum()),n=sizes,stress_ready=bool(all((g&v).sum()>=50 for v in m.values())),availability=availability.round(5).tolist(),
            positive=round(float((y>0).sum()/np.isfinite(y).sum()),5) if enough else None,
            sd=round(float(np.std(x[:,1]-x[:,0],ddof=1)),5))
    return out
if __name__=='__main__':
    os.umask(0o077)
    start=time.monotonic()
    d=audit(*inputs())
    d['elapsed']=round(time.monotonic()-start,3)
    txt=json.dumps(d,separators=(',',':'),allow_nan=False)
    f=ROOT/'feasibility.json'
    with f.open('x') as fp:fp.write(txt)
    print(txt)
    print('D11_QC_END',sha(f))
