"""D08 locked event-anchored contrasts. Never display records."""
from pathlib import Path
import os,json,hashlib,time
import numpy as np
import pandas as pd
from scipy.stats import t
ROOT=Path.home()/'codas_v104_31c5d5ef'/'discovery_d02'
PANEL=ROOT/'events08'
LAGS=np.array([[1,2,3],[29,30,31],[57,58,59]])-1
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def band(n): return int(n)//25*25 if n>=50 else None
def ci(x):
    mu=np.mean(x)
    margin=np.std(x,ddof=1)*t.ppf(.9875,len(x)-1)/np.sqrt(len(x))
    if not np.isfinite(margin) or margin==0:raise ValueError('degenerate')
    return np.round([mu,mu-margin,mu+margin],6).tolist()
def parse(s):
    a=np.full((120,3),np.nan)
    seen=set()
    for row in json.loads(s):
        k=row['lagday']
        if k is None:continue
        if k in seen or not 1<=k<=120:raise ValueError('alignment')
        seen.add(k)
        if row['copies']!=1 or row['dup']!=1 or row['nz']!=4:continue
        st,z,w=row['st'],row['z'],row['wear']
        if st is None or w is None or z is None: continue
        if not 0<=st<=45000 or not 0<=z<=w:raise ValueError('range')
        if 900<=w<=1440:a[k-1]=[np.log1p(st),np.log1p(z),w]
    return a
def load(name):
    if name not in ['dev','reserved']:raise ValueError('panel')
    p=PANEL/(name+'.csv')
    qc=json.loads((PANEL/'qc.json').read_text())
    if not(sha(p)==qc[name] and sha(ROOT/'events08.sql')==qc['source'] and
        qc['code']=='da539c8ee6f857cb178ecef2f3bded1880910b77f9673fc60086428d8db9397c'):
        raise ValueError('source')
    f=pd.read_csv(p)
    if not f.nc.eq(4).all() or not (f.pid.mod(10).lt(7)==(name=='dev')).all() or f.duplicated(['pid','event_flag']).any():
        raise ValueError('partition')
    ed=f[f.event_flag==1].set_index('pid')
    op=f[f.event_flag==0].set_index('pid')
    if not op.index.isin(ed.index).all() or len(op)<100:raise ValueError('unpaired')
    days=np.stack([np.stack([parse(v) for v in g.loc[op.index,'days_json']]) for g in [ed,op]],axis=1)
    # earlier ED days in development, including those without outpatient controls
    hist=None
    if name=='dev':
        hist=np.vstack([parse(v)[66:] for v in ed.days_json])
        hist=hist[np.isfinite(hist).all(1)]
    return days,hist,len(ed)
def design(a):
    x=a[...,0]
    return np.stack([np.ones_like(x),x,x*x,a[...,2]/1440],-1)
def fit(h):
    if len(h)<1000:raise ValueError('historical support')
    b,_,rank,_=np.linalg.lstsq(design(h),h[:,1],rcond=None)
    if rank!=4 or not np.isfinite(b).all():raise ValueError('rank')
    return b
def windows(x,m):
    # x is people x visits x periods x phase. Use only phases observed for every visit-period.
    return np.where(m[:,None,None,:],x,0).sum(-1)/np.maximum(m.sum(1),1)[:,None,None]
def diffs(x):
    r=x[:,:,0]-x[:,:,1]
    y=r[:,0]-r[:,1]
    placebo=(x[:,0,1]-x[:,0,2])-(x[:,1,1]-x[:,1,2])
    return np.stack([y,r[:,0],r[:,1],placebo,y-placebo],1)
def outcome(x,s,w,available,min_n,min_s,kind):
    base=available.all((1,2))
    strict=(w>=1200).all((1,2))
    omit=base.copy()
    omit[:,0]=False
    r={}
    for key,m,required in [('main',base,2),('strict',strict,2),('skip',omit,2),('full',base,3)]:
        keep=m.sum(1)>=required
        if keep.sum()<(min_n if key=='main' else min_s):
            r[key]=[band(keep.sum())]
            if key=='main':return dict(r,passed=False)
            continue
        arr=diffs(windows(x,m))
        r[key]=[band(keep.sum()),ci(arr[keep,0])]
        if key=='main':
            for j,k in enumerate(['ed','op','placebo','net'],1): r[k]=ci(arr[keep,j])
            if kind=='L':
                z=windows(s,m)
                stable=keep&(np.abs(z[:,:,0]-z[:,:,1])<=np.log(1.25)).all(1)
                r['stable']=[band(stable.sum())]
                if stable.sum()>=min_s:r['stable'].append(ci(arr[stable,0]))
    margin=.05 if kind=='R' else .03
    stress=['strict','skip','full']+(['stable'] if kind=='L' else [])
    r['passed']=bool(r['main'][1][2]<-margin and r['net'][2]<-margin and r['ed'][2]<0
        and abs(r['placebo'][0])<abs(r['main'][1][0])/2 and all(len(r[k])==2 and r[k][1][0]<0 for k in stress))
    return r
def evaluate(days,b,ne,tests,dev):
    u=days[:,:,LAGS,:]
    s,w=u[...,0],u[...,2]
    available=np.isfinite(w)
    occ=available.mean(3)
    change=diffs(occ)[:,0]
    obs=float(change.mean())
    out=dict(index=band(ne),paired=band(len(u)),availability=np.round(occ.mean(0),5).tolist(),missing_check=round(obs,6))
    for k in tests:
        if k not in ['R','L']:raise ValueError('unknown marker')
        x=s if k=='R' else u[...,1]-design(u)@b
        r=outcome(x,s,w,available,250 if dev else 100,100 if dev else 50,k)
        r['passed']=bool(r['passed'] and abs(obs)<=.03)
        out[k]=r
    return out
def run():
    os.umask(0o077)
    start=time.monotonic()
    dest=ROOT/'test08'
    dest.mkdir(exist_ok=False)
    a,h,n=load('dev')
    b=fit(h)
    r=evaluate(a,b,n,['R','L'],True)
    (dest/'dev.json').open('x').write(json.dumps(r,allow_nan=False))
    tests=[k for k in ['R','L'] if r[k]['passed']]
    internal=None
    if tests:
        v,_,nv=load('reserved')
        internal=evaluate(v,b,nv,tests,False)
    report=dict(dev=r,internal=internal,elapsed=round(time.monotonic()-start,2),clinical_prediction=False)
    (dest/'source.sha').open('x').write(sha(Path(__file__)))
    txt=json.dumps(report,allow_nan=False,separators=(',',':'))
    (dest/'aggregate.json').open('x').write(txt)
    print(txt)
    print('D08_END',sha(dest/'aggregate.json'))
if __name__=='__main__':run()
