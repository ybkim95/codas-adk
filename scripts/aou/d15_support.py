"""Dev marginal support, no model fit. No individual output."""
import json,hashlib,time,os
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path.home()/'codas_v104_31c5d5ef'/'discovery_d02'/'adm15'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def band(n):return int(n)//25*25 if n>=50 else None
def two(x):return min(int(x.sum()),len(x)-int(x.sum()))>=50
def prop(x):return round(float(x.mean()),4) if two(x) else None
def parse(raw):
    a=np.full((84,4),np.nan)
    prev=-1
    for d in json.loads(raw):
        t=d['t']
        s,l,m,w=[d[k] for k in ('st','lt','mv','wear')]
        if not (type(t)==int and prev<t<84 and 100<=s<=45000 and min(l,m)>=0 and l+m<=1440 and 900<=w<=1440):
            raise ValueError('daily validity')
        a[t]=[s,l,m,w]
        prev=t
    if np.isfinite(a[:,0]).reshape(3,28).sum(1).min()<16:raise ValueError('block')
    return a
def load(stage):
    if stage not in ('dev','reserved'):raise ValueError('stage')
    f=ROOT/(stage+'.csv')
    meta=json.loads((ROOT/'qc.json').read_text())
    if sha(f)!=meta[stage] or sha(ROOT.parent/'adm15.sql')!=meta['source'] or sha(Path(__file__).with_name('d15_extract.py'))!=meta['code']:raise ValueError('integrity')
    p=pd.read_csv(f).sort_values('pid').reset_index(drop=True)
    if (not p.pid.is_unique or not (p.pid.mod(10).lt(7)==(stage=='dev')).all()
        or not p.age.between(18,88).all() or not p.vis.ge(2).all() or not p.gap.between(0,364).all()
        or not p[['y','lagged','broad','late','contact']].isin([0,1]).all().all()
        or not (p.lagged<=p.y).all() or not (p.broad>=p.y).all()):raise ValueError('cohort')
    return np.stack([parse(raw) for raw in p.days_json]),p
def strict(a):return ((a[:,:,3]>=1200).reshape(len(a),3,28).sum(2)>=16).all(1)
def audit(a,p):
    u=np.isfinite(a[:,:,0])
    j=strict(a)
    if min(len(p),p.y.sum(),len(p)-p.y.sum())<50:return dict(ready=False)
    stress=[p.y[j],p.lagged,p.broad,p.y[p.late==1],p.contact]
    ok=all(two(x) for x in stress)
    return dict(n=band(len(p)),events=band(p.y.sum()),late=prop(p.late),contact=prop(p.contact),
        strict=prop(j),bmi=prop(p.bmi.notna()),days=round(float(u.sum(1).mean()),2),
        adjacent=round(float((u[:,1:]&u[:,:-1]).sum(1).mean()),2),stress=ok,
        ready=bool(ok and p.y.sum()>=200 and p.late.mean()>=.60))
def emit(data,path):
    s=json.dumps(data,separators=(',',':'),allow_nan=False)
    with path.open('x') as fp:fp.write(s)
    print(s)
    print('D15_END',sha(path))
if __name__=='__main__':
    os.umask(0o077)
    t=time.monotonic()
    result=audit(*load('dev'))
    emit(dict(result,elapsed=round(time.monotonic()-t,3)),ROOT/'support.json')
