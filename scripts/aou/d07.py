"""No follow-up lab values for analysis. Only D04 development record availability."""
import hashlib,json,os,time,warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.exceptions import ConvergenceWarning

TRAITS='SBP DBP BMI glucose HDL TG'.split()
def digest(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def sensor(v):
    if not isinstance(v,str):return None
    x=np.full((112,2),np.nan)
    days=set()
    for r in json.loads(v):
        i=r['lagday']
        if type(i)!=int or not 1<=i<=112 or i in days: raise ValueError('day')
        days.add(i)
        x[112-i]=[r['st'],r['sl']]
    ok=np.isfinite(x)
    both=ok.all(1)
    if both.reshape(2,8,7).reshape(2,4,2,7).sum(axis=(1,3)).min()<7: return None
    return [*ok.sum(0),both.sum(),*x[both].mean(0)]
def fold(a,b):
    m=np.nanmedian(a,0)
    x,y=[np.where(np.isfinite(i),i,m) for i in [a,b]]
    s=np.maximum(x.std(0),1e-8)
    mu=x.mean(0)
    return (x-mu)/s,(y-mu)/s
def measure(g,t):
    a=[sensor(v) for v in g.days_json]
    take=np.array([v is not None for v in a])
    h=g.loc[take].copy()
    y=h.y.to_numpy(int)
    if min(*np.bincount(y,minlength=2),int(g.loc[~take,'y'].sum()),int((1-g.loc[~take,'y']).sum()))<100:
        raise ValueError('insufficient')
    for c in ['vis','gap']: h[c]=np.log1p(h[c])
    if t=='TG':
        for c in ['prior_val','current_val']: h[c]=np.log(h[c])
    cols='current_val prior_val gap age female vis bp glu stat'.split()+([] if t=='BMI' else ['bmi'])
    z=np.column_stack([h[cols].to_numpy(float),np.array([v for v in a if v is not None])])
    p=np.full(len(h),np.nan)
    b=p.copy()
    for tr,te in KFold(5,shuffle=True,random_state=2107).split(z):
        x,u=fold(z[tr],z[te])
        b[te]=y[tr].mean()
        p[te]=LogisticRegression(C=1,max_iter=2000).fit(x,y[tr]).predict_proba(u)[:,1]
    if not np.isfinite(p).all(): raise ValueError('prediction')
    k=len(p)//5
    order=np.argsort(p)
    w=1/np.maximum(.05,p[y==1])
    lo,hi=y[order[:k]],y[order[-k:]]
    rate=lambda v: round(float(v.mean()),4) if min(v.sum(),len(v)-v.sum())>=50 else None
    return [int(v)//25*25 for v in [len(g),len(h),y.sum()]]+[rate(g.loc[~take,'y']),rate(y),
        round(float(roc_auc_score(y,p)),4),round(float(((b-y)**2-(p-y)**2).mean()),5),
        rate(lo),rate(hi),round(float(w.mean()**2/(w*w).mean()),4)]
def present(x):
    if not isinstance(x,str): raise ValueError('encoding')
    return int(bool(x.strip()) and x.lower() not in ('na','nan','null'))
def run():
    warnings.simplefilter('error',ConvergenceWarning)
    os.umask(0o077)
    start=time.monotonic()
    root=Path.home()/'codas_v104_31c5d5ef'/'discovery_d02'
    folder=root/'panel'
    qc=json.loads((folder/'qc.json').read_text())
    if (digest(folder/'dev.csv')!=qc['dev'] or digest(root/'panel.sql')!=qc['source'] or
        qc['script']!='d1d5e12e62ffc7e4e0b218049f6bf12ede7971a7e2d6444e1b7c23d8c1fe8280'):
        raise ValueError('panel receipt')
    p=pd.read_csv(folder/'dev.csv',converters={'y':present})
    if not p.pid.mod(10).lt(7).all() or p.duplicated(['pid','trait']).any() or set(p.trait)!=set(TRAITS):
        raise ValueError('cohort')
    report={t:measure(p.loc[p.trait==t].sort_values('pid'),t) for t in TRAITS}
    out=root/'d07'
    out.mkdir(exist_ok=False)
    (out/'source.sha').open('x').write(digest(Path(__file__)))
    txt=json.dumps(report,allow_nan=False,separators=(',',':'))
    (out/'selection.json').open('x').write(txt)
    print(txt)
    print('D07_END',digest(out/'selection.json'),round(time.monotonic()-start,2))
if __name__=='__main__': run()
