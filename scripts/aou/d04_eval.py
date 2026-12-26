"""D04 participant-level screening using verified, local-to-Workbench discovery records."""
import time,sys,os,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from scripts.aou import v104_score as score
from scripts.aou.v104_summary import rnd,band
from scripts.aou.v104_measure import digest
if __package__:
    from .d04_panel import OUT,TARGETS,parse_days
else:
    from d04_panel import OUT,TARGETS,parse_days
BLOCK={4:'fasting_not_verified',5:'direction_conflict',8:'direction_conflict'}
CLIN='current_val prior_val gap age female vis glu stat bp'.split()
EXTRA='st sl nsteps nsleep njoint'.split()
SPEC=Path(__file__).with_name('d04_specs.json')
if not SPEC.exists(): SPEC=Path('protocols/d04_specs.json')
D=np.arange(112)
def registry():
    if digest(SPEC)!='20512a5cfd5d598e5a09cb379d5f01d3e27dd757de19adb85ec1dacba7ebcaba':
        raise ValueError('family')
    return json.loads(SPEC.read_text())
def stats(a,mask):
    x,y=a[:2,mask]
    n=len(x)
    cx=x-x.mean()
    cy=y-y.mean()
    den=np.linalg.norm(cx)*np.linalg.norm(cy)
    lo=D[mask]<56
    return dict(st=x.mean(),sl=y.mean(),activity_sd=x.std(ddof=1),sleep_sd=y.std(ddof=1),
        sleep_drop=y[lo].mean()-y[~lo].mean(),surge=np.sort(x)[-int(np.ceil(.2*n)):].sum()/x.sum(),
        short=(y<360).mean(),inactive=(x<4000).mean(),dual=((y<360)&(x<4000)).mean(),
        coupled=cx@cy/den if den>1e-10 else np.nan)
def features(raw):
    a=parse_days(raw)
    x,y=np.isfinite(a[:2])
    m=x&y
    one=m&((D//7)%2==0)
    two=m&~one
    if any(k.reshape(2,56).sum(1).min()<7 for k in [one,two]): return {}
    r=dict(nsteps=x.sum(),nsleep=y.sum(),njoint=m.sum())
    for mask,tag in [(m,''),(one,'_a'),(two,'_b')]:
        r.update({k+tag:v for k,v in stats(a,mask).items()})
    return r
def prepare(g,t):
    f=pd.DataFrame.from_records([features(v) for v in g.days_json])
    if f.empty: return pd.DataFrame()
    x=g.reset_index(drop=True).drop(columns='days_json').join(f).dropna(subset=['njoint']).set_index('pid')
    for k in ('current_val','prior_val','y'):
        lo,hi=TARGETS[t][2:]
        if not x[k].dropna().between(lo,hi).all(): raise ValueError('outcome range')
        if t=='TG': x[k]=np.log(x[k])
    if not x.gap.gt(14).all() or not x.index.is_unique: raise ValueError('timeline')
    x['future_target']=x.y
    return x
def transform(a,b):
    ok=np.isfinite(a).any(0)
    a,b=a[:,ok],b[:,ok]
    lo,med,hi=np.nanpercentile(a,[1,50,99],axis=0)
    train=np.clip(np.where(np.isfinite(a),a,med),lo,hi)
    test=np.clip(np.where(np.isfinite(b),b,med),lo,hi)
    center=train.mean(0)
    scale=train.std(0)
    scale[scale<1e-10]=1
    return (train-center)/scale,(test-center)/scale
def fit(a,b,y,alpha):
    tr,te=transform(a,b)
    return y.mean()+te@np.linalg.solve(tr.T@tr+alpha*np.eye(tr.shape[1]),tr.T@(y-y.mean()))
def forecasts(f,k,cov,raw,training=None):
    n=len(f)
    if training is not None: f=pd.concat([f,training])
    if not f.index.is_unique: raise ValueError('person overlap')
    y=f.y.to_numpy(float)
    curr=f.current_val.to_numpy(float)
    arrays=[f[cols].to_numpy(float) for cols in [cov,raw]]
    marker=f[[k]].to_numpy(float)
    def models(tr,te):
        return np.column_stack([curr[te]]+[fit(a[tr],a[te],y[tr],alpha) for a in arrays for alpha in [10,100]])
    pred=np.full((n,4),np.nan)
    outer=KFold(5,shuffle=True,random_state=10410).split(f) if training is None else [(np.arange(n,len(f)),np.arange(n))]
    choices=[]
    for tr,te in outer:
        val=np.full((len(tr),5),np.nan)
        for a,b in KFold(4,shuffle=True,random_state=10411).split(tr):
            val[b]=models(tr[a],tr[b])
        j=int(np.square(y[tr,None]-val).mean(0).argmin())
        choices.append(j)
        pred[te,:3]=models(tr,te)[:,[1,3,j]]
        if j==0:
            pred[te,3]=curr[te]+fit(marker[tr],marker[te],y[tr]-curr[tr],10)
        else:
            z=np.column_stack([arrays[(j-1)//2],marker])
            pred[te,3]=fit(z[tr],z[te],y[tr],10 if j%2 else 100)
    y=y[:n]
    if not np.isfinite(pred).all() or y.var()==0: raise ValueError('model failure')
    err=np.abs(pred-y[:,None])
    diff=err[:,:3]**2-err[:,3,None]**2
    boot=np.random.default_rng(10412).integers(n,size=(2000,n))
    interval=np.quantile(diff[boot].mean(1)/np.var(y[boot],axis=1)[:,None],[.025,.975],axis=0)
    slope=np.polyfit(pred[:,3],y,1)[0]
    mae=1-err[:,3].mean()/err[:,2].mean()
    return dict(gain=rnd(diff[:,2].mean()/y.var()),lo=rnd(interval[0,2]),hi=rnd(interval[1,2]),
        clinical_low=rnd(interval[0,0]),raw_low=rnd(interval[0,1]),mae=rnd(mae),slope=rnd(slope),
        base=rnd(1-np.square(err[:,2]).mean()/y.var()),choices=choices,
        performance=bool(interval[0,2]>.005 and min(interval[0,:2])>0 and mae>=.01 and .85<=slope<=1.15))
def assess(x,i,sp,training=None):
    k,t,sign=sp['marker'],sp['trait'],sp['sign']
    if len(x)<100: return dict(measured=False,n='suppressed')
    z=x[[k,k+'_a',k+'_b']].dropna()
    rho=spearmanr(z.iloc[:,1],z.iloc[:,2])[0] if len(z)>=100 and z.std().min()>0 else np.nan
    f=x.dropna(subset=['y',k]).sort_index()
    info=dict(pairs=band(len(z)),rho=rnd(rho),measured=bool(len(z)>=300 and rho>=1/3),n=band(len(f)))
    if len(f)<(100 if training is not None else 200): return info
    cov=CLIN+([] if t=='BMI' else ['bmi'])
    raw=cov+EXTRA+(['inactive','short'] if k=='dual' else [])
    r=score.hc3(f,k,raw)
    if not r: return info
    sensitive=[]
    for g in [f[f.njoint>=70],f[f.copies==1]]:
        h=score.hc3(g,k,raw) if len(g)>=100 else None
        sensitive.append(bool(h and sign*h['beta']>0))
    train=training.dropna(subset=['y',k]).sort_index() if training is not None else None
    return dict(info,p=r['p'],beta=rnd(r['beta']),direction=bool(sign*r['beta']>0),sensitivity=sensitive,
            **forecasts(f,k,cov,raw,train))
def decide(results):
    p={i:r.get('p',1.) if i not in BLOCK and r['measured'] else 1. for i,r in results.items()}
    if len(p)!=12: raise ValueError('incomplete')
    last=0.
    for idx,i in enumerate(sorted(p,key=p.get)):
        r=results[i]
        last=min(1.,max(last,(12-idx)*p[i]))
        r.update(holm=last,narrative=BLOCK.get(i),lead=bool(last<.05 and r['direction'] and
            all(r['sensitivity']) and r['performance']))
    return min(((r['holm'],i) for i,r in results.items() if r['lead']),default=None)
def run():
    os.umask(0o077)
    start=time.monotonic()
    root=OUT/'panel'
    dest=OUT/'score04'
    dest.mkdir(exist_ok=False)
    reg=registry()
    qc=json.loads((root/'qc.json').read_text())
    if digest(root/'dev.csv')!=qc['dev'] or digest(OUT/'panel.sql')!=qc['source'] or digest(Path('d04_panel.py'))!=qc['script']:
        raise ValueError('input provenance')
    p=pd.read_csv(root/'dev.csv')
    if not p.pid.mod(10).lt(7).all() or p.duplicated(['pid','trait']).any(): raise ValueError('split')
    results={}
    for t in TARGETS:
        f=prepare(p.loc[p.trait==t],t)
        for i,sp in enumerate(reg,1):
            if sp['trait']==t: results[i]=assess(f,i,sp)
    lead=decide(results)
    internal=None
    (dest/'dev.json').open('x').write(json.dumps(results,allow_nan=False))
    if lead:
        i=lead[1]
        sp=reg[i-1]
        t=sp['trait']
        ev=pd.read_csv(root/'reserved.csv')
        if not ev.pid.mod(10).ge(7).all() or set(p.pid)&set(ev.pid): raise ValueError('partition')
        train=prepare(p.loc[p.trait==t],t)
        internal=assess(prepare(ev.loc[ev.trait==t],t),i,sp,train)
    report=dict(source=digest(Path(__file__)),protocol='2ac30f9',results=results,internal=internal,
        elapsed=round(time.monotonic()-start,2),promotion=False)
    (dest/'aggregate.json').open('x').write(json.dumps(report,allow_nan=False))
    print('D04',report['elapsed'],lead,internal)
    for i,r in sorted(results.items()):
        print(i,*[rnd(r.get(k)) if k in ['p','holm'] else r.get(k) for k in
        'pairs rho n beta p holm base gain lo hi mae slope direction sensitivity'.split()])
if __name__=='__main__': run()
