"""D20. Live evidence gates run before outcomes and before authorizing any internal evaluation."""
import os,json,time,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr,norm
from sklearn.linear_model import LogisticRegression
if __package__:from . import d20_support as a
else:import d20_support as a
SUPPORT='6f93504eb89ff8dd50b5fe6bb811a6e24eff6f4a4aeefba46485762b070ec1f5'
Z=norm.ppf(1-.05/28)
def verify():
    if a.s.sha(Path(a.__file__))!='97c232a641e3d1dbe09abf77691d29287a6e572276fb5cb3f77b1c6e02103f1e' or a.s.sha(a.OUT/'support.json')!=SUPPORT:
        raise ValueError('preflight receipt')
    if a.s.sha(Path(__file__).with_name('signal_overlap.py'))!='23b96208d002013803fbe9cc07e229056dd278d717c14e66ceb2933ace3c70eb':raise ValueError('overlap')
def days(h,steps,total,keys):
    z=a.prepare(h,steps,total)
    _,_,quiet,night,v,_,_,_=z
    counts=((h!=255)&(steps!=255)).mean(1)
    def med(values,mask):
        ok=mask.any(1)
        out=np.full(len(mask),np.nan)
        if ok.any():out[ok]=np.nanmedian(np.where(mask[ok],values[ok],np.nan),axis=1)
        return out
    references=dict(day=med(h[:,360:1320],quiet),night=med(h[:,60:300],night))
    out={}
    for k in keys:
        active,u,w=a.mask(z,k)
        idx=np.flatnonzero(u)
        r=np.full((112,8),np.nan)
        if len(idx):
            b=active[u]
            t=np.column_stack([med(h[u,360+shift:1320+shift],b) for shift in (0,-20,20)])
            r[u]=np.c_[t,references[a.SPECS[k][-1]][u],total[u],np.where(b,v[u],0).sum(1)/b.sum(1),
                        np.log1p(b.sum(1)),counts[u]]
        out[k]=(np.stack([u,w]),r)
    return out
def design(p,m,t):
    sel=a.enough(m)
    q=p.loc[sel]
    u=m[sel]
    values=t[sel]
    if not np.isfinite(values[u]).all():raise ValueError('missing')
    def avg(mask):return np.where(mask[:,:,None],values,0.).sum(1)/mask.sum(1)[:,None]
    v=avg(u)
    age=(q.age-55)/15
    x=np.c_[age,age**2,q.female,q.bmi_cov.fillna(25),q.bmi_cov.isna(),np.log1p(q.ehr_visits),
             q.glucose_lowering_use,q.statin_use,np.log1p(v[:,4]),v[:,5],v[:,6],u.sum(1),v[:,7]]
    b=q.beta_blocker_use.to_numpy()
    y=np.c_[v[:,0]-v[:,3],v[:,0]-(v[:,1]+v[:,2])/2,v[:,0],v[:,3],v[:,1]-v[:,3],v[:,2]-v[:,3]]
    split=[]
    for alt in (a.ALT,~a.ALT):
        w=avg(u&alt)
        split.append(w[:,0]-w[:,3])
    return sel,x,b,y,np.column_stack(split)
def balance(x,b):
    z=(x-x.mean(0))/np.where(x.std(0)>1e-8,x.std(0),1.)
    p=LogisticRegression(C=1,max_iter=1000,tol=1e-9).fit(z,b).predict_proba(z)[:,1]
    w=np.where(b>0,1-p,p)
    masks=[b==j for j in (1,0)]
    eff=min(w[k].sum()**2/(w[k]@w[k]) for k in masks)
    def imbalance(weights):
        q,r=[np.average(z[k],axis=0,weights=weights[k]) for k in masks]
        return np.max(abs(q-r))
    return w,float(eff),float(imbalance(w)),float(imbalance(np.ones_like(w)))
def fit(x,b,y):
    d=np.c_[np.ones(len(x)),b,x]
    if np.linalg.matrix_rank(d)==np.linalg.matrix_rank(np.delete(d,1,axis=1)):raise ValueError('exposure')
    inv=np.linalg.pinv(d,rcond=1e-10)
    beta=inv@y
    hat=np.sum(d*inv.T,axis=1)
    if max(hat)>=.999999:raise ValueError('leverage')
    se=np.linalg.norm((y-d@beta)*(inv[1]/(1-hat))[:,None],axis=0)
    coef=beta[1]
    if not np.allclose(coef,np.linalg.lstsq(d,y,rcond=1e-10)[0][1],atol=1e-9):raise ValueError('ols')
    return np.c_[coef,coef-Z*se,coef+Z*se]
def gates(r):
    z,d=r['ci']
    return dict(gap=bool(z[0]<=-2 and z[2]<0),net=bool(d[0]<=-1 and d[2]<0),
         timing=bool(z[0]<min(r['offset'])),stress=bool(max(max(m) for m in r['stress'].values())<0))
def assess(main,strict):
    _,x,b,y,_=main
    w,eff,sm,raw=balance(x,b)
    ci=fit(x,b,y)
    if abs(ci[0,0]-ci[2,0]+ci[3,0])>1e-7 or abs(ci[1,0]-ci[0,0]+ci[4:,0].mean())>1e-7:raise ValueError('identity')
    ow=np.array([np.average(y[b==k],axis=0,weights=w[b==k]) for k in [1,0]])
    stress=dict(strict=fit(*strict[1:4])[:2,0].tolist(),clinical=fit(x[:,:8],b,y)[:2,0].tolist(),overlap=(ow[0,:2]-ow[1,:2]).tolist())
    r=dict(ci=ci[:2].tolist(),parts=ci[2:4,0].tolist(),offset=ci[4:,0].tolist(),stress=stress)
    r['checks']=gates(r)
    r['passed']=all(r['checks'].values())
    return r
def preflight(data):
    _,x,b,_,z=data
    w,eff,sm,raw=balance(x,b)
    rho=float(spearmanr(*z.T)[0])
    return dict(rho=rho,smd=sm,before=raw,ess35=bool(eff>=35),ready=bool(eff>=35 and sm<=.2 and rho>=.50))
def clean(o):
    if isinstance(o,dict):return {k:clean(v) for k,v in o.items()}
    if isinstance(o,list):return [clean(v) for v in o]
    if isinstance(o,(float,np.floating)):return round(float(o),7)
    return o
def score(stage,keys,authorize=None):
    verify()
    if stage=='dev':
        if tuple(keys)!=tuple(a.SPECS) or authorize is not None:raise ValueError('family')
    elif stage!='internal' or not keys or authorize is None or authorize()!=tuple(keys):raise ValueError('authorization')
    if stage=='dev':
        previous=a.OUT/'dev_events.jsonl'
        if previous.exists():
            expected=dict(previous=SUPPORT,key='study',state='locked',evidence=list(keys))
            if (a.OUT/'dev.json').exists() or previous.read_text()!=json.dumps(expected,separators=(',',':'))+'\n':
                raise ValueError('previous run advanced')
    log=a.OUT/(stage+'_v2_events.jsonl')
    prev=SUPPORT
    def event(k,state,evidence):
        nonlocal prev
        rec=dict(previous=prev,key=k,state=state,evidence=clean(evidence))
        text=json.dumps(rec,separators=(',',':'),allow_nan=False)
        with log.open('x' if prev==SUPPORT else 'a') as f:f.write(text+'\n')
        prev=hashlib.sha256(text.encode()).hexdigest()
    event('study','locked',list(keys))
    sig,ix,t,p=a.read(stage)
    people=[days(*sig[i],r,keys) for i,r in zip(ix,t)]
    qc=a.qc(p,[{k:w[k][0] for k in keys} for w in people],stage,keys)
    if stage=='dev':
        old=json.loads((a.OUT/'support.json').read_text())
        old.pop('elapsed')
        if old!=qc:raise ValueError('matching')
    packs={};checks={}
    for k in keys:
        if not qc['support'][k]['ready']:
            event(k,'insufficient',False)
            continue
        masks,v=[np.stack(w) for w in zip(*(r[k] for r in people))]
        main,strict=[design(p,masks[:,j],v) for j in (0,1)]
        packs[k]=(main,strict)
        checks[k]=preflight(main)
        event(k,'measurement',checks[k])
    common=None
    if packs:
        ok=np.logical_and.reduce([q[0][0] for q in packs.values()])
        if ok.sum()>=100:
            y=np.column_stack([r[ok[u],0] for (u,_,_,r,_),_s in packs.values()])
            u,x,*other=next(iter(packs.values()))[0]
            c=a.s.precheck(list(packs),y,x[ok[u],:8])
            common=dict(dim=c['participation'],overlap=c['overlap'])
    event('study','redundancy',common)
    results={}
    for k in packs:
        if not checks[k]['ready']:
            event(k,'measurement_failed',False)
            continue
        r=assess(*packs[k])
        results[k]=r
        event(k,'eligible_next_stage' if r['passed'] and stage=='dev' else ('internal_concordance' if r['passed'] else 'challenged'),r)
    event('study','closed',list(results))
    return dict(qc=qc if stage=='internal' else None,preflight=checks,common=common,results=results,log=a.s.sha(log))
if __name__=='__main__':
    os.umask(0o077)
    start=time.monotonic()
    a.emit(clean(dict(score('dev',tuple(a.SPECS)),elapsed=time.monotonic()-start)),'dev')
