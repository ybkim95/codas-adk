"""D20 component audit and verification of live event-log digest."""
import os,json,time,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import norm
if __package__:from . import d20_eval as v
else:import d20_eval_v2 as v
a=v.a
DEV='d6a7cd43055c35998be91b81d213e4d060c603f9f1e2c1f704bc763ad9bb8d60'
def events(o):
    rows=[]
    prev=v.SUPPORT
    def add(k,state,data):
        nonlocal prev
        line=json.dumps(dict(previous=prev,key=k,state=state,evidence=data),separators=(',',':'),allow_nan=False)
        rows.append(line)
        prev=hashlib.sha256(line.encode()).hexdigest()
    add('study','locked',list(a.SPECS))
    for k in a.SPECS:add(k,'measurement',o['preflight'][k])
    add('study','redundancy',o['common'])
    for k,r in o['results'].items():
        if r['passed'] or r['checks']!=v.gates(r) or all(r['checks'].values()):raise ValueError('review')
        add(k,'challenged',r)
    add('study','closed',list(o['results']))
    text='\n'.join(rows)+'\n'
    if hashlib.sha256(text.encode()).hexdigest()!=o['log']:raise ValueError('evidence')
    return text
def partial(x,b,y,z):
    d=np.c_[np.ones(len(x)),x]
    u,s,_=np.linalg.svd(d,full_matrices=False)
    q=u[:,s>s[0]*1e-10]
    exposure=b-q@(q.T@b)
    den=exposure@exposure
    beta=(exposure@y)/den
    err=y-q@(q.T@y)-np.outer(exposure,beta)
    leverage=(q*q).sum(1)+exposure**2/den
    se=np.sqrt(np.sum((err*(exposure/(1-leverage))[:,None])**2,0))/den
    return np.c_[beta,beta-z*se,beta+z*se]
def eligible(h,s):
    mask=(h[:,60:300]!=255)&(s[:,60:300]<=5)
    w=mask.reshape(112,2,120).sum(2).min(1)>=60
    y=np.full(112,np.nan)
    if w.any():y[w]=np.nanmedian(np.where(mask[w],h[w,60:300],np.nan),axis=1)
    return y
def components(p,m,t,night,strict):
    keep=m&np.isfinite(night)
    k=a.enough(keep)
    if min(a.count(p,k))<(50 if strict else 80):return None
    sel,x,b,y,_=v.design(p,keep,t)
    n=np.where(keep[sel],night[sel],0.).sum(1)/keep[sel].sum(1)
    active,low=y[:,2],y[:,3]
    out=np.c_[active,low,n,active-low,active-n,low-n]
    ci=partial(x,b,out,norm.ppf(1-.05/12))
    if not np.allclose(ci[4,0]-ci[3,0],ci[5,0],atol=1e-9):raise ValueError('reference')
    if strict:return ci[:,0].tolist()
    w,eff,smd,_=v.balance(x,b)
    ow=np.array([np.average(out[b==j],axis=0,weights=w[b==j]) for j in (1,0)])
    return dict(ci=ci.tolist(),weighted=(ow[0]-ow[1]).tolist(),balanced=eff>=35 and smd<=.2)
def run():
    v.verify()
    f=a.OUT/'dev.json'
    if a.s.sha(f)!=DEV or a.s.sha(Path(v.__file__))!='bdf35da47507eb7e752d6bbeadb8ab26ec6419fa0b2484ba1511293fbe3a2674':raise ValueError('source')
    old=json.loads(f.read_text())
    if (a.OUT/'dev_v2_events.jsonl').read_text()!=events(old):raise ValueError('events')
    sig,ix,t,p=a.read('dev')
    data=[v.days(*sig[i],tot,a.SPECS) for i,tot in zip(ix,t)]
    night=np.stack([eligible(*sig[i]) for i in ix])
    main=strict=None
    for k in a.SPECS:
        m,r=[np.stack(w) for w in zip(*(d[k] for d in data))]
        _,x,b,y,_=v.design(p,m[:,0],r)
        ci=partial(x,b,y,v.Z)
        if not np.allclose(ci[:2],old['results'][k]['ci'],rtol=0,atol=6e-8):raise ValueError('crosscheck')
        if k=='V':
            main=components(p,m[:,0],r,night,False)
            strict=components(p,m[:,1],r,night,True)
    return dict(parity=True,chain=True,main=main,strict=strict)
if __name__=='__main__':
    os.umask(0o077)
    t0=time.monotonic()
    a.emit(v.clean(dict(run(),elapsed=time.monotonic()-t0)),'audit')
