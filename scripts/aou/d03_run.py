"""D03. Frozen temporal contrast on existing in-Workbench discovery signals."""
import numpy as np
import json,os,time
from pathlib import Path
from scipy.stats import t as student
if __package__:
    from . import d01_run as d
else:
    import d01_run as d

def days(h,s,strict):
    j=(h!=255)&(s!=255)
    n=j.sum(1)
    ev=j[:,1080:].sum(1)
    v=np.where(s!=255,s,0)
    b=np.where((s>=100)&(s!=255),s,0)
    total=v.sum(1)
    valid=(total>=100)&(total<=45000)&(n>=(1200 if strict else 1000))&(ev>=(330 if strict else 270))
    valid&=j.reshape(112,4,360).sum(2).min(1)>=180
    z=np.stack([b[:,1080:].sum(1)/1000,b.sum(1)/1000,total/1000,n/1000,ev/360],axis=1)
    q=j[:,60:300]&(s[:,60:300]<=(0 if strict else 5))
    nq=q.sum(1)
    enough=(j[:,60:300].sum(1)>=180)&(nq>=120)
    pulse=np.full(112,np.nan)
    if enough.any():
        pulse[enough]=np.nanmedian(np.where(q[enough],h[enough,60:300],np.nan),axis=1)
    return z,valid,pulse,nq

def design(z,valid,pulse,nq):
    a=np.arange(7,111)
    a=a[valid[a]&valid[a-7]&np.isfinite(pulse[a])&np.isfinite(pulse[a+1])]
    a=a[np.bincount(a%7,minlength=7)[a%7]>=2]
    if len(a)<21 or min((z[a,0]>=.5).sum(),(z[a,0]<.5).sum())<3: return None
    m=np.column_stack([z[a],z[a-7],a/112,nq[a]/240,nq[a+1]/240,pulse[a],pulse[a+1]])
    for phase in range(7):
        keep=a%7==phase
        if keep.any(): m[keep]-=m[keep].mean(0)
    return m

def fit(groups,minimum):
    g=len(groups)
    if g<minimum:
        return dict(people=d.band(g),support=False)
    lens=[len(x) for x in groups]
    m=np.concatenate(groups)
    x=m[:,:-2]
    y=np.column_stack([m[:,-1]-m[:,-2],m[:,-2:]])
    if not np.isfinite(m).all() or np.linalg.matrix_rank(x)<x.shape[1] or np.linalg.cond(x)>1e7:
        raise ValueError('rank or finite')
    inv=np.linalg.inv(x.T@x)
    coef=inv@(x.T@y)
    res=y-x@coef
    begin=np.cumsum([0]+lens[:-1])
    margin=student.ppf(.975,g-1)
    def contrast(i,j=0):
        b=float(i@coef[:,j])
        u=np.add.reduceat((x@(inv@i))*res[:,j],begin)
        se=np.sqrt((u@u)*g/(g-1))
        if not np.isfinite(se) or se<=0: raise ValueError('variance')
        return [b,float(b-margin*se),float(b+margin*se)]
    a,b=np.eye(x.shape[1])[[0,5]]
    return dict(support=True,people=d.band(g),pairs=d.band(len(x)),delta=contrast(a),
        before=contrast(a,1),after=contrast(a,2),week=contrast(b),net=contrast(a-b))

def gate(r):
    return bool(r['support'] and r['delta'][1]>.10 and r['after'][1]>0 and r['net'][1]>0)
def specific(r,s):
    return bool(gate(r) and all(r[k][1]>-.15 and r[k][2]<.15 for k in ['before','week'])
                     and s['support'] and s['delta'][1]>0)
def evaluate(signals,mask,minimum):
    groups=[[],[]]
    for i in np.nonzero(mask)[0]:
        for j in (0,1):
            m=design(*days(*signals[i],bool(j)))
            if m is not None: groups[j].append(m)
    a,b=[fit(x,minimum) for x in groups]
    return dict(main=a,strict=b,gate=gate(a),specific=specific(a,b))
def run():
    os.umask(0o077)
    start=time.monotonic()
    dest=d.ROOT.parent/'discovery_d03'
    dest.mkdir(exist_ok=False)
    manifest=d.load('verified_manifest')
    for k in ('signals.npy','keys.npz'):
        if d.digest(d.ROOT/k)!=manifest[k]: raise ValueError('source')
    if d.digest(Path(d.__file__))!='0ce6e3091bc8773275fa1ea4bfb2e7d1d0b6b3985f62e3780b082d803e56e643':
        raise ValueError('split')
    ids=np.load(d.ROOT/'keys.npz')['ids']
    signals=np.load(d.ROOT/'signals.npy',mmap_mode='r')
    if signals.shape!=(len(ids),2,112,1440): raise ValueError('dimensions')
    dev=d.split(ids)
    a=evaluate(signals,dev,300)
    (dest/'development.json').open('x').write(json.dumps(a,allow_nan=False))
    b=evaluate(signals,~dev,150) if a['gate'] else None
    out=dict(development=a,internal=b,elapsed=round(time.monotonic()-start,2),
             analysis=d.digest(Path(__file__)),specific=bool(b and a['specific'] and b['specific']),promotion=False)
    (dest/'aggregate.json').open('x').write(json.dumps(out,allow_nan=False,indent=2))
    for label,r in [('development',a),('internal',b)]:
        if r is None: continue
        print(label,r['gate'],r['specific'])
        for name in ['main','strict']:
            print(name,json.dumps({k:np.round(v,5).tolist() if type(v)==list else v for k,v in r[name].items()}))
    print('D03_END',out['elapsed'])
if __name__=='__main__': run()
