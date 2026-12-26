"""D19. Preflight without calculating pulse values. No clinical inputs."""
import numpy as np
import json,os,time,hashlib
from pathlib import Path
if __package__:from codas.core.signal_overlap import precheck
else:from signal_overlap import precheck
ROOT=Path.home()/'codas_v104_31c5d5ef'/'discovery_104a'
OUT=ROOT.parent/'d19'
EXPRS=('volume','minutes80','minutes100','late60')
D=np.arange(112)
def sha(p):
    a=hashlib.sha256()
    with p.open('rb') as f:
        for v in iter(lambda:f.read(2**20),b''):a.update(v)
    return a.hexdigest()
def band(n):return int(n)//25*25 if n>=50 else None
def read(stage):
    if stage not in ['dev','internal']:raise ValueError('stage')
    m=json.loads((ROOT/'verified_manifest.json').read_text())
    for name in ['signals.npy','keys.npz']:
        if sha(ROOT/name)!=m[name]:raise ValueError('array')
    keys=np.load(ROOT/'keys.npz')
    ids=keys['ids']
    if not np.array_equal(ids,np.unique(ids)):raise ValueError('order')
    sig=np.load(ROOT/'signals.npy',mmap_mode='r')
    if sig.dtype!=np.uint8 or sig.shape!=(len(ids),2,112,1440) or keys['totals'].shape!=(len(ids),112):raise ValueError('shape')
    size=int(.7*len(ids))
    perm=np.random.default_rng(105401).permutation(len(ids))
    ix=perm[:size] if stage=='dev' else perm[size:]
    if np.intersect1d(perm[:size],perm[size:]).size:raise ValueError('split')
    return sig,ix,keys['totals'][ix]
def prepare(h,s,total):
    if (h.shape!=(112,1440) or s.shape!=h.shape or total.shape!=(112,) or
        ((h!=255)&((h<30)|(h>220))).any() or ((s!=255)&(s>250)).any()):raise ValueError('data')
    joint=(h!=255)&(s!=255)
    night=joint[:,60:300]
    quiet=night&(s[:,60:300]<=5)
    q=quiet.reshape(112,2,120).sum(2)
    count=joint.sum(1)
    day=joint[:,360:1320].reshape(112,4,240).sum(2)
    v=np.where(s!=255,s,0)
    full=v.sum(1)
    daily=np.isfinite(total)&(total>=100)&(total<=45000)&(full>=100)&(full<=45000)
    daily&=np.abs(np.log1p(full.astype(float))-np.log1p(total.astype(float)))<=np.log(1.1)
    daysteps=v[:,360:1320]
    late=daysteps[:,720:]
    x=np.log1p(np.column_stack([daysteps.sum(1),(daysteps>=80).sum(1),(daysteps>=100).sum(1),
                                     np.where(late>=60,late,0).sum(1)]).astype(float))
    masks=[]
    for strict in (False,True):
        whole=daily&(count>=(1200 if strict else 900))
        pulse=whole&(night.sum(1)>=180)&(q.min(1)>=(90 if strict else 60))
        use=(D%56<54)&pulse&np.roll(pulse,-1)&np.roll(pulse,-2)
        use&=(day.min(1)>=(210 if strict else 180))&(day.sum(1)>=(900 if strict else 840))
        masks.append(use)
    c=np.column_stack([day.sum(1)/960,count/1440,*[np.roll(quiet.sum(1),-k)/240 for k in range(3)]])
    return x,c,np.array(masks),quiet,daily&(count>=900)
def eligible(u):
    return (u.sum(1)>=42)&(u.reshape(len(u),2,4,2,7).sum((2,4)).min((1,2))>=7)
def build(stage,score=False):
    sig,ix,totals=read(stage)
    xs=[];cs=[];ms=[];ys=[];ds=[]
    for i,total in zip(ix,totals):
        h,s=sig[i]
        x,c,mask,q,d=prepare(h,s,total)
        xs.append(x);cs.append(c);ms.append(mask);ds.append(d)
        if score:
            p=np.full(112,np.nan)
            use=q.any(1)
            if use.any():p[use]=np.nanmedian(np.where(q[use],h[use,60:300],np.nan),axis=1)
            ys.append(np.column_stack([np.roll(p,-k) for k in range(3)]))
    return tuple(np.array(t) for t in (xs,cs,ms,ys,ds))
def support(a,stage):
    x,c,m,_,d=a
    sel,strict=[eligible(m[:,i]) for i in range(2)]
    if (strict&~sel).any():raise ValueError('strict mask')
    use=sel[:,None]&m[:,0]
    out=dict(n=band(len(sel)),available=band(int(d.sum())),people=band(sel.sum()),days=band(use.sum()),
             strict=band(strict.sum()) if sel.sum()-strict.sum()>=50 else None,
             ready=bool(sel.sum()>=(300 if stage=='dev' else 120) and strict.sum()>=(150 if stage=='dev' else 75)))
    if out['ready']:
        overlap=precheck(EXPRS[1:],x[use][:,1:],np.c_[x[use][:,0],c[use]])
        out.update(overlap=overlap['overlap'],dim=overlap['participation'])
    return out
def emit(o,name):
    OUT.mkdir(exist_ok=True,mode=0o700)
    f=OUT/(name+'.json')
    txt=json.dumps(o,separators=(',',':'),allow_nan=False)
    f.open('x').write(txt)
    print(txt)
    print('D19_END',sha(f))
if __name__=='__main__':
    os.umask(0o077)
    t=time.monotonic()
    emit(dict(support(build('dev'),'dev'),elapsed=round(time.monotonic()-t,3)),'support')
