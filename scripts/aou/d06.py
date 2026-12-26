"""Precommitted D06 P01 only. Offline, no clinical features or API access."""
import json,time,os
from pathlib import Path
import numpy as np
from scipy.stats import t,spearmanr
from scipy.ndimage import maximum_filter1d
if __package__:
    from .d05 import sha,band
else:
    from codas_d05 import sha,band

EXPR='center_pulse_after_minus_before(delay=5,width=1,min_spm=60)'
DIRECTION=-1
def events(h,s):
    # j = start t-6. 11 quiet minutes, exactly one active flank.
    mid=s[:,6:-6]
    left,right=s[:,:-12],s[:,12:]
    buf=maximum_filter1d(s,11,axis=1)[:,6:-6]
    complete=maximum_filter1d(h,13,axis=1)[:,6:-6]<255
    keep=(mid==0)&(left<255)&(right<255)&(buf<=5)&complete
    keep&=((left>=60)&(right<=5))|((right>=60)&(left<=5))
    day,j=np.nonzero(keep)
    m=j+6
    ok=(m>=20)&(m<1420)
    day,j,m=day[ok],j[ok],m[ok]
    ok=(h[day,m-20]<255)&(h[day,m+20]<255)
    day,j,m=day[ok],j[ok],m[ok]
    active=np.maximum(left[day,j],right[day,j])
    key=(m//240)*20+active//20
    return np.stack([day,m,key,left[day,j]>=60,buf[day,j]==0],axis=1).astype(int)
def match(e,min_weight):
    if not len(e): return None
    n=np.bincount(e[:,2]*2+e[:,3],minlength=240).reshape(120,2)
    weight=n.min(1)
    if weight.sum()<min_weight: return None
    w=weight[e[:,2]]/n[e[:,2],e[:,3]]*(2*e[:,3]-1)/weight.sum()
    return e,w
def value(h,z):
    e,w=z
    return w@h[e[:,0,None],e[:,1,None]+np.array([0,-20,20,-1,1])]
def support(sig,mask):
    groups=[]
    for i in np.flatnonzero(mask):
        e=events(*sig[i])
        a=match(e,4)
        if a is None: continue
        b=match(e[e[:,4]==1],4)
        c,d=[match(e[(e[:,0]//7)%2==j],2) for j in [0,1]]
        groups.append((i,a,b,c,d))
    return groups
def interval(x):
    mu=x.mean()
    half=t.ppf(.9875,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return np.round([mu,mu-half,mu+half],5).tolist()
def stability(repeats):
    if len(repeats)<100: return dict(n=band(len(repeats)),passed=False)
    rng=np.random.default_rng(6206)
    y=np.array(repeats)
    rho=lambda a:spearmanr(a[:,0],a[:,1])[0]
    ci=np.quantile([rho(y[rng.integers(len(y),size=len(y))]) for _ in range(2000)],[.025,.975])
    if not np.isfinite(ci).all(): return dict(n=band(len(y)),passed=False)
    return dict(n=band(len(y)),r=round(float(rho(y)),5),bounds=np.round(ci,5).tolist(),passed=bool(ci[0]>.5))
def evaluate(sig,mask,n,ns):
    groups=support(sig,mask)
    strict=sum(x[2] is not None for x in groups)
    out=dict(n=band(len(groups)),strict_n=band(strict),passed=False)
    if len(groups)<n or strict<ns: return out
    vals,stress,repeats=[],[],[]
    for i,a,b,c,d in groups:
        h,s=sig[i]
        v=value(h,a)
        rev=h[:,::-1]
        backward=match(events(rev,s[:,::-1]),4)
        if backward is None or not np.allclose(value(rev,backward)[[0,2,1,4,3]],-v,atol=1e-9,rtol=0):
            raise ValueError('time parity')
        vals.append(v)
        if b is not None: stress.append(value(h,b)[0])
        if c is not None and d is not None: repeats.append([value(h,c)[0],value(h,d)[0]])
    x=np.array(vals)
    effect=interval(x[:,0])
    net=interval(x[:,0]-x[:,1:3].mean(1))
    far=x[:,1:3].mean(0)
    near=x[:,3:].mean(0)
    stress=interval(np.array(stress))
    # P01 expects negative after-minus-before
    out.update(center=effect,net=net,zero=stress,far=np.round(far,5).tolist(),near=np.round(near,5).tolist(),
        repeat=stability(repeats),time_check=True,
        passed=bool(effect[2]<-1 and net[2]<-1 and max(near)<0 and stress[0]<0 and max(abs(far))<abs(effect[0])/2))
    return out
def run():
    os.umask(0o077)
    start=time.monotonic()
    root=Path.home()/'codas_v104_31c5d5ef'/'discovery_104a'
    manifest=json.loads((root/'verified_manifest.json').read_text())
    for f in ['signals.npy','keys.npz']:
        if sha(root/f)!=manifest[f]: raise ValueError('input')
    ids=np.load(root/'keys.npz')['ids']
    sig=np.load(root/'signals.npy',mmap_mode='r')
    if not np.array_equal(ids,np.unique(ids)) or sig.shape!=(len(ids),2,112,1440) or sig.dtype!=np.uint8:
        raise ValueError('array')
    dev=np.zeros(len(ids),bool)
    dev[np.random.default_rng(105401).permutation(len(ids))[:int(.7*len(ids))]]=True
    dest=root.parent/'discovery_d06'
    dest.mkdir(exist_ok=False)
    a=evaluate(sig,dev,200,100)
    (dest/'development.json').open('x').write(json.dumps(a,allow_nan=False))
    b=evaluate(sig,~dev,80,50) if a['passed'] else None
    report=dict(dev=a,internal=b,elapsed=round(time.monotonic()-start,2),clinical=False,selected='P01')
    txt=json.dumps(report,allow_nan=False,separators=(',',':'))
    (dest/'report.json').open('x').write(txt)
    (dest/'code.sha').open('x').write(sha(Path(__file__)))
    print(txt)
    print('D06_END',sha(dest/'report.json'))
if __name__=='__main__': run()
