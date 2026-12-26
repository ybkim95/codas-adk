"""D19 person-balanced association and repeated-week measurement gates."""
import os,time,json
from pathlib import Path
import numpy as np
from scipy.stats import norm,rankdata,spearmanr
if __package__:from . import d19_support as s
else:import d19_support as s
SUPPORT='7e347aa0a08bf93424316d30f96955372efd19afbd44eb3e600e0d1d0bc22793'
KEYS=('V','P00','P10','P12')
Z=norm.ppf(1-.05/60)
def verify():
    for f,h in [(Path(s.__file__),'c3eade65296bfadd423e4ccab0999e0b23a97ed38a71b570370442bb64f2a1a0'),
                (s.OUT/'support.json',SUPPORT),
                (Path(__file__).with_name('signal_overlap.py'),'23b96208d002013803fbe9cc07e229056dd278d717c14e66ceb2933ace3c70eb')]:
        if s.sha(f)!=h:raise ValueError('receipt')
def select(a,strict=False):
    x,c,m,y,_=a
    u=m[:,int(strict)]
    k=s.eligible(u)
    if not np.isfinite(y[k][u[k]]).all():raise ValueError('pulse')
    return x[k],c[k],u[k],y[k]
def means(m,t):
    count=m.sum(1)
    if min(count)<1:raise ValueError('empty window')
    return np.where(m[:,:,None],t,0.).sum(1)/count[:,None]
def change(m,t):
    a=m&(s.D<56)
    b=m&(s.D>=56)
    return means(b,t)-means(a,t),b.sum(1)-a.sum(1)
def halves(m,t):
    q=(s.D//7)%2==0
    return np.stack([np.stack([means(u,t),change(u,t)[0]],axis=1) for u in (m&q,m&~q)],axis=-1)
def corr(z):
    a=rankdata(z,axis=1)
    a-=a.mean(1,keepdims=True)
    n=np.linalg.norm(a,axis=1,keepdims=True)
    if np.min(n)<1e-10:raise ValueError('scale')
    a/=n
    return (a[...,0]*a[...,1]).sum(1)
def reliability(sample,boot=10000):
    x,_,m,y=sample
    z=halves(m,np.stack((x[:,:,0],y[:,:,1]),axis=-1))
    r=corr(z[None])[0]
    for j,k in np.ndindex((2,2)):
        if abs(spearmanr(*z[:,j,k].T)[0]-r[j,k])>1e-11:raise ValueError('rank parity')
    o=dict(n=s.band(len(x)),level=r[0].tolist(),change=r[1].tolist(),gap=(r[0]-r[1]).tolist())
    if boot:
        gen=np.random.default_rng(1907)
        draws=[]
        for i in range(0,boot,50):
            a=corr(z[gen.integers(0,len(z),(min(50,boot-i),len(z)))])
            draws.append(a[:,0]-a[:,1])
        o['ci']=np.quantile(np.concatenate(draws),[.05/60,1-.05/60],axis=0).tolist()
    return o
def residual(x,y):
    return y-x@np.linalg.lstsq(x,y,rcond=1e-10)[0]
def moments(u,v):
    return np.stack([u*v,u*u,v*v],axis=-1).mean(axis=0)
def influence(a):
    xy,xx,yy=a.mean(0).T
    if min(np.min(xx),np.min(yy))<1e-10:raise ValueError('scale')
    b=xy/np.sqrt(xx*yy)
    inf=a[...,0]/np.sqrt(xx*yy)-.5*b*(a[...,1]/xx+a[...,2]/yy)
    return b,inf
def ci(b,inf):
    d=Z*np.std(inf,axis=0,ddof=1)/np.sqrt(len(inf))
    return np.stack([b,b-d,b+d],axis=-1)
def short(sample,j,mode):
    x,c,m,y=sample
    phase=np.c_[np.eye(8)[s.D//14],np.eye(7)[s.D%7]]
    arr=[]
    for xx,cc,mask,yy in zip(x,c,m,y):
        d=phase[mask]
        if mode!='raw':d=np.c_[d,cc[mask]]
        if mode=='volume':d=np.c_[d,xx[mask,0],xx[mask,0]**2]
        w=residual(d,np.c_[xx[mask,j],yy[mask]])
        arr.append(moments(np.broadcast_to(w[:,[0]],w[:,1:].shape),w[:,1:]))
    b,inf=influence(np.array(arr))
    h=np.array([[0,1,0],[-1,1,0],[0,1,-1]])
    return ci(h@b,inf@h.T),b
def slow(sample,j,mode):
    x,c,m,y=sample
    a=(s.D//7)%2==0
    t=np.concatenate([x[:,:,[j]],y[:,:,[1]],c,x[:,:,[0]],x[:,:,[0]]**2],axis=2)
    def one(h1,h2):
        u,nu=change(h1,t)
        v,nv=change(h2,t)
        w=np.ones((len(u),1))
        if mode!='raw':w=np.c_[w,u[:,2:7],nu,v[:,2:7],nv]
        if mode=='volume':w=np.c_[w,u[:,-2:]]
        xx,yy=residual(w,np.c_[u[:,0],v[:,1]]).T
        b,inf=influence(np.c_[xx*yy,xx*xx,yy*yy])
        if abs(b-np.corrcoef(xx,yy)[0,1])>1e-10:raise ValueError('slow parity')
        return ci(b,inf)
    return one(m,m),[one(m&a,m&~a)[0],one(m&~a,m&a)[0]]
def estimate(sample,j,mode='main'):
    a,b=short(sample,j,mode)
    c,d=slow(sample,j,mode)
    return np.vstack([a,c]),b,d
def group_gates(interval,probes,cross):
    a=np.array(interval)
    p=np.array(list(probes.values()))
    return dict(acute=bool(a[0,1]>0 and a[0,0]>=.02),timing=bool(min(a[1:3,1])>0),
         slow=bool(a[3,2]<0 and a[3,0]<=-.05),stability=bool(np.all(p[:,:3]>0) and np.all(p[:,3]<0)),
         cross=bool(max(cross)<0))
def candidate(main,strict,j):
    a,b,d=estimate(main,j)
    probes=dict(strict=estimate(strict,j)[0][:,0].tolist(),raw=estimate(main,j,'raw')[0][:,0].tolist())
    if j:probes.update(volume=estimate(main,j,'volume')[0][:,0].tolist())
    checks=group_gates(a,probes,d)
    return dict(interval=a.tolist(),timing=b.tolist(),cross=list(d),probe=probes,checks=checks,passed=all(checks.values()))
def run(a,stage,keys,measure):
    q=s.support(a,stage)
    if stage=='dev':
        r=json.loads((s.OUT/'support.json').read_text())
        r.pop('elapsed')
        if q!=r or keys!=KEYS or not measure:raise ValueError('support drift')
    if not q['ready'] or q['overlap']:return dict(qc=q,scored=False)
    main,strict=select(a),select(a,True)
    out=dict(n=q['people'],strict=q['strict'],scored=True)
    if measure:
        v=reliability(main)
        w=reliability(strict,0)
        out['measurement']=dict(main=v,strict=w,passed=min(v['ci'][0]+w['gap'])>.2)
    out['results']={k:candidate(main,strict,KEYS.index(k)) for k in keys}
    return out
def clean(o):
    if isinstance(o,dict):return {k:clean(v) for k,v in o.items()}
    if isinstance(o,list):return [clean(v) for v in o]
    if isinstance(o,(float,np.floating)):return round(float(o),7)
    return o
if __name__=='__main__':
    os.umask(0o077)
    t=time.monotonic()
    verify()
    (s.OUT/'dev_once').open('x').close()
    out=run(s.build('dev',True),'dev',KEYS,True)
    s.emit(clean(dict(out,elapsed=round(time.monotonic()-t,3))),'dev')
