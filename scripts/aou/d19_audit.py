"""Post-decision, descriptive, D01 development only."""
import os,json,time,itertools
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr,t
if __package__:from . import d19_eval as v
else:import d19_eval as v
s=v.s
DEV='4ed6f34e920a77b8c98b5f54d6410565aff0dd09a57fa30c7c6289cd8c18f771'
def ranks(t):
    return np.array([spearmanr(a,b)[0] for a,b in t.transpose(1,2,0)])
def order(sample):
    x,_,m,y=sample
    z=np.stack([x[:,:,0],y[:,:,1]],axis=2)
    a=np.where(m[:,:,None],z,np.nan).reshape(len(m),2,4,2,7,2)
    avg=np.nanmean(a,axis=(2,4)).transpose(0,1,3,2)
    out=dict(early=ranks(avg[:,0]),late=ranks(avg[:,1]),delta=ranks(avg[:,1]-avg[:,0]))
    good=m.reshape(len(m),16,7).sum(2).min(1)>=2
    if good.sum()<100:return out
    k=m[good].reshape(-1,16,7)
    sel=np.argsort(np.random.default_rng(19093).random(k.shape)+2*(~k),axis=2)[:,:,:2]
    w=np.take_along_axis(z[good].reshape(-1,16,7,2),sel[:,:,:,None],axis=2)
    # people, 8 fortnight pairs, metric, alternate weeks
    b=w.mean(axis=2).reshape(-1,8,2,2).transpose(0,1,3,2)
    candidates=[]
    for add in itertools.combinations(range(1,8),3):
        first=np.isin(np.arange(8),[0,*add])
        candidates.append(ranks(b[:,~first].mean(1)-b[:,first].mean(1)))
    c=np.stack(candidates)
    out.update(n=s.band(int(good.sum())),fixed_early=ranks(b[:,:4].mean(1)),
        fixed_late=ranks(b[:,4:].mean(1)),fixed_delta=c[0],other=np.median(c[1:],axis=0),
        rank=(c>c[0]).sum(0)+1)
    return {k:u.tolist() if hasattr(u,'tolist') else u for k,u in out.items()}
def independent(sample,ref):
    x,c,m,y=sample
    a=[]
    for xx,cc,mm,yy in zip(x,c,m,y):
        d=np.arange(112)[mm]
        w=np.column_stack([d//14==i for i in range(8)]+[d%7==i for i in range(6)]+list(cc[mm].T))
        r=np.eye(len(d))-w@np.linalg.pinv(w,rcond=1e-10)
        z=r@np.c_[xx[mm],yy[mm]]
        a.append(z.T@z/len(z))
    g=np.mean(a,0)
    corr=g/np.sqrt(np.outer(np.diag(g),np.diag(g)))
    z=np.where(m[:,:,None],np.dstack([x,y[:,:,1],c]),np.nan)
    u=np.nanmean(z[:,56:],axis=1)-np.nanmean(z[:,:56],axis=1)
    d=np.c_[np.ones(len(u)),u[:,5:],m[:,56:].sum(1)-m[:,:56].sum(1)]
    r=u[:,:5]-d@(np.linalg.pinv(d,rcond=1e-10)@u[:,:5])
    test=np.c_[corr[:4,4:],np.corrcoef(r.T)[:4,4]]
    desired=np.array([ref[k]['timing']+[ref[k]['interval'][3][0]] for k in v.KEYS])
    if not np.allclose(test,desired,rtol=0,atol=6e-8):raise ValueError('replay')
    return True
def switches(mask,steps,night):
    seq=np.arange(112).reshape(8,14)[:,:7].ravel()
    a=seq[mask[seq]&mask[seq+7]]
    b=a+7
    late=steps[:,2]
    hi=np.where(late[a]>late[b],a,b)
    lo=a+b-hi
    k=late[hi]-late[lo]>=500
    for z in steps[:,:2].T:
        lower=np.minimum(z[hi],z[lo])
        k&=(lower>0)&(np.maximum(z[hi],z[lo])<=1.20*lower)
    i,j=hi[k],lo[k]
    r=night[i]-night[j]
    return np.c_[r,r[:,1]-r[:,0],r[:,1]-r[:,2],steps[i]-steps[j]]
def switch_report(sample,indices):
    x,_,m,y=sample
    sig,ix,_=s.read('dev')
    rows=[]
    count=0
    for j,k in enumerate(ix[indices]):
        st=sig[k,1,:,360:1320]
        st=np.where(st!=255,st,0)
        v=np.where(st>=60,st,0)
        day=np.c_[st.sum(1),v.sum(1),v[:,720:].sum(1)].astype(float)
        if not np.allclose(np.log1p(day[:,[0,2]]),x[j][:,[0,3]]):raise ValueError('reconstruction')
        pairs=switches(m[j],day,y[j])
        if len(pairs):rows.append(pairs.mean(0));count+=len(pairs)
    n=len(rows)
    if n<100:return dict(eligible=False)
    b=np.mean(rows,0)
    delta=t.ppf(.975,n-1)*np.std(rows,0,ddof=1)/np.sqrt(n)
    return dict(eligible=True,n=s.band(n),pairs=s.band(count),effects=np.c_[b,b-delta,b+delta].tolist())
def run():
    v.verify()
    f=s.OUT/'dev.json'
    if s.sha(f)!=DEV:raise ValueError('receipt')
    ref=json.loads(f.read_text())
    a=s.build('dev',True)
    data=v.select(a)
    o=order(data)
    if not np.allclose(o['delta'],ref['measurement']['main']['change'],rtol=0,atol=6e-8):raise ValueError('order')
    return dict(parity=independent(data,ref['results']),order=o,switch=switch_report(data,s.eligible(a[2][:,0])))
if __name__=='__main__':
    os.umask(0o077)
    t0=time.monotonic()
    s.emit(v.clean(dict(run(),elapsed=round(time.monotonic()-t0,3))),'audit')
