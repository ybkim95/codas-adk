"""D05 sensor-only forecast. Emit size-filtered aggregate metrics only."""
import json,os,time,warnings,hashlib
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.stats import norm

def features(h,s):
    if h.shape!=(112,1440) or s.shape!=h.shape or h.dtype!=np.uint8 or s.dtype!=np.uint8:
        raise ValueError('bad signals')
    joint=(h!=255)&(s!=255)
    night=slice(60,300)
    day=slice(360,1320)
    n=joint[:,night]
    q=n&(s[:,night]<=5)
    cnt=q.reshape(112,2,120).sum(2)
    ok=(cnt.min(1)>=60)&(n.sum(1)>=180)
    hr=np.where(q,h[:,night],np.nan)
    step=s[:,day]
    cov=joint[:,day].reshape(112,4,240).sum(2)
    count=np.where(step!=255,step,0).sum(1)
    valid=(cov.sum(1)>=840)&(cov.min(1)>=180)&(count<=45000)
    strict=(cov.sum(1)>=930)&(cov.min(1)>=225)&valid
    activity=np.where(valid,count,np.nan)
    pulse=np.full(112,np.nan)
    if ok.any(): pulse[ok]=np.nanmedian(hr[ok],axis=1)
    def hist(a): return np.lib.stride_tricks.sliding_window_view(a,29)[:,:28]
    x=hist(activity)
    p=hist(pulse)
    ix=np.arange(28,112)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        med=np.nanmedian(x,1)
        pm=np.nanmedian(p,1)
        take=ok[ix]&ok[ix-7]&(np.isfinite(p).sum(1)>=14)&(np.isfinite(x).sum(1)>=14)&(med>=2000)
        if not take.any(): return np.empty((0,WIDTH))
        ix=ix[take]
        x,p,med,pm=x[take],p[take],med[take],pm[take]
        x=x/med[:,None]
        recent=x[:,-7:]
        phase=x[:,::7]
        prior=p-pm[:,None]
        earlysteps=np.where(s[ix,night]!=255,s[ix,night],0).sum(1)
        base=[med,np.nanmean(x,1),np.nanstd(x,1),np.nanmean(abs(np.diff(x,axis=1)),1),
              np.nanpercentile(x,10,axis=1),np.nanpercentile(x,90,axis=1),
              (x<.6).sum(1)/np.isfinite(x).sum(1),
              np.nanmean(phase,1),np.nanstd(phase,1),np.isfinite(phase).sum(1),
              np.nanmean(recent,1),np.nanstd(recent,1),np.nanmean(x[:,-3:],1),x[:,-1],x[:,-2],x[:,-7],
              np.isfinite(x).sum(1),np.isfinite(recent).sum(1),
              pm,np.nanstd(prior,1),np.nanmean(prior[:,-3:],1),prior[:,-1],np.isfinite(p).sum(1),
              n[ix].sum(1),cnt[ix,0],cnt[ix,1],earlysteps,np.log1p(earlysteps)]
        a=np.column_stack([*base,pulse[ix]-pm,pulse[ix-7]-pm,
                           valid[ix],strict[ix],x[:,-1]>=.8,activity[ix]<.6*med,ix])
        if a.shape[1]!=WIDTH: raise ValueError('width')
        return a
WIDTH=35
SIGNAL,LAG,VALID,STRICT,STABLE,TARGET,DAY=range(28,35)
Z=norm.ppf(.9875)
def band(n): return int(n)//25*25 if n>=50 else None
def ci(x,se):
    return np.round([x,x-Z*se,x+Z*se],7).tolist()
def mean_ci(y,g):
    _,a=np.unique(g,return_inverse=True)
    m=y.mean()
    u=np.bincount(a,y-m)
    return ci(m,np.linalg.norm(u)*np.sqrt(len(u)/(len(u)-1))/len(y))
def design(a,k):
    x=a[:,:28]
    x=np.column_stack([x,~np.isfinite(x)])
    if k is None: return x
    return np.column_stack([x,a[:,k],np.maximum(0,a[:,k])])
def matrix(x,stats=None):
    if stats is None:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            mid=np.nan_to_num(np.nanmedian(x,axis=0))
        w=np.where(np.isfinite(x),x,mid)
        stats=(mid,w.mean(0),np.maximum(w.std(0),1.e-5))
    mid,m,s=stats
    return np.column_stack([np.ones(len(x)),(np.where(np.isfinite(x),x,mid)-m)/s]),stats
def fit(x,y):
    if len(np.unique(y))<2: raise ValueError('one class')
    z,stats=matrix(x)
    b=np.zeros(z.shape[1])
    penalty=np.eye(len(b))
    penalty[0,0]=0
    for _ in range(60):
        r=expit(z@b)
        mat=z.T@(z*(r*(1-r))[:,None])+penalty
        delta=np.linalg.solve(mat,z.T@(y-r)-penalty@b)
        if abs(delta).max()<1e-8: return b,stats
        b+=delta
    raise ValueError('no convergence')
def predict(model,x):
    b,s=model
    return expit(matrix(x,s)[0]@b)
def increment(x,y,g):
    # Unpenalized estimating equations except for the same unit ridge as forecasts.
    b,stats=fit(x,y)
    z=matrix(x,stats)[0]
    r=expit(z@b)
    bread=z.T@(z*(r*(1-r))[:,None])+np.eye(len(b))
    bread[0,0]-=1
    a=z.copy()
    a[:,-2:]=-stats[1][-2:]/stats[2][-2:]
    c=a.copy()
    c[:,-2:]+=5/stats[2][-2:]
    p,q=expit(a@b),expit(c@b)
    grad=(c.T@(q*(1-q))-a.T@(p*(1-p)))/len(y)
    d=q-p
    _,ix=np.unique(g,return_inverse=True)
    u=np.bincount(ix,(y-r)*(z@np.linalg.solve(bread,grad))+(d-d.mean())/len(d))
    return ci(d.mean(),u.std(ddof=1)*np.sqrt(len(u)))

def enough(y,g,n):
    return len(np.unique(g))>=n and min(len(np.unique(g[y==v])) for v in (0,1))>=50
def compare(a,g,missing,models=None):
    y=(1-a[:,VALID]) if missing else a[:,TARGET]
    xs=[design(a,k) for k in ([None,SIGNAL] if missing else [None,SIGNAL,LAG])]
    if models is None:
        unique=np.unique(g)
        folds=np.array_split(np.random.default_rng(104805).permutation(unique),5)
        pred=np.full((len(y),len(xs)),np.nan)
        for fold in folds:
            val=np.isin(g,fold)
            for j,x in enumerate(xs):
                pred[val,j]=predict(fit(x[~val],y[~val]),x[val])
        models=[fit(x,y) for x in xs]
    else:
        pred=np.column_stack([predict(m,x) for m,x in zip(models,xs)])
    if not np.isfinite(pred).all(): raise ValueError('incomplete predictions')
    loss=(pred-y[:,None])**2
    gain=loss[:,0]-loss[:,1]
    result=dict(rate=round(y.mean(),5),brier=np.round(loss.mean(0),7).tolist(),gain=mean_ci(gain,g))
    if not missing:
        result.update(lag=mean_ci(loss[:,2]-loss[:,1],g),plus5=increment(xs[1],y,g))
    return result,models,gain
def evaluate(a,g,n,models=None):
    valid=a[:,VALID]==1
    data=a[valid]
    ids=g[valid]
    out=dict(total=band(len(a)),people=band(len(np.unique(ids))),observed=band(len(data)),passed=False)
    if not enough(data[:,TARGET],ids,n) or not enough(a[:,VALID],g,n):
        return out,None
    r,main,gain=compare(data,ids,False,None if models is None else models[0])
    miss,missing,_=compare(a,g,True,None if models is None else models[1])
    out.update(activity=r,unavailable=miss)
    for name,k in [('strict',STRICT),('stable',STABLE)]:
        keep=data[:,k]==1
        if not enough(data[keep,TARGET],ids[keep],n//2): return out,None
        out[name]=[band(len(np.unique(ids[keep]))),band(keep.sum()),*mean_ci(gain[keep],ids[keep])]
    out['passed']=bool(r['gain'][1]>0 and r['gain'][0]>=.0005 and r['plus5'][1]>0 and
        r['lag'][1]>0 and min(out['strict'][2],out['stable'][2])>0 and miss['gain'][0]<r['gain'][0])
    return out,(main,missing)
def extract(sig,mask):
    vals=[features(*sig[i]) for i in np.flatnonzero(mask)]
    return np.vstack(vals),np.repeat(np.flatnonzero(mask),list(map(len,vals)))
def sha(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def run():
    os.umask(0o077)
    t=time.monotonic()
    root=Path.home()/'codas_v104_31c5d5ef'/'discovery_104a'
    manifest=json.loads((root/'verified_manifest.json').read_text())
    for file in ['signals.npy','keys.npz']:
        if sha(root/file)!=manifest[file]: raise ValueError('input')
    ids=np.load(root/'keys.npz')['ids']
    sig=np.load(root/'signals.npy',mmap_mode='r')
    if not np.array_equal(ids,np.unique(ids)) or sig.shape!=(len(ids),2,112,1440): raise ValueError('keys')
    dev=np.zeros(len(ids),bool)
    dev[np.random.default_rng(105401).permutation(len(ids))[:int(.7*len(ids))]]=True
    dest=root.parent/'discovery_d05'
    dest.mkdir(exist_ok=False)
    a,models=evaluate(*extract(sig,dev),300)
    (dest/'development.json').open('x').write(json.dumps(a,allow_nan=False))
    b=evaluate(*extract(sig,~dev),120,models)[0] if a['passed'] else None
    report=dict(dev=a,internal=b,elapsed=round(time.monotonic()-t,2),clinical=False,model_selected=False)
    txt=json.dumps(report,allow_nan=False,separators=(',',':'))
    (dest/'report.json').open('x').write(txt)
    (dest/'code.sha').open('x').write(sha(Path(__file__)))
    print(txt)
    print('D05_END',sha(dest/'report.json'))
if __name__=='__main__': run()
