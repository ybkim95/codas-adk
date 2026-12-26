"""D11 lock. Development only. Person-level contrasts."""
from pathlib import Path
import os,json,time
import numpy as np
from scipy.stats import t
if __package__:
    from .d11_qc import sha,band,inputs,masks,ROOT,audit
else:
    from d11_qc import sha,band,inputs,masks,ROOT,audit

SUPPORT='57ddf524c32d61367f03b5d98d1358cc0bfe8f8d3c2ea456642dc3daf79361be'
def ci(x,y=None):
    samples=[x] if y is None else [x,y]
    n=np.array(list(map(len,samples)))
    if min(n)<50:raise ValueError('support')
    m=x.mean()-(0 if y is None else y.mean())
    v=np.array([z.var(ddof=1) for z in samples])/n
    if not np.isfinite(v).all() or v.sum()<=0:raise ValueError('variance')
    df=v.sum()**2/(v**2/(n-1)).sum()
    w=t.ppf(.975,df)*np.sqrt(v.sum())
    return np.round([m,m-w,m+w],6).tolist()
def compare(p,a,name):
    ok=masks(p,a)[name]
    b=p.arm.to_numpy()[ok]==1
    def diff(x):return ci(x[b],x[~b])
    z=a[ok]
    valid=z[:,:,:,2]>=(1200 if name=='strict' else 900)
    if not (valid.sum(2)>=14).all():raise ValueError('insufficient days')
    means=np.where(valid[:,:,:,None],z[:,:,:,:2],0).sum(2)/valid.sum(2)[:,:,None]
    score=means[:,:,1]-means[:,:,0]
    change=score[:,2]-score[:,1]
    placebo=score[:,1]-score[:,0]
    result=dict(contrast=diff(change))
    if name=='main':
        delta=means[:,2]-means[:,1]
        result.update(B=ci(change[b]),C=ci(change[~b]),placebo=diff(placebo),net=diff(change-placebo),
            upper=diff(delta[:,1]),steps=diff(delta[:,0]),
            pre_X=diff(score[:,1]),pre_upper=diff(means[:,1,1]),pre_steps=diff(means[:,1,0]))
        if abs(result['upper'][0]-result['steps'][0]-result['contrast'][0])>2e-6:raise ValueError('components')
    return result
def checks(out):
    m=out['main']
    return dict(primary=m['contrast'][2]<-.05,net=m['net'][2]<-.05,
        B=m['B'][2]<0,upper=m['upper'][2]<0,
        timing=abs(m['placebo'][0])<abs(m['contrast'][0])/2,
        **{k:out[k]['contrast'][2]<0 for k in ['stable','strict','clean']})
def evaluate(p,a):
    result={k:compare(p,a,k) for k in ['main','stable','strict','clean']}
    result['checks']=checks(result)
    result['passed']=all(result['checks'].values())
    return result
if __name__=='__main__':
    os.umask(0o077)
    start=time.monotonic()
    f=ROOT/'feasibility.json'
    if sha(f)!=SUPPORT or sha(Path(__file__).with_name('d11_qc.py'))!='522f501287d0a5a591d5093b55aba66b77ea1e93946a30ade445217904d745e3': raise ValueError('lock')
    p,a=inputs()
    if audit(p,a)!={k:v for k,v in json.loads(f.read_text()).items() if k!='elapsed'}:raise ValueError('support drift')
    result=evaluate(p,a)
    result.update(elapsed=round(time.monotonic()-start,3),internal=None)
    txt=json.dumps(result,separators=(',',':'),allow_nan=False)
    f=ROOT/'rx11_result.json'
    with f.open('x') as fp: fp.write(txt)
    print(txt)
    print('D11_EVAL_END',sha(f))
