"""One forecast per person, fixed folds, refit development intervals."""
from pathlib import Path
import os,time,json,hashlib
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
if __package__:
    from . import d14_base as b
else:
    import d14_base as b

s=b.s
ROOT=b.ROOT
PILOT='6256660e3f40603f82a5c3f11d73201249310f65cd3cc449cc97ddfa571792a9'
def check():
    os.umask(0o077)
    if s.sha(Path(b.__file__))!='5f485a42f0ea990f29718b1b1228e4c0f0efee1ab2afbfc378f498c0cfba39a3' or s.sha(ROOT/'pilot14.json')!=PILOT:
        raise ValueError('preflight')
def target(x,floor=100,coverage=900):
    mask=(x[...,0]>=floor)&(x[...,4]>=coverage)
    count=mask.sum(1)
    val=np.where(mask,np.log1p(x[...,0]),0).sum(1)/np.maximum(1,count)
    return np.where(count>=4,val,np.nan)
def prepare(stage):
    p=b.records(stage)
    m=b.forecast(p)
    raw=p.days_json.to_numpy()[m.pop('keep')]
    x=np.stack([b.period(z,True) for z in raw])
    return m,dict(main=target(x),strict=target(x,coverage=1200),expanded=target(x,floor=0))
def ipw(d,ok):
    q=np.zeros(len(ok))
    for k in range(5):
        hold=d['fold']==k
        x=d['U']
        if np.unique(ok[~hold]).size==1:
            q[hold]=ok[~hold].mean()
        else:
            scaler=StandardScaler().fit(x[~hold])
            fit=LogisticRegression(C=.1,max_iter=2000).fit(scaler.transform(x[~hold]),ok[~hold])
            q[hold]=fit.predict_proba(scaler.transform(x[hold]))[:,1]
    return 1/np.maximum(.2,q[ok])
def metrics(y,h,r,w):
    q=w/w.sum()
    v=q@((y-q@y)**2)
    if v<=0:raise ValueError('zero variance')
    return np.array([q@((y-h)**2-(y-r)**2)/v, q@(abs(y-h)-abs(y-r))])
def resample(d,y,pr,internal,n):
    rng=np.random.default_rng(14073 if internal else 14072)
    weights=rng.multinomial(len(y),np.full(len(y),1/len(y)),size=n)
    ans=np.empty((n,2))
    for i,w in enumerate(weights):
        h,r=[pr[k] if internal else b.oof(d[k],y,d['fold'],w) for k in ('H','R')]
        ans[i]=metrics(y,h,r,w)
    return np.percentile(ans,[1.25,98.75],axis=0).T
def assess(z,internal):
    gain=z['gain']
    return dict(direction=z['coef']>0,primary=gain[0]>=.02 and gain[1]>0,mae=z['mae_gain'][0]>0,
        persistence=z['R']['r2']>max(z['F']['r2'],z['pre']['r2']),
        calibration=.70<=z['R']['slope']<=1.30 and abs(z['R']['bias'])<=.15,
        strict=z['strict'] is not None and z['strict']>0,expanded=z['expanded'] is not None and z['expanded']>0,
        **({} if internal else dict(weighted=z['weighted']>0)))
def estimate(m,t,frozen=None,boot=None):
    internal=frozen is not None
    ok=np.isfinite(t['main'])
    if ok.sum()<(100 if internal else 300):return dict(eligible=False,passed=False),None
    y=t['main'][ok]
    d={k:x[ok] for k,x in m.items()}
    w=np.ones(len(y))
    models=('H','R') if internal else ('H','R','U')
    coef=frozen if internal else {k:b.fit(d[k],y,w) for k in models}
    pr={k:b.predict(d[k],coef[k]) if internal else b.oof(d[k],y,d['fold'],w) for k in models}
    pr.update(F=d['F'],pre=d['pre'])
    z=dict(eligible=True,observed=s.band(len(y)),forecast_people=s.band(len(ok)) if (~ok).sum()>=50 else None,
        observed_rate=s.safe_ratio(ok.sum(),len(ok)),coef=s.rnd(coef['R'][-1]))
    for k,v in pr.items():
        z[k]=dict(r2=s.rnd(1-np.mean((y-v)**2)/y.var()),mae=s.rnd(abs(y-v).mean()),
            slope=s.rnd(np.mean((v-v.mean())*(y-y.mean()))/v.var()),bias=s.rnd((v-y).mean()))
    base=metrics(y,pr['H'],pr['R'],w)
    cis=resample(d,y,pr,internal,boot if boot else (4999 if internal else 1999))
    for i,key in enumerate(['gain','mae_gain']):z[key]=[s.rnd(a) for a in (base[i],*cis[i])]
    if not internal:z['weighted']=s.rnd(metrics(y,pr['H'],pr['R'],ipw(m,ok))[0])
    for name in ['strict','expanded']:
        real=t[name][ok]
        a=np.isfinite(real)
        z[name]=s.rnd(metrics(real[a],pr['H'][a],pr['R'][a],w[a])[0]) if a.sum()>=(75 if internal else 150) else None
    z['checks']=assess(z,internal)
    z['passed']=all(z['checks'].values())
    return z,coef
def save(out,f):
    txt=json.dumps(out,separators=(',',':'),allow_nan=False)
    with f.open('x') as stream:stream.write(txt)
    print(txt)
    print('D14_END',s.sha(f))
def run():
    check()
    tick=time.monotonic()
    dest=ROOT/'d14'
    dest.mkdir(mode=0o700,exist_ok=False)
    m,t=prepare('dev')
    if s.band(np.isfinite(t['main']).sum())!=400:raise ValueError('D13 population mismatch')
    out,coef=estimate(m,t)
    if out['passed']:
        f=dest/'frozen.npz'
        np.savez(f,H=coef['H'],R=coef['R'])
        (dest/'private.json').open('x').write(json.dumps(dict(fixed=s.sha(f),code=s.sha(Path(__file__)))))
    save(dict(dev=out,internal=None,elapsed=round(time.monotonic()-tick,3)),dest/'dev.json')
if __name__=='__main__':run()
