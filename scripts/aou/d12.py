"""D12. No clinical outcomes or models. D05 support audit only in development."""
import time,json,os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom
if __package__:
    from . import d10 as a,d05 as b
else:
    import d10b as a,codas_d05 as b
ROOT=a.ROOT

def bounds(x,q):
    x=np.sort(x)
    n=len(x)
    lower=int(binom.ppf(.0125,n,q))
    upper=int(binom.ppf(.9875,n,q))+1
    if not (1<=lower<upper<=n and np.isfinite(x).all()):raise ValueError('interval')
    return [a.rnd(u) for u in (np.quantile(x,q),x[lower-1],x[upper-1])]

def measure(e,h):
    raw=e[a.ZONES].to_numpy(float)
    z=raw.sum(1)
    ok=e.hrfatburn_days.eq(90).to_numpy()&(raw>=0).all(1)&(z<=1440+1e-6)
    if ok.sum()<150:return None
    x=z[ok]-h[ok,-90:].mean(1)
    every=h[ok,-90:].min(1)>0
    return dict(n=a.band(len(x)),median=bounds(x,.5),p90=bounds(abs(x),.9),
                every_median=a.rnd(np.median(x[every])) if every.sum()>=100 else None)

def decision(d):
    return bool(d and d['median'][1]>30 and d['p90'][1]>120)

def support(mask,hit):
    event=mask&hit
    pos=event.any(1)
    if min(pos.sum(),(mask.any(1)&~pos).sum())<50:return None
    return [a.band(pos.sum()),a.band(event.sum()),a.rnd(event.sum()/mask.sum())]

def legacy(sig,dev,d,j,v):
    full=np.stack([(sig[i,1]==0).all(1) for i in dev])
    observed=np.zeros_like(full)
    low=observed.copy()
    for i,k in enumerate(dev):
        f=b.features(*sig[k])
        day=f[:,b.DAY].astype(int)
        observed[i,day]=f[:,b.VALID]==1
        low[i,day]=f[:,b.TARGET]==1
    low&=observed
    if a.band(observed.sum())!=50325 or round(low.sum()/observed.sum(),5)!=.12668:
        raise ValueError('D05 parity')
    discord=(v==0)&(d>=1000)
    return dict(complete=support((j>=1200)&np.isfinite(d),full&discord),
                low=support(low,discord),D05_parity=True)

def run():
    for mod,key in [(a,'14d5a76a7c424c85bb968c1df66a26c6194fa74224ec71c56e431f98ff65c800'),
                    (b,'1f5edd40394b1be4fc48c4ff63d93df60b451dfedfe88aab89d9f7b8cd96e423')]:
        if a.sha(Path(mod.__file__))!=key:raise ValueError('code')
    meta=json.loads((ROOT/'verified_manifest.json').read_text())
    f='v7_hba1c.timeline.csv'
    for name in [f,'keys.npz','signals.npy']:
        if a.sha(ROOT/name)!=meta[name]:raise ValueError('input')
    z=np.load(ROOT/'keys.npz')
    ids=z['ids']
    sig=np.load(ROOT/'signals.npy',mmap_mode='r')
    if sig.shape!=(len(ids),2,112,1440) or sig.dtype!=np.uint8: raise ValueError('shape')
    p=pd.read_csv(ROOT/f,usecols=a.KEY+['hrfatburn_days']+a.ZONES)
    dev,e=a.select(p,ids)
    h,j,v=a.extract(sig,dev)
    ref=ROOT/'d10_aggregate.json'
    if a.sha(ref)!='1588226314bc4b8af01e17809288ef02df09a48e3bec5a67247d72558ee377c2':raise ValueError('reference')
    old=json.loads(ref.read_text())
    if a.proxy(e,h,j)!=old['proxy'] or a.steps(z['totals'][dev],v,j,900)!=old['steps']['900']:raise ValueError('parity')
    x=measure(e,h)
    if not x or x['median'][0]<=30 or x['p90'][0]<=120:raise ValueError('screen')
    out=dict(dev=x,baseline=legacy(sig,dev,z['totals'][dev],j,v))
    chosen=np.setdiff1d(np.arange(len(ids)),dev)
    if np.intersect1d(dev,chosen).size or len(dev)+len(chosen)!=len(ids):raise ValueError('partition')
    ix=p[p.days_from_start.eq(p.locked_day)].set_index('person_index').loc[ids[chosen]]
    if not np.array_equal(ix.index.to_numpy(),ids[chosen]):raise ValueError('order')
    h,j,v=a.extract(sig,chosen)
    y=measure(ix,h)
    controls=a.steps(z['totals'][chosen],v,j,900)
    out.update(internal=y,passed=decision(y),controls={k:controls[k] for k in ('matched','med','excess')} if controls and 'matched' in controls else None)
    return out
if __name__=='__main__':
    os.umask(0o077)
    f=ROOT/'d12_measurement.json'
    if f.exists():raise SystemExit('already complete')
    start=time.monotonic()
    d=run()
    d['elapsed']=round(time.monotonic()-start,3)
    txt=json.dumps(d,separators=(',',':'),allow_nan=False)
    with f.open('x') as fp:fp.write(txt)
    print(txt)
    print('D12_END',a.sha(f))
