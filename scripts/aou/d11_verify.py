"""Independent development-only replay. No person-level output."""
from pathlib import Path
from math import log1p
from statistics import mean
import hashlib,json,time,os
import numpy as np
import pandas as pd
ROOT=Path.home()/'codas_v104_31c5d5ef'
def verify(f,digest):
    h=hashlib.sha256()
    with f.open('rb') as fp:
        for b in iter(lambda:fp.read(2**20),b''):h.update(b)
    if h.hexdigest()!=digest:raise ValueError('hash')
    return f
def rnd(x):return round(float(x),6)
def band(n):return int(n)//25*25
def pct(x):return [rnd(z) for z in np.percentile(x,[2.5,97.5])]
def extract(days,cut):
    w=[[],[],[]]
    for r in days:
        k=r['rel']
        if k is None or (r['nz'],r['dup'],r['copies'])!=(4,1,1):continue
        if 100<=r['st']<=45000 and cut<=r['wear']<=1440 and 0<=r['hi']<=r['wear']:
            block=(k+77)//42
            if (k+77)%42>27 or not 0<=block<3:raise ValueError('date')
            a,b=log1p(r['hi']),log1p(r['st'])
            w[block].append([a-b,a,b])
    if min(map(len,w))<14:return None
    early,pre,post=[[mean(t) for t in zip(*row)] for row in w]
    delta=post[0]-pre[0]
    pl=pre[0]-early[0]
    return [delta,pl,delta-pl,post[1]-pre[1],post[2]-pre[2],*pre]
def rx():
    root=ROOT/'discovery_d02'/'rx11'
    want=json.loads(verify(root/'rx11_result.json','3636cb9aaaaa82b86078036cfbe43715208aeed4988d186f81a667e0c1d6aa3a').read_text())
    f=verify(root/'dev.csv',json.loads((root/'qc.json').read_text())['dev'])
    groups={k:[[],[]] for k in ['main','strict','stable','clean']}
    for r in pd.read_csv(f).itertuples():
        if r.pid%10>=7:raise ValueError('split')
        days=json.loads(r.days_json)
        t=extract(days,900)
        if t is None:continue
        groups['main'][r.arm].append(t)
        if abs(t[4])<=.15:groups['stable'][r.arm].append(t)
        if r.history and not (r.mixed or r.acute):groups['clean'][r.arm].append(t)
        strict=extract(days,1200)
        if strict is not None:groups['strict'][r.arm].append(strict)
    for k,(c,b) in groups.items():
        names=['contrast','placebo','net','upper','steps','pre_X','pre_upper','pre_steps']
        diff=np.mean(b,axis=0)-np.mean(c,axis=0)
        for i,name in enumerate(names if k=='main' else names[:1]):
            if rnd(diff[i])!=want[k][name][0]:raise ValueError('parity')
    c,b=[np.array(g)[:,0] for g in groups['main']]
    if rnd(b.mean())!=want['main']['B'][0] or rnd(c.mean())!=want['main']['C'][0]:raise ValueError('arm')
    def omit(x):return (x.sum()-x)/(len(x)-1)
    widths=np.r_[omit(b)-c.mean(),b.mean()-omit(c)]
    rng=np.random.default_rng(110077)
    def boot(x):return rng.choice(x,(10000,len(x))).mean(1)
    return dict(parity=True,range_width=rnd(np.ptp(widths)),bootstrap=pct(boot(b)-boot(c)))
def steps():
    root=ROOT/'discovery_104a'
    want=json.loads(verify(root/'d10_aggregate.json','1588226314bc4b8af01e17809288ef02df09a48e3bec5a67247d72558ee377c2').read_text())
    meta=json.loads((root/'verified_manifest.json').read_text())
    sig=np.load(verify(root/'signals.npy',meta['signals.npy']),mmap_mode='r')
    z=np.load(verify(root/'keys.npz',meta['keys.npz']))
    dev=np.random.default_rng(105401).permutation(len(sig))[:int(.7*len(sig))]
    total=z['totals'][dev]
    vol=np.zeros(total.shape)
    n=np.zeros(total.shape)
    for j,i in enumerate(dev):
        pulse,step=sig[i]
        n[j]=np.count_nonzero(np.maximum(pulse,step)!=255,axis=-1)
        vol[j]=np.sum(step,axis=-1,where=step<=250,dtype=np.float64)
    out={}
    for k in [900,1200]:
        ok=np.isfinite(total)&(n>=k)
        d=np.where(ok,np.log((total+1)/(vol+1)),0)
        low=ok&(vol<100)
        m=want['steps'][str(k)]['days']
        if [band(ok.any(1).sum()),band(ok.sum()),rnd((abs(d)>np.log(1.10)).sum()/ok.sum()),rnd(low.sum()/ok.sum())]!=m:
            raise ValueError('day parity')
        if min(low.any(1).sum(),(ok&~low).any(1).sum())<50:raise ValueError('support')
        den=(d*d).sum(1)
        num=(d*d*low).sum(1)
        rng=np.random.default_rng(110077)
        draws=[]
        for _ in range(100):
            ix=rng.integers(len(den),size=(100,len(den)))
            draws.extend(num[ix].sum(1)/den[ix].sum(1))
        def support(event):
            person=event.any(1)
            if min(person.sum(),(ok.any(1)&~person).sum())<50:return None
            return [band(person.sum()),band(event.sum())]
        out[k]=dict(share=rnd(num.sum()/den.sum()),bootstrap=pct(draws),
            low_high=support(low&(total>=1000)),zero_high=support(ok&(vol==0)&(total>=1000)))
    return out
if __name__=='__main__':
    os.umask(0o077)
    t=time.monotonic()
    obj=dict(rx=rx(),steps=steps(),elapsed=round(time.monotonic()-t,3))
    txt=json.dumps(obj,separators=(',',':'),allow_nan=False)
    f=ROOT/'discovery_d02'/'rx11'/'audit.json'
    with f.open('x') as fp:fp.write(txt)
    print(txt)
    print('RX_AUDIT_END',hashlib.sha256(txt.encode()).hexdigest())
