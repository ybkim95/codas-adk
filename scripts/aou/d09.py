"""Separate sensor QC, never join panels, no effect estimates."""
import json,os,time
from pathlib import Path
import numpy as np
import pandas as pd
if __package__:
    from .d05 import sha,band
else:
    from codas_d05 import sha,band
ROOT=Path.home()/'codas_v104_31c5d5ef'
def rate(a,b):
    b=a&b
    if min(np.any(b,1).sum(),np.any(a&~b,1).sum())<50:return None
    return round(float(b.sum()/a.sum()),6)
def stats(mask,comparisons):
    n=mask.any(1).sum()
    if n<50:return None
    return [band(n),band(mask.sum()),*[rate(mask,test) for test in comparisons]]
def stratify(mask,v,tests):
    return [stats(mask&(v==0),tests),stats(mask&(v>0)&(v<100),tests),stats(mask&(v>=100),tests)]
def read_day(raw):
    a=np.full((54,4),np.nan)
    for r in json.loads(raw):
        lag=r['lagday']
        if lag is None or not 67<=lag<=120:continue
        if r['nz']==4 and r['copies']==1 and r['dup']==1 and 900<=r['wear']<=1440:
            a[lag-67]=[r['st'],r['wear'],r['z'],None if r['lt'] is None or r['mv'] is None else r['lt']+r['mv']]
    return a
def daily():
    root=ROOT/'discovery_d02'/'events08'
    f=root/'dev.csv'
    if sha(f)!=json.loads((root/'qc.json').read_text())['dev']:raise ValueError('panel')
    p=pd.read_csv(f)
    if not p.pid.mod(10).lt(7).all(): raise ValueError('partition')
    p=p[p.event_flag==1]
    if not p.pid.is_unique: raise ValueError('duplicate')
    v,h,z,a=np.stack([read_day(raw) for raw in p.days_json],axis=-1).transpose(1,2,0)
    ok=np.isfinite(v)
    if np.isfinite(a[ok]).mean()<.99: raise ValueError('activity data')
    base=[h>=1200,z>=30,(h==1440)&(z==0)]
    strata=stratify(ok,v,base)
    for group,mask in zip(strata,[v==0,(v>0)&(v<100),v>=100]):
        if group:group.append(rate(ok&mask&np.isfinite(a),a>0))
    return dict(all=stats(ok,[v<100]),groups=strata)
def minute(h,s):
    valid=s<255
    return np.stack([(h<255).sum(1),((h<255)&valid).sum(1),np.where(valid,s,0).sum(1)],axis=1)
def minute_qc():
    root=ROOT/'discovery_104a'
    meta=json.loads((root/'verified_manifest.json').read_text())
    for k in ['signals.npy','keys.npz']:
        if sha(root/k)!=meta[k]:raise ValueError('array')
    z=np.load(root/'keys.npz')
    ids=z['ids']
    if not np.array_equal(ids,np.unique(ids)):raise ValueError('order')
    dev=np.random.default_rng(105401).permutation(len(ids))[:int(.7*len(ids))]
    sig=np.load(root/'signals.npy',mmap_mode='r')
    daily=z['totals'][dev]
    if sig.shape!=(len(ids),2,112,1440) or daily.shape!=(len(dev),112):raise ValueError('shape')
    h,j,v=np.stack([minute(*sig[i]) for i in dev],axis=-1).transpose(1,2,0)
    has=np.isfinite(daily)
    if (daily[has]<100).any():raise ValueError('pre-filter')
    out=dict(pulse=stats(h>=900,[j<900]))
    for cut in [900,1200]:
        ok=j>=cut
        out[str(cut)]=dict(all=stats(ok,[v<100]),groups=stratify(ok,v,[has,daily>=1000]),
            converse=stats(ok&(v>=1000),[~has]))
    return out
if __name__=='__main__':
    os.umask(0o077)
    start=time.monotonic()
    a=daily()
    b=minute_qc()
    txt=json.dumps(dict(daily=a,minute=b,elapsed=round(time.monotonic()-start,2)),separators=(',',':'),allow_nan=False)
    f=ROOT/'discovery_d09.json'
    f.open('x').write(txt)
    print(txt)
    print('D09_END',sha(f))
