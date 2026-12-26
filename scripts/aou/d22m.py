"""Fixed pulse classification illustration, no person-specific thresholds."""
import os,time,json
from pathlib import Path
import numpy as np
if __package__:from . import d19_support as s
else:import d19_support as s
CUTS=np.array([75,80,85,90,95,100,110,120,130,140,150])
def calc(h,steps,total):
    if (h.shape!=(112,1440) or steps.shape!=h.shape or total.shape!=(112,) or
        ((h!=255)&((h<30)|(h>220))).any() or ((steps!=255)&(steps>250)).any()):raise ValueError('minutes')
    present=h!=255
    count=present.sum(1)
    joint=present&(steps!=255)
    daily=np.where(steps==255,0,steps).sum(1)
    ok=(daily>=100)&(daily<=45000)&(total>=100)&(total<=45000)
    ok&=np.abs(np.log1p(daily)-np.log1p(np.where(ok,total,0)))<=np.log(1.1)
    def counts(mask):
        day,minute=np.nonzero(mask)
        indices=day*256+h[day,minute].astype(int)
        return np.bincount(indices,minlength=112*256).reshape(112,256)[:,CUTS-1]
    raw=counts(present)
    low=counts(joint&(steps<=5))
    def summary(n):
        mask=ok&(joint.sum(1)>=n)
        if mask.sum()<28:return None
        scale=1440/count[mask,None]
        return np.stack([raw[mask],raw[mask]*scale,low[mask]*scale]).mean(1)
    return summary(960),summary(1200)
def run():
    os.umask(0o077)
    start=time.monotonic()
    if s.sha(Path(s.__file__))!='c3eade65296bfadd423e4ccab0999e0b23a97ed38a71b570370442bb64f2a1a0':raise ValueError('source')
    sig,ix,tot=s.read('dev')
    rows=[calc(*sig[i],u) for i,u in zip(ix,tot)]
    out={'grid':CUTS.tolist()}
    for j,k in enumerate(['main','strict']):
        d=np.asarray([r[j] for r in rows if r[j] is not None])
        if len(d)<300:raise ValueError('support')
        out[k]=dict(n25=len(d)//25*25 if not j or len(rows)-len(d)>=50 else None,values=d.mean(0).round(3).tolist())
    if abs(sum(r[0] is not None for r in rows)-sum(r[1] is not None for r in rows))<50:out['strict']['n25']=None
    out['elapsed']=round(time.monotonic()-start,4)
    folder=s.ROOT.parent/'d22m'
    folder.mkdir(mode=0o700,exist_ok=False)
    f=folder/'summary.json'
    txt=json.dumps(out,separators=(',',':'),allow_nan=False)
    f.open('x').write(txt)
    print(txt)
    print('D22_END',s.sha(f))
if __name__=='__main__':run()
