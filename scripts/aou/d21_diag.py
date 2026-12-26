"""Post hoc. Recheck development only with a separate iteration over daily entries."""
import sys,os,time,json,math
from pathlib import Path
import numpy as np
if __package__:from .d21b_route import b,eligible
else:from d21b_route import b,eligible
def reason(r):
    sl,bed,start,end=(r[k] for k in ['xs','xb','onset','finish'])
    if sl is None:return 'missing'
    if None in [bed,start,end]:return 'incomplete'
    if not 60<=sl<=900 or not sl<=bed<=960:return 'duration'
    if end<60:return 'early'
    if end>840:return 'late'
    if not -600<=start<=360:return 'onset'
    if abs(end-start-bed)>5:return 'length'
    return 'valid'
def examine(frame,dev):
    rows=[]
    tags=['missing','incomplete','duration','early','late','onset','length','valid','daytime','high','both']
    same=True
    for p in frame.itertuples():
        if not p.colon or p.near or p.female not in [0,1]:continue
        d={r['rel']:r for r in json.loads(p.days_json)}
        if sum(d[t]['xs'] is not None for t in range(-35,-14))<12:continue
        days=[]
        for t in [-7,0,7,-3,-10,4,-1,-8,6]:
            r=d[t]
            tag=reason(r)
            pulse=all(960<=(d[u]['coverage'] or 0)<=1440 for u in (t-1,t))
            z=[tag==k for k in tags[:8]]+[r['xs'] is not None and (r['onset'] or 0)>=360 and (r['finish'] or 0)>r['onset'],
                tag=='missing' and pulse,tag=='missing' and r['sl'] is None]
            same &= z[0]==z[-1]
            days.append(z)
        rows.append(days[:3])
    v=np.array(rows,dtype=int)
    def delta(y):return round(float((2*y[:,1]-y[:,0]-y[:,2]).mean()*50),5)
    diff={k:delta(v[:,:,i]) for i,k in enumerate(tags)}
    for name,key in [('missing','V'),('high','high'),('both','both')]:
        if diff[name]!=dev['results'][key]['main'][0]:raise ValueError('disagree')
    if delta(v[:,:,1:7].sum(2))!=dev['extra']['quality']:raise ValueError('QC drift')
    def release(y):
        hits=y.any(1).sum()
        return delta(y) if min(hits,len(y)-hits)>=50 else None
    return dict(parity=True,same=bool(same),delta={k:release(v[:,:,i]) for i,k in enumerate(tags)})
if __name__=='__main__':
    os.umask(0o077)
    start=time.monotonic()
    eligible()
    out=examine(b.a.read('dev'),json.loads((b.a.OUT/'b_dev.json').read_text()))
    b.a.save('diag',dict(out,elapsed=round(time.monotonic()-start,4)))
