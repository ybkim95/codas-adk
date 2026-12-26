"""Post hoc unit audit only, no scoring of reserved or clinical data."""
import os,time,json
import numpy as np
if __package__:
    from .d21_diag import b,eligible,reason
    from codas.core.sleep_units import main_quality
else:
    from d21_diag import b,eligible,reason
    from d21_sleep_units import main_quality
def qc(frame):
    rows=[]
    for p in frame.itertuples():
        if not p.colon or p.near or p.female not in [0,1]:continue
        d={r['rel']:r for r in json.loads(p.days_json)}
        if sum(d[t]['xs'] is not None for t in range(-35,-14))<12:continue
        triplet=[]
        for t in [-7,0,7]:
            r=d[t]
            a=main_quality(r)
            old=reason(r)
            s,e,bed,total=[r[k] for k in ['onset','finish','bed','xb']]
            mismatch=(None not in [s,e,bed,total] and total-(e-s)>5 and abs(e-s-bed)<=5)
            triplet.append([a=='length',a=='valid',old!='valid' and a=='valid',mismatch])
        rows.append(triplet)
    def delta(y):
        n=y.any(1).sum()
        if min(n,len(y)-n)<50:return None
        return round(float((2*y[:,1]-y[:,0]-y[:,2]).mean()*50),5)
    return dict(zip(['length','valid','rescored_qc_only','mixed'],map(delta,np.array(rows,dtype=int).transpose(2,0,1))))
if __name__=='__main__':
    os.umask(0o077)
    t=time.monotonic()
    eligible()
    if b.file_sha(b.a.OUT/'diag.json')!='631995d059b5fa12a1bd8a3dc691a1282978df43ae29cd4afed7b297dac91978':raise ValueError('diagnostic')
    r=qc(b.a.read('dev'))
    b.a.save('units',dict(r,elapsed=round(time.monotonic()-t,4)))
