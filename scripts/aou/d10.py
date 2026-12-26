"""D10. Read only existing V104a sensor bundle in Workbench."""
from pathlib import Path
import hashlib, json, os, time
import numpy as np
import pandas as pd

ROOT = Path.home() / 'codas_v104_31c5d5ef' / 'discovery_104a'
ZONES = ['hr'+z+'_minute_in_zone_mean' for z in ('fatburn','cardio','peak','outof')]
KEY = ['person_index','days_from_start','locked_day','index_wear_ok']
SHIFTS = [0,-1,1,-7,7]

def sha(f):
    h = hashlib.sha256()
    with f.open('rb') as s:
        for block in iter(lambda:s.read(2**20),b''):
            h.update(block)
    return h.hexdigest()

def select(p, ids):
    if not np.array_equal(ids,np.unique(ids)) or p[KEY].isna().any().any():
        raise ValueError('key integrity')
    p = p.sort_values(KEY[:2])
    if p.duplicated(KEY[:2]).any(): raise ValueError('duplicate')
    g = p.groupby(KEY[0])
    first = p[g.days_from_start.diff()>14].drop_duplicates(KEY[0])
    if (len(first)!=g.ngroups or not first.days_from_start.eq(first.locked_day).all()
        or g.locked_day.nunique().max()!=1):
        raise ValueError('first eligibility')
    ok = p.index_wear_ok.eq(1)&g.index_wear_ok.shift().eq(1)
    e = p[ok&p.days_from_start.eq(p.locked_day)]
    if not np.array_equal(e.person_index.to_numpy(),ids): raise ValueError('unpaired keys')
    dev = np.random.default_rng(105401).permutation(len(ids))[:int(.7*len(ids))]
    return dev,e.iloc[dev]

def band(n):
    return int(n)//25*25 if n>=50 else None

def rate(mask,event):
    yes,no = mask&event,mask&~event
    if min(x.reshape(len(x),-1).any(1).sum() for x in (yes,no))<50: return None
    return rnd(yes.sum()/mask.sum())

def rnd(x):
    return round(float(x),6)

def proxy(e,h,j):
    a = e[ZONES].to_numpy(float)
    z = a.sum(1)
    valid = e.hrfatburn_days.eq(90).to_numpy() & (a>=0).all(1) & (z<=1440+1e-6)
    if valid.sum()<50: return None
    def compare(m):
        obs = m[:,-90:].mean(1)
        d = (z-obs)[valid]
        return [rnd(np.median(d)),*[rnd(x) for x in np.percentile(abs(d),[50,90])],
                *[rate(valid,(z>=k)!=(obs>=k)) for k in (900,1200)]]
    return dict(n=band(valid.sum()),hr=compare(h),joint=compare(j))

def steps(d,v,j,cut):
    ok = np.isfinite(d)&(j>=cut)
    r = np.log1p(v)
    s = np.log1p(d)
    limit = np.log(1.10)
    if ok.any(1).sum()<50: return None
    res = dict(days=[band(ok.any(1).sum()),band(ok.sum()),rate(ok,abs(s-r)>limit),rate(ok,v<100)])
    cols = np.arange(7,d.shape[1]-7)
    offsets = cols[:,None]+np.array(SHIFTS)
    use = ok[:,offsets].all(2)
    keep = use.sum(1)>=14
    if keep.sum()>=50:
        delta = abs(s[:,offsets]-r[:,cols,None])
        x = np.nanmedian(np.where(use[:,:,None],delta,np.nan)[keep],axis=1)
        res.update(matched=[band(len(x)),band(use[keep].sum())],
            med=[rnd(t) for t in np.median(x,axis=0)],p90=[rnd(t) for t in np.percentile(x,90,axis=0)],
            excess=[rnd(t) for t in np.median(x[:,1:]-x[:,:1],axis=0)],
            large=[rate(np.ones(len(x),bool),u>limit) for u in x.T])
    return res

def extract(a,dev):
    def read(h,s):
        if (((h!=255)&((h<30)|(h>220))).any() or ((s!=255)&(s>250)).any()):
            raise ValueError('sensor')
        return (h!=255).sum(1),((s!=255)&(h!=255)).sum(1),np.where(s!=255,s,0).sum(1)
    h,j,v = np.stack([read(*a[i]) for i in dev],axis=-1).transpose(0,2,1)
    return h,j,v

def run():
    manifest = json.loads((ROOT/'verified_manifest.json').read_text())
    f = 'v7_hba1c.timeline.csv'
    for name in [f,'signals.npy','keys.npz']:
        if sha(ROOT/name)!=manifest[name]: raise ValueError('provenance')
    z = np.load(ROOT/'keys.npz')
    ids = z['ids']
    p = pd.read_csv(ROOT/f,usecols=KEY+['hrfatburn_days']+ZONES)
    dev,e = select(p,ids)
    a = np.load(ROOT/'signals.npy',mmap_mode='r')
    if a.dtype!=np.uint8 or a.shape!=(len(ids),2,112,1440): raise ValueError('shape')
    d = z['totals'][dev]
    if d.shape!=(len(e),112) or ((d<100)|(d>45000)).any(): raise ValueError('summary')
    h,j,v = extract(a,dev)
    return dict(dev=band(len(dev)),proxy=proxy(e,h,j),steps={k:steps(d,v,j,k) for k in (900,1200)})

if __name__=='__main__':
    os.umask(0o077)
    t=time.monotonic()
    out=run()
    out.update(elapsed=round(time.monotonic()-t,2),code=sha(Path(__file__)))
    txt=json.dumps(out,separators=(',',':'),allow_nan=False)
    f=ROOT/'d10_aggregate.json'
    with f.open('x') as fp: fp.write(txt)
    print(txt)
    print('D10_END',sha(f))
