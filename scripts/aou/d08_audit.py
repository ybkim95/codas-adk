"""One diagnostic on development data only. No new visits or revised outcomes."""
import hashlib,json,math,os,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
ROOT=Path.home()/'codas_v104_31c5d5ef'/'discovery_d02'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def reconstruct(rows):
    kept={}
    for key,flag,raw in rows:
        record={}
        for r in json.loads(raw):
            lag=r['lagday']
            if lag is None or r['copies']!=1 or r['nz']!=4 or r['dup']!=1: continue
            if 900<=r['wear']<=1440:
                if lag in record or not 1<=lag<=120:raise ValueError('bad day')
                record[lag]=[float(r['st']),float(r['z']),float(r['wear'])]
        if flag in kept.setdefault(key,{}):raise ValueError('duplicated index')
        kept[key][flag]=record
    hist=[row for g in kept.values() for j,row in g[1].items() if j>=67]
    h=np.asarray(hist)
    s=np.log1p(h[:,0])
    x=np.array([s*0+1,s,s**2,h[:,2]/1440]).T
    coef=np.linalg.solve(x.T@x,x.T@np.log1p(h[:,1]))
    def transformed(day):
        st,z,w=day
        x=math.log1p(st)
        return np.array([x,math.log1p(z)-np.dot([1,x,x*x,w/1440],coef)])
    a=[]
    flags=[]
    for g in kept.values():
        if len(g)!=2:continue
        eligible=[j for j in (1,2,3) if all(j+k in g[v] for k in (0,28,56) for v in [0,1])]
        if len(eligible)<2:continue
        low=min(g[v][j+k][0] for v in (0,1) for j in eligible for k in [0,28,56])<100
        a.append(np.mean([transformed(g[1][j])-transformed(g[0][j])+transformed(g[0][j+28])-transformed(g[1][j+28]) for j in eligible],axis=0))
        flags.append(low)
    return np.array(a),np.array(flags)
def influence(x,low,margin):
    mass=(x-x.mean())**2
    mass/=mass.sum()
    n=len(x)
    omitted=(x.sum()-x)/(n-1)
    approx=((norm.ppf(.9875)+norm.ppf(.80))*x.std(ddof=1)/margin)**2
    return dict(top=round(float(np.sort(mass)[-math.ceil(n/10):].sum()),5),
        low_mass=round(float(mass[low].sum()),5) if min(sum(low),sum(~low))>=50 else None,
        omit=np.round([omitted.min(),omitted.max()],6).tolist(),illustrative_n=int(math.ceil(approx/25)*25))
def run():
    t0=time.monotonic()
    os.umask(0o077)
    path=ROOT/'test08'/'aggregate.json'
    qc=json.loads((ROOT/'events08'/'qc.json').read_text())
    f=ROOT/'events08'/'dev.csv'
    if sha(path)!='06204fb962a21fa96301add189ff85ba007af7f67639e43a0bcbd1422272efff' or sha(f)!=qc['dev']:
        raise ValueError('unexpected inputs')
    old=json.loads(path.read_text())
    if old['internal'] is not None: raise ValueError('unexpected exposure')
    p=pd.read_csv(f)
    if not (p.pid%10<7).all(): raise ValueError('scope')
    a,low=reconstruct(p[['pid','event_flag','days_json']].itertuples(index=False,name=None))
    out=dict(low_fraction=round(float(low.mean()),5) if min(sum(low),sum(~low))>=50 else None)
    for k,x,m in zip(['R','L'],a.T,[.05,.03]):
        n,ci=old['dev'][k]['main']
        if old['dev'][k]['passed'] or len(a)//25*25!=n or abs(x.mean()-ci[0])>5.01e-7:
            raise ValueError('parity')
        out[k]=influence(x,low,m)
    out.update(parity=True,elapsed=round(time.monotonic()-t0,2))
    txt=json.dumps(out,separators=(',',':'),allow_nan=False)
    dest=ROOT/'test08'/'alignment.json'
    dest.open('x').write(txt)
    print(txt)
    print('D08_AUDIT',sha(dest))
if __name__=='__main__':run()
