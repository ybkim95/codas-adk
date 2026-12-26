"""D17 development support. Deliberately does not load response values."""
import os,json,time,hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
if __package__:from codas.core.signal_overlap import precheck
else:from signal_overlap import precheck
ROOT=Path.home()/'codas_v104_31c5d5ef'/'discovery_d02'/'survey17'
KEYS=('P02','P11','P12')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def parse(r):
    a=np.full((28,6),np.nan)
    seen=set()
    for item in json.loads(r):
        if set(item)!={'lagday','st','lt','mv','wear','bed','sl'}:raise ValueError('fields')
        t=item['lagday']
        if type(t)!=int or not 1<=t<=28 or t in seen:raise ValueError('date')
        seen.add(t)
        if None in item.values():continue
        st,lt,mv,w,sl,bed=[item[k] for k in ['st','lt','mv','wear','sl','bed']]
        if (100<=st<=45000 and min(lt,mv)>=0 and lt+mv<=1440 and 900<=w<=1440
            and 180<=sl<=960 and sl<=bed<=1100):a[t-1]=[st,lt,mv,w,sl,bed]
    return a
def load(stage):
    if stage not in ['dev','reserved']:raise ValueError('stage')
    f=ROOT/(stage+'x.csv')
    m=json.loads((ROOT/'qc.json').read_text())
    if sha(f)!=m[stage+'x'] or sha(ROOT.parent/'survey17.sql')!=m['source'] or sha(Path(__file__).with_name('d17_extract.py'))!=m['code']:
        raise ValueError('receipts')
    p=pd.read_csv(f).sort_values('pid').reset_index(drop=True)
    if (set(p)!=set(['pid','age','female','yr','mo','days_json']) or not p.pid.is_unique
        or not (p.pid.mod(10).lt(7)==(stage=='dev')).all() or not p.age.between(18,88).all()
        or not p.mo.between(1,12).all()):raise ValueError('panel')
    return np.stack([parse(r) for r in p.days_json]),p.drop(columns=['days_json']),m
def mask(a,p,probe):
    if probe not in ('main','strict','dense'):raise ValueError('probe')
    u=a[:,:,3]>=(1200 if probe=='strict' else 900)
    a1=np.arange(28)//7%2==0
    k=(u.sum(1)>=(21 if probe=='dense' else 14))&p.female.isin([0,1]).to_numpy()
    for w in [a1,~a1]:k&=u[:,w].sum(1)>=3
    return k,u
def markers(a):
    steps,lt,mv,wear,sl,bed=a.transpose(2,0,1)
    return np.column_stack([np.nanstd(np.log1p(steps),1,ddof=1),np.nanmean(np.log1p(bed-sl),1),np.nanstd(sl,1,ddof=1)])
def design(a,p,probe='main'):
    k,u=mask(a,p,probe)
    a=np.where(u[k,:,None],a[k],np.nan)
    p=p.loc[k]
    v=np.nanmean(a,axis=1)
    age=(p.age.to_numpy()-50)/15
    st=v[:,0]/5000
    sl=(v[:,4]-420)/60
    mo=p.mo.to_numpy()*np.pi/6
    yr=p.yr.to_numpy()-2020
    x=np.column_stack([age,age**2,p.female,yr,yr**2,np.cos(mo),np.sin(mo),st,st**2,np.log(st),
          sl,sl**2,u[k].sum(1),v[:,3],u[k,:7].sum(1)])
    alt=np.arange(28)//7%2==0
    return k,x,markers(a),markers(a[:,alt]),markers(a[:,~alt])
def band(n):return (int(n)//25)*25 if n>=50 else None
def qc(a,p,m):
    k,u=mask(a,p,'main')
    flow=[m['total'],m['both'],len(p),int(u.any(1).sum()),int(k.sum())]
    if any(flow[i]<flow[i+1] for i in range(4)):raise ValueError('flow')
    cens=[band(n) if i==0 or flow[i-1]-n>=50 else None for i,n in enumerate(flow)]
    if k.sum()<200:return dict(flow=cens,ready=False)
    _,x,z,u1,u2=design(a,p)
    overlap=precheck(KEYS,z,x)
    rho=[round(float(spearmanr(v,w)[0]),5) for v,w in zip(u1.T,u2.T)]
    stress=min(mask(a,p,q)[0].sum() for q in ('strict','dense'))>=200
    return dict(flow=cens,split=rho,overlap=overlap,days=round(float(u[k].sum(1).mean()),3),
          stress200=bool(stress),ready=bool(stress and k.sum()>=500 and not overlap['overlap']))
def emit(o,name):
    dest=ROOT/(name+'.json')
    txt=json.dumps(o,separators=(',',':'),allow_nan=False)
    dest.open('x').write(txt)
    print(txt)
    print('D17_END',sha(dest))
if __name__=='__main__':
    os.umask(0o077)
    t=time.monotonic()
    emit(dict(qc(*load('dev')),elapsed=round(time.monotonic()-t,3)),'support')
