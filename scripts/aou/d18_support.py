"""D18 only reads the separated covariates."""
import os,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
if __package__:
    from .d17_support import sha,parse,mask,band,precheck
    from codas.core.design_preflight import PairedPlan
else:
    from d17_support import sha,parse,mask,band,precheck
    from design_preflight import PairedPlan
ROOT=Path.home()/'codas_v104_31c5d5ef'/'discovery_d02'/'mood18'
def read(stage,visit,key,m):
    if stage not in ('dev','reserved') or visit not in ('a','b') or key not in ('x','y'):raise ValueError('file')
    k=stage+visit+key
    f=ROOT/(k+'.csv')
    if sha(f)!=m[k]:raise ValueError('drift')
    p=pd.read_csv(f)
    if (not p.pid.is_unique or not p.pid.is_monotonic_increasing or not (p.pid.mod(10).lt(7)==(stage=='dev')).all()
        or not (p.gap.eq(0) if visit=='a' else p.gap.between(60,300)).all()):raise ValueError('partition or timeline')
    return p
def load(stage,paired):
    m=json.loads((ROOT/'qc.json').read_text())
    if sha(ROOT.parent/'mood18.sql')!=m['source'] or sha(Path(__file__).with_name('d18_extract.py'))!=m['code']:
        raise ValueError('source')
    data=[]
    for visit in ('ab' if paired else 'a'):
        p=read(stage,visit,'x',m)
        if set(p)!=set('pid gap age female yr mo days_json'.split()):raise ValueError('schema')
        a=np.stack([parse(r) for r in p.days_json]) if len(p) else np.empty((0,28,6))
        data.append((a,p.drop(columns='days_json')))
    return data,m
def align(data,probe):
    sub=[]
    for a,p in data:
        k,u=mask(a,p,probe)
        sub.append((np.where(u[k,:,None],a[k],np.nan),p.loc[k].set_index('pid')))
    if len(sub)==1:return sub
    idx=sub[0][1].index.intersection(sub[1][1].index)
    pairs=[(a[p.index.get_indexer(idx)],p.loc[idx]) for a,p in sub]
    f,l=[p for _,p in pairs]
    if not f.female.equals(l.female) or not np.allclose((l.age-f.age)*365.25,l.gap,atol=.01):
        raise ValueError('paired timing')
    return pairs
def design(pairs):
    xs=[]
    markers=[]
    extra=[]
    for j,(a,p) in enumerate(pairs):
        sl=a[:,:,4]
        alt=np.arange(28)//7%2==0
        markers.append(np.column_stack([np.nanstd(t,1,ddof=1) for t in (sl,sl[:,alt],sl[:,~alt])]))
        v=np.nanmean(a,1)
        age=(p.age-50)/15
        st=v[:,0]/5000
        sleep=(v[:,4]-420)/60
        count=np.isfinite(sl)
        if j==0:xs.extend([age,age**2,p.female])
        else:xs.extend([p.gap/100,(p.gap/100)**2])
        month=(p.yr-2019)*12+p.mo
        xs.extend([*(month==t for t in range(1,49)),st,st**2,np.log(st),sleep,sleep**2,
            count.sum(1),count[:,:7].sum(1),v[:,3]])
        extra.extend([v[:,1],v[:,2],v[:,5]-v[:,4]])
    if len(pairs)>1:xs.append(markers[0][:,0])
    return np.column_stack(xs),markers[-1]-(markers[0] if len(pairs)>1 else 0),np.column_stack(extra)
def support(data,m):
    a,p=data[0]
    k,u=mask(a,p,'main')
    flow=[m['total'],m['both'],len(p),int(u.any(1).sum()),int(k.sum())]
    if any(a<b for a,b in zip(flow,flow[1:])):raise ValueError('flow')
    out=dict(flow=[band(t) if not i or flow[i-1]-t>=50 else None for i,t in enumerate(flow)])
    for j,key in enumerate(('first','change'),1):
        pairs=align(data[:j],'main')
        n=len(pairs[0][1])
        stress=min(len(align(data[:j],probe)[0][1]) for probe in ('strict','dense'))
        need=PairedPlan(max(n,1),1.,0.,.15,8).assess()['n_required']
        row=dict(n=band(n) if j==1 or k.sum()-n>=50 else None,need=need,stress200=stress>=200,ready=False)
        if n>=200 and row['n'] is not None:
            x,z,_=design(pairs)
            precheck(['P12'],z[:,[0]],x)
            row.update(rho=round(float(spearmanr(*z[:,1:].T)[0]),5),days=round(float(np.isfinite(pairs[-1][0][:,:,4]).sum(1).mean()),3),
                ready=n>=need and stress>=200)
        out[key]=row
    return out
def emit(o,name):
    dest=ROOT/(name+'.json')
    txt=json.dumps(o,separators=(',',':'),allow_nan=False)
    dest.open('x').write(txt)
    print(txt)
    print('D18_END',sha(dest))
if __name__=='__main__':
    os.umask(0o077)
    t=time.monotonic()
    emit(dict(support(*load('dev',True)),elapsed=round(time.monotonic()-t,3)),'support')
