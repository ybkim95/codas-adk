"""Safe aggregate review in Workbench. No raw exceptions or listing private artifacts."""
import json,sys
import pandas as pd
import numpy as np
if __package__:
    from .v104_live import ROOT, TIB
else:
    from v104_live import ROOT, TIB

def load(name):
    return json.loads((ROOT/(name+'.json')).read_text())
def band(n):
    return int(n)//25*25 if n>=50 else 'suppressed'
def rnd(x):
    return round(float(x),5) if x is not None and np.isfinite(float(x)) else None
def vec(x):
    return list(map(rnd,x))
def quality():
    z=pd.read_csv(ROOT/'features.csv')
    if len(z)<100:
        raise ValueError('insufficient study size')
    q=load('quality')
    costs=load('costs')
    print("standard-rate USD",round(sum(x['billed'] for x in costs.values())*6.25/TIB,4))
    print("discordance among days with 1200+ step observations", rnd(q['discordance']))
    print("people contributing to discordance audit, lost 5m support",band((z.validDays>0).sum()),band(z.lost.sum()))
    mins=z[['joint','stepsOnly','hrOnly']].sum()
    print("joint / steps-only / HR-only shares of union",vec(mins/mins.sum()))
    print("zero step fraction of joint",rnd(z.zeros.sum()/mins.joint))
    info=np.load(ROOT/'keys.npz')['qc']
    for name,(n,d,b,gap) in zip(['HR','steps'],info):
        print(name,'duplicates/invalid/all-invalid rates',vec([d/(d+n),b/(n+d),gap/n]))
    for k in ['H1','H2']:
        r=q[k]
        print(k,"available, repeat subset, rho, SB, pass",band(q['coverage'][k]),band(r['n']),rnd(r['rho']),rnd(r['sb']),r['passed'])
        if q['coverage'][k]>=50:
            print(k,'q25/50/75',vec(z[k].quantile([.25,.50,.75])))
    print('days joint, days step medians',vec([z.jointDays.median(),z.stepDays.median()]))
    if 'pairs' in z and z.H1.notna().sum()>=50:
        print("paired median, cadence imbalance",vec([z.loc[z.H1.notna(),'pairs'].median(),z.balance.median()]))
    print("n rounded down to 25. No inferred small cells.")
def score():
    data=load('score')
    for k in ['H1','H2']:
        r=data[k]
        print(k,band(r['n']),r['blocked_by'])
        if r['n']<50:
            continue
        def detail(name,v):
            if v and v['n']>=50:
                print(name,band(v['n']),rnd(v['beta']),vec(v['ci']),rnd(v['p']))
            else:
                print(name,'unavailable')
        detail(k,r['primary'])
        print('holm',rnd(r['holm']),'stable n',band(r['stable_n']))
        for name in ['stable','opportunity','zone','no_conflict']:
            detail(name,r[name])
        for name,v in r['checks'].items():
            detail(name,v)
        p=r['perf']
        print('R2 clinical/raw/augmented/persistence/selected',vec(p['level_r2']),'slope',rnd(p['slope']))
        for name,v in p['vs'].items():
            print(name,rnd(v['gain']),vec(v['ci']),rnd(v['mae']),vec(v['mae_ci']),rnd(v['weighted']))
        print('refit gains vs raw',vec(p['refit_raw']))
if __name__=='__main__':
    {'quality':quality,'score':score}[sys.argv[1]]()
