"""Development-only comparator decomposition. No re-selection or change to D01 decisions."""
import hashlib
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold
import d01_run as d

def audit(f,s):
    k=s['id']
    f=f.dropna(subset=[k])
    cov=d.covariates(s)
    if not f.index.is_unique: raise ValueError('clustering')
    y=f.future_target.to_numpy(float)
    p=np.empty((len(f),4))
    clin=d.score.CLIN
    sets=[clin,clin+[k],cov,cov+[k]]
    for tr,te in KFold(5,shuffle=True,random_state=105402).split(y):
        for i,c in enumerate(sets):
            p[te,i]=d.score.fold_fit(f[c].to_numpy(float),y,tr,te)
    r=1-np.square(p-y[:,None]).mean(0)/y.var()
    return dict(clinical=r[0],rich=r[2],rich_gain=r[3]-r[2],lean_gain=r[1]-r[0])

def verify(reg,res):
    arr=[]
    for s in reg:
        k=s['id']
        z=res[k]
        c=z['clinical']
        row=[k]
        for name in ['dev','internal']:
            x,y=z[name]
            row.extend([x['n'],round(x['rho'],4),round(y['rho'],4),int(x['ok'] and y['ok'])])
        row.append(c['n'])
        if c['tested']:
            row.extend([round(x,4) for x in [c['beta'],c['p'],z['holm'],*[c['perf'][q] for q in ('gain','low','high','mae')]]])
            row.extend([int(c['direction']),sum(c['sensitivity'].values())])
        arr.append(row)
    print('aggregate-check',hashlib.sha256(json.dumps(arr).encode()).hexdigest())

def run():
    dest=d.ROOT.parent/'discovery_d01'
    r=json.loads((dest/'aggregate.json').read_text())
    if r['internal_clinical'] is not None or any(x['lead'] for x in r['results'].values()): raise ValueError('not closed')
    reg=d.specs()
    verify(reg,r['results'])
    sig,ids=d.inputs()
    x=pd.read_csv(dest/'private_features.csv',index_col='person_index',float_precision='round_trip')
    if not np.array_equal(ids,x.index): raise ValueError('key')
    f=d.clinical(ids[d.split(ids)],x)
    out={}
    for s in reg:
        k=s['id']
        c=r['results'][k]['clinical']
        if not c['tested']: continue
        v=audit(f,s)
        if abs(v['rich_gain']-c['perf']['raw'])>.000006: raise ValueError('misalignment')
        out[k]=v
    frame=pd.DataFrame(out).T
    print('clinical R2 / rich R2 / rich increment / clinical increment')
    for k,v in frame.iterrows():
        print(k,*np.round(v.to_numpy(),5))
    print('positive',int((frame.rich_gain>0).sum()),int((frame.lean_gain>0).sum()))
    (dest/'diagnostic.json').open('x').write(json.dumps(out))
if __name__=='__main__': run()
