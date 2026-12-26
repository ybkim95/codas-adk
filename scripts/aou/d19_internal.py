"""D19 internal measurement only. Do not compute pulse/activity associations."""
import os,time,json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
if __package__:from . import d19_eval as v
else:import d19_eval as v
s=v.s
DEV='4ed6f34e920a77b8c98b5f54d6410565aff0dd09a57fa30c7c6289cd8c18f771'
def allow(d):
    if (set(d['results'])!=set(v.KEYS) or not d['measurement']['passed']
        or min(d['measurement']['main']['ci'][0]+d['measurement']['strict']['gap'])<=.2):return False
    for x in d['results'].values():
        if x['passed'] or x['checks']!=v.group_gates(x['interval'],x['probe'],x['cross']) or all(x['checks'].values()):return False
    return True
def independent(sample,ref):
    x,c,m,y=sample
    levels=[];changes=[]
    for var in (x[:,:,0],y[:,:,1]):
        pairs=[]
        for parity in [0,1]:
            w=np.arange(112).reshape(16,7)[parity::2].ravel()
            t=np.where(m[:,w],var[:,w],np.nan)
            pairs.append((np.nanmean(t,axis=1),np.nanmean(t[:,28:],axis=1)-np.nanmean(t[:,:28],axis=1)))
        levels.append(spearmanr(pairs[0][0],pairs[1][0])[0])
        changes.append(spearmanr(pairs[0][1],pairs[1][1])[0])
    if not np.allclose([levels,changes],[ref['level'],ref['change']],atol=1e-12,rtol=0):raise ValueError('rank verification')
def run():
    v.verify()
    if s.sha(Path(v.__file__))!='3007e82dc2593865c3fb27cdc63df8845418be3cd7896f7bcc1178c9a05427b9':raise ValueError('code')
    f=s.OUT/'dev.json'
    if s.sha(f)!=DEV or not allow(json.loads(f.read_text())):raise ValueError('development')
    (s.OUT/'measurement_once').open('x').close()
    a=s.build('internal',True)
    main,strict=v.select(a),v.select(a,True)
    n=len(main[0]);b=len(strict[0])
    if n<120 or b<75:return dict(eligible=False,passed=False)
    p=v.reliability(main)
    q=v.reliability(strict,0)
    independent(main,p)
    independent(strict,q)
    if n-b<50:q['n']=None
    return dict(eligible=True,main=p,strict=q,parity=True,passed=min(p['ci'][0]+q['gap'])>.20,associations=False)
if __name__=='__main__':
    os.umask(0o077)
    t=time.monotonic()
    s.emit(v.clean(dict(run(),elapsed=round(time.monotonic()-t,3))),'internal')
