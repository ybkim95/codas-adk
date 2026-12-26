"""Public design scenarios only. Rounded aggregate sizes, no individual inputs."""
from pathlib import Path
import json,sys
from statistics import NormalDist
import numpy as np
def scenario(n,r2,gain,seed,runs=2000):
    if not (n>20 and 0<=r2<1 and 0<=gain<1-r2): raise ValueError('variance')
    rng=np.random.default_rng(seed)
    counts=np.zeros(4)
    normal=NormalDist()
    for i in range(0,runs,100):
        b,z,e=rng.normal(size=(3,min(100,runs-i),n))*np.sqrt([r2,gain,1-r2-gain])[:,None,None]
        y=b+z+e
        s=(y-y.mean(1,keepdims=True))**2
        d=(z+e)**2-e**2
        v=s.mean(1)
        ratio=d.mean(1)/v
        err=(d-s*ratio[:,None]).std(1,ddof=1)/(v*np.sqrt(n))
        r=ratio-1.959964*err>.005
        m=np.abs(e).mean(1)<=.99*np.abs(z+e).mean(1)
        extra=rng.normal(size=e.shape) if gain==0 else z
        corr=lambda a:a-a.mean(1,keepdims=True)
        x,t=corr(extra),corr(z+e)
        stat=np.arctanh((x*t).sum(1)/np.sqrt((x*x).sum(1)*(t*t).sum(1)))*np.sqrt(n-18)
        a=stat>normal.inv_cdf(1-.025/12)
        counts+=np.array([r,m,r&m,r&m&a]).sum(1)
    return dict(n=n,base=r2,gain=gain,expected_mae=round(1-np.sqrt(1-gain/(1-r2)),6),
        lower_pass=counts[0]/runs,mae_pass=counts[1]/runs,both=counts[2]/runs,joint=counts[3]/runs)
def run(root):
    import hashlib
    p=root/'D04/results.txt'
    if hashlib.sha256(p.read_bytes()).hexdigest()!='c46cc45497155885c11d693ccf2cdce8be46a071025205f6da016b94c6d7dc63': raise ValueError('provenance')
    rows=[s.split() for s in p.read_text().splitlines()[1:7]]
    traits=['SBP','DBP','BMI','glucose','HDL','TG']
    result={t:[scenario(int(z[3]),float(z[7]),g,7070+i) for g in [0,.005,.01,.02,.04]] for i,(t,z) in enumerate(zip(traits,rows))}
    (root/'D07/oracle.json').open('x').write(json.dumps(result,indent=2))
    for k,v in result.items():print(k,[r['joint'] for r in v])
if __name__=='__main__': run(Path(sys.argv[1]))
