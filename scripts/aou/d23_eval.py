"""D23 participant-clustered within-person contrasts. No prediction claims."""
import json,hashlib,os,time
from statistics import NormalDist
from pathlib import Path
import numpy as np
if __package__:from . import d23_support as a
else:import d23_support as a
SUPPORT='225da3f664ddbf4889bcfb74dc97118a2321d8cb267b1e717141a7c4c7fcad4a'
KEYS=tuple(a.SPECS)
CHECKS=('level','timing','increment','robust','comparator')
CRIT=NormalDist().inv_cdf(1-.05/42)
def labels(p,stage):
    y=a.read(stage,'y')
    if not p[['pid','t']].equals(y[['pid','t']]):raise ValueError('misalignment')
    ok=p.units.isin(['10*3/uL','10*9/L'])&p.exact.ge(0)&y.anc.between(.05,80)&y.alc.between(.05,40)
    if not (np.array_equal(ok,p.valid.eq(1)) and np.array_equal(y.mcv.between(50,140),p.control.eq(1))):
        raise ValueError('eligibility drift')
    return y
def matrix(d,y,control=False):
    d=d.merge(y,on=['pid','t'],validate='one_to_one',how='left',sort=False)
    if not (d.anc.between(.05,80)&d.alc.between(.05,40)).all():raise ValueError('wrong label')
    d['ln']=np.log(d.anc)
    d['ll']=np.log(d.alc)
    d['ratio']=np.log(d.anc/d.alc)
    cols=['ratio','ln','ll']
    if control:
        if not d.mcv.between(50,140).all():raise ValueError('control')
        d['cm']=np.log(d.mcv);cols.append('cm')
    _,idx,n=np.unique(d.pid.to_numpy(),return_inverse=True,return_counts=True)
    if n.min()<2 or len(n)<100:raise ValueError('clusters')
    w=1/(n[idx]-1.)
    return d,a.centered(d,cols),a.design(d),idx,w
def pair(d,k,w):
    x=a.centered(d,['a'+k,'d'+k])
    sig=np.sqrt((w[:,None]*x**2).sum()/(2*len(np.unique(d.pid))))
    if not np.isfinite(sig) or sig<=1e-8:raise ValueError('constant')
    return x/sig
def estimate(x,y,c,ix,w):
    if not (np.isfinite(np.column_stack([x,y,c,w])).all() and (w>0).all()):raise ValueError('invalid')
    sw=np.sqrt(w[:,None])
    block=sw*np.column_stack([x,y])
    adj=sw*c
    res=block-adj@np.linalg.lstsq(adj,block,rcond=None)[0]
    x,y=res[:,:2],res[:,2:]
    if np.linalg.matrix_rank(x)!=2 or np.linalg.cond(x)>1000:raise ValueError('identification')
    inv=np.linalg.inv(x.T@x)
    beta=inv@(x.T@y)
    if not np.allclose(beta[:,0],beta[:,1]-beta[:,2],rtol=0,atol=1e-8):raise ValueError('components')
    u=y[:,0]-x@beta[:,0]
    scores=np.stack([np.bincount(ix,weights=col*u) for col in x.T],axis=1)
    g=len(scores)
    influence=scores@inv
    def ci(v):
        t=float(v@beta[:,0])
        h=float(np.linalg.norm(influence@v)*np.sqrt(g/(g-1))*CRIT)
        return [t,t-h,t+h]
    return ci(np.array([1,0])),ci(np.array([1,-1])),beta
def fit(m,k,plus=False):
    d,y,c,ix,w=m
    x=pair(d,k,w)
    if plus:
        if k=='V':raise ValueError('self')
        c=np.column_stack([c,pair(d,'V',w)])
    return estimate(x,y,c,ix,w)
def gates(row):
    t=row['level'][0]
    aug=row['added']
    if (aug is None)!=(row['name']=='V'):raise ValueError('increment')
    inc=aug is None or (aug[0]>=.02 and aug[1]>0)
    return dict(level=t>=.04 and row['level'][1]>0,timing=row['timing'][1]>0,
        increment=inc,robust=min(row['stress'])>=.4*t and min(row['stress'])>0,
        comparator=abs(row['control'][1])<.01 and row['control'][0]>=.4*t and row['control'][0]>0)
def evaluate(sets,y,keys):
    mats={k:matrix(d,y,k=='control') for k,d in sets.items() if k!='timed' or d.pid.nunique()>=100}
    stress=[k for k in ['strict','routine','timed'] if k in mats]
    out={}
    for k in keys:
        main,timing,b=fit(mats['main'],k)
        added=None if k=='V' else fit(mats['main'],k,True)[0]
        ctrl=fit(mats['control'],k)[2]
        r=dict(name=k,level=main,timing=timing,added=added,components=b[0,1:].tolist(),far=float(b[1,0]),
            stress=[fit(mats[j],k)[0][0] for j in stress],control=ctrl[0,[0,3]].tolist())
        r['checks']=gates(r)
        r['passed']=all(r['checks'].values())
        out[k]=r
    return out
def chain(stage,parent,qc,results):
    lines=[]
    def rec(k,state,data):
        nonlocal parent
        line=json.dumps([parent,stage,k,state,data],separators=(',',':'),allow_nan=False)
        lines.append(line)
        parent=hashlib.sha256(line.encode()).hexdigest()
    rec('study','support',qc)
    for k,r in results.items():rec(k,'passed' if r['passed'] else 'challenged',r)
    return ''.join(line+'\n' for line in lines)
def run(stage,keys,parent):
    os.umask(0o077)
    t=time.monotonic()
    if a.q.digest(a.ROOT/'support.json')!=SUPPORT or a.q.digest(Path(a.__file__))!='d408f5a847c0ef30b19ab8cf6ad8525c9d1cc68887094b81f3defdf439af848d':
        raise ValueError('support')
    if stage=='dev':
        if keys!=KEYS or parent!=SUPPORT:raise ValueError('family')
    elif stage=='reserved':
        from d23_route import eligible
        if eligible()!=(keys,parent) or not keys:raise ValueError('gate')
    else:raise ValueError('stage')
    f=a.ROOT/(stage+'.jsonl')
    if f.exists() or f.with_suffix('.json').exists():raise ValueError('no repeat')
    p=a.read(stage,'x')
    main,sets=a.cohorts(p)
    qc=a.qc(p,stage,main,sets)
    if stage=='dev':
        old=json.loads((a.ROOT/'support.json').read_text());old.pop('elapsed')
        if old!=qc:raise ValueError('changed support')
    rows={}
    if qc['ready']:
        rows=evaluate(sets,labels(p,stage),keys)
        rows=json.loads(json.dumps(rows,allow_nan=False),parse_float=lambda x:round(float(x),6))
        if any(gates(r)!=r['checks'] for r in rows.values()):raise ValueError('boundary rounding')
    f.open('x').write(chain(stage,parent,qc,rows))
    a.save(stage,dict(qc=qc,results=rows,events=a.q.digest(f),elapsed=round(time.monotonic()-t,4)))
if __name__=='__main__':run('dev',KEYS,SUPPORT)
