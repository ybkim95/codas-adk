"""Independent H/R point calculation before one D14 internal forecast."""
from pathlib import Path
import json,math,time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score,mean_absolute_error
if __package__:
    from . import d14_eval as e
else:
    import d14_eval as e
b,s=e.b,e.s
DEST=e.ROOT/'d14'
DEV='85064b4750775f6b6d3e59ab0a0bc6e8fe7456978dab67d7942ceeba0c1f015e'
def ref_days(raw,duration):
    vals=[[],[],[],[]]
    for r in json.loads(raw):
        k=r['rel']
        if k is None or (r['copies'],r['nz'],r['dup'])!=(1,4,1):continue
        st,lt,mv,wear=[r[q] for q in ['st','lt','mv','wear']]
        if None in (st,lt,mv,wear) or min(lt,mv)<0 or lt+mv>1440 or not 100<=st<=45000 or not 900<=wear<=1440:continue
        j=0 if k<=-57 else 1 if k<0 else 2 if k<=7 else 3
        day=k+[63,35,-1,-29][j]
        if day not in range(7):raise ValueError('period')
        vals[j].append([math.log(st+1),math.log(lt+1),math.log(mv+1),wear,day])
    if any(len(z)<4 for z in vals[:3]):return None
    weeks=[np.asarray(z) for z in vals[:3]]
    pre=np.vstack(weeks[:2])
    row=[math.log(1+duration)]
    for i in range(3):row.extend(v[:,i].mean() for v in weeks[:2])
    row.extend(pre[:,:3].std(0))
    row.extend(map(len,weeks))
    for i in [3,4]:row.extend(v[:,i].mean() for v in weeks)
    row.extend([weeks[2][:,0].mean(),pre[:,0].mean()])
    row.append(np.asarray(vals[3])[:,0].mean() if len(vals[3])>=4 else np.nan)
    return row
def alternate(p):
    a=np.array([v for x in p.itertuples() if (v:=ref_days(x.days_json,x.duration)) is not None])
    ids=np.random.default_rng(14071).permutation(np.arange(len(a))%5)
    ok=np.isfinite(a[:,-1])
    x=a[ok]
    return dict(H=x[:,:19],R=x[:,:20],S=x[:,[0,20,19]],pre=x[:,20],y=x[:,21],fold=ids[ok])
def trained(x,y):
    scale=StandardScaler().fit(x)
    model=Ridge(alpha=.02*len(y),solver='svd').fit(scale.transform(x),y)
    return scale,model
def fitall(d,coef):
    trained_models={}
    for k in ('H','R','S'):
        scale,model=trained(d[k],d['y'])
        z=model.coef_/scale.scale_
        values=np.r_[model.intercept_-z@scale.mean_,z]
        if k in coef:np.testing.assert_allclose(coef[k],values,rtol=1e-7,atol=1e-8)
        trained_models[k]=(scale,model)
    return trained_models
def verify(d,summary,trained_models=None):
    y=d['y']
    if summary['observed']!=s.band(len(y)):raise ValueError('size')
    delta=y-d['pre']
    report={}
    for k in ('H','R','S'):
        x=d[k]
        if trained_models is None:
            pr=np.empty(len(y))
            for j in range(5):
                v=d['fold']==j
                scale,model=trained(x[~v],y[~v])
                pr[v]=model.predict(scale.transform(x[v]))
        else:
            scale,model=trained_models[k]
            pr=model.predict(scale.transform(x))
        r2=s.rnd(r2_score(y,pr))
        if k!='S' and (r2!=summary[k]['r2'] or s.rnd(mean_absolute_error(y,pr))!=summary[k]['mae']):
            raise ValueError('point parity')
        raw=abs(np.exp(pr)-np.exp(y))
        report[k]=dict(r2=r2,steps_mae=s.rnd(raw.mean()),steps_median=s.rnd(np.median(raw)),
            change_r2=s.rnd(r2_score(delta,pr-d['pre'])),vs_no_change=s.rnd(1-np.mean((y-pr)**2)/np.mean(delta**2)))
    return report
def run():
    e.check()
    tick=time.monotonic()
    if s.sha(DEST/'dev.json')!=DEV:raise ValueError('development')
    receipt=json.loads((DEST/'private.json').read_text())
    if receipt['code']!=s.sha(Path(e.__file__)) or receipt['code']!='a8d3e7ff37666f49b7c003e809d69a4754b338e60e91d879bad2d4b4f84e85aa':
        raise ValueError('model code')
    if receipt['fixed']!=s.sha(DEST/'frozen.npz'):raise ValueError('frozen')
    dev=json.loads((DEST/'dev.json').read_text())['dev']
    if not dev['passed'] or not all(e.assess(dev,False).values()):raise ValueError('gate')
    coef=dict(np.load(DEST/'frozen.npz',allow_pickle=False))
    d=alternate(b.records('dev'))
    fixed=fitall(d,coef)
    parity=verify(d,dev)
    path=DEST/'internal.json'
    if path.exists():raise ValueError('already complete')
    with (DEST/'started').open('x') as fp:
        json.dump(dict(code=s.sha(Path(__file__)),audit=parity,simple=[fixed['S'][0].mean_.tolist(),
            fixed['S'][0].scale_.tolist(),fixed['S'][1].coef_.tolist(),fixed['S'][1].intercept_]),fp)
    m,t=e.prepare('reserved')
    if s.band(np.isfinite(t['main']).sum())!=175:raise ValueError('population')
    out,_=e.estimate(m,t,coef)
    bcheck=verify(alternate(b.records('reserved')),out,fixed)
    e.save(dict(internal=out,dev_context=parity,internal_context=bcheck,parity=True,
        elapsed=round(time.monotonic()-tick,3)),path)
if __name__=='__main__':run()
