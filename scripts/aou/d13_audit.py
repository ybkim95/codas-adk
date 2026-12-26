"""D13 same-data independent calculation plus one post hoc matched-days stress."""
import time,csv,json,math
from statistics import mean
from pathlib import Path
from scipy.stats import ttest_1samp
from scipy.optimize import linear_sum_assignment
import numpy as np
if __package__:
    from . import d13_eval as test
else:
    import d13_eval as test
s=test.source
DEV='ea5d7d29607b827ac798d03dce2998b6258cf4de43499e69f8b4aba68227e51c'
def guard():
    test.start()
    if s.sha(Path(test.__file__))!='70b65de8ae57fa2be65fbe0f70ef5f6325817001745e9b544457f6ba30b57ee3' or s.sha(s.ROOT/'effects_dev.json')!=DEV:
        raise ValueError('unverified score')
def paired(pre,early):
    # columns: log step, log mv/light. Invalid pairs cost more than all feasible costs combined.
    cost=np.abs(pre[:,None,0]-early[None,:,0])
    ok=cost<=math.log(1.10)
    i,j=linear_sum_assignment(np.where(ok,cost,100.0))
    good=ok[i,j]
    if good.sum()<2:return None
    return [*(early[j[good]]-pre[i[good]]).mean(0),early[:,1].mean()-pre[:,1].mean()]
def challenge(a,r):
    u,m=s.masks(a,r,'main')
    paired_rows=[]
    for x,y in zip(a[m],u[m]):
        t=np.log1p(x[...,:3])
        vals=np.stack([t[...,0],t[...,2]-t[...,1]],axis=2)
        delta=paired(vals[:2][y[:2]],vals[2][y[2]])
        if delta is not None:paired_rows.append(delta)
    n=len(paired_rows)
    if n<50 or m.sum()-n<50:return dict(qualified=False)
    st,ratio,raw=np.array(paired_rows).T
    def summary(x):
        interval=ttest_1samp(x,0).confidence_interval(.95)
        return [s.rnd(x.mean()),s.rnd(interval.low),s.rnd(interval.high)]
    contrast=summary(ratio)
    return dict(n=s.band(n),retained=s.rnd(n/m.sum()),matched=contrast,steps=summary(st),unmatched=summary(raw),
        qualified=bool(n>=75 and abs(st.mean())<.02 and contrast[2]<-.05))
def block(row,probe):
    vals=[[],[],[],[]]
    for d in json.loads(row['days_json']):
        k=d['rel']
        if k is None or (d['nz'],d['dup'],d['copies'])!=(4,1,1):continue
        if not all(d[n] is not None for n in ['wear','st','lt','mv']):continue
        if d['wear']<(1200 if probe=='strict' else 900) or d['wear']>1440:continue
        if min(d['lt'],d['mv'])<0 or d['lt']+d['mv']>1440:continue
        if not (0 if probe=='all_steps' else 1000 if probe=='thousand' else 100)<=d['st']<=45000:continue
        week=0 if k<=-57 else 1 if k<0 else 2 if k<=7 else 3
        st,light,mv=[math.log(1+d[n]) for n in ('st','lt','mv')]
        vals[week].append([st,mv-light,mv,light])
    if probe=='no_later' and int(row['again']):return None
    if probe=='first_only':vals=vals[:3]
    if min(map(len,vals))<4:return None
    return [[mean(x) for x in zip(*w)] for w in vals]
def verify(stage,results):
    f=s.ROOT/(stage+'.csv')
    if s.sha(f)!=json.loads((s.ROOT/'qc.json').read_text())[stage]:raise ValueError('panel')
    with f.open() as fp:rows=list(csv.DictReader(fp))
    if len({r['pid'] for r in rows})!=len(rows) or not all((int(r['pid'])%10<7)==(stage=='dev') for r in rows):raise ValueError('overlap')
    def check(x,vec):
        interval=ttest_1samp(x,0).confidence_interval(.975)
        if not np.allclose([x.mean(),interval.low,interval.high],vec,atol=5.01e-7,rtol=0):raise ValueError('estimate')
    for name in ('main','strict','thousand','no_later','all_steps','first_only'):
        values=np.array([v for row in rows if (v:=block(row,name)) is not None])
        for col,key in enumerate(('R','L')):
            o=results[key]
            if not o['eligible']:continue
            x=values[:,:,col]
            m=x[:,2]-x[:,1]
            if name=='main':
                p=x[:,1]-x[:,0]
                for z,v in [('primary',m),('placebo',p),('net',m-p),('rebound',x[:,3]-x[:,2]),('remaining',x[:,3]-x[:,1])]:
                    check(v,o[z])
                if col==1:
                    check(values[:,2,2]-values[:,1,2],o['mv'])
                    check(values[:,2,3]-values[:,1,3],o['light'])
            else:
                check(m,o[name][0])
                if name!='first_only' and abs((x[:,3]-x[:,2]).mean()-o[name][1])>5.01e-7:raise ValueError('rebound')
    for key in ('R','L'):
        x=results[key]
        if not x['eligible']:continue
        if x['checks']!=test.assess(x,key) or x['passed']!=all(x['checks'].values()):raise ValueError('gate')
    return True
if __name__=='__main__':
    guard()
    tick=time.monotonic()
    v=json.loads((s.ROOT/'effects_dev.json').read_text())
    if not all(v[k]['passed'] for k in ('R','L')):raise ValueError('unexpected result')
    parity=verify('dev',v)
    x=challenge(*s.load('dev'))
    s.emit(dict(parity=parity,volume=x,elapsed=round(time.monotonic()-tick,3)),s.ROOT/'audit13.json')
