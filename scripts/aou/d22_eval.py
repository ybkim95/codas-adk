"""D22 verified aggregate-only stages, locked paired observation contrasts."""
import json,hashlib,os,time
from pathlib import Path
from statistics import NormalDist
import numpy as np
if __package__:
    from . import d22_support as a
    from codas.core.zone_operator import measure,check
    from codas.core.signal_overlap import precheck
    from codas.core.design_preflight import PairedPlan
else:
    import d22_check as a
    from d22_operator import measure,check
    from d22_overlap import precheck
    from d22_plan import PairedPlan
SUPPORT='0275cc373098025e327ff6981a38d45d5d43f5966851fd77fea4f2762b1398c0'
SPECS=dict(V='V',T00='day_halfLT_15',T01='excess_halfLT_15',T10='day_mv_15',T11='excess_mv_15')
CHECKS=('main','net','timing','stress','upper','anchors')
def ci(y,g,alpha=.005):
    a,b=y[g],y[~g]
    if min(len(a),len(b))<60 or not np.isfinite(y).all():raise ValueError('paired support')
    m=a.mean()-b.mean()
    h=NormalDist().inv_cdf(1-alpha/2)*np.sqrt(a.var(ddof=1)/len(a)+b.var(ddof=1)/len(b))
    return list(map(float,[m,m-h,m+h]))
def pair(d,mask,i=2):
    v=d.reshape(len(d),6,14)
    diff=np.where(mask,v[:,i+1]-v[:,i],0.)
    return diff.sum(1)/np.maximum(1,mask.sum(1))
def fit(y,g,x):
    z=np.column_stack([np.ones(len(g)),x])
    r=g.astype(float)-z@np.linalg.lstsq(z,g.astype(float),rcond=None)[0]
    if r@r<.01*len(g):raise ValueError('identifiability')
    return float((r@y)/(r@r))
def checks(r):
    t,lo,_=r['main']
    m=5 if r['name']=='V' else 2
    return dict(main=t>=m and lo>0,net=r['net'][1]>0,
        timing=max(map(abs,r['placebo']))<.5*t,stress=min(r['stress'])>=.5*t,
        upper=all(k is None or k>0 for k in r['strata']),
        anchors=all(x[1]>-l and x[2]<l for x,l in zip(r['controls'],[500,8,30])) and len(r['controls'])==3)
def analyze(d,keys):
    u=a.masks(d)
    use=u.pop('use')
    x=d[use]
    g=x[:,42,0]==1
    mask={k:y[use] for k,y in u.items()}
    dc=x[:,42,1]
    span,b,c,p,s,l,m=np.moveaxis(x[:,:,6:],2,0)
    raw=b+c+p
    def main(y):return pair(y,mask['main'])
    def early(y):return pair(y,mask['near'],0)
    with np.errstate(divide='ignore',invalid='ignore'):
        v=1440*raw/span
    activity=dict(mv=m,lt=l,halfLT=l*.5)
    signals={}
    for k in keys:
        expr=SPECS[k]
        if check(expr)!=1:raise ValueError('sign')
        signals[k]=measure(expr,v if k=='V' else raw,activity)
    ov=precheck(list(keys),np.column_stack([early(y) for y in signals.values()]),np.column_stack([early(s),early(span),early(m)]))
    n1,n0=int(g.sum()),int((~g).sum())
    plan=PairedPlan(n1*n0//(n1+n0),70.,0.,12.,10).assess()
    cov=np.column_stack([main(s),main(l),main(m),main(span),dc,x[:,42,2]])
    controls=[ci(main(y),g,.10) for y in [s,m,span]]
    rows={}
    for k,y in signals.items():
        effect=main(y);pl=early(y);late=pair(y,mask['late'],4)
        sensitivity=[]
        for key,minimum in [('strict',6),('tight',3)]:
            z=mask[key].sum(1)>=minimum
            sensitivity.append(ci(pair(y,mask[key])[z],g[z])[0])
        strata=[]
        for val in [0,1]:
            z=dc==val
            strata.append(ci(effect[z],g[z])[0] if min((z&g).sum(),(z&~g).sum())>=75 else None)
        row=dict(name=k,main=ci(effect,g),net=ci(effect-.5*(pl+late),g),
            placebo=[ci(t,g)[0] for t in [pl,late]],stress=sensitivity+[fit(effect,g,cov)],strata=strata,controls=controls)
        row['checks']=checks(row)
        row['passed']=all(row['checks'].values())
        rows[k]=row
    return dict(ov=ov,nneed=plan['n_required'],planning=plan['adequate_for_primary'],
        raw=ci(main(raw),g),arms=[float(main(v)[z].mean()) for z in [g,~g]],results=rows)
def chain(root,stage,report):
    lines=[]
    def record(k,state,value):
        nonlocal root
        line=json.dumps([root,stage,k,state,value],separators=(',',':'),allow_nan=False)
        root=hashlib.sha256(line.encode()).hexdigest()
        lines.append(line)
    record('study','support',report['qc'])
    if report['qc']['ready']:
        record('study','overlap',report['ov'])
        for k,r in report['results'].items():
            record(k,'passed' if r['passed'] else 'challenged',r)
    return ''.join(line+'\n' for line in lines)
def run(stage,keys,parent):
    os.umask(0o077)
    start=time.monotonic()
    if a.q.digest(Path(a.__file__))!='f0a2d3e7b86f44999692c36cc35244a6787f84653e545d53d35ebe73e525e227' or a.q.digest(a.OUT/'support.json')!=SUPPORT:raise ValueError('support')
    if stage=='dev':
        if keys!=tuple(SPECS) or parent!=SUPPORT:raise ValueError('slots')
    elif stage=='reserved':
        from d22_route import eligible
        if eligible()!=(keys,parent):raise ValueError('lock')
    else:raise ValueError('stage')
    log=a.OUT/(stage+'.jsonl')
    if log.exists() or log.with_suffix('.json').exists():raise ValueError('no repeat')
    x=a.panel(a.read(stage))
    qc=a.qc(x,stage)
    if stage=='dev':
        prev=json.loads((a.OUT/'support.json').read_text())
        prev.pop('elapsed')
        if qc!=prev:raise ValueError('replay')
    ans=dict(qc=qc)
    if qc['ready']:ans.update(analyze(x,keys))
    # Decisions are made on full precision. Round only if every Boolean replays unchanged.
    ans=json.loads(json.dumps(ans,allow_nan=False),parse_float=lambda x:round(float(x),5))
    if any(checks(r)!=r['checks'] for r in ans.get('results',{}).values()):raise ValueError('boundary precision')
    log.open('x').write(chain(parent,stage,ans))
    ans.update(events=a.q.digest(log),elapsed=round(time.monotonic()-start,4))
    a.save(stage,ans)
if __name__=='__main__':run('dev',tuple(SPECS),SUPPORT)
