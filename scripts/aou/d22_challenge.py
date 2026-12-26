"""Separate row-wise implementation of V and matched tests. Both stages required."""
import json,os,time,math
from statistics import NormalDist
import numpy as np
if __package__:from .d22_route import eligible,e
else:from d22_route import eligible,e
def remeasure(p):
    out=[]
    for s in p.days_json:
        r={v['rel']:v for v in json.loads(s)}
        def vals(v,fields):return tuple(v[k] for k in fields.split())
        def drops(v):return vals(v,'df dc dp')
        def gaps(v):return vals(v,'gf gc gp')
        delta=drops(r[0])
        edge=gaps(r[-1])
        if not set(edge)<={0,1}:continue
        if any(gaps(v)!=edge or drops(v)!=(delta if t>=0 else (0,0,0)) for t,v in r.items()):continue
        ok={}
        for t,v in r.items():
            span,st,light,mv,fb,c,peak=vals(v,'span st lt mv burn cardio peak')
            if None in (span,st,light,mv):continue
            if not (960<=span<=1440 and 0<=st<=60000 and min(light,mv)>=0 and light+mv<=1440):continue
            raw=fb+c+peak
            if not 0<=raw<=span:raise ValueError('arithmetic')
            ok[t]=np.array([1440*raw/span,raw,1440*(c+peak)/span,st])
        def diff(t,gap=14):
            days=[ok[j+gap]-ok[j] for j in range(t,t+14) if j in ok and j+gap in ok]
            return np.mean(days,axis=0) if len(days)>=8 else np.full(4,np.nan)
        v=diff(-14)
        early,late=diff(-42)[0],diff(14)[0]
        if not np.isfinite(v[0]+early+late):continue
        out.append([*delta,*v,v[0]-(early+late)/2,diff(-42,70)[0]])
    return np.array(out)
def matched(x,report):
    g=x[:,0]==1
    def mean(y,trim=False):
        if trim:
            k=len(y)//10
            y=np.sort(y)[k:len(y)-k]
        return y.mean()
    estimates=[x[g,3].mean(),x[~g,3].mean(),*(x[g,i].mean()-x[~g,i].mean() for i in [3,4,7])]
    ref=report['results']['V']
    if np.max(np.abs(np.array(estimates)-[*report['arms'],ref['main'][0],report['raw'][0],ref['net'][0]]))>1.1e-5:raise ValueError('parity')
    strata=[]
    for c,p in [(0,1),(1,0),(1,1)]:
        mask=(x[:,1]==c)&(x[:,2]==p)
        if min((mask&g).sum(),(mask&~g).sum())>=75:strata.append(mask)
    if not strata:return dict(parity=True,passed=False,reason='support')
    def estimate(col,trim=False,rate=False):
        means=[];variances=[];weights=[]
        for t in strata:
            m=t&np.isfinite(x[:,col])
            a,b=x[m&g,col],x[m&~g,col]
            if min(len(a),len(b))<75:return None
            if rate:a,b=(a>0)*100.,(b>0)*100.
            means.append(mean(a,trim)-mean(b,trim))
            weights.append(1/(1/len(a)+1/len(b)))
            variances.append(a.var(ddof=1)/len(a)+b.var(ddof=1)/len(b))
        w=np.array(weights)/sum(weights)
        avg=float(w@means)
        if trim:return avg
        h=NormalDist().inv_cdf(.995)*math.sqrt((w*w)@variances)
        return [avg,avg-h,avg+h]
    v,u,s,h=[estimate(i) for i in [3,5,6,8]]
    tr=estimate(3,True)
    passed=v[1]>0 and h is not None and h[1]>0 and tr>5 and u[1]>-4 and u[2]<4 and s[1]>-500 and s[2]<500
    return dict(parity=True,matched=len(strata),main=v,upper=u,steps=s,horizon=h,trim=tr,increase=estimate(3,rate=True),passed=passed)
def run():
    os.umask(0o077)
    start=time.monotonic()
    keys,_=eligible()
    root=e.a.OUT
    out={}
    for stage in ['dev','reserved']:
        report=json.loads((root/(stage+'.json')).read_text())
        if not report['qc']['ready'] or (stage=='reserved' and tuple(report['results'])!=keys):raise ValueError('stage')
        out[stage]=matched(remeasure(e.a.read(stage)),report)
    out['elapsed']=time.monotonic()-start
    e.a.save('challenge',json.loads(json.dumps(out,allow_nan=False),parse_float=lambda x:round(float(x),5)))
if __name__=='__main__':run()
