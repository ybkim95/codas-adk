"""Second implementation using raw event day labels. Retrospective verification only."""
import numpy as np
import json,time,os
from statistics import NormalDist
if __package__:from .d24_route import eligible,e,DEV,read_receipt
else:from d24_route import eligible,e,DEV,read_receipt
a=e.a
INTERNAL='6af38bd8f04219e54a6d82410737ad8e03331ac079065b484a56e48d6bf07de4'
Z=NormalDist().inv_cdf(.9975)
def eq(v,w):
    if not np.allclose(v,w,atol=5.01e-7,rtol=0):raise ValueError('disagreement')
def bounds(x,se):
    return [x,x-Z*se,x+Z*se]
def avg(x):return bounds(np.mean(x),np.sqrt(np.var(x,ddof=1)/len(x)))
def residual(x,y,c):
    vals=np.c_[x,y]
    r=vals-c@(np.linalg.pinv(c)@vals)
    xx,xy,yy=r[:,0]**2,r[:,0]*r[:,1],r[:,1]**2
    u=np.c_[xx,xy,yy]
    t=np.corrcoef(r.T)[0,1]
    a,b,d=u.mean(0)
    jac=np.array([-.5*t/a,1/np.sqrt(a*d),-.5*t/d])
    return t,(u-u.mean(0))@jac
def assoc(df,s,h,sl,ref):
    results=[]
    for j in range(2):
        x=s[:,0,j];y=s[:,1,j];c=h[:,0,j]
        q=np.array([.5,-1,.5])
        m=np.c_[np.ones(len(x)),df.yr,df.age,df.female.fillna(0),df.female.isna(),
                df['prod']==207,np.sin(df.mo*np.pi/6),np.cos(df.mo*np.pi/6),
                x[:,0]+x[:,2],c.sum(1),c@q]
        z=x@q
        if sl is not None:
            l=sl[:,0,j]
            m=np.c_[m,z,l[:,0]+l[:,2]]
            z=l@q
        results.append(residual(z,y@q,m))
    (t,u),(v,w)=results
    eq(bounds(t,u.std(ddof=1)/np.sqrt(len(u))),ref['main'])
    eq(bounds(t-v,(u-w).std(ddof=1)/np.sqrt(len(u))),ref['net'])
    eq(v,ref['control'])
def audit(stage,parent,h):
    d=read_receipt(a.ROOT/(stage+'.json'),h)
    log=a.ROOT/(stage+'.jsonl')
    if d['events']!=a.q.digest(log) or log.read_text()!=e.chain(parent,stage,d['qc'],d['results']):raise ValueError('history')
    p=a.read(stage)
    values=[];index=[]
    for i,entry in enumerate(p.days_json):
        data={(v['ep'],v['rel']):v for v in json.loads(entry)}
        rows=[data[k,j] for k in (0,1) for j in (-6,1,8,-3,4,11)]
        if not all(r['ak']==r['hk']==1 and r['span'] is not None and r['st'] is not None
            and 960<=r['span']<=1440 and 0<=r['st']<=60000 for r in rows):continue
        index.append(i)
        def night(r):
            return r['sl'] if r['sk']==1 and r['sl'] and r['bed'] and 180<=r['sl']<=960 and r['sl']<=r['bed']<=1200 else None
        values.append([[r['st'],r['span'],night(r) if stage=='dev' else None] for r in rows])
    v=np.array(values,dtype=float).reshape(-1,2,2,3,3)
    st,c,l=np.moveaxis(v,-1,0)
    g=d['results']['G'];b=g['ref']
    if a.band(len(st))!=g['n'][0]:raise ValueError('volume')
    s=np.log(st+500)
    m=s@np.array([.5,-1,.5])
    eq(m[:,0,0].mean(),b['first'])
    eq(avg(m[:,1,0]),b['second'])
    eq(avg(m[:,1,0]-m[:,0,0]),b['diff'])
    q=np.array([-.5,1,-.5,.5,-1,.5,.5,-1,.5,-.5,1,-.5])
    net=s.reshape(-1,12)@q
    raw=st.reshape(-1,12)@q
    eq(avg(net),b['net'])
    eq(raw.mean(),g['raw'])
    if stage=='dev':
        df=p.iloc[index]
        assoc(df,s,c,None,d['results']['V']['ref'])
        ok=np.isfinite(l).all((1,2,3))
        assoc(df.loc[ok],s[ok],c[ok],l[ok],d['results']['P10']['ref'])
    rng=np.random.default_rng(24260)
    draws=np.c_[raw,net][rng.integers(len(raw),size=(8000,len(raw)))].mean(1)
    def trim(x):
        n=len(x)//20
        return np.sort(x)[n:-n].mean()
    def loo(x):return np.max(abs(x-x.mean()))/(len(x)-1)
    return dict(steps=np.round(st.mean(0),1).tolist(),ci=avg(raw),boot=np.quantile(draws,[.0025,.9975],axis=0).tolist(),
                trimmed=[trim(raw),trim(net)],influence=[loo(raw),loo(net)])
if __name__=='__main__':
    os.umask(0o077)
    t=time.monotonic()
    if eligible()[0]!=('G',):raise ValueError('selection')
    z=dict(parity=True,dev=audit('dev',e.SUPPORT,DEV),reserved=audit('reserved',DEV,INTERNAL),elapsed=round(time.monotonic()-t,4))
    a.save('audit',json.loads(json.dumps(z,allow_nan=False),parse_float=lambda x:round(float(x),6)))
