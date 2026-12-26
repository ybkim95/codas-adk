"""D17 post-score development diagnostic. Rebuild days without using the fit code."""
import json,os,time,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import norm
import pandas as pd
ROOT=Path.home()/'codas_v104_31c5d5ef'/'discovery_d02'/'survey17'
DEV='15547980e2a515720be487f39c3befc54a2226342b3e9b54575b410ab797195c'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def raw(p):
    mat=[]
    for r in p.sort_values('pid').itertuples():
        if r.female not in [0,1]:continue
        days=[]
        for d in json.loads(r.days_json):
            if any(v is None for v in d.values()):continue
            j,s,w,l,b=d['lagday'],d['st'],d['wear'],d['sl'],d['bed']
            if (1<=j<=28 and 100<=s<=45000 and 900<=w<=1440 and 180<=l<=960 and l<=b<=1100
                and min(d['lt'],d['mv'])>=0 and d['lt']+d['mv']<=1440):days.append((j,s,w,l,b))
        if len(days)<14:continue
        j,s,w,l,b=np.array(sorted(days)).T
        split=((j-1)%14<7).sum()
        if min(split,len(days)-split)<3:continue
        a=(r.age-50)/15
        m=r.mo*np.pi/6
        u=r.yr-2020
        st=s.mean()/5000
        sl=(l.mean()-420)/60
        med=np.median(l)
        short=np.delete(l,np.argmax(abs(l-med)))
        mat.append([1,a,a*a,r.female,u,u*u,np.cos(m),np.sin(m),st,st*st,np.log(st),sl,sl*sl,
           len(days),w.mean(),(j<=7).sum(),r.fatigue,r.limitation,np.log(1+s).std(ddof=1),
           np.log(1+b-l).mean(),l.std(ddof=1),short.std(ddof=1),np.median(abs(l-med)),(short.mean()-420)/60])
    return np.array(mat)
def partial(x,y,z):
    q,_=np.linalg.qr(x,mode='reduced')
    r=np.column_stack([z,y])
    res=r-q@(q.T@r)
    u,v=res[:,0],res[:,1:]
    n=len(z)
    m=y-y.mean(0)
    top=u@v
    b=top/np.sqrt((u@u)*(m*m).sum(0))
    # Delete each person exactly from the three sums of products.
    den=1-np.square(q).sum(1)
    leave=(top-v*(u/den)[:,None])/np.sqrt(((u@u)-u*u/den)[:,None]*((m*m).sum(0)-n/(n-1)*m*m))
    leave=np.column_stack([leave,leave[:,0]-leave[:,1]])
    return np.r_[b,b[0]-b[1]],leave.std(0)*np.sqrt(n-1),u.std()
def predict(x,y):
    fold=np.random.default_rng(1705).permutation(len(y))%5
    v=np.zeros(len(y))
    for j in range(5):
        k=fold==j
        v[k]=x[k]@(np.linalg.pinv(x[~k])@y[~k])
    return 1-np.mean((y-v)**2)/y.var(),np.mean(abs(y-v))
def audit(mat,dev):
    x,y=mat[:,:16],mat[:,16:18]
    if len(x)//25*25!=dev['n']:raise ValueError('n')
    base,mae=predict(x,y[:,0])
    rel=[]
    for j,key in enumerate(('P02','P11','P12')):
        z=mat[:,18+j]
        b,se,scale=partial(x,y,z)
        gain,err=predict(np.column_stack([x,z]),y[:,0])
        v=dev['results'][key]
        ci=np.array(v['ci'])
        if not np.allclose(np.r_[b,base,gain],np.r_[ci[:,0],v['r2']],rtol=0,atol=1e-7):
            raise ValueError('parity')
        rel.extend(abs(se/((ci[:,2]-ci[:,1])/2/norm.ppf(1-.05/12))-1))
    z=mat[:,21]
    alt=x.copy()
    alt[:,11]=mat[:,-1]
    alt[:,12]=alt[:,11]**2
    return dict(parity=True,max_rel_se=round(float(max(rel)),6),p12_resid_min=round(float(scale),3),
        fatigue_mae=np.round([mae,err],6).tolist(),trim=partial(alt,y,z)[0].round(6).tolist(),
        mad=partial(x,y,mat[:,22])[0].round(6).tolist())
if __name__=='__main__':
    t=time.monotonic()
    os.umask(0o077)
    meta=json.loads((ROOT/'qc.json').read_text())
    if sha(ROOT/'dev.json')!=DEV:raise ValueError('effect')
    frames=[]
    for key in ['devx','devy']:
        f=ROOT/(key+'.csv')
        if sha(f)!=meta[key]:raise ValueError('inputs')
        frames.append(pd.read_csv(f))
    p=frames[0].merge(frames[1],on='pid',validate='one_to_one')
    if not (len(p)==len(frames[0])==len(frames[1]) and p.pid.mod(10).lt(7).all()):raise ValueError('alignment')
    obj=audit(raw(p),json.loads((ROOT/'dev.json').read_text()))
    txt=json.dumps(dict(obj,elapsed=round(time.monotonic()-t,3)),separators=(',',':'),allow_nan=False)
    f=ROOT/'audit.json'
    f.open('x').write(txt)
    print(txt)
    print('D17_END',sha(f))
