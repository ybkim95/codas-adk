"""Post hoc measurement diagnostics. Does not modify either primary verdict."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import os
if __package__:
    from .v104_measure import ROOT,write,A,B,HALF,D,spells,rmst,bouts,NAN,digest
    from .v104_summary import band,rnd,vec,load
    from .v104_score import episodes,RAW,CLIN,hc3,SimpleImputer,StandardScaler,read_panel,eligibility
else:
    from v104_measure import ROOT,write,A,B,HALF,D,spells,rmst,bouts,NAN,digest
    from v104_summary import band,rnd,vec,load
    from v104_score import episodes,RAW,CLIN,hc3,SimpleImputer,StandardScaler,read_panel,eligibility

def person(h,s):
    good=(h<255)&(s<255)
    joint=good.sum(axis=1)>=600
    vol=np.where(s<255,s,0).sum(axis=1)
    ok=((s<255).sum(axis=1)>=600)&(vol>=100)&(vol<=45000)
    def support(x,n):
        return min((x&A).sum(),(x&B).sum())>=n
    day,_,_,_,sustain=bouts(s,h)
    def starts(valid):
        return min((valid&A[day]).sum(),(valid&B[day]).sum())>=2
    out=dict(joint=support(joint,14),onset=support(joint,14) and starts(joint[day]),
             sustained=support(joint,14) and starts(joint[day]&sustain),
             padded=((s<255).sum(axis=1)==1440).sum(),stepdays=ok.sum(),
             motion_no_hr=((s>=60)&(s<255)&(h==255)).sum(),motion=((s>=60)&(s<255)).sum())
    for name,step,mask in [('ind',s,ok),('both',np.where(good,s,255),ok&joint)]:
        dy,d,e,_,_=spells(step)
        for tag,part in [('a',HALF),('b',~HALF),('full',D>=0)]:
            q=mask&part
            if not support(q,14 if tag=='full' else 7):
                continue
            def sub(half):
                ix=(q&half)[dy]
                return rmst(d[ix],e[ix],14 if tag=='full' else 7)
            early,late=sub(A),sub(B)
            out[name+'level'+tag]=(early+late)/2
            out[name+'change'+tag]=early-late
            out[name+'vol'+tag]=np.mean(vol[q&A])-np.mean(vol[q&B])
    return out

def diagnostic():
    os.umask(0o077)
    assert digest(ROOT/'signals.npy')==load('minutes_ok')['sha']
    z=pd.read_csv(ROOT/'features.csv').set_index('person_index')
    data=np.load(ROOT/'signals.npy',mmap_mode='r')
    diag=pd.DataFrame([person(*row) for row in data],index=np.load(ROOT/'keys.npz')['ids'])
    assert diag.index.equals(z.index)
    valid=z.H2.notna()
    assert np.allclose(diag.indchangefull,z.H2,equal_nan=True)
    print('H1 joint days / two starts each / sustained each / matched',*[band(diag[k].sum()) for k in ['joint','onset','sustained']],band(z.H1.notna().sum()))
    print('active minutes missing HR',rnd(diag.motion_no_hr.sum()/diag.motion.sum()))
    print('complete step days out of all possible',rnd(diag.padded.sum()/(len(z)*112)))
    res={}
    for name in ['ind','both']:
        cols=[name+metric+tag for metric in ['level','change','vol'] for tag in ['a','b']]
        a=diag.loc[valid,cols].dropna()
        if len(a)<100:
            continue
        x=a.to_numpy()
        rng=np.random.default_rng(1040)
        def rho(v):
            return np.array([spearmanr(v[:,j],v[:,j+1])[0] for j in (0,2,4)])
        b=np.array([rho(x[rng.integers(0,len(x),len(x))]) for _ in range(1000)])
        r=rho(x)
        delta=r[0]-r[1]
        ci=np.quantile(np.column_stack([b,b[:,0]-b[:,1]]),[.025,.975],axis=0)
        print(name,band(len(a)),'level/change/steps/difference rho',vec([*r,delta]))
        print('lower / upper',vec(ci[0]),vec(ci[1]))
        res[name]=dict(n=len(a),rho=r.tolist(),difference=delta,ci=ci.tolist())
    z=z.join(diag[['bothchangefull']])
    a=z[['bothchangefull','H2']].dropna()
    if len(a)>=100:
        print('joint-only concordance',band(len(a)),rnd(spearmanr(a.iloc[:,0],a.iloc[:,1])[0]))
    p=read_panel()
    e=eligibility(p)
    e=e.loc[e.wear_ok]
    a,_=episodes(p,target='hba1c',episode_mode='one_per_person')
    f=a[a.sensor_evaluable_at_index==1].set_index('person_index').join(z).join(e['sleep_variability'])
    f=f[f.H2.notna()]
    stable=f[(f['first']>=2000)&(abs(f.dSteps)<=.1*f['first'])]
    thin=CLIN+['act_steps_mean','dSteps','stepDays','dMinutes','hrfatburn_minute_in_zone_mean']
    if len(stable)>=100:
        x=StandardScaler().fit_transform(SimpleImputer(strategy='median').fit_transform(stable[RAW+['H2']]))
        x=np.column_stack([np.ones(len(x)),x])
        h=(x*np.linalg.pinv(x).T).sum(axis=1)
        print("stable design rank, leverage close to 1",np.linalg.matrix_rank(x),bool(h.max()>=1-1e-8))
    for key,frame,col,covs in [('stable_reduced',stable,'H2',thin),('all_reduced',f,'H2',thin),('coobserved',f,'bothchangefull',RAW)]:
        v=hc3(frame,col,covs)
        if v:
            print(key,band(v['n']),rnd(v['beta']),vec(v['ci']),rnd(v['p']))
        else:
            print(key,'unavailable')
        res[key]=v
    write(ROOT/'posthoc_measurement.json',res)
    print('POSTHOC_DONE')
if __name__=='__main__':
    diagnostic()
