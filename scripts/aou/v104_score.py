"""Frozen exploratory evaluation. Only safe aggregate exports. No cloud or model APIs."""
import json, os, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import KFold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from codas.core.transition_engine import build_fixed_horizon_prospective_episodes as episodes
if __package__:
    from .v104_measure import digest
    from .v104_panel import read_panel, eligibility, ROOT, write
else:
    from v104_measure import digest
    from v104_panel import read_panel, eligibility, ROOT, write

CLIN="""age female bmi_cov ehr_visits glucose_lowering_use beta_blocker_use
antihypertensive_use statin_use target_at_index repeated_baseline_target_mean prior_target_change
prior_target_rate_per_90d dt_prior_days prior_visit_count_up_to_index""".split()
WEAR="""act_steps_mean act_very_active_minutes_mean act_fairly_active_minutes_mean act_lightly_active_minutes_mean
act_sedentary_minutes_mean mainsleep_minute_asleep_mean mainsleep_minute_in_bed_mean
hrfatburn_minute_in_zone_mean hrcardio_minute_in_zone_mean hrpeak_minute_in_zone_mean
hroutof_minute_in_zone_mean""".split()
RAW=CLIN+WEAR+['delta_'+k for k in WEAR]+"""sleep_variability act_days sleep_days hrfatburn_days
first dSteps dDays dMinutes dJoint stepDays jointDays""".split()
CHECKS={'H1':['H1quiet','H1early','H1pre','H1low','H1lag-15','H1lag15','dRest','dActive'],
        'H2':['H2zero','H2phase','H2joint','H2low']}

def fold_fit(x,y,tr,te):
    model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),Ridge(alpha=10))
    return model.fit(x[tr],y[tr]).predict(x[te])

def predict(f,k,seed=104):
    n=len(f)
    y=f.future_target.to_numpy(float)
    if not f.index.is_unique or not np.isfinite(y).all() or np.var(y)==0:
        raise ValueError('invalid person level labels')
    xx=[f[c].to_numpy(float) for c in (CLIN,RAW,RAW+[k])]
    output=np.full((n,5),np.nan)
    output[:,3]=f.target_at_index
    for tr,te in KFold(5,shuffle=True,random_state=seed).split(y):
        for j,x in enumerate(xx):
            output[te,j]=fold_fit(x,y,tr,te)
        inner=np.full((len(tr),3),np.nan)
        inner[:,2]=output[tr,3]
        for a,b in KFold(4,shuffle=True,random_state=seed+1).split(tr):
            for j,x in enumerate(xx[:2]):
                inner[b,j]=fold_fit(x,y,tr[a],tr[b])
        choice=np.mean((inner-y[tr,None])**2,axis=0).argmin()
        output[te,4]=output[te,[0,1,3][choice]]
    if not np.isfinite(output).all():
        raise ValueError('nonfinite out-of-fold estimate')
    return output

def hc3(f,k,covs=RAW):
    a=f.dropna(subset=[k,'future_target'])
    z=a[k].to_numpy(float)
    if len(a)<50 or np.std(z)<1e-9:
        return None
    y=a.future_target.to_numpy(float)
    x=StandardScaler().fit_transform(SimpleImputer(strategy='median').fit_transform(a[covs]))
    nuisance=np.column_stack((np.ones(len(y)),x))
    z=(z-z.mean())/z.std()
    x=np.column_stack((nuisance,z))
    rank=np.linalg.matrix_rank(x)
    if rank==np.linalg.matrix_rank(nuisance) or len(y)-rank<12:
        return None
    inv=np.linalg.pinv(x)
    coef=inv@y
    leverage=(x*inv.T).sum(axis=1)
    if leverage.max()>=1-1e-8:
        return None
    se=np.linalg.norm(inv[-1,:]*(y-x@coef)/(1-leverage))
    if not np.isfinite(se) or se<=1e-10:
        return None
    b=float(coef[-1])
    df=len(y)-rank
    m=student.ppf(.975,df)*se
    return dict(n=len(a),beta=b,ci=[b-m,b+m],p=float(2*student.sf(abs(b/se),df)))

def compare(f,k):
    y=f.future_target.to_numpy(float)
    pred=predict(f,k)
    err=pred-y[:,None]
    r2=1-np.mean(err**2,axis=0)/np.var(y)
    se=err**2-err[:,2,None]**2
    ae=np.abs(err)-np.abs(err[:,2,None])
    w=f.obs_w.to_numpy(float)
    var=np.average((y-np.average(y,weights=w))**2,weights=w)
    boot=np.random.default_rng(10441).integers(0,len(f),(2000,len(f)))
    vs={}
    for name,j in [('M0',0),('raw',1),('persistence',3),('selected',4)]:
        vs[name]=dict(gain=r2[2]-r2[j],ci=np.quantile(se[boot,j].mean(1)/np.var(y[boot],axis=1),[.025,.975]).tolist(),
            mae=ae[:,j].mean(),mae_ci=np.quantile(ae[boot,j].mean(1),[.025,.975]).tolist(),
            weighted=np.average(se[:,j],weights=w)/var)
    refits=[(np.square(p[:,1]-y)-np.square(p[:,2]-y)).mean()/np.var(y)
            for p in (predict(f,k,i) for i in [201,202,203,204,205])]
    if np.std(pred[:,2])==0:
        raise ValueError("constant predictions")
    slope=np.polyfit(pred[:,2],y,1)[0]
    return dict(vs=vs,level_r2=r2.tolist(),slope=slope,refit_raw=refits,
                weighted_ess=w.sum()**2/(w@w))

def weights(e):
    x=e[['hba1c','bmi_cov','age','female','ehr_visits','glucose_lowering_use','beta_blocker_use',
        'statin_use','act_days','hrfatburn_days','act_steps_mean','sleep_days','stepDays','jointDays','dSteps']].to_numpy(float)
    y=e.label.to_numpy(dtype=int)
    o=np.zeros(len(y))
    for tr,te in KFold(5,shuffle=True,random_state=104).split(y):
        model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=1000))
        o[te]=model.fit(x[tr],y[tr]).predict_proba(x[te])[:,1]
    return y.mean()/np.clip(o,.05,.95)

def holm(p):
    a,b=sorted(p,key=p.get)
    return {a:min(1.,2*p[a]),b:min(1.,max(2*p[a],p[b]))}

def evaluate(f,k):
    f=f.dropna(subset=[k]).sort_index()
    result=dict(n=len(f),primary=None)
    if len(f)<50 or f[k].std()<1e-9:
        return result
    result.update(primary=hc3(f,k),perf=compare(f,k),checks={})
    for c in CHECKS[k]:
        result['checks'][c]=hc3(f,c) if c in f else None
    stable=f.loc[(f['first']>=2000)&(f.dSteps.abs()<=.10*f['first'])]
    result['stable_n']=len(stable)
    result['stable']=hc3(stable,k)
    result['opportunity']=hc3(f,k,RAW+['dStarts'])
    result['no_conflict']=hc3(f.loc[~f.conflict],k)
    result['zone']=hc3(f.loc[f.zone_ok],k)
    return result

def verdict(k,r,q,adjusted):
    failures=[]
    if not q[k]['passed']:
        failures.append('RELIABILITY_OR_SUPPORT')
    if q['discordance'] is None or q['discordance']>=.10:
        failures.append('DAILY_DISCORDANCE')
    if r['n']<100:
        failures.append('INSUFFICIENT_MARKER_LABELS')
    if not r['primary']:
        return failures+['ESTIMATE_UNAVAILABLE']
    if r['primary']['beta']<=0 or adjusted>=.05:
        failures.append('DIRECTION_OR_HOLM')
    if not r['stable'] or r['stable']['beta']<=0:
        failures.append('STABLE_NOT_ESTABLISHED')
    v=r['perf']['vs']
    if v['selected']['ci'][0]<=.005 or min(v['M0']['ci'][0],v['raw']['ci'][0])<=0:
        failures.append('PREDICTION_GAIN_NOT_MET')
    if v['selected']['mae']<.01 or not .85<=r['perf']['slope']<=1.15:
        failures.append('MAE_OR_CALIBRATION')
    if any(not z or z['beta']<=0 for z in (r['opportunity'],r['no_conflict'],r['zone'])):
        failures.append('SENSITIVITY_UNRESOLVED')
    for c,z in r['checks'].items():
        if c=='dRest':
            continue
        negative=c.startswith('H1lag') or c=='H1quiet'
        if not z or (negative and abs(z['beta'])>=abs(r['primary']['beta'])) or (not negative and z['beta']<=0):
            failures.append(c)
    return failures or ['REQUIRES_EXTERNAL_REPLICATION']

def run():
    os.umask(0o077)
    q=json.loads((ROOT/'quality.json').read_text())
    if (ROOT/'score.json').exists():
        raise FileExistsError("Preserve prior scores. For V10.4a see protocols/v104b_corrections.md.")
    if digest(ROOT/'features.csv')!=q['sha']:
        raise ValueError('feature checksum mismatch')
    z=pd.read_csv(ROOT/'features.csv').set_index('person_index')
    p=read_panel()
    e=eligibility(p)
    e=e[e.wear_ok].sort_index()
    if not e.index.equals(z.index) or not z.index.is_unique:
        raise ValueError('different people')
    e=e.join(z)
    e['obs_w']=weights(e)
    # Include only contributing lab occasions when checking same-day conflicts.
    from scripts.aou.v104b_review import relevant_conflict
    a,_=episodes(p,target='hba1c',episode_mode='one_per_person')
    a=a[a.sensor_evaluable_at_index==1].set_index('person_index')
    if not a.index.sort_values().equals(e.index[e.label]):
        raise ValueError('different label or sensor eligibility')
    f=a.join(e[['obs_w','zone_ok','sleep_variability',*z.columns]],validate='one_to_one')
    f['conflict']=relevant_conflict(p,f)
    result={k:evaluate(f,k) for k in CHECKS}
    adj=holm({k:r['primary']['p'] if r['primary'] else 1. for k,r in result.items()})
    for k,r in result.items():
        r.update(holm=adj[k],blocked_by=verdict(k,r,q,adj[k]))
    result.update(design='V10.4b conflict correction d3d6b48, exploratory',promotion=False,
        script=digest(Path(__file__)),features=q['sha'],clinical=digest(ROOT/'v7_hba1c.timeline.csv'))
    write(ROOT/'score.json',result)
    print('SCORING_DONE')
if __name__=='__main__':
    run()
