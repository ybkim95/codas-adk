"""D01, local Workbench numerical evaluator. No model, credential or query calls."""
import json,os,time,sys,warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from scripts.aou import v104_score as score
from scripts.aou.v104_measure import digest,ROOT
from scripts.aou.v104_summary import band,load,rnd
SPECS=Path(__file__).with_name('d01_expressions.json')
if not SPECS.exists(): SPECS=Path('protocols/d01_expressions.json')
def specs():
    if digest(SPECS)!='71ff187d8e9f4ca6a87e22582a17b437c7ee42e66a036399f3c0494a05e60601':
        raise ValueError('registry mismatch')
    return json.loads(SPECS.read_text())
DAYS=np.arange(112)
PHASE=np.exp(2j*np.pi*np.arange(1440)/1440)
def split(ids):
    if not np.array_equal(ids,np.unique(ids)): raise ValueError('key order')
    chosen=np.zeros(len(ids),bool)
    chosen[np.random.default_rng(105401).permutation(len(ids))[:int(.7*len(ids))]]=True
    return chosen

def daily(h,s):
    joint=(h!=255)&(s!=255)
    count=joint.sum(1)
    valid=(s!=255)
    v=np.where(valid,s,0).astype(float)
    vol=v.sum(1)
    ok=(count>=600)&(vol>=100)&(vol<=45000)&(joint.reshape(112,4,360).sum(2).min(1)>=120)
    quiet=joint&(s<=5)
    def mean(mask,threshold):
        n=mask.sum(1)
        return np.where(n>=threshold,np.where(mask,h,0).sum(1)/np.maximum(n,1),np.nan)
    t=np.arange(1440)
    night=mean(quiet&(t<360),60)
    day=mean(quiet&(t>=600)&(t<960),60)
    floor=np.full(112,np.nan)
    enough=(quiet.sum(1)>=180)&ok
    if enough.any():
        floor[enough]=np.nanpercentile(np.where(quiet[enough],h[enough],np.nan),10,axis=1)
    top=np.partition(v,-30,axis=1)[:,-30:].sum(1)
    den=np.maximum(vol,1)
    metrics=dict(night=night,day=day,dip=day-night,evening=v[:,1080:].sum(1)/den,
        late=v[:,900:].sum(1)/den,spread=1-np.abs(np.einsum('ij,j->i',v,PHASE))/den,
        brisk=np.where(v>=100,v,0).sum(1)/den,burst=top/den,peak=top/30,volume=vol,
        floor=floor,strain=mean(joint&(s>=60)&(s<=99),5)-day)
    return {k:np.where(ok,x,np.nan) for k,x in metrics.items()},count

def ranks(x):
    return pd.DataFrame(x).rank(axis=1).to_numpy()
def aggregate(d,sp,mask,minimum):
    x=np.where(mask,d[sp['a']],np.nan)
    op=sp['op']
    if op=='coupling':
        y=d[sp['b']]
        x=np.where(np.isfinite(y),x,np.nan)
        y=np.where(np.isfinite(x),y,np.nan)
    valid=np.isfinite(x).reshape(len(x),2,56).sum(2).min(1)>=minimum
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        if op=='median':
            z=np.nanmedian(x,1)
        elif op=='iqr':
            z=np.diff(np.nanpercentile(x,[25,75],axis=1),axis=0)[0]
        elif op=='change':
            z=np.nanmedian(x[:,56:],1)-np.nanmedian(x[:,:56],1)
        elif op=='coupling':
            def center(r):
                return np.nan_to_num(r-np.nanmean(r,1)[:,None])
            a,b=center(ranks(x)),center(ranks(y))
            den=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
            z=np.where(den>0,(a*b).sum(1)/den,np.nan)
        else: raise ValueError(op)
    return np.where(valid,z,np.nan)

def derive(signals,ids,reg):
    if signals.shape!=(len(ids),2,112,1440) or signals.dtype!=np.uint8: raise ValueError('bad array')
    samples=[daily(h,s) for h,s in signals]
    data={k:np.stack([d[k] for d,c in samples]) for k in samples[0][0]}
    coverage=np.stack([c for d,c in samples])
    m=np.isfinite(data['volume'])
    values={'coverage':np.median(coverage,axis=1),'validDaysD':m.sum(1)}
    for key in data:
        values['med_'+key]=aggregate(data,{'a':key,'op':'median'},m,14)
    for sp in reg:
        for suf,ok in [('',m),('strict',m&(coverage>=1000))]:
            for tag,phase in [('',True),('odd',(DAYS//7)%2==1),('even',(DAYS//7)%2==0)]:
                values[sp['id']+suf+tag]=aggregate(data,sp,ok&phase,7 if tag else 14)
    return pd.DataFrame(values,index=pd.Index(ids,name='person_index'))
def agreement(f,k):
    s=f[[k,k+'odd',k+'even']].dropna()
    if len(s)<100 or (s.std()<1e-10).any(): return dict(n=band(len(s)),rho=None,ok=False)
    r=float(spearmanr(s.iloc[:,1],s.iloc[:,2])[0])
    return dict(n=band(len(s)),rho=rnd(r),ok=bool(len(s)>=200 and r>=1/3))
def holm32(p):
    if len(p)>32 or any(not 0<=v<=1 for v in p.values()): raise ValueError('invalid family')
    last=0.
    out={}
    for i,k in enumerate(sorted(p,key=p.get)):
        last=min(1.,max(last,(32-i)*p[k]))
        out[k]=last
    return out

def inputs():
    manifest=load('verified_manifest')
    for name in ('signals.npy','keys.npz','features.csv','v7_hba1c.timeline.csv','quality.json','panel_ok.json'):
        if digest(ROOT/name)!=manifest[name]: raise ValueError('input changed')
    for key in ('score','panel','measure','summary'):
        name='v104_'+key+'.py'
        if digest(Path('scripts/aou')/name)!=manifest[name]: raise ValueError('code changed')
    if digest(Path('v104b_engine.py'))!='cb1daacdb97819b3522312e6296557b0fa1f8d10fc261128528b6fd658488314':
        raise ValueError('engine changed')
    if not 0<=load('quality')['discordance']<.1: raise ValueError('quality gate')
    return np.load(ROOT/'signals.npy',mmap_mode='r'),np.load(ROOT/'keys.npz')['ids']
def clinical(ids,features):
    import v104b_engine as fixed
    from v104b_review import relevant_conflict
    p=score.read_panel()
    p=p.loc[p.person_index.isin(ids)].copy()
    e=score.eligibility(p)
    if not e.wear_ok.all() or not np.array_equal(e.index,ids): raise ValueError('different participants')
    a,_=fixed.build_fixed_horizon_prospective_episodes(p,target='hba1c',episode_mode='one_per_person')
    a=a[a.sensor_evaluable_at_index==1].set_index('person_index').sort_index()
    if not a.index.equals(e.index[e.label]) or not a.t_index.eq(e.loc[a.index,'locked_day']).all():
        raise ValueError('index drift')
    z=pd.read_csv(ROOT/'features.csv').set_index('person_index')
    if not z.index.equals(features.index): raise ValueError('different keys')
    f=a.join(e[['sleep_variability']]).join(z).join(features)
    f['clean']=~relevant_conflict(p,f)
    return f

def covariates(sp):
    cols=score.RAW+['med_peak','med_volume','med_floor','coverage','validDaysD']
    if sp['op']=='coupling':
        cols+=['med_'+sp['a'],'med_'+sp['b']]
    return list(dict.fromkeys(cols))

def performance(f,k,cov,train=None):
    n=len(f)
    if train is not None:
        if len(train.index.intersection(f.index)): raise ValueError('overlap')
        f=pd.concat([f,train])
    if not f.index.is_unique: raise ValueError('repeated participant')
    y=f.future_target.to_numpy(float)
    pred=np.full((n,5),np.nan)
    pred[:,3]=f.target_at_index.to_numpy()[:n]
    xs=[f[c].to_numpy(float) for c in [score.CLIN,cov,cov+[k]]]
    folds=KFold(5,shuffle=True,random_state=105402).split(y) if train is None else [(np.arange(n,len(y)),np.arange(n))]
    for tr,te in folds:
        for j,x in enumerate(xs): pred[te,j]=score.fold_fit(x,y,tr,te)
        q=np.full((len(tr),3),np.nan)
        q[:,2]=f.target_at_index.to_numpy()[tr]
        for a,b in KFold(4,shuffle=True,random_state=105403).split(tr):
            for j,x in enumerate(xs[:2]): q[b,j]=score.fold_fit(x,y,tr[a],tr[b])
        choice=np.square(q-y[tr,None]).mean(0).argmin()
        pred[te,4]=pred[te,[0,1,3][choice]]
    y=y[:n]
    if not np.isfinite(pred).all() or np.var(y)<=0: raise ValueError('invalid prediction')
    rng=np.random.default_rng(105404)
    boot=rng.integers(n,size=(2000,n))
    var=y[boot].var(1)
    if not (var>0).all(): raise ValueError('zero variance')
    err=np.abs(pred-y[:,None])
    diff=err**2-err[:,2,None]**2
    bounds=np.quantile(diff[boot].mean(1)/var[:,None],[.025,.975],axis=0)
    slope=float(np.polyfit(pred[:,2],y,1)[0])
    mae=float((err[:,4]-err[:,2]).mean())
    return dict(gain=rnd(diff[:,4].mean()/y.var()),raw=rnd(diff[:,1].mean()/y.var()),
        low=rnd(bounds[0,4]),high=rnd(bounds[1,4]),mae=rnd(mae),slope=rnd(slope),
        raw_low=rnd(bounds[0,1]),clinical_low=rnd(bounds[0,0]),
        passed=bool(bounds[0,4]>.005 and min(bounds[0,0],bounds[0,1])>0 and mae>=.01 and .85<=slope<=1.15))

def assess(f,sp,train=None):
    k=sp['id']
    cov=covariates(sp)
    g=f.dropna(subset=[k])
    out=dict(n=band(len(g)),tested=False)
    if len(g)<(150 if train is None else 100): return out
    if sp['op']=='median' and 'med_'+sp['a'] in cov:
        return dict(out,reason='identical_to_comparator')
    h=score.hc3(g,k,cov)
    if h is None: return dict(out,reason='not_estimable')
    tests={}
    for name,a,key in [('clean',g[g.clean],k),('strict',f.dropna(subset=[k+'strict']),k+'strict'),
                       ('no_bb',g[g.beta_blocker_use==0],k)]:
        r=score.hc3(a,key,cov) if len(a)>=100 else None
        tests[name]=bool(r and r['beta']*sp['sign']>0)
    out.update(tested=True,beta=rnd(h['beta']),p=h['p'],direction=bool(h['beta']*sp['sign']>0),
               sensitivity=tests,perf=performance(g,k,cov,train))
    return out

def run():
    os.umask(0o077)
    start=time.monotonic()
    dest=ROOT.parent/'discovery_d01'
    dest.mkdir(exist_ok=False)
    reg=specs()
    signals,ids=inputs()
    dev=split(ids)
    x=derive(signals,ids,reg)
    x.to_csv(dest/'private_features.csv')
    results={}
    for sp in reg:
        k=sp['id']
        results[k]={s:[agreement(x.loc[group],k+suffix) for suffix in ('','strict')]
                    for s,group in [('dev',dev),('internal',~dev)]}
    measured=time.monotonic()
    (dest/'measurement.json').write_text(json.dumps(results,indent=2))
    print('MEASURED',len(reg),band(dev.sum()),band((~dev).sum()),flush=True)
    f=clinical(ids[dev],x)
    p={}
    for sp in reg:
        k=sp['id']
        rec=results[k]
        rec['clinical']=r=assess(f,sp)
        p[k]=r.get('p',1.) if all(v['ok'] for v in rec['dev']) else 1.
    adj=holm32(p)
    leads=[]
    for k,v in results.items():
        r=v['clinical']
        v['holm']=adj[k]
        v['lead']=bool(adj[k]<.05 and r['direction'] and all(r['sensitivity'].values()) and r['perf']['passed'])
        if v['lead']: leads.append((adj[k],k))
    final=None
    if leads:
        k=min(leads)[1]
        if all(v['ok'] for v in results[k]['internal']):
            item=next(h for h in reg if h['id']==k)
            final=dict(lead=k,internal=assess(clinical(ids[~dev],x),item,f.dropna(subset=[k])))
    report=dict(protocol='19b00bf',development_n=band(dev.sum()),internal_n=band((~dev).sum()),
                clinical_dev_n=band(len(f)),elapsed=round(time.monotonic()-start,2),
                measure_seconds=round(measured-start,2),source=digest(Path(__file__)),results=results,
                internal_clinical=final,promotion=False)
    (dest/'aggregate.json').open('x').write(json.dumps(report,allow_nan=False,indent=2))
    print('D01_DONE',report['elapsed'],report['clinical_dev_n'],len(leads),flush=True)

if __name__=='__main__': run()
