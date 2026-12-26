"""Select one observable, with explicit disagreement and no participant inputs."""
import sys,json,hashlib
from pathlib import Path
from codas.core.d05_loop import get,form
from codas.core.measurement_decision import typed_pool
CARD="""Generate one falsifiable wearable hypothesis following the FIRST RECORDED conventional beta blocker (B) vs ACE inhibitor or ARB (C). Do Fitbit outputs decouple after B? Use 28-day means of daily log(1+minutes) after minus before. Contrast change in B minus change in C. Earlier pre-period serves as timing placebo. Each signal is a log difference with a concurrent activity term, not raw HR. No prescription advice, causal efficacy, adherence, actual effort or illness inference.
Prior 1. PMID 36538192 small randomized bisoprolol experiment in young adults lowered exercise HR without corresponding change in maximal workload. Prior 2. European Heart Journal conference abstract ehaf784.4477 already reports average HR reduction around beta blocker records in All of Us. No novelty in simple HR change. Prior 3. Nature Communications 10.1038/s41467-026-78529-2 highlights window dependence in longitudinal Fitbit results. No study establishes the direction of this device contrast. Zone algorithms can change and activity minutes may use related signals. A concurrent step contrast is less mechanically tied to HR than active minutes. Prefer a sensitive and specific proxy with sufficient nonzero days and a strong rival.\x20
Options: zone = minutes in Fat Burn+Cardio+Peak, upper = Cardio+Peak only, burn = Fat Burn only. reference is steps, light active minutes or fairly plus very active minutes (mv). Expression = log(1+signal minutes) minus log(1+reference in stated units). Direction lower means a more negative change in B. Select an actual interaction with a reference. Prevent false discovery if step volume changes or observation is unequal."""
FIELDS=dict(signal='zone upper burn',reference='steps light mv',direction='higher lower',
    stress='stable_steps no_acute strict_coverage',rival='indication activity_reduction algorithm recording')
def spec(x):
    if set(x)!=set(FIELDS) or any(x[k] not in FIELDS[k].split() for k in FIELDS):raise ValueError('invalid')
    w='log1p_'+x['signal']+'_minus_log1p_'+x['reference']
    return dict(expression=w,direction=1 if x['direction']=='higher' else -1,signal=x['signal'],
        reference=x['reference'],control=x['stress'],rival=x['rival'],
        text=w+' post minus pre is '+x['direction']+' in B than C. Stress test: '+x['stress'])
def run(root):
    out=root.parent/'proposals.json'
    existing=json.loads(out.read_text()) if out.exists() else None
    if existing and existing['hashes']!={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob('*.json'))}: raise ValueError('receipt')
    pool={}
    for i in [0,1]:
        for j,k in enumerate(['unconstrained','zone','upper','burn']):
            seed=11200+10*i+j
            key=f'P{i}{j}'
            f=FIELDS if j==0 else {**FIELDS,'signal':k}
            pool[key]=spec(get(root,key,i,seed,CARD+'\nSignal choice: '+k+'. Select the reference, direction, rival and test.',form(f,seed)))
    groups=typed_pool(pool)
    keys=[ids[0] for ids in groups['eligible'].values()]
    votes=[]
    if len(keys)>=2:
        for i in [1,0]:
            for j in [0,1]:
                order=keys[::1 if j==0 else -1]
                q=CARD+'\nChoose the strongest hypothesis and a stress test. '+json.dumps({k:pool[k]['text'].split(' Stress')[0] for k in order})
                seed=11300+10*i+j
                votes.append(get(root,f'R{i}{j}',i,seed,q,form(dict(best=' '.join(order),stress=FIELDS['stress']),seed)))
    winner=next((k for k in keys if sum(r['best']==k for r in votes)>=3),None)
    # Evaluate all sensitivity probes regardless of model preference.
    report=dict(pool=pool,groups=groups,votes=votes,winner=winner,hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob('*.json'))})
    if existing:
        if report!=existing:raise ValueError('drift')
    else:out.open('x').write(json.dumps(report,indent=2))
    print(groups,votes,winner,pool.get(winner))
if __name__=='__main__':run(Path(sys.argv[1]))
