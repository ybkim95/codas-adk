"""Select one observable, with explicit disagreement and no participant inputs."""
import sys,json,hashlib
from pathlib import Path
from codas.core.d05_loop import get,form
from codas.core.measurement_decision import typed_pool
CARD="""Design a retrospective paired study of a first eligible recorded ED visit. Daily Fitbit deviations on days -3 to -1 vs same phase 28 days earlier, mirrored by a prior outpatient visit with same windows. Person is own control. Target: which extra digital phenotype changes more before ED than before outpatient, beyond same-day steps and amount of pulse monitoring? A conventional benchmark separately tests a step decline. Evidence: PMID 41397288 reported fewer steps and higher resting pulse before acute presentation in a selected series (209 with data). PMID 41862772 Nature Medicine 2026 estimated fitness decline associated with unplanned utilization in heart failure using a different device/model. PMID 34845389 HR alerts can reflect travel or alcohol. None tests these digital phenotypes. Wrist zones depend on proprietary settings. Device data do not measure oxygen uptake, illness, sleep or actual physical load. No interpretation as prospective prediction.
Available wearable measures (day summary): mv = fairly plus very active minutes, light = lightly active minutes, zone = recorded minutes in Fat Burn, Cardio or Peak, high = Cardio plus Peak minutes. All are log(1+minutes) adjusted for log(1+steps), its square and observed heart zone duration using many earlier reference days in development. Goal: choose a novel directional within-person residual contrast not a volume proxy. Prioritize day coverage, sound counterfactual and clinical relevance."""
FIELDS=dict(signal='mv light zone high',direction='higher lower',stress='same_steps no_prior_day high_coverage',rival='observation activity_reduction timing')
def spec(x):
    if set(x)!=set(FIELDS) or any(x[k] not in FIELDS[k].split() for k in FIELDS):raise ValueError('invalid')
    k=x['signal']
    w='residual_log_minutes_'+k
    return dict(expression=w,direction=1 if x['direction']=='higher' else -1,signal=k,control=x['stress'],rival=x['rival'],
        text=w+' is '+x['direction']+' in the pre-ED minus reference change than in the outpatient contrast. Stress test: '+dict(
        same_steps='similar observed step totals in both windows',no_prior_day='omit the day just before both visits',high_coverage='all zone sums >=1200 minutes')[x['stress']])
def run(root):
    out=root.parent/'proposals.json'
    existing=json.loads(out.read_text()) if out.exists() else None
    if existing and existing['hashes']!={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob('*.json'))}: raise ValueError('receipt')
    pool={}
    for i in [0,1]:
        for j,k in enumerate(['mv','light','zone','high']):
            seed=8200+10*i+j
            key=f'P{i}{j}'
            f={**FIELDS,'signal':k}
            pool[key]=spec(get(root,key,i,seed,CARD+'\nEvaluate '+k+' only. Choose whether the residual change is higher or lower than at outpatient, an alternative explanation and stress test.',form(f,seed)))
    groups=typed_pool(pool)
    keys=[ids[0] for ids in groups['eligible'].values()]
    votes=[]
    if len(keys)>=2:
        for i in [1,0]:
            for j in [0,1]:
                order=keys[::1 if j==0 else -1]
                q=CARD+'\nChoose the strongest hypothesis and a control. '+json.dumps({k:pool[k]['text'].split(' Stress')[0] for k in order})
                seed=8300+10*i+j
                votes.append(get(root,f'R{i}{j}',i,seed,q,form(dict(best=' '.join(order),stress=FIELDS['stress']),seed)))
    winner=next((k for k in keys if sum(r['best']==k for r in votes)>=3),None)
    # Evaluate all sensitivity probes regardless of model preference.
    report=dict(pool=pool,groups=groups,votes=votes,winner=winner,hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob('*.json'))})
    if existing:
        if report!=existing:raise ValueError('drift')
    else:out.open('x').write(json.dumps(report,indent=2))
    print(groups,votes,winner,pool.get(winner))
if __name__=='__main__':run(Path(sys.argv[1]))
