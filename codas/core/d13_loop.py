"""Select one observable, with explicit disagreement and no participant inputs."""
import sys,json,hashlib
from pathlib import Path
from codas.core.d05_loop import get,form
from codas.core.measurement_decision import typed_pool
CARD="""Propose a testable phenotype of recovery from an overnight inpatient record. Compare participant-level changes from one pre-admission week to days 1 to 7 after record end, test reversal on days 29 to 35 and compare a placebo change between two pre weeks. Main benchmark separately tests lower step counts. Select a distinct relative activity contrast that should change early and recover later. Fitbit day fields are algorithmic proxies, not direct measures of capacity, exertion, sleep, true wear or illness. No attribution to treatment. Use an observable ratio and a competing explanation. Consider very low activity and recording artifacts.
Evidence A: PMID 43162041 in All of Us surgery found higher preoperative steps associated with higher postoperative levels, not slope. B: Hospital-ADL PMC10197221 studied light activity after acute hospitalizations of older people using Fitbit, assessing activity for up to one week after discharge. It did not validate this relative change measure. C: Nature Medicine doi 10.1038/s41591-026-04247-3 used a different smartwatch to study heart failure exacerbations. These motivate comparisons and do not validate our signs, device, population or proxies. No novelty claim.
Day variables: steps = daily recorded steps, light = lightly active minutes, mv = fairly plus very active minutes, active = light + mv. Each expression is log(1+numerator) minus log(1+denominator). Options st_active, st_light, mv_active, mv_light, mv_steps. st means steps. Prefer interpretable contrasts with limited floor effects and unlikely to duplicate the simple step benchmark. Avoid inferring cadence, gait speed or intensity at equal load. Higher or lower refers to the early post minus pre difference. Require opposite trend from early to late. Person and 7-day blocks control stable attributes and weekly phase composition only."""
FIELDS=dict(signal='st_active st_light mv_active mv_light mv_steps',direction='higher lower',
    stress='strict_coverage no_readmission positive_steps',rival='illness activity_reduction algorithm recording',prior='A B C')
def spec(x):
    if set(x)!=set(FIELDS) or any(x[k] not in FIELDS[k].split() for k in FIELDS):raise ValueError('invalid')
    left,right=x['signal'].split('_')
    w='log1p_'+('steps' if left=='st' else left)+'_minus_log1p_'+right
    return dict(expression=w,direction=1 if x['direction']=='higher' else -1,signal=x['signal'],
        control=x['stress'],rival=x['rival'],prior=x['prior'],
        text=w+' is '+x['direction']+' early after the recorded stay than before and then moves back. Stress test: '+x['stress'])
def run(root):
    out=root.parent/'proposals.json'
    existing=json.loads(out.read_text()) if out.exists() else None
    if existing and existing['hashes']!={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob('*.json'))}: raise ValueError('receipt')
    pool={}
    for i in [0,1]:
        for j,k in enumerate(['unconstrained','unconstrained','st_active st_light','mv_steps mv_active mv_light']):
            seed=13200+10*i+j
            key=f'P{i}{j}'
            f=FIELDS if j<2 else {**FIELDS,'signal':k}
            pool[key]=spec(get(root,key,i,seed,CARD+'\nSignal choice: '+k+'. Choose one listed expression, direction, relevant motivating study, rival and test.',form(f,seed)))
    groups=typed_pool(pool)
    keys=[ids[0] for ids in groups['eligible'].values()]
    votes=[]
    if len(keys)>=2:
        for i in [1,0]:
            for j in [0,1]:
                order=keys[::1 if j==0 else -1]
                q=CARD+'\nChoose the most informative nontrivial expression and stress test from the list. '+json.dumps({k:pool[k]['text'].split(' Stress')[0] for k in order})
                seed=13300+10*i+j
                votes.append(get(root,f'R{i}{j}',i,seed,q,form(dict(best=' '.join(order),stress=FIELDS['stress']),seed)))
    winner=next((k for k in keys if sum(r['best']==k for r in votes)>=3),None)
    # Evaluate all sensitivity probes regardless of model preference.
    report=dict(pool=pool,groups=groups,votes=votes,winner=winner,hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob('*.json'))})
    if existing:
        if report!=existing:raise ValueError('drift')
    else:out.open('x').write(json.dumps(report,indent=2))
    print(groups,votes,winner,pool.get(winner))
if __name__=='__main__':run(Path(sys.argv[1]))
