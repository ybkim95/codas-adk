"""Bounded public-prior hypotheses and independent order-reversed critiques."""
import json,sys,hashlib
from pathlib import Path
from codas.core.d05_loop import form,get
from codas.core.measurement_decision import typed_pool
CARD="""Forecast a person's mean of log(1+steps) on days 29 to 35 after an overnight inpatient record ends. Predict at end of day 7. Two pre-admission weeks and first week days 1 to 7 have >=4 daily observations each. No lab, outcome or participant information. Control for pre levels and variability, record length and coverage, then for the first week's mean and dispersion of steps, light and higher activity minutes and the step range. Is there residual information in day order? No claim about health, clinical outcomes, sleep, treatment effect, real-time availability, diagnosis or actual capacity.
Prior A. PMID 43162041 All of Us surgery. Higher immediate preoperative steps were associated with higher postoperative steps but not recovery slope. B. PMID 37202735 Hospital-ADL assessed steps and activity minutes via Fitbit in older adults in the first week after discharge in relation to later functional recovery. C. PMID 31323392 perioperative monitoring showed different postoperative activity trajectories by operation and admission type. These motivate but do not test the proposed feature. Case mix, weekday, selection and sensor availability can confound. Aggregate change does not establish individual prediction.
One signal daily for days 1-7. steps=log(1+steps), light=log(1+lightly active minutes), mv=log(1+fairly plus very active minutes), mix=mv minus light. One statistic. slope=linear slope vs actual day number; robust=median slope of all pairs of observed days; terminal=last two observed values mean minus first two observed values mean; roughness=mean absolute difference between successive observed values divided by their day gap before averaging. Direction higher means a larger statistic predicts higher future log steps conditional on all comparator variables. A temporal control will shuffle days within people, preserving recorded values and missing day slots. A placebo pre-period statistic and a strict recording check will also be used. No other inputs. Answer compactly."""
FIELDS=dict(signal='steps light mv mix',stat='slope robust terminal roughness',direction='higher lower',
            motivation='A B C',mechanism='',falsifier='')
def spec(x):
    if set(x)!=set(FIELDS) or any(v and x[k] not in v.split() for k,v in FIELDS.items()):raise ValueError('invalid')
    expr=x['stat']+'_'+x['signal']
    return dict(**{k:v for k,v in x.items() if k!='direction'},expression=expr,
        direction=1 if x['direction']=='higher' else -1,text='Higher '+expr+' predicts '+x['direction']+' week-five mean log1p steps given history and first-week unordered summaries.')
def run(root,replay=False):
    dest=root.parent/'proposals.json'
    expected=json.loads(dest.read_text()) if dest.exists() else None
    def hashes():return {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(root.glob('*.json'))}
    if (replay and not expected) or (expected and hashes()!=expected['hashes']):raise ValueError('receipt')
    def query(name,i,seed,q,fields):
        if replay and not (root/(name+'.json')).exists():raise ValueError('no new calls in replay')
        return get(root,name,i,seed,q,form(fields,seed))
    pool={}
    for i in (0,1):
        for j,theme in enumerate(('best single dynamic signal','robustness to anomalous days','activity composition beyond steps','unstable early patterns')):
            name=f'P{i}{j}'
            q=CARD+'\nChoose a novel falsifiable marker for '+theme+'. For mechanism explain why conditional. For falsifier specify an observation that would reject this. Each <=22 words.'
            pool[name]=spec(query(name,i,14000+10*i+j,q,FIELDS))
    groups=typed_pool(pool)
    keys=[ids[0] for ids in groups['eligible'].values()]
    votes=[]
    if len(keys)>=2:
        for i in (1,0):
            for j in (0,1):
                order=keys if j==0 else keys[::-1]
                q=CARD+'\nReview these anonymous predictions for novelty beyond order-free summaries and plausibility. Choose one or abstain. Give its strongest failure mode and a discriminating check, <=25 words each. '+json.dumps({k:pool[k]['text'] for k in order})
                votes.append(query(f'R{i}{j}',i,14100+10*i+j,q,dict(best=' '.join(order+['abstain']),failure='',test='')))
    winner=next((k for k in keys if sum(v['best']==k for v in votes)>=3),None)
    reg=dict(pool=pool,groups=groups,votes=votes,winner=winner,hashes=hashes())
    if expected:
        if reg!=expected:raise ValueError('drift')
    else:dest.open('x').write(json.dumps(reg,indent=2))
    return reg
if __name__=='__main__':print(run(Path(sys.argv[1]))['winner'])
