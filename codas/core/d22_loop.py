"""Pre-score proposals for classifying a zone-summary discontinuity. No participant input."""
import sys,json,hashlib
from pathlib import Path
from codas.core.d05_loop import get,form
from codas.core.reviewed_tournament import prepare,digest
from scripts.aou.discovery_review import gate
Q="""Design a non-clinical falsification study of measurement discontinuity in Fitbit summaries. All of Us user support documents Out of Range, Fat Burn, Cardio, Peak by percent of maximum. Fitbit documentation also describes personalized heart rate reserve on some devices. Never assume a formula, true exertion, an age change, causality or a specific device. PMID 42995193 compares phenotyping methods in 29,303 AoU participants and their associations with disease, not these boundary effects.
Group A has a persistent 1 bpm downward shift of the lower Fat Burn threshold and possible steps down of upper thresholds. Group B has no change in this lower threshold but at least one higher boundary steps down. Compare post-minus-pre change in A minus the same change in B, paired phases of the same week. Fixed researcher reference is time in Fat Burn plus Cardio plus Peak normalized to 1440 recorded zone minutes. Lowering a threshold may include extra minutes at a fixed pulse distribution. No data supplied. Propose a distinct consequence, not another threshold definition for A. Select a summary, predict a direction and name a rival interpretation. higher means the signed A minus B change is positive. The software generates the exact statement and binds each rival to its own probe. State one short speculative reason for the direction, referring to this specific summary. Do not report a result."""
OPTIONS=[
('share fraction','share = percent of non-Out-of-Range minutes in Fat Burn, or fraction = percent in Cardio plus Peak. Use one minute pseudocount per component.'),
('flag30 flag60 flag90','flagN = percentage of days with at least N recorded minutes in Fat Burn plus Cardio plus Peak.'),
('ratio margin','ratio = log ratio of (Fat Burn plus Cardio plus Peak minutes +1) to (steps in thousands +1), margin = Fat Burn plus Cardio plus Peak minutes minus fairly and very active minutes.')]
PROBE=dict(activity='step_stability',coverage='strict_coverage',trend='displaced')
def propose(root,live=False):
    pool={};hashes={}
    for i in [0,1]:
        for j,(names,desc) in enumerate(OPTIONS):
            k=f'P{i}{j}';seed=22400+i*10+j
            f=root/'model'/(k+'.json')
            if not live and not f.exists():raise ValueError('receipt')
            r=get(root/'model',k,i,seed,Q+'\n'+desc,form(dict(operator=names,relation='higher lower',rival='activity coverage trend',reason=''),seed))
            op=r['operator']
            flip=op=='fraction'
            sign=(1 if r['relation']=='higher' else -1)*(-1 if flip else 1)
            expr='share' if flip else op
            pool[k]=dict(r,expression=expr,direction=sign,probe=PROBE[r['rival']],
                prediction='A minus B change in '+expr+' is '+('positive' if sign>0 else 'negative'))
            hashes[k]=hashlib.sha256(f.read_bytes()).hexdigest()
    return dict(pool=pool,hashes=hashes)
def review(pool,checks):
    result=prepare(pool,checks)
    for k,s in result['offers'].items():
        if gate(s,checks[k])!='eligible_for_lock' or s['probe']!=PROBE[s['rival']]:raise ValueError('review')
    return result
if __name__=='__main__':
    root=Path(sys.argv[1])
    d=propose(root,True)
    (root/'proposals.json').open('x').write(json.dumps(d,indent=2))
    for k,r in d['pool'].items():print(k,r)
