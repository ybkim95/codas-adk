"""CoDaS candidate generator, cross-sectional wrist-pulse measurement stress test."""
from pathlib import Path
import hashlib,json,sys
from codas.core.d05_loop import get,form
from codas.core.reviewed_tournament import prepare,digest
PRIOR="""Known-group stress test in an observational cohort with prior HbA1c tests. Recorded group B has ATC C07 beta-blocking class in the year before a visit index, possibly other medications. C has other antihypertensive class records and no C07 record. Not evidence of actual drug use, timing, initiation, indication or causal effect.
A PMID 36538192: single-dose bisoprolol in 21 healthy adults lowered exercise HR response without lowering maximal workload or VO2 max. B European Heart Journal congress abstract doi 10.1093/eurheartj/ehaf784.4477 studied mean heart rate around beta-blocker records in AoU. C PMID 42045581 All of Us Fitbit data, selection and recording caveats. None has validated this contrast.
Propose a specific recorded pulse gap that might distinguish B from C, beyond a static difference in quiet pulse. Exposure period overlaps 112 days of wrist records. For each qualifying day, median wrist pulse at active minutes minus median wrist pulse at low-step reference minutes. Average these daily differences equally per person. Active requires joint steps and pulse for the specified minute and the previous and next minute. The center minute must be in selected cadence range (lower included, upper included). When sustained both flanks must also have >=40 steps/minute; when unrestricted flanks have no cadence requirement. Reference is <=5 recorded steps/min either during 06:00-21:59 (day) or 01:00-04:59 (night). Not verified sleep, walking, exercise or equivalent workload.
Direction lower means smaller active minus reference gap in B than C. Higher means larger. Challenge the reading by displacing pulse 20 minutes on same rows (timing), stricter coverage (recording), and adjusting for cadence and amount (activity). Select one rival and matching probe: motion_misalignment with timing, missingness with recording, different_activity with activity. State an explicit directional comparison of the active-minus-reference difference for B versus C, one concise sentence conditional on plausibility only. No extra statements. No clinical advice."""
BANDS=['40_59 50_69 60_79','70_89 80_99 90_109','90_119 100_119 100_129']
def propose(root,live=False):
    pool={};hashes={}
    for i in [0,1]:
        for j,band in enumerate(BANDS):
            name=f'P{i}{j}';seed=20001+10*i+j
            f=root/'model'/(name+'.json')
            if not live and not f.is_file():raise ValueError('missing receipt')
            schema=form(dict(cadence=band,flanks='sustained unrestricted',reference='day night',relation='higher lower',
                rival='motion_misalignment missingness different_activity',probe='timing recording activity',prediction=''),seed)
            q=PRIOR+'\nChoose from '+band+' (steps per minute).'
            r=get(root/'model',name,i,seed,q,schema)
            pool[name]=dict(r,expression='_'.join(r[k] for k in ['cadence','flanks','reference']),
               direction=1 if r['relation']=='higher' else -1)
            hashes[name]=hashlib.sha256(f.read_bytes()).hexdigest()
    return dict(pool=pool,hashes=hashes)
def verify(pool,reviews):
    from scripts.aou.discovery_review import gate
    a=prepare(pool,reviews)
    pairs=dict(motion_misalignment='timing',missingness='recording',different_activity='activity')
    for k,r in a['offers'].items():
        if gate(r,reviews[k])!='eligible_for_lock' or pairs[r['rival']]!=r['probe']:raise ValueError('inconsistent')
    return a
if __name__=='__main__':
    root=Path(sys.argv[1])
    d=propose(root,True)
    (root/'proposals.json').open('x').write(json.dumps(d,indent=2))
    for k,v in d['pool'].items():print(k,v)
