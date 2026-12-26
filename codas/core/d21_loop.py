"""CoDaS candidate generator, endoscopy-associated sleep patterns."""
from pathlib import Path
import hashlib,json,sys
from codas.core.d05_loop import get,form
from codas.core.reviewed_tournament import prepare,digest
PRIOR="""Propose a falsifiable wearable signature contrasting a colonoscopy code group C with an upper endoscopy only code group E. Observational event-day comparison of Fitbit main sleep logs ending on the recorded procedure date (day 0) or next date (day 1). For each component take within-person change vs mean of same 7-day phase across four preceding weeks then compare C minus E. Not causal. No actual regimen, appointment time, symptom, or indication observed. No diagnosis.
PMID 36148830 randomized bowel preparation substudy found self-reported sleep disturbance particularly with early morning colonoscopies, differing by regimen. US Multi-Society Task Force 2025 recommends split dosing. These are motivating priors, neither tested this wearable contrast or recovery. Shared early appointments may affect both C and E. A simple day 0 reduction in minutes asleep is the reference test.
Choose one MORE SPECIFIC feature from the supplied dictionary. Higher means a larger signed change in C than E, lower means a smaller signed change. Use one short sentence explicitly stating C vs E direction for that feature with a possible explanation framed as conjecture. Never assert actual dosing or timing. Choose the strongest alternative explanation and corresponding probe: missingness with coverage, chronic_difference with placebo, combined_procedures with isolated. No study results."""
BANDS=[dict(end="clock minutes at end of day 0 sleep log, later is higher",start="clock minutes at start of day 0 sleep log relative to midnight, later is higher"),
       dict(bed="day 0 minutes in bed",awake="day 0 minutes in bed minus minutes asleep"),
       dict(rebound="day 1 minutes asleep alone",net="sum of minutes asleep across day 0 plus day 1")]
def propose(root,live=False):
    pool={};hashes={}
    for i in [0,1]:
        for j,band in enumerate(BANDS):
            name=f'P{i}{j}';seed=21001+10*i+j
            f=root/'model'/(name+'.json')
            if not live and not f.is_file():raise ValueError('missing receipt')
            schema=form(dict(feature=' '.join(band),relation='higher lower',
                rival='missingness chronic_difference combined_procedures',probe='coverage placebo isolated',prediction=''),seed)
            q=PRIOR+'\nChoose from '+json.dumps(band)
            r=get(root/'model',name,i,seed,q,schema)
            pool[name]=dict(r,expression=r['feature'],
               direction=1 if r['relation']=='higher' else -1)
            hashes[name]=hashlib.sha256(f.read_bytes()).hexdigest()
    return dict(pool=pool,hashes=hashes)
def verify(pool,reviews):
    from scripts.aou.discovery_review import gate
    a=prepare(pool,reviews)
    pairs=dict(missingness='coverage',chronic_difference='placebo',combined_procedures='isolated')
    for k,r in a['offers'].items():
        if gate(r,reviews[k])!='eligible_for_lock' or pairs[r['rival']]!=r['probe']:raise ValueError('inconsistent')
    return a
if __name__=='__main__':
    root=Path(sys.argv[1])
    d=propose(root,True)
    (root/'proposals.json').open('x').write(json.dumps(d,indent=2))
    for k,v in d['pool'].items():print(k,v)
