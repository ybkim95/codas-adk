"""Bounded mechanism challenge. No partition summaries or study results in prompts."""
import hashlib,json,sys
from pathlib import Path
from codas.core.d05_loop import get,form
from codas.core.reviewed_tournament import prepare
from scripts.aou.discovery_review import gate
PRIOR="""Public studies only. A doi:10.1038/s41746-022-00591-z reported heterogeneous wearable responses after COVID vaccination, with stronger effects after second versus first records in some groups. B doi:10.1038/s41746-026-02659-6 compares an individualized digital biomarker with serum measures in phase 1 volunteers. These are motivation only, no assumption of immune response, safety, verified dose or serum tests in this task.
Two same product mRNA vaccination records separated by exactly 21 or 28 days per person. Question: can a wearable feature around record one distinguish people with a larger transient step deficit around record two beyond record one's own step deficit? A deficit in steps is mean of log(500+steps) on days -6 and +8 minus log(500+steps) on day +1 relative to each record. All follow-up is retrospective. Each other marker uses the identical flanking days minus central day definition. For sleepMinutes and bedMinutes use raw minutes, for lightMinutes log(15+minutes), for moderateVigorousMinutes log(5+minutes). positive_part truncates negative marker values to zero. signed leaves as is. A higher marker score could predict a larger or smaller step deficit around record two. The control substitutes -3,+4,+11 for both records. Must outperform that control and add information to the first step deficit. Account for age, sex at birth, calendar time, product, recording duration, baseline steps. No direct clinical interpretations. Propose a specific mechanism in one sentence and state the observable result that would defeat your prediction. Avoid circularity. State direction relative to the signed or truncated DEFICIT metric, not activity level."""
THEMES=[('sleepMinutes bedMinutes','sleep or time budget displacement'),
        ('lightMinutes moderateVigorousMinutes','intensity of movement versus volume')]
def propose(root,live=False):
    pool={};hashes={}
    for i in [0,1]:
        for j,(choices,theme) in enumerate(THEMES):
            k=f'P{i}{j}';seed=24100+10*i+j
            f=root/'model'/(k+'.json')
            if not live and not f.exists():raise ValueError('missing')
            schema=form(dict(marker=choices,transform='signed positive_part',effect='larger smaller',
                 rival='wear weekly_routine step_volume',prior='A B',mechanism='',defeat=''),seed)
            r=get(root/'model',k,i,seed,PRIOR+'\nFocus on '+theme+'.',schema)
            pool[k]=dict(r,direction=1 if r['effect']=='larger' else -1,expression=r['marker']+'_'+r['transform'])
            hashes[k]=hashlib.sha256(f.read_bytes()).hexdigest()
    return dict(pool=pool,hashes=hashes)
def verify(pool,reviews):
    r=prepare(pool,reviews)
    for k,x in r['offers'].items():
        if gate(x,reviews[k])!='eligible_for_lock':raise ValueError('review')
    return r
if __name__=='__main__':
    root=Path(sys.argv[1]);(root/'model').mkdir(exist_ok=True)
    p=propose(root,True)
    (root/'proposals.json').open('x').write(json.dumps(p,indent=2))
    print(json.dumps(p['pool'],indent=2))
