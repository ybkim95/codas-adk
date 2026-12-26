"""Public-only choices. Two signed associations, no direction changes after collection."""
import json,sys,hashlib
from pathlib import Path
from codas.core.d05_loop import get,form
from codas.core.reviewed_tournament import prepare,digest
PROMPT="""Design a test for a reversal across timescales, using a single daytime activity exposure. Predict directions, not causes.
A Nature Communications 2025 doi 10.1038/s41467-025-58271-x, 14689 active wearable users, later strenuous exercise associated with higher overnight pulse. B PMID 30513777 exercise interventions can lower resting pulse over time, especially endurance. C PMID 32023264 seasonal and other variation in daily resting pulse. D PMID 42045581 All of Us device and selection limitations. None directly validates this test.
Available 112 days. Pulse is median recorded 01:00-04:59 bpm at <=5 steps/min with filters, not necessarily sleep or rest. Exposure is log(1+daily quantity) from 06:00-21:59. Short association within person: higher-than-typical exposure and next morning pulse (adjusting local block and weekly phase). Must be stronger in signed direction than previous morning or a morning later. Slow association across people: second vs first 56-day change in average exposure paired to change in average pulse. For a group-level reversal both must be nonzero in opposite directions. Volume benchmark log1p(total steps); candidates must also be examined controlling for volume. Device issues, illness and scheduling may confound. No clinical outcome.
minute counts are number of minutes at or above step threshold. top is mean cadence in highest N minutes; not necessarily consecutive. late is steps after 17:59 at or above specified step/min, through 21:59. Choose which specific exposure could best distinguish short and slow associations. Give a concise conditional prediction explicitly saying which pulse is higher and which is lower for greater exposure, no causal certainty. Choose ONE alternative and matching disproof of the time-specific reading: weekly_schedule with displaced_morning_equal, recording with stricter_recording_fails, or volume with adjustment_erases. Use the texts only for conditional predictions. No other assertions."""
GROUPS=['minutes60 minutes80 minutes100 minutes120','top10 top20 top30 top60','late0 late60 late80 late100']
def proposals(root,live=False):
    pool={};hashes={}
    for i in (0,1):
        for j,ops in enumerate(GROUPS):
            k=f'P{i}{j}';seed=19000+i*10+j
            f=root/'model'/(k+'.json')
            if not live and not f.exists():raise ValueError('missing receipt')
            q=PROMPT+'\nChoose one from '+ops+'.'
            v=get(root/'model',k,i,seed,q,form(dict(expression=ops,short='higher lower',slow='higher lower',
                rival='weekly_schedule recording volume',falsifier='displaced_morning_equal stricter_recording_fails adjustment_erases',
                prediction=''),seed))
            pool[k]=dict(v,direction=1 if v['short']=='higher' else -1)
            hashes[k]=hashlib.sha256(f.read_bytes()).hexdigest()
    return dict(pool=pool,hashes=hashes)
def check(pool,reviews):
    a=prepare(pool,reviews)
    pairs=dict(weekly_schedule='displaced_morning_equal',recording='stricter_recording_fails',volume='adjustment_erases')
    for k,r in pool.items():
        if k in a['offers'] and (r['slow']==r['short'] or pairs[r['rival']]!=r['falsifier'] or
            reviews[k].get('slow')!=r['slow'] or r['direction']!=(1 if r['short']=='higher' else -1)):
            raise ValueError('inconsistent claim')
    return a
if __name__=='__main__':
    root=Path(sys.argv[1])
    a=proposals(root,True)
    (root/'proposals.json').open('x').write(json.dumps(a,indent=2))
    for k,v in a['pool'].items(): print(k,v)
