"""Observation process critique on public schema, no participant data in prompt."""
from pathlib import Path
import sys,json,hashlib
from codas.core.d21_loop import get,form
Q="""A prior development screen indicated poor availability of usable Fitbit main sleep on day 0 around recorded colonoscopy. We cannot estimate duration reliably. Goal: a new event-specific failure of observation, not sleep duration. Primary test by investigator is excess absence of a unique main log on day 0 vs average of day -7 and day +7 within the same people. Prior: PMID 36148830 reports sleep disturbance during preparation; AoU wearable data guide warns about recording bias. Neither proves any recording mechanism. No regimen data. Day 0 log ends on date of procedure. Challenge an overinterpretation: a missing main sleep log could simply reflect general device loss. Select ONE falsifiable, more specific paired test than main-log absence, use differences day 0 minus control average. Give one short sentence with a conjecture for your selected joint outcome, plus one clear limitation. Do not equate recorded coverage to verified wear or imply causality.
high = absent unique extended main sleep AND at least 16 recorded zone hours on calendar days t-1 and t. activity = absent unique extended main sleep AND positive daily steps on t-1 and t. both = absent unique extended main sleep AND absent unique original main sleep. More means a positive difference, less means negative. Neither conditional on day 0 recording. Both summaries may share a source."""
def propose(root,live=False):
    out={};hashes={}
    for i in [0,1]:
        seed=21310+i
        name='B'+str(i)
        f=root/'model'/(name+'.json')
        if not live and not f.exists():raise ValueError('receipt')
        r=get(root/'model',name,i,seed,Q,form(dict(joint='high activity both',sign='more less',prediction='',limitation=''),seed))
        out[name]=dict(r,expression=r['joint'],direction=1 if r['sign']=='more' else -1)
        hashes[name]=hashlib.sha256(f.read_bytes()).hexdigest()
    return dict(pool=out,hashes=hashes)
if __name__=='__main__':
    root=Path(sys.argv[1])
    r=propose(root,True)
    (root/'b_proposals.json').open('x').write(json.dumps(r,indent=2))
    print(r['pool'])
