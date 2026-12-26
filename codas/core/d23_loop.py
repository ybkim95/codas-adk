"""Bounded pre-score generation for repeated CBC comparisons. No AoU values."""
from pathlib import Path
import json,sys,hashlib
from codas.core.d05_loop import get,form
from codas.core.reviewed_tournament import prepare,digest
from scripts.aou.discovery_review import gate
Q="""Propose a mechanistically falsifiable wearable hypothesis concerning repeated outpatient and acute-care blood tests. Target log ratio of neutrophils to lymphocytes (NLR), comparing a person's own blood draws. No disease, causal, treatment, or prognostic claim.
A. doi:10.1038/s41514-026-00349-x studies activity rhythms, immune-inflammation index and aging, not short-term within-person NLR. B. PMID 39826619 studied passive wearables and inflammatory bowel disease flares. C. PMID 42390909 reports exercise can transiently raise NLR at 1 to 3 hours, heterogeneous studies. None tested this contrast. Competing hypotheses: transient malaise preceding a higher NLR reduces movement (deficit), OR elevated activity before a higher NLR (surplus, exercise alternative). No same-day data. Even 1 day may exceed exercise effects.
Compare recent days to the average in the same seven-day phase 2,3,4 weeks earlier. Repeat countertest substituting the immediately prior week for recent. Potential rivals are partial recording, acute encounters or recent glucocorticoid records. Pick one, its probe will be bound by code. Goal is added information over a signed average step deficit in the previous week. Do not see outcomes. Select a direction of behavior, a window and aggregation. mean = average one-sided departure across days, maximum = strongest single departure, breadth = fraction of days beyond a log 1.5 departure. high departure scores always hypothesize higher NLR by construction. Answer only with the requested categorical choices."""
PROBE=dict(recording='strict',acute='no_acute',steroids='no_steroid')
MENU=['steps','light','mv']
def propose(root,live=False):
    pool={};receipts={}
    for i in [0,1]:
        for j,k in enumerate(MENU):
            seed=23000+10*i+j
            name=f'P{i}{j}'
            f=root/'model'/(name+'.json')
            if not live and not f.exists():raise ValueError('missing model receipt')
            schema=form(dict(change='deficit surplus',window='3 7',summary='mean maximum breadth',
                rival='recording acute steroids',prior='A B C'),seed)
            q=Q+'\nActivity input: '+dict(steps='log(500+steps)',light='log(15+lightly active minutes)',mv='log(5+fairly plus very active minutes)')[k]
            r=get(root/'model',name,i,seed,q,schema)
            expr='_'.join([k,r['change'],r['window'],r['summary']])
            pool[name]=dict(r,expression=expr,direction=1,probe=PROBE[r['rival']],
                prediction='Larger '+expr+' is associated with higher within-person log NLR and exceeds its prior-week association.')
            receipts[name]=hashlib.sha256(f.read_bytes()).hexdigest()
    return dict(pool=pool,hashes=receipts)
def verify(pool,reviews):
    a=prepare(pool,reviews)
    for k,x in a['offers'].items():
        if gate(x,reviews[k])!='eligible_for_lock' or x['probe']!=PROBE[x['rival']]:raise ValueError('review')
    return a
if __name__=='__main__':
    root=Path(sys.argv[1])
    p=propose(root,True)
    (root/'proposals.json').open('x').write(json.dumps(p,indent=2))
    for k,r in p['pool'].items():print(k,r)
