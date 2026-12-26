"""Allow a single pre-outcome repair for pure probe mismatch. Preserve every parent."""
from codas.core.d21_loop import PRIOR,propose,form,get,verify,digest
from codas.core.measurement_decision import typed_pool
import sys,json,hashlib
from pathlib import Path
MATCH=dict(chronic_difference='placebo',combined_procedures='isolated',missingness='coverage')
def repairable(pool,reviews):
    ok=typed_pool(pool)['eligible']
    return [k for k,x in pool.items() if k in ok.get(x['expression'],[])
            and reviews[k]['digest']==digest(x) and reviews[k]['decision']=='reject'
            and all(reviews[k][v] is True for v in ['timing','source','comparison','formula','endpoint_verified'])
            and reviews[k]['prose_direction']==x['direction'] and MATCH[x['rival']]!=x['probe']]
def revise(root,live=False):
    p=propose(root)
    reviews=json.loads((Path(__file__).parents[2]/'protocols/d21_initial.json').read_text())
    if repairable(p['pool'],reviews)!=['P11']:raise ValueError('repair eligibility')
    old=p['pool']['P11']
    prompt=PRIOR+'\nFrozen proposal '+json.dumps(old)+'. Your probe did not test your rival. Retain feature, directional change and rival. State one conjecture for a more negative change in minutes in bed for C than E (avoid causal assertions) and explain how a result on the same weekday a week before the procedure would challenge specificity.'
    schema=form(dict(prediction='',critique=''),21111)
    path=root/'model/R11.json'
    if not live and not path.exists():raise ValueError('no receipt')
    v=get(root/'model','R11',1,21111,prompt,schema)
    p['pool']['R11']=dict(old,probe=MATCH[old['rival']],parent=digest(old),**{}) | v
    p['hashes']['R11']=hashlib.sha256(path.read_bytes()).hexdigest()
    return p
if __name__=='__main__':
    root=Path(sys.argv[1])
    p=revise(root,True)
    (root/'revised.json').open('x').write(json.dumps(p,indent=2))
    print(p['pool']['R11'])
