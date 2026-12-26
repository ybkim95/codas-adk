"""Calculate development precision from pre-index aggregate only."""
from codas.core.design_preflight import PairedPlan,feasibility
import json,sys,hashlib
from pathlib import Path
SUPPORT='57ddf524c32d61367f03b5d98d1358cc0bfe8f8d3c2ea456642dc3daf79361be'
def review(f):
    if hashlib.sha256(f.read_bytes()).hexdigest()!=SUPPORT:raise ValueError('support')
    d=json.loads(f.read_text())
    b,c=d['1'],d['0']
    x,y=[g['n']['main'] for g in (b,c)]
    n=x*y//(x+y)
    b1,b2=b['availability'][1:]
    c1,c2=c['availability'][1:]
    diff=(b2-b1)-(c2-c1)
    report=dict(effective=n,diff=round(diff,5))
    for effect in (.25,.15):
        report[str(effect)]=feasibility(PairedPlan(n,max(b['sd'],c['sd'])+.00001,.05,effect,1),
            measurement_review=all(g['stress_ready'] and g['positive']>=.10 for g in (b,c)) and min(x,y)>=100,
            ascertainment_review=abs(diff)<=.05,variance_source='outcome_blind_pilot')
    return report
if __name__=='__main__':print(json.dumps(review(Path(sys.argv[1])),indent=2))
