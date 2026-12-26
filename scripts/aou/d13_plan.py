"""Validate the signed tournament and pre-outcome feasibility."""
from pathlib import Path
import sys,json
from scripts.aou.discovery_review import gate,sha
from codas.core.design_preflight import PairedPlan,feasibility
from scripts.aou.d13_support import VARS,OPERANDS
def sign(base):
    f=base/'proposals.json'
    sig=json.loads((Path(__file__).resolve().parents[2]/'protocols/d13_review.json').read_text())
    d=json.loads(f.read_text())
    key=d['winner']
    if (sha(f)!=sig['selection_digest'] or gate(d['pool'][key],sig)!='eligible_for_lock' or
        d['pool'][key]['signal']!='mv_light' or OPERANDS!=(2,1) or d['pool'][key]['direction']!=-1):
        raise ValueError('selection')
    return key
def screen(d):
    if not d.get('main'):return {}
    _,p,f,t=d['available']
    ascertain=bool(d['retained'] is not None and d['retained']>=.50 and max(abs(f-p),abs(t-p))<=.12)
    out={}
    for k in ('R','L'):
        ok=d['main']>=150 and d['stress_min75'] and (k=='R' or all(d['positive'][VARS[i]] for i in OPERANDS))
        out[k]={str(y):feasibility(PairedPlan(d['main'],max(.1,1.25*(.000001+d['sd'][k])),.1,y,2),
                     measurement_review=ok,ascertainment_review=ascertain,variance_source='outcome_blind_pilot') for y in (.35,.20)}
    return out
if __name__=='__main__':
    x=Path(sys.argv[1])
    sign(x)
    print(json.dumps(screen(json.loads((x/'support.json').read_text())),indent=2))
