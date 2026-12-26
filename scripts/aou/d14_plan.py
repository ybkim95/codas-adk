"""D14 source gate and outcome-blind scale calculations."""
import sys,json,math
from pathlib import Path
from scripts.aou.discovery_review import gate,sha
from scripts.aou.d13_audit import DEV
from scripts.aou.d13_eval import SUPPORT
from codas.core.design_preflight import PairedPlan,feasibility
from codas.core.d14_loop import run
def review(base):
    f=base/'D14'
    r=json.loads((Path(__file__).resolve().parents[2]/'protocols/d14_review.json').read_text())
    if sha(f/'proposals.json')!=r['selection_digest']:raise ValueError('tournament')
    reg=run(f/'model',replay=True)
    if reg['winner'] is not None or len(reg['votes'])!=4:raise ValueError('abstention')
    if gate(dict(expression='mean_F_log1p_steps',direction=1),r)!='eligible_for_lock':raise ValueError('review')
    for file,digest in [('support',SUPPORT),('dev',DEV)]:
        if sha(base/'D13'/(file+'.json'))!=digest:raise ValueError('D13')
    d=json.loads((base/'D13/support.json').read_text())
    out={'L':'abstain','R':'reference','scope':'hypothetical Gaussian loss scenarios only'}
    for name,b,gains in [('H',.4,[.1,.05]),('U',.45,[.05,.03])]:
        for delta in gains:
            sd=math.sqrt(4*(1-b-delta)*delta+2*delta**2)
            result=feasibility(PairedPlan(d['main'],sd,0,delta,2),measurement_review=d['stress_min75'],
                ascertainment_review=d['retained']>=.5,variance_source='outcome_blind_scenario')
            # The variance is hypothetical, never reclassify as empirical evidence.
            out[name+str(delta)]=dict(n_required=result['n_required'],power=result['approximate_power'],
                empirical_precision_verified=False,reasons=result['reasons'])
    return out
if __name__=='__main__':print(json.dumps(review(Path(sys.argv[1])),indent=2))

def confirm(base):
    f=base/'D14/pilot.json'
    if sha(f)!='6256660e3f40603f82a5c3f11d73201249310f65cd3cc449cc97ddfa571792a9':raise ValueError('pilot')
    sd=json.loads(f.read_text())['sd']
    review(base)
    d=json.loads((base/'D13/support.json').read_text())
    return {str(delta):feasibility(PairedPlan(d['main'],sd,0,delta,2),measurement_review=d['stress_min75'],
          ascertainment_review=d['retained']>=.5,variance_source='outcome_blind_pilot') for delta in [.1,.05]}
