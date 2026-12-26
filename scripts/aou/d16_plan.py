from pathlib import Path
import sys,json,math
from scripts.aou.discovery_review import gate,sha
from codas.core.design_preflight import PairedPlan
from codas.core.d16_loop import family
SUPPORT='82c3bbc835de36fa8c03d9145b3ad7e659fb419c52b8bfc13c8e111db75cfc0c'
def verify(root):
    if sha(root/'support.json')!=SUPPORT:raise ValueError('quality')
    a=json.loads((root/'support.json').read_text())
    review=json.loads((Path(__file__).resolve().parents[2]/'protocols/d16_review.json').read_text())
    g=family(root)
    offers={k:x['expression'] for k,x in g['offers'].items() if gate(x,review[k])=='eligible_for_lock' and x['direction']==-1}
    if offers!={'P10':'q75_above','P11':'q75_burn','P12':'q75_upper'}:raise ValueError('review')
    n=a['flow'][-1]
    if not a['ready'] or n<500 or not a['lab_range'] or not a['minimum_stress_150']:raise ValueError('support')
    # Normal approximation for Fisher-z of a partial r with 27 nuisance columns plus intercept.
    results={str(r):PairedPlan(n-31,1,0,math.atanh(r),6).assess() for r in [.08,.14,.2]}
    if not results['0.14']['adequate_for_primary']:raise ValueError('precision')
    return dict(screen=results,family=g,scope='Fisher z under bivariate normality only. HC3, tracking, split and negative controls not assured.')
if __name__=='__main__':print(json.dumps(verify(Path(sys.argv[1])),indent=2))
