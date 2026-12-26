from pathlib import Path
import sys,json
from scripts.aou.discovery_review import gate,sha
from codas.core.d17_loop import family
from codas.core.design_preflight import PairedPlan
SUPPORT='b444f0b4584855c87ef5c42a27b5b6d1b9687797a2384798be9c4a03dfe72a93'
def verify(root):
    if sha(root/'support.json')!=SUPPORT:raise ValueError('support')
    q=json.loads((root/'support.json').read_text())
    g=family(root)
    reviews=json.loads((Path(__file__).resolve().parents[2]/'protocols/d17_review.json').read_text())
    names={k:v['expression'] for k,v in g['offers'].items() if gate(v,reviews[k])=='eligible_for_lock' and v['direction']==1}
    if names!=dict(P02='fatigue__sd_logsteps',P11='fatigue__mean_gap',P12='fatigue__sd_sleep'):raise ValueError('review')
    if not q['ready'] or q['overlap']['overlap'] or q['overlap']['signals']!=['P02','P11','P12']:raise ValueError('coverage')
    tests={str(effect):PairedPlan(q['flow'][-1]-17,1.5,0,effect,6).assess() for effect in [.05,.1]}
    if not tests['0.1']['adequate_for_primary']:raise ValueError('precision')
    return dict(family=g,scenarios=tests,scope='Standardized residual signal times standardized outcome difference. Assumed SD 1.5, not actual precision.')
if __name__=='__main__':print(json.dumps(verify(Path(sys.argv[1])),indent=2))
