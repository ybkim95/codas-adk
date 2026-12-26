"""Six signed differential associations of wearable summaries with two reported outcomes."""
from pathlib import Path
import json,hashlib,sys
from codas.core.d05_loop import get,form
from codas.core.reviewed_tournament import prepare,digest
CARD="""Which specific daily wearable statistic relates MORE to fatigue than to physical limitations or conversely? Two concurrent single-item self-reports. Fatigue 0 none to 4 very severe over the past week. Limitation 0 completely able to carry out everyday physical activities to 4 unable. High scores are worse. Predict association beyond nonlinear age, sex, calendar, mean steps and sleep duration, recording coverage. A 28-day window before survey date, >=14 days with joint main sleep and activity summaries. No diagnosis, causal claim, precise timing, independent replication or effect estimates.
A PMID 40742761 student passive sensing, tiredness associations weaker than those with sleep. B PMID 41718056 older adults, many step-related differences attenuate with age/sex adjustment. C PMID 42995193 Nature Communications 2026 All of Us, wearable phenotypes often highly correlated, longer measurement improves stability. D PMID 42045581 Nature Medicine AoU wearables dataset, device and selection limitations. No reference validates these proposed contrasts.
Intensities are Fitbit categories, not gait. mv=log1p(fairly+very active minutes), light=log1p(lightly active minutes), balance=mv minus light. Bed gap=minutes in bed minus minutes asleep, not measured awakening. gap=log1p(bed gap), inefficiency=gap in raw minutes divided by time in bed. Sleep length is recorded minutes asleep. Day variation sd=sample SD, iqr=75th minus 25th percentile. Mean, median, q25 and q75 are within-person daily summaries.
Choose one statistic. Give directional mechanism comparing BOTH outcomes explicitly and a rival explanation, each <=28 words. Direction worse means higher statistic predicts more of the chosen problem AND a more positive standardized relationship to it than to the other. Better means the reverse. No arbitrary numerical threshold."""
GROUPS=[('intensity','mean_mv median_mv q75_mv mean_light mean_balance q75_balance'),
        ('sleep maintenance proxies','mean_gap median_gap mean_inefficiency q75_inefficiency'),
        ('variability and lower tail','sd_sleep iqr_sleep sd_logsteps iqr_logsteps q25_logsteps')]
def run(root,replay=False):
    pool={};receipts={}
    for i in (0,1):
        for j,(theme,ops) in enumerate(GROUPS):
            k=f'P{i}{j}';seed=17000+i*10+j
            f=root/'model'/(k+'.json')
            if replay and not f.is_file():raise ValueError('missing')
            q=CARD+'\nSelect a marker of '+theme+' most likely to distinguish fatigue from limitation.'
            x=get(root/'model',k,i,seed,q,form(dict(expression=ops,target='fatigue limitation',relation='worse better',
                 prior='A B C D',mechanism='',rival=''),seed))
            receipts[k]=hashlib.sha256(f.read_bytes()).hexdigest()
            pool[k]=dict(x,direction=1 if x['relation']=='worse' else -1,
                falsifier='Failed signed target or paired contrast interval, instability, no prediction improvement, or failed internal evaluation.')
    obj=dict(pool=pool,hashes=receipts)
    path=root/'proposals.json'
    if path.exists() or replay:
        if json.loads(path.read_text())!=obj:raise ValueError('drift')
    else:path.open('x').write(json.dumps(obj,indent=2))
    return obj
def family(root):
    reg=run(root,True)
    reviews=json.loads((Path(__file__).resolve().parents[2]/'protocols/d17_review.json').read_text())
    if set(reviews)!=set(reg['pool']):raise ValueError('review missing')
    # Two predictions using the same statistic with opposing targets are not duplicates.
    specs={k:dict(v,expression=v['target']+'__'+v['expression']) for k,v in reg['pool'].items()}
    return prepare(specs,reviews)
if __name__=='__main__':run(Path(sys.argv[1]))
