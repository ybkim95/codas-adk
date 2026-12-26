"""Public literature only. No votes. All scientifically eligible expressions share one test family."""
from pathlib import Path
import json,hashlib
from codas.core.d05_loop import get,form
from codas.core.reviewed_tournament import prepare,digest
CARD="""Propose a signed association of changes within the same person between two hemoglobin (Hb, g/L, not HbA1c) lab dates. At each date, use the preceding 14 days only. Predict the change in Hb as a function of a change in a Fitbit zone time summary conditional on step volume, light and moderate-to-vigorous activity minutes, recorded minutes and their changes, age, sex and interval. No bpm, verified wear, matched workload, diagnosis, causation or real-time inference.
Priors: A. PMID 3781951, experimental anemia during submaximal cycling increased cardiac output in part through higher heart rate, but maximal exercise heart rate decreased. B. PMID 41126752, healthy donors showed a temporary median HR rise after blood donation on days 1-3, close to baseline by days 4-7. Volume or stress may explain it. C. PMID 34031607, Nature Medicine wearables and lab ML, proximity and monitoring duration matter. D. PMID 42995193 2026 Nature Communications AoU, longer windows gave more stable activity and disease associations. Neither C nor D establishes Hb tracking. No paper validates Fitbit zone durations for this use.
Allowed daily x = log1p(minutes in zone): burn=Fat Burn, above=Fat Burn+Cardio+Peak, upper=Cardio+Peak. Device thresholds, nonwear, medication and shared illness can confound. Each window is summarized by median, mean, or 75th percentile q75 of x. Positive delta means SECOND minus FIRST. Your structured answer must indicate explicitly what happens to the statistic when hemoglobin FALLS: rises or falls. Explain the hypothesized direction and strongest rival, <=22 words each. Choose one adversarial challenge: strict recording, no ED/inpatient, or no recorded beta blockers. All must be checked. A 28-day displaced interval tests specificity to the time of measurement. Do not suggest alternative endpoints."""
def run(root,replay=False):
    pool={}
    receipts={}
    for i in (0,1):
        for j,zone in enumerate(['above','burn','upper']):
            k=f'P{i}{j}'
            seed=16500+10*i+j
            f=root/'model'/(k+'.json')
            if replay and not f.is_file():raise ValueError('missing receipt')
            q=CARD+'\nUse only '+zone+'. Choose a statistic for that signal and a mechanism.'
            x=get(root/'model',k,i,seed,q,form(dict(stat='mean median q75',on_hb_fall='rises falls',
                prior='A B C D',mechanism='',rival='',challenge='strict no_acute no_beta'),seed))
            receipts[k]=hashlib.sha256(f.read_bytes()).hexdigest()
            pool[k]=dict(x,zone=zone,expression=x['stat']+'_'+zone,direction=-1 if x['on_hb_fall']=='rises' else 1,
                 falsifier='Signed partial association fails its family bound or fails timing, alternative-explanation or internal checks.')
    reg=dict(pool=pool,hashes=receipts)
    dest=root/'proposals.json'
    if replay or dest.exists():
        if json.loads(dest.read_text())!=reg:raise ValueError('drift')
    else:dest.open('x').write(json.dumps(reg,indent=2))
    return reg
def family(root):
    reg=run(root,True)
    reviews=json.loads((Path(__file__).resolve().parents[2]/'protocols/d16_review.json').read_text())
    if set(reviews)!=set(reg['pool']):raise ValueError('review missing')
    return prepare(reg['pool'],reviews)
if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]))
