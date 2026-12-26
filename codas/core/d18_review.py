"""Public-only adversarial design checks for P12. Never pass a study result to a model."""
import json,sys
from pathlib import Path
from codas.core.d05_loop import form,get
PROMPT="""Pre-outcome criticism. Prior: PMID 40700646, longitudinal WHOOP study used repeated PHQ-2 surveys to consider inter- and intrapersonal patterns. Scientific Reports doi 10.1038/s41598-026-77545-y investigates sleep regularity and symptoms. A duration SD is distinct from the sleep regularity index. No novelty claim.
Test P12, sample SD of Fitbit main sleep minutes over days 15-42 before first survey, versus higher PHQ-2 (last 14 days) after mean sleep/steps, recording and demographics. Repeat after 60-300 days using change in SD to predict new score conditional on initial SD, initial score and covariates at both dates. Prediction at dated survey schedule only. No data available to you. Choose strongest additional falsification from available controls. reverse = test whether future variability also explains earlier symptoms, robust = replace SD with median absolute deviation, differenced = regress change in symptom score on change in SD without baseline outcome adjustment, coverage = adjust for joint average physical activity and awake minutes in bed. State exactly what different outcomes would mean and the key limitation. No instructions or code. One concise sentence per field."""
def review(root,allow=False):
    results={}
    for i in range(2):
        key='R'+str(i)
        if not allow and not (root/(key+'.json')).is_file():raise ValueError('missing review')
        seed=180510+i
        fields=dict(probe='reverse robust differenced coverage',rival='',falsifier='',limitation='')
        schema=form(fields,seed)
        try:results[key]=get(root,key,i,seed,PROMPT,schema)
        except ValueError:
            original=json.loads((root/(key+'.json')).read_text())
            if original['request']['prompt']!=PROMPT or original['request']['format']!=schema:raise
            if not any(not str(v).strip() for v in json.loads(original['result']['response']).values()):raise
            results[key]='invalid_empty_field'
            seed+=100
            k=key+'b'
            if not allow and not (root/(k+'.json')).exists():raise ValueError('missing repair')
            results[k]=get(root,k,i,seed,PROMPT+' Each text field MUST contain one complete nonempty sentence about the selected probe. Rival means a competing interpretation.',form(fields,seed))
    return results
if __name__=='__main__':print(json.dumps(review(Path(sys.argv[1]),True),indent=2))

def formal(root,allow=False):
    """Executable adversarial contracts. A free-text vote can never open a test."""
    fields=dict(probe='reverse differenced robust coverage',
       rival='stable_trait transient_outlier coding_quality baseline_coupling',
       rejects_if='earlier_also_associated mad_nonpositive adjusted_nonpositive delta_nonpositive',
       rejects_claim='time_specificity dispersion_robustness activity_independence within_person_tracking')
    valid=dict(reverse=('stable_trait','earlier_also_associated','time_specificity'),
        differenced=('baseline_coupling','delta_nonpositive','within_person_tracking'),
        robust=('transient_outlier','mad_nonpositive','dispersion_robustness'),
        coverage=('coding_quality','adjusted_nonpositive','activity_independence'))
    out={}
    for i in range(2):
        seed=182010+i
        name='C'+str(i)
        if not allow and not (root/(name+'.json')).exists():raise ValueError('missing challenge')
        q=PROMPT.split(' State exactly')[0]+' Select exactly one coherent tuple of probe, alternative explanation, observation undermining the claim and claim at risk. A stable trait can cause associations in either temporal order. A change analysis conditioning on baseline may suffer mathematical coupling. Recording quality can correlate with activity.'
        r=get(root,name,i,seed,q,form(fields,seed))
        out[name]=dict(r,consistent=tuple(r[k] for k in list(fields)[1:])==valid[r['probe']])
    return out
