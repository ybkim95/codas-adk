"""Independent new development family. Structured local proposals, public sources only."""
import json,sys
from pathlib import Path
from codas.core.d01_propose import call
OUTCOMES=['SBP','DBP','BMI','glucose','HDL','TG']
SIGNALS=dict(sleep_sd='SD of observed main sleep duration',short='fraction of nights <6h',
    efficiency='mean main sleep duration divided by time in bed on matched nights',
    low_tail='10th percentile daily steps',activity_sd='SD daily steps',
    step_drop='first minus second half mean steps',sleep_drop='first minus second half mean sleep duration',
    volatility='mean absolute difference in steps between adjacent observed days',
    coupled='same-date within-person correlation of sleep minutes and steps',
    dual='fraction of joint days with <6h sleep and <4000 steps',
    inactive='fraction of observed days under 4000 steps',
    surge='fraction of total observed steps from top 20 percent most active days')
def run(base):
    for j,model in enumerate(['qwen3.5:9b','gemma3:12b']):
        for i in (0,3):
            items=OUTCOMES[i:i+3]
            order=list(SIGNALS)[::(1 if not j else -1)]
            props={}
            for label in items:
                p=dict(marker=dict(type='string',enum=order),direction=dict(type='string',enum=(['higher','lower'] if not j else ['lower','higher'])),
                    why=dict(type='string'),rival=dict(type='string'),prior=dict(type='string',enum=['A','B','C','D']))
                props[label]=dict(type='object',properties=p,required=list(p),additionalProperties=False)
            schema=dict(type='object',properties=props,required=items,additionalProperties=False)
            q=f"""CoDaS. Propose a distinct measurable hypothesis for each of {items} predicting clinical measurements 180 days after an index visit using the preceding 112 days of Fitbit. Use medical history including previous measurements, medication, visits and mean activity and sleep as comparators. For each choose one mechanistically plausible marker and predict whether its higher value forecasts a higher or lower future measurement. Explain a substantive reporting gap, not just a generic correlation. Provide a concrete rival. Never imply a causal effect. No data provided. Choose different markers. Your focus: {['consistency vs volume, downside risk','compensation or discordance across days'][j]}.
Available operators {json.dumps(SIGNALS)}. No sleep stages, no intraday timing, no causal ordering within a date.
Public priors to challenge: A PMID 42969108 All of Us nightly sleep irregularity associated with incident hypertension, T2D. B Nature Communications 10.1038/s41467-026-78529-2 physical activity summary and duration matter for disease associations. C Nature Medicine 10.1038/s41591-022-02012-w step counts and incident chronic diseases including obesity. D Nature 10.1038/s41586-026-10179-2 wearable + blood biomarkers for insulin resistance. None is evidence of incremental future prediction. Glucose fasting status unknown. Answer concisely."""
            call(base/f'panel{j}{i}.json',model,10800+j*10+i,q,schema)
if __name__=='__main__': run(Path(sys.argv[1]))
