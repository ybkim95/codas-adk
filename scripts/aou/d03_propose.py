"""A new outcome-blind temporal question after detecting a day-order error in D01 narratives."""
from codas.core.d01_propose import call
import json,sys
from pathlib import Path
def run(dest):
    q="""CoDaS D03. Review after the previous generation paired the morning of day t with exercise later on day t. That order cannot test carryover to the following night. No clinical labels or identifiable data in this exercise.
Prior: Nature Communications 10.1038/s41467-025-58271-x late strenuous exercise associated with elevated subsequent nocturnal resting HR in active adults. PMID 42901123 RCT review found no consistent time advantage for most cardiometabolic measures. Do not claim exercise, sleep, circadian phase, HbA1c change or causality from steps and pulse alone.
Ask one specific novel extension comparing temporal direction within the same person. A=step exposure on day t. H=median quiet-minute (<=5 steps/min) heart rate at 01-05 day t+1 minus 01-05 on day t. Select one exposure: all steps or brisk steps (steps from minutes with >=100 steps). Compare 18-24 or 20-24 to all other times of day conditional on total steps, daily brisk steps and wear coverage. Choose the most consequential and measurable one. Specify whether more late steps should predict higher or lower H, why, and how a finding could be false. Include a negative control prediction for a 7-day shifted exposure and a concrete explanation for reverse time. Mechanistic claims must be testable. Output in English, concise."""
    p={'steps':dict(type='string',enum=['brisk','all']),'start':dict(type='integer',enum=[20,18]),
       'direction':dict(type='string',enum=['higher','lower'])}
    p.update({k:dict(type='string') for k in ('question','rationale','counterexample','reverse','negative')})
    form=dict(type='object',properties=p,required=list(p),additionalProperties=False)
    call(dest/'lead.json','gemma3:12b',10701,q,form)
    h=json.loads((dest/'lead.json').read_text())['result']['response']
    query=q+'\nYou are now the skeptical reviewer. Do not change the selected test. Identify a specific overlooked bias, how it could create the direction, a competing measurement and a prespecified disqualifying test. Answer only as reviewer. Proposal: '+h
    p={k:dict(type='string') for k in ('bias','pathway','alternative','falsifier')}
    form=dict(type='object',properties=p,required=list(p),additionalProperties=False)
    call(dest/'review.json','qwen3.5:9b',10702,query,form)
if __name__=='__main__': run(Path(sys.argv[1]))
