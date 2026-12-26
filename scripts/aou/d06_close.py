"""Replay a closed aggregate, not participant data or additional model calls."""
import json,sys
from pathlib import Path
from codas.core.claim_graph import ScientificClaimGraph
from codas.core.measurement_decision import typed_pool,contrast_decision,forecast_decision
from codas.agents.hypothesis_lifecycle import update_belief
from codas.core.d06_loop import run
from scripts.aou.d06 import sha,EXPR,DIRECTION
from scripts.aou.d05_close import audit
def load(p): return json.loads(p.read_text())
def close(base):
    audit(base/'D05')
    r5=load(base/'D05/report.json')
    root=base/'D06'
    r6=load(root/'report.json')
    if sha(root/'selection.json')!='eacc2cf313b1587786c7edea727ddd88113afd4756139cfe0158270f75abab44':
        raise ValueError('selection')
    z=load(root/'selection.json')
    calls=sorted((root/'model').glob('*.json'))
    if set(p.stem for p in calls)!={k+str(i)+str(j) for k in ['P','R'] for i in range(2) for j in range(3 if k=='P' else 2)}:
        raise ValueError('files')
    if z['hashes']!={p.name:sha(p) for p in calls} or sha(root/'report.json')!='f4093c622d93b9aaf7873ef9334babf2a54143bcdbae0f7887d7b3b9944528b8':
        raise ValueError('evidence')
    if sha(root/'codas_d06.py')!='9a601710dbe210abf7564338d32af6c30129bdbcce831a3fbc0c93d5b724b87a':
        raise ValueError('analysis')
    run(root/'model',replay=True)
    signed=typed_pool(z['pool'])
    item=z['pool'][z['selected']]
    if (r6['internal'] is not None or r6['selected']!=z['selected'] or item['direction']!=DIRECTION
        or item['expression']!=EXPR or EXPR not in signed['eligible']): raise ValueError('decision drift')
    sec=sum(r['end']-r['start'] for r in map(load,calls))
    d5=forecast_decision(r5['dev'],.0005)
    d6=contrast_decision(r6['dev'],DIRECTION)
    board=dict(outcome_stem='sensor_only',analyses=[],rounds=[])
    for feat,ans,result,ref,design in [('D05_R',d5,r5,'D05','ef8414f'),('D06_P01',d6,r6,'D06','9f17f39')]:
        if ans['advance']: raise ValueError('review')
        for stage in ['PROPOSED','UNDER_TEST',ans['status']]:
            final=stage==ans['status']
            if final:
                board['confounder_columns']=['prior_history'] if ref=='D05' else ['participant','clock_block','cadence_bin']
                board['analyses'].append(dict(analysis_id=feat,tool='sensitivity_battery',args={'feature':feat},
                    result=dict(evaluable=True,metrics=result,decision=ans),confounders=board['confounder_columns']))
            change=update_belief(board,feature=feat,new_status=stage,rationale=ans['reason'] if final else design,
                evidence_ref=feat if final else design,actor='signed_aggregate_replay',
                refined_scope='D01_dev_observed_sensor_days' if ref=='D05' else 'D01_dev_signed_group_contrast')
            if 'error' in change: raise ValueError(change)
    for h,sign,construct in zip(board['working_hypotheses'],[1,-1],['low activity risk at +5 bpm',EXPR]):
        h.update(direction=sign,construct=construct)
    graph=ScientificClaimGraph(code_commit='f6c2a0b')
    for k,s in z['pool'].items():
        measured=k==z['selected']
        node=graph.add_claim_node(node_id='D06_'+k,scientific_question='Signed centered pulse difference in mirrored step patterns?',
            origin='human_ai_codesigned',competing_explanations=['context','lag'],observable_predictions=[s['definition']],
            required_resolution='aligned_minute_steps_and_hr',actual_input_resolution='aligned_minute_steps_and_hr',
            requested_claim_scope='observed_steps_pulse_distribution_proxy',feature_name='D06_'+k,feature_formula=s['expression'],
            cohort_and_time_contract=dict(share='A',protocol='9f17f39',selection='87bf6e5'),
            test_family_id='D06',falsification_protocol=['far','near','stress','net_margin'],
            falsification_passed=False if measured else None,has_m0_comparator=False,has_mraw_comparator=False,
            evidence_metrics=dict(run_id='D06',source=z['hashes'][k+'.json'],aggregate=r6 if measured else None,
                decision=d6 if measured else 'never_scored',receipt=sha(root/'report.json') if measured else None))
        if node['release_gate']['promotion_permitted']: raise ValueError('promotion')
    return dict(graph=graph.to_dict(),board=board['working_hypotheses'],d05=d5,d06=d6,calls=len(calls),
        model_seconds=round(sec,2),direction_review_after_selection=signed,
        scope='Retrospective. FALSIFIED applies only to the signed observed contrast, not its cause. No clinical inference.')
if __name__=='__main__':
    base=Path(sys.argv[1])
    obj=close(base)
    print(obj['d05'],obj['d06'],obj['model_seconds'])
    (base/'D06/graph_scoped.json').open('x').write(json.dumps(obj,indent=2))
