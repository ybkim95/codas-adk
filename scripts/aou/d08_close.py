"""D07–09 local aggregate audit. No credentials, queries, or model generation."""
from pathlib import Path
import csv,json,math,sys
from scripts.aou.measurement_history import index,load,sha
from codas.core.d08_loop import run
from codas.core.claim_graph import ScientificClaimGraph
from codas.agents.hypothesis_lifecycle import update_belief

FILES={
'D07/selection.json':'0f1cdfd78645a335748d2fbb1bcd302a7453fe050b2d59137558007a25a34dd5',
'D07/oracle.json':'56bb4ff65c17c4adba20d80f39ed3429fef801a73783533266e0d768fbeb5f08',
'D08/proposals.json':'ad33e68565294ea35bbbdded4acd916de5b898e29034377f9819087fff803f85',
'D08/aggregate.json':'06204fb962a21fa96301add189ff85ba007af7f67639e43a0bcbd1422272efff',
'D08/alignment.json':'de87b7eb7f0a52fc18624123fa646cf3583e0c847d6c857e96a713b4e2b5f777',
'D09/report.json':'98fa3e06a3acb56df8c861b4f76e59e768a14e4467978ca2770f51f9c69a5319',
'D07/codas_d07.py':'7edc3c0a5c937a47e1054b92e8879dc76404a80f5ea16b64f54c18a389838953',
'D08/d08_extract.py':'da539c8ee6f857cb178ecef2f3bded1880910b77f9673fc60086428d8db9397c',
'D08/d08_eval.py':'a20a4ebffadeaf65b4c12629b4f0e3e7b56534173f803bb12559c82a7f215161',
'D08/d08_audit.py':'f50df07da56a1d93a898682c87dd4280aeb679ea1faa210a78e66bf56ad0b5aa',
'D09/d09.py':'b622fd8757c1d1aab794959213aff9871edbe916a945a3a5fc3cfcd5ff000bf4'}

def assess(x,k,missing):
    def point(ci):
        a,b,c=ci
        if not (b<=a<=c and all(math.isfinite(x) for x in ci)):raise ValueError('interval')
        return a
    main=x['main'][1]
    v=point(main)
    for key in ['net','ed','op','placebo']:point(x[key])
    threshold=-.05 if k=='R' else -.03
    checks=dict(primary=main[2]<threshold,trend=x['net'][2]<threshold,event=x['ed'][2]<0,
        placebo=abs(x['placebo'][0])<abs(v)*.5,available=abs(missing)<=.03,
        sample=x['main'][0]>=250)
    for name in ['strict','skip','full']+(['stable'] if k=='L' else []):
        checks[name]=len(x[name])==2 and x[name][0]>=100 and point(x[name][1])<0
    if all(checks.values())!=x['passed']:raise ValueError('inconsistent result')
    return checks
def audit(base):
    for f,h in FILES.items():
        if sha(base/f)!=h:raise ValueError(f)
    sess=base/'D08'
    reg=load(sess/'proposals.json')
    expected={f'{k}{i}{j}.json' for k in 'PR' for i in range(2) for j in range(4 if k=='P' else 2)}
    if set(reg['hashes'])!=expected or {x.name:sha(x) for x in (sess/'model').glob('*.json')}!=reg['hashes']:
        raise ValueError('model receipts')
    run(sess/'model')
    outcome=load(sess/'aggregate.json')
    d=outcome['dev']
    if outcome['internal'] is not None or not load(sess/'alignment.json')['parity'] or reg['winner']!='P02':
        raise ValueError('exposure')
    calls,attempts=index(base)
    for f in sorted((sess/'model').glob('*.json')):
        x=load(f)
        r=x['result']
        calls.append(dict(file=str(f.relative_to(base)),sha=sha(f),started=x['start'],finished=x['end'],
                model=r['model'],prompt_tokens=r['prompt_eval_count'],response_tokens=r['eval_count']))
    for k,p in reg['pool'].items():
        reason=('conflict_group' if p['expression'] in reg['groups']['conflicts'] else 'precision_failed' if k=='P02'
            else 'duplicate_unscored' if k.startswith('P1') else 'unselected')
        attempts.append(dict(run='D08',id=k,source=k+'.json',endpoint='ED_vs_outpatient',expression=p['expression'],
            direction=p['direction'],decision=reason,effect_estimated=k=='P02',internal_clinical=False))
    if len(calls)!=46 or len(attempts)!=65 or sum(r['effect_estimated'] for r in attempts)!=37:
        raise ValueError('lineage')
    graph=ScientificClaimGraph(code_commit='bcf66a6')
    state=dict(outcome_stem='visit_type_contrast',analyses=[],rounds=[],confounder_columns=['person','matched_phase'])
    for key,label,formula,scope in [('R','D08_R','log1p_steps','daily_volume'),
            ('L','D08_P02','residual_log_minutes_zone','activity_adjusted_zone_minutes_proxy')]:
        x=d[key]
        checks=assess(x,key,d['missing_check'])
        if x['passed'] or not x['main'][1][1]<0<x['main'][1][2]: raise ValueError('scope')
        for status in ['PROPOSED','UNDER_TEST','CHALLENGED']:
            final=status=='CHALLENGED'
            if final:state['analyses'].append(dict(analysis_id=label,tool='sensitivity_battery',args={'feature':label},
                result=dict(evaluable=True,checks=checks,results=x),confounders=state['confounder_columns']))
            a=update_belief(state,feature=label,new_status=status,rationale='interval spans zero' if final else formula,
                evidence_ref=label if final else '72047b3',refined_scope='D08 paired discovery only',actor='aggregate_replay')
            if 'error' in a:raise ValueError(a)
        state['working_hypotheses'][-1].update(direction=-1,construct=formula)
        v=graph.add_claim_node(node_id=label,scientific_question='Greater pre-ED decline than pre-outpatient?',
            origin='human_directed' if key=='R' else 'human_ai_codesigned',
            competing_explanations=['availability','activity','time trend'],observable_predictions=['negative change difference'],
            required_resolution='daily_summaries',actual_input_resolution='daily_summaries',requested_claim_scope=scope,
            feature_name=label,feature_formula=formula,cohort_and_time_contract=dict(protocol='72047b3',share='A',partition='dev'),
            test_family_id='D08',falsification_protocol=list(checks),falsification_passed=False,has_m0_comparator=False,
            has_mraw_comparator=False,evidence_metrics=dict(run_id='D08',aggregate=x,conditions=checks,receipt=FILES['D08/aggregate.json']))
        if v['release_gate']['promotion_permitted']:raise ValueError('promotion')
    return sorted(calls,key=lambda v:v['started']),attempts,dict(graph=graph.to_dict(),board=state['working_hypotheses'],
        files=FILES,meaning='retrospective replay only, default confidence is not a posterior',internal=False,clinical_prediction=False)
if __name__=='__main__':
    base=Path(sys.argv[1])
    calls,attempts,graph=audit(base)
    for name,rows in [('model_calls_D09.csv',calls),('attempts_D09.csv',attempts)]:
        with (base/name).open('x') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (base/'D08/graph.json').open('x').write(json.dumps(graph,indent=2))
    print(len(calls),len(attempts),sum(x['finished']-x['started'] for x in calls))
