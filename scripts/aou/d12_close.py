"""Aggregate replay of D10–D12. Does not query the Workbench."""
from pathlib import Path
import json,csv,sys
from scripts.aou.d08_close import audit,load,sha,ScientificClaimGraph,update_belief
from scripts.aou.d11_eval import checks
from scripts.aou.d12 import decision
from scripts.aou.d11_plan import review,SUPPORT
from scripts.aou.discovery_review import gate
from codas.core.d11_loop import run
HASHES={'D10/report.json':'1588226314bc4b8af01e17809288ef02df09a48e3bec5a67247d72558ee377c2',
        'D11/support.json':SUPPORT,
        'D11/result.json':'3636cb9aaaaa82b86078036cfbe43715208aeed4988d186f81a667e0c1d6aa3a',
        'D11/audit.json':'dd13a3f29b52f058be9fad7888e86d88e88f326ccaac2c9720c8429a6a75713d',
        'D12/report.json':'fd6e4c1ddc254888cf9931889f2d43bf964133d2dad964f3b96cb35fe363337c'}
def close(base):
    for path,h in HASHES.items():
        if sha(base/path)!=h:raise ValueError(path)
    for src,dst in [('d10','D10/d10b'),('d11_qc','D11/d11_qc'),('d11_eval','D11/d11_eval'),
                    ('d11_extract','D11/d11_extract'),('d11_verify','D11/d11_verify'),('d12','D12/d12')]:
        if sha(Path(__file__).with_name(src+'.py'))!=sha(base/(dst+'.py')):raise ValueError(src)
    sess=base/'D11'
    reg=load(sess/'proposals.json')
    signed=load(Path(__file__).resolve().parents[2]/'protocols/d11_review.json')
    if (signed['selection_digest']!=sha(sess/'proposals.json') or reg['winner']!='P02'
        or gate(reg['pool']['P02'],signed)!='eligible_for_lock'): raise ValueError('review')
    records={f.name:sha(f) for f in (sess/'model').glob('*.json')}
    if records!=reg['hashes'] or len(records)!=12:raise ValueError('missing model call')
    run(sess/'model')
    plan=review(sess/'support.json')
    if plan!=load(sess/'preflight.json') or not plan['0.25']['ready_for_design_review']:raise ValueError('design')
    d=load(sess/'result.json')
    u=load(base/'D12/report.json')
    if (d['internal'] is not None or not load(sess/'audit.json')['rx']['parity'] or checks(d)!=d['checks']
        or d['passed']!=all(d['checks'].values()) or d['passed'] or decision(u['internal'])!=u['passed']
        or u['passed'] or not u['baseline']['D05_parity']):raise ValueError('decision')
    calls,attempts,_=audit(base)
    for path in sorted((sess/'model').glob('*.json')):
        v=load(path)
        r=v['result']
        calls.append(dict(file=str(path.relative_to(base)),sha=sha(path),started=v['start'],finished=v['end'],
            model=r['model'],prompt_tokens=r['prompt_eval_count'],response_tokens=r['eval_count']))
    for k,p in reg['pool'].items():
        win=k==reg['winner']
        first=reg['groups']['eligible'][p['expression']][0]
        attempts.append(dict(run='D11',id=k,source=k+'.json',endpoint='C07_vs_C09',expression=p['expression'],
            direction=p['direction'],decision='margin_failed' if win else 'duplicate_unscored' if first!=k else 'unselected',
            effect_estimated=win,internal_clinical=False))
    if len(calls)!=58 or len(attempts)!=73 or sum(r['effect_estimated'] for r in attempts)!=38:raise ValueError('lineage')
    for c in calls:
        if sha(base/c['file'])!=c['sha'] or c['started']>=c['finished']:raise ValueError('calls')
    graph=ScientificClaimGraph(code_commit='446d082')
    label='D11_P02'
    formula=reg['pool']['P02']['expression']
    state=dict(outcome_stem='recorded_drug_contrast',analyses=[],rounds=[],confounder_columns=['arm','period'])
    for status in ['PROPOSED','UNDER_TEST','CHALLENGED']:
        final=status=='CHALLENGED'
        if final:state['analyses'].append(dict(analysis_id=label,tool='sensitivity_battery',args={'feature':label},
            result=dict(evaluable=True,checks=d['checks'],results=d),confounders=state['confounder_columns']))
        a=update_belief(state,feature=label,new_status=status,rationale='main CI excludes minimum decline, net uncertain' if final else formula,
            evidence_ref=label if final else 'b07c235',refined_scope='D11 development only',actor='aggregate_replay')
        if 'error' in a:raise ValueError(a)
    state['working_hypotheses'][-1].update(direction=-1,construct=formula)
    node=graph.add_claim_node(node_id=label,scientific_question='Does the zone minus step measure decline more after first B than C records?',
        origin='human_ai_codesigned',competing_explanations=['steps','timing','clinical indication','device'],
        observable_predictions=['change contrast below -0.05'],required_resolution='daily_summaries',
        actual_input_resolution='daily_summaries',requested_claim_scope='activity_adjusted_zone_minutes_proxy',
        feature_name=label,feature_formula='log1p(cardio + peak) - log1p(steps)',
        cohort_and_time_contract=dict(protocol='b07c235',share='A',partition='dev'),test_family_id='D11',
        falsification_protocol=list(d['checks']),falsification_passed=False,has_m0_comparator=False,
        has_mraw_comparator=False,evidence_metrics=dict(run_id='D11',aggregate=d,conditions=d['checks'],receipt=HASHES['D11/result.json']))
    if node['release_gate']['promotion_permitted']:raise ValueError('promotion')
    return sorted(calls,key=lambda v:v['started']),attempts,dict(graph=graph.to_dict(),board=state['working_hypotheses'],
        hashes=HASHES,meaning='Retrospective replay. No clinical inference or probability calibration.',
        sensor_only_internal='D12 D01 sensors',D12_combined_pass=u['passed'],D11_internal=False)
if __name__=='__main__':
    base=Path(sys.argv[1])
    calls,attempts,graph=close(base)
    for name,rows in [('model_calls_D12.csv',calls),('attempts_D12.csv',attempts)]:
        with (base/name).open('x') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (base/'D11/graph.json').open('x').write(json.dumps(graph,indent=2))
    print(len(calls),len(attempts),sum(x['finished']-x['started'] for x in calls),sum(x['finished']-x['started'] for x in calls[-12:]))
