"""D17 aggregate replay. Retain every screened and excluded proposal."""
from pathlib import Path
import sys,csv,json
from scripts.aou.d16_close import replay as before,sha,load,update_belief
from scripts.aou.d17_plan import verify,SUPPORT
from scripts.aou.d17_eval import checks
from scripts.aou.d17_audit import DEV
HASH=dict(support=SUPPORT,dev=DEV,audit='214a7f58826d8c7347a98d3eb3f90fe8e5ec94ab1dab4d262b4db9d10f45aca6')
def replay(base):
    root=base/'D17'
    for k,v in HASH.items():
        if sha(root/(k+'.json'))!=v:raise ValueError('receipt')
    for k in ('d17_support','d17_extract','d17_eval','d17_audit','d17_function','d17_map'):
        f=k+'.py'
        if sha(Path(__file__).with_name(f))!=sha(root/f):raise ValueError('code')
    if sha(root/'signal_overlap.py')!=sha(Path(__file__).resolve().parents[2]/'codas/core/signal_overlap.py'):
        raise ValueError('signal check drift')
    plan=verify(root)
    if plan!=load(root/'plan.json'):raise ValueError('prospective review')
    eligible=plan['family']['offers']
    dev=load(root/'dev.json')
    audit=load(root/'audit.json')
    if not (dev['prediction_parity'] and audit['parity'] and dev['internal'] is None and set(eligible)==set(dev['results'])):
        raise ValueError('review or execution')
    support=load(root/'support.json')
    if not support['ready'] or audit['max_rel_se']>.05 or support['flow'][-1]!=dev['n']:raise ValueError('diagnostic')
    redundancy=support['overlap']
    calls,attempts,_=before(base)
    reg=load(root/'proposals.json')
    state=dict(outcome_stem='survey_fatigue_contrast',analyses=[],rounds=[],confounder_columns=['activity','coverage','age','sex','calendar','sleep'])
    for k,q in reg['pool'].items():
        f=root/'model'/(k+'.json')
        v=load(f)
        r=v['result']
        if sha(f)!=reg['hashes'][k] or v['end']<=v['start']:raise ValueError('lineage')
        calls.append(dict(file=str(f.relative_to(base)),sha=sha(f),started=v['start'],finished=v['end'],
            model=r['model'],prompt_tokens=r['prompt_eval_count'],response_tokens=r['eval_count']))
        attempts.append(dict(run='D17',id=k,source='model/'+k+'.json',endpoint='fatigue_vs_limitation',
                expression=q['expression'],direction=q['direction'],decision=('differential_failed' if k=='P12' else 'target_failed') if k in eligible else 'review_issue',
                effect_estimated=k in eligible,internal_clinical=False))
        if k not in eligible:continue
        out=dev['results'][k]
        if checks(out)!=out['checks'] or out['passed'] or all(out['checks'].values()):raise ValueError('decision')
        failed=[r for r,passed in out['checks'].items() if not passed]
        if k=='P12' and failed!=['contrast']:raise ValueError('P12 outcome')
        feature='D17_'+k
        for status in ('PROPOSED','UNDER_TEST','CHALLENGED'):
            final=status=='CHALLENGED'
            if final:state['analyses'].append(dict(analysis_id=feature,tool='sensitivity_battery',args={'feature':feature},
                result=out,confounders=state['confounder_columns']))
            x=update_belief(state,feature=feature,new_status=status,refined_scope='Fatigue relative to everyday physical limitation, same survey',
                evidence_ref=feature if final else '8610994',actor='aggregate_replay',
                rationale='Failed criteria '+', '.join(failed) if final else q['expression'])
            if 'error' in x:raise ValueError(x)
        state['working_hypotheses'][-1].update(direction=q['direction'],construct=q['expression'])
    if len(calls)!=126 or len(attempts)!=125 or sum(x['effect_estimated'] for x in attempts)!=45:raise ValueError('counts')
    graph=dict(board=state['working_hypotheses'],analyses=state['analyses'],prescore_overlap=redundancy,
            files=HASH,clinical_promotion=False,internal_scored=False,scope='Aggregate replay, not independent validation. Confidence is uncalibrated.')
    return sorted(calls,key=lambda x:x['started']),attempts,graph
if __name__=='__main__':
    base=Path(sys.argv[1])
    calls,attempts,graph=replay(base)
    for f,rows in [('model_calls_D17.csv',calls),('attempts_D17.csv',attempts)]:
        with (base/f).open('x') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (base/'D17/graph.json').open('x').write(json.dumps(graph,indent=2))
    print(len(calls),len(attempts),sum(x['finished']-x['started'] for x in calls),sum(x['finished']-x['started'] for x in calls[-6:]),graph["prescore_overlap"])
