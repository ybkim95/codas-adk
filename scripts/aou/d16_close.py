"""D16 aggregate replay. Retain every screened and excluded proposal."""
from pathlib import Path
import sys,csv,json
from scripts.aou.d15_close import replay as before,sha,load,update_belief
from scripts.aou.d16_plan import verify,SUPPORT
from scripts.aou.d16_eval import gates
from scripts.aou.d16_audit import DEV
from codas.core.signal_overlap import summarize
HASH=dict(support=SUPPORT,dev=DEV,audit='134b4be33e2a8bf2e29596c365fd1dccbae60d111eaba1fac25264aca5d4105e')
def replay(base):
    root=base/'D16'
    for k,v in HASH.items():
        if sha(root/(k+'.json'))!=v:raise ValueError('receipt')
    for k in ('d16_support','d16_extract','d16_eval','d16_audit','discovery_schema'):
        f=k+'.py'
        if sha(Path(__file__).with_name(f))!=sha(root/f):raise ValueError('code')
    plan=verify(root)
    if plan!=load(root/'plan.json'):raise ValueError('prospective review')
    eligible=plan['family']['offers']
    dev=load(root/'dev.json')
    audit=load(root/'audit.json')
    if not (dev['parity'] and audit['parity'] and dev['internal'] is None and set(eligible)==set(dev['results'])):
        raise ValueError('review or execution')
    a,b,c=audit['near_pairs']
    redundancy=summarize(['P10','P11','P12'],[[1,a,b],[a,1,c],[b,c,1]],n=dev['n'])
    if abs(redundancy['participation']-audit['participation'])>2e-6:raise ValueError('dependence')
    calls,attempts,_=before(base)
    reg=load(root/'proposals.json')
    state=dict(outcome_stem='hemoglobin_change',analyses=[],rounds=[],confounder_columns=['activity','coverage','age','sex','gap'])
    for k,q in reg['pool'].items():
        f=root/'model'/(k+'.json')
        v=load(f)
        r=v['result']
        if sha(f)!=reg['hashes'][k] or v['end']<=v['start']:raise ValueError('lineage')
        calls.append(dict(file=str(f.relative_to(base)),sha=sha(f),started=v['start'],finished=v['end'],
            model=r['model'],prompt_tokens=r['prompt_eval_count'],response_tokens=r['eval_count']))
        attempts.append(dict(run='D16',id=k,source='model/'+k+'.json',endpoint='Hb_change_g_L',
                expression=q['expression'],direction=q['direction'],decision='tracking_failed' if k in eligible else 'review_issue',
                effect_estimated=k in eligible,internal_clinical=False))
        if k not in eligible:continue
        out=dev['results'][k]
        if gates(out)!=out['checks'] or out['passed'] or out['checks']['association'] or out['checks']['timing']:
            raise ValueError('decision')
        feature='D16_'+k
        for status in ('PROPOSED','UNDER_TEST','CHALLENGED'):
            final=status=='CHALLENGED'
            if final:state['analyses'].append(dict(analysis_id=feature,tool='sensitivity_battery',args={'feature':feature},
                result=out,confounders=state['confounder_columns']))
            x=update_belief(state,feature=feature,new_status=status,refined_scope='Recorded Hb change and preceding vendor zone durations',
                evidence_ref=feature if final else 'eb35264',actor='aggregate_replay',
                rationale='Family and timing limits cross zero' if final else q['expression'])
            if 'error' in x:raise ValueError(x)
        state['working_hypotheses'][-1].update(direction=q['direction'],construct=q['expression'])
    if len(calls)!=120 or len(attempts)!=119 or sum(x['effect_estimated'] for x in attempts)!=42:raise ValueError('counts')
    graph=dict(board=state['working_hypotheses'],analyses=state['analyses'],posthoc_overlap=redundancy,
            files=HASH,clinical_promotion=False,internal_scored=False,scope='Aggregate replay, not independent validation. Confidence is uncalibrated.')
    return sorted(calls,key=lambda x:x['started']),attempts,graph
if __name__=='__main__':
    base=Path(sys.argv[1])
    calls,attempts,graph=replay(base)
    for f,rows in [('model_calls_D16.csv',calls),('attempts_D16.csv',attempts)]:
        with (base/f).open('x') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (base/'D16/graph.json').open('x').write(json.dumps(graph,indent=2))
    print(len(calls),len(attempts),sum(x['finished']-x['started'] for x in calls),sum(x['finished']-x['started'] for x in calls[-6:]),graph["posthoc_overlap"])
