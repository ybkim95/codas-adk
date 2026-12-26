"""Verify D20 model receipts, failed start, recovery code and live-state record, aggregate replay separately."""
from pathlib import Path
import csv,sys,json
from scripts.aou.d19_close import replay as before,sha,load,update_belief,audit,render
from scripts.aou.d20_audit import events,DEV
from scripts.aou.d20_eval import SUPPORT
from scripts.aou.d20_support import SPECS
from scripts.aou.d20_eval import gates
from codas.core.stage_receipt import route,read_receipt
from codas.core.d20_loop import propose,verify
from codas.core.design_preflight import PairedPlan
HASH=dict(support=SUPPORT,dev=DEV,audit='48e2d79febc35301aaad6be5ac1c8cd320ea1e68503347328a20f41370fcb9af',
          proposals='728a6f915529e08d7bf2ded042366306f35715f28779022eaae44377ce3e8ee1')
def replay(base):
    repo=Path(__file__).resolve().parents[2]
    root=base/'D20'
    for k,h in HASH.items():
        if sha(root/(k+'.json'))!=h:raise ValueError('aggregate')
    for f,h in [('d20_eval.py','8c7ddd57558f080cb0a9e2f257b8bf3e25f497976e0213174be06f73003daf48'),
                ('d20_eval_v2.py','bdf35da47507eb7e752d6bbeadb8ab26ec6419fa0b2484ba1511293fbe3a2674')]:
        if sha(root/f)!=h:raise ValueError('revision')
    for name in ['d20_support.py','d20_eval.py','d20_audit.py','d20_loop.py']:
        f=Path(__file__).with_name(name) if name!='d20_loop.py' else repo/'codas/core'/name
        if name=='d20_eval.py':
            if sha(f)!=sha(root/'d20_eval_closed.py'):raise ValueError('closure')
        elif sha(f)!=sha(root/name):raise ValueError('source')
    for name,h in [('d20.md','c9e494f970bb3d7ff2c06917ba556c60daf1c472c71d499f444133e07bac2a87'),
                   ('d20_audit.md','be6cc8ed257b67296792ac6a62163233bf1b46d26415d8a63729fd976e533be5'),
                   ('d20_review.json','b653d28f89803d2c6e00bd0cd26631603114763d05f6d8478423536468e38bd5')]:
        if sha(repo/'protocols'/name)!=h or sha(base/'protocols'/name)!=h:raise ValueError('protocol')
    q,dev,extra,reg=[load(root/(k+'.json')) for k in HASH]
    if not (propose(root)==reg and extra['chain'] and extra['parity'] and events(dev)==(root/'events.jsonl').read_text()
        and dev['log']==sha(root/'events.jsonl') and dev['qc'] is None):raise ValueError('evidence')
    decisions=route(read_receipt(root/'dev.json',DEV)['results'],locked_keys=tuple(SPECS),
        declared_checks=('gap','net','timing','stress'),recalculate=gates)
    if any(d.eligible for d in decisions):raise ValueError('D20 closed')
    reviews=load(repo/'protocols/d20_review.json')
    approved=verify(reg['pool'],reviews)
    if set(approved['offers'])!=set(SPECS)-{'V'} or set(SPECS)!=set(dev['results']):raise ValueError('slots')
    plans={}
    for k,(lo,hi,sustained,ref) in SPECS.items():
        if k!='V':
            selected=approved['offers'][k]
            if selected['expression']!=f"{lo}_{hi}_{'sustained' if sustained else 'unrestricted'}_{ref}" or selected['direction']!=-1:
                raise ValueError('operator drift')
        f=dev['preflight'][k]
        if not (q['support'][k]['ready'] and f['ready'] and f['smd']<=.20 and f['rho']>=.50 and f['ess35']):raise ValueError('quality')
        b,c=q['support'][k]['main']
        plans[k]=PairedPlan(b*c//(b+c),10.,0.,5.,14).assess()
    if not all(v['adequate_for_primary'] for v in plans.values()):raise ValueError('planning')
    calls,attempts,_=before(base)
    state=dict(outcome_stem='recorded_drug_context',analyses=[],rounds=[],confounder_columns=['demographics','recorded history','activity','coverage'])
    for k,p in reg['pool'].items():
        f=root/'model'/(k+'.json')
        u=load(f);r=u['result']
        calls.append(dict(file=str(f.relative_to(base)),sha=sha(f),started=u['start'],finished=u['end'],
              model=r['model'],prompt_tokens=r['prompt_eval_count'],response_tokens=r['eval_count']))
        tested=k in approved['offers']
        attempts.append(dict(run='D20',id=k,source='model/'+k+'.json',endpoint='pulse_gap_by_C07_history',
            expression=p['expression'],direction=p['direction'],decision='context_failed' if tested else 'review_issue',
            effect_estimated=tested,internal_clinical=False))
        if not tested:continue
        feature='D20_'+k
        result=dev['results'][k]
        failed=[name for name,passed in result['checks'].items() if not passed]
        for status in ('PROPOSED','UNDER_TEST','CHALLENGED'):
            final=status=='CHALLENGED'
            if final:state['analyses'].append(dict(analysis_id=feature,tool='sensitivity_battery',args={'feature':feature},
              result=result,confounders=state['confounder_columns']))
            ans=update_belief(state,feature=feature,new_status=status,refined_scope='Annual C07 record versus other antihypertensive history; association only',
                evidence_ref=feature if final else 'c8c7f74',actor='aggregate_replay',
                rationale='Failed criteria '+', '.join(failed) if final else p['expression'])
            if 'error' in ans:raise ValueError(ans)
        state['working_hypotheses'][-1].update(direction=-1,construct=p['expression'])
    if len(calls)!=143 or len(attempts)!=137 or sum(x['effect_estimated'] for x in attempts)!=51:raise ValueError('counts')
    graph=dict(board=state['working_hypotheses'],analyses=state['analyses'],files=HASH,planning=plans,review=approved,
        live_event_hash=dev['log'],clinical_promotion=False,model_internal_scoring=False,
        scope='Live measurement and decision events, separate retrospective belief replay. Confidence not calibrated.')
    return sorted(calls,key=lambda r:r['started']),attempts,graph
if __name__=='__main__':
    base=Path(sys.argv[1])
    calls,attempts,graph=replay(base)
    for name,rows in [('model_calls_D20.csv',calls),('attempts_D20.csv',attempts)]:
        with (base/name).open('x') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (base/'D20/graph.json').open('x').write(json.dumps(graph,indent=2))
    data,stats=audit(base,version='D20',attempt_version='D20',expected=(143,137))
    (base/'D20/lineage.json').open('x').write(json.dumps(stats,indent=2))
    (base/'Trajectory_ko.html').write_text(render(data,stats,version='D20'))
    print(stats,sum(r['finished']-r['started'] for r in calls[-6:]))
