"""Retrospective aggregate replay. Never generate replacement calls or rescore participants."""
from pathlib import Path
import json,csv,sys
from scripts.aou.d13_close import replay as before,sha,load,update_belief
from scripts.aou.d14_plan import confirm,review
from scripts.aou.d14_eval import assess,PILOT
from scripts.aou.d14_internal import DEV
from codas.core.reviewed_tournament import prepare,digest
from codas.core.measurement_decision import interval
FILES=dict(pilot=PILOT,dev=DEV,internal='14a1696552c63319c67e59bf709bbd72e4f979ab2bcdef1d250f619f1464bd2b')
def validate(d,internal):
    if not d['eligible'] or d['observed']!=(175 if internal else 400):raise ValueError('population')
    pairs=[('gain','r2',1),('mae_gain','mae',-1)]
    for key,metric,sign in pairs:
        point,*_=interval(d[key])
        if abs(point-sign*(d['R'][metric]-d['H'][metric]))>1.1e-6:raise ValueError('gain')
    if d['checks']!=assess(d,internal) or not d['passed'] or not all(d['checks'].values()):raise ValueError('decision')
def replay(base):
    root=base/'D14'
    for name,h in FILES.items():
        if sha(root/(name+'.json'))!=h:raise ValueError('receipt')
    for mod in ('base','plan','eval','internal'):
        f='d14_'+mod+'.py'
        if sha(Path(__file__).with_name(f))!=sha(root/f):raise ValueError('source')
    if review(base)!=load(root/'plan.json') or confirm(base)!=load(root/'precision.json') or not confirm(base)['0.1']['ready_for_design_review']:raise ValueError('precision')
    calls,attempts,_=before(base)
    dev=load(root/'dev.json')
    internal=load(root/'internal.json')
    if dev['internal'] is not None or not internal['parity']:raise ValueError('exposure')
    validate(dev['dev'],False)
    validate(internal['internal'],True)
    for k,d in [('dev',dev),('internal',internal)]:
        for model in ['H','R']:
            if d[k][model]['r2']!=internal[k+'_context'][model]['r2']:raise ValueError('reproduction')
    reg=load(root/'proposals.json')
    signed=load(Path(__file__).resolve().parents[2]/'protocols/d14_review.json')
    if len(reg['hashes'])!=12 or reg['winner'] is not None:raise ValueError('review')
    for name,h in reg['hashes'].items():
        f=root/'model'/name
        v=load(f)
        r=v['result']
        if h!=sha(f) or not r['done'] or r['done_reason']!='stop' or v['end']<=v['start']:raise ValueError('call')
        calls.append(dict(file=str(f.relative_to(base)),sha=h,started=v['start'],finished=v['end'],
            model=r['model'],prompt_tokens=r['prompt_eval_count'],response_tokens=r['eval_count']))
    cards={}
    for k,q in reg['pool'].items():
        reason=signed['review'][k]
        # Simulate revised review gate only; never run a replacement ballot.
        good=reason=='order_test_plausible'
        cards[k]=dict(digest=digest(q),decision='accept' if good or k=='P00' else 'reject',
            prose_direction=-1 if k=='P00' else q['direction'],formula=True,source=True,comparison=True,
            timing=k!='P03',falsifier=good)
        attempts.append(dict(run='D14',id=k,source='model/'+k+'.json',endpoint='week5_steps',expression=q['expression'],
            direction=q['direction'],decision='abstained' if good else 'direction_conflict' if k=='P00' else 'review_issue',
            effect_estimated=False,internal_clinical=False))
    sandbox=prepare(reg['pool'],cards)
    if sandbox['excluded'].get('P00')!='direction_conflict' or 'P02' in sandbox['offers']:raise ValueError('review drift')
    if len(calls)!=94 or len(attempts)!=97 or sum(v['effect_estimated'] for v in attempts)!=39:raise ValueError('inventory')
    state=dict(outcome_stem='week5_steps',analyses=[],rounds=[],confounder_columns=['history','coverage','duration'])
    label='D14_R'
    for status in ['PROPOSED','UNDER_TEST','SUPPORTED']:
        final=status=='SUPPORTED'
        if final:state['analyses'].append(dict(analysis_id=label,tool='incumbent_benchmark',args={'feature':label},
            result=dict(development=dev['dev'],internal=internal['internal']),confounders=state['confounder_columns']))
        x=update_belief(state,feature=label,new_status=status,rationale='gain replicated vs H only' if final else 'mean first-week log1p steps',
            evidence_ref=label if final else 'e72454f',refined_scope='Observed week-five mean log steps only',actor='aggregate_replay')
        if 'error' in x:raise ValueError(x)
    state['working_hypotheses'][0].update(direction=1,construct='mean_F_log1p_steps')
    graph=dict(board=state['working_hypotheses'],analyses=state['analyses'],files=FILES,review=signed['review'],
         simulated_review_only=sandbox,origin='human_directed',model_tournament='abstained',
         clinical_promotion=False,increment_over_simple_model=False,independent_replication=False,
         scope='Retrospective replay. Sensor forecast benchmark only. Confidence field is not calibrated.')
    return sorted(calls,key=lambda v:v['started']),attempts,graph
if __name__=='__main__':
    base=Path(sys.argv[1])
    calls,attempts,graph=replay(base)
    for f,rows in [('model_calls_D14.csv',calls),('attempts_D14.csv',attempts)]:
        with (base/f).open('x') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (base/'D14/graph.json').open('x').write(json.dumps(graph,indent=2))
    print(len(calls),len(attempts),sum(x['finished']-x['started'] for x in calls),sum(x['finished']-x['started'] for x in calls[-12:]))
