"""Append only D15 evidence. Replay the actual ballots rather than assigning a winner."""
import sys,json,csv
from pathlib import Path
from codas.core import d15_loop,d15_balanced
from scripts.aou.d14_close import replay as before,load,sha,update_belief
from codas.core.design_preflight import PairedPlan
FILES=dict(pilot='d24eca9c4d2bb6916e02435253f51561de142e53a46ce3215c0ad29256b21098',
    support='0dac129fc75c475df366443032f7b7eb7b95774c12404166d937802cb13782f9',
    covcheck='16bc8c9e674bed2058048e3081e61cfb372f4eff0b625f8a8bbe55ad0bfb2635',
    dev='8cf07bd3bfd22d43eb7c4db89523cd4e6a5deff8653010c0845e89f6f5ce5294')
def replay(base):
    root=base/'D15'
    for name,h in FILES.items():
        if sha(root/(name+'.json'))!=h:raise ValueError('receipt')
    for mod in ('extract','support','qc','pilot','eval'):
        f='d15_'+mod+'.py'
        if sha(Path(__file__).with_name(f))!=sha(root/f):raise ValueError('source')
    calls,attempts,_=before(base)
    rounds=[]
    for name,folder,engine,review in [('A',root,d15_loop,'d15_review'),('B',root/'constrained',d15_balanced,'d15_balanced_review')]:
        reviews=load(Path(__file__).resolve().parents[2]/'protocols'/(review+'.json'))
        res=engine.run(folder,reviews,replay=True)
        if res['decision']['winner'] is not None or len(res['votes'])!=(0 if name=='A' else 4):raise ValueError('ranking')
        rounds.append(dict(eligible=list(res['round']['offers']),excluded=res['round']['excluded'],
            votes=[v['best'] for v in res['votes']],decision=res['decision']))
        for k,h in res['hashes'].items():
            f=folder/'model'/(k+'.json')
            v=load(f)
            r=v['result']
            if sha(f)!=h or v['end']<=v['start']:raise ValueError('receipt')
            calls.append(dict(file=str(f.relative_to(base)),sha=h,started=v['start'],finished=v['end'],
                model=r['model'],prompt_tokens=r['prompt_eval_count'],response_tokens=r['eval_count']))
        for k,q in load(folder/'pool.json')['pool'].items():
            reason=res['round']['excluded'].get(k,'abstained')
            reason={'opposing_signs':'conflict_group','review_rejected':'review_issue'}.get(reason,reason)
            attempts.append(dict(run='D15',id=name+k,source=str((folder/'model'/(k+'.json')).relative_to(root)),
                endpoint='inpatient_record',expression=q['expression'],direction=q['direction'],decision=reason,
                effect_estimated=False,internal_clinical=False))
    if len(calls)!=114 or len(attempts)!=113 or sum(v['effect_estimated'] for v in attempts)!=39:raise ValueError('inventory')
    a,p,dev=[load(root/(k+'.json')) for k in ('covcheck','pilot','dev')]
    check=PairedPlan(a['n'],p['simulated_sd'],0,.004,2).assess()
    if not a['ready'] or not check['adequate_for_primary'] or a['bmi']<.2:raise ValueError('support')
    g,lo,hi=dev['gain']
    h,r,s=dev['H'],dev['R'],dev['stress']
    if abs(h[0]-r[0]-g)>1.1e-7 or not lo<=g<=hi:raise ValueError('gain')
    gates=[g>=.001,lo>0,max(dev['coef'])<0,h[1]>r[1],r[2]>h[2],g>dev['noise'],g>s['contact'],
           all(s[k]>0 for k in ('strict','lagged','late','broad'))]
    if dev['passed']!=gates or any(gates) or dev['advance'] or not dev['parity']:raise ValueError('decision')
    if (root/'internal.json').exists():raise ValueError('unexpected evaluation')
    state=dict(outcome_stem='inpatient_record',analyses=[],rounds=[],confounder_columns=['history','coverage','calendar'])
    label='D15_R'
    for status in ['PROPOSED','UNDER_TEST','CHALLENGED']:
        final=status=='CHALLENGED'
        if final:state['analyses'].append(dict(analysis_id=label,tool='incumbent_benchmark',args={'feature':label},
            result=dict(development=dev),confounders=state['confounder_columns']))
        x=update_belief(state,feature=label,new_status=status,rationale='No incremental gain on recorded inpatient endpoint' if final else '84 day step volume',
            evidence_ref=label if final else '4b7d0fd',refined_scope='Any recorded overnight admission within 365 days',actor='aggregate_replay')
        if 'error' in x:raise ValueError(x)
    state['working_hypotheses'][0].update(direction=-1,construct='mean_log1p_steps')
    graph=dict(board=state['working_hypotheses'],analyses=state['analyses'],files=FILES,rounds=rounds,
        scenario_only=check,clinical_promotion=False,internal_scored=False,independent_replication=False,
        scope='Retrospective replay of investigator comparator only. No model candidate scored. Confidence is not calibrated.')
    return sorted(calls,key=lambda v:v['started']),attempts,graph
if __name__=='__main__':
    base=Path(sys.argv[1])
    calls,attempts,graph=replay(base)
    for f,rows in [('model_calls_D15.csv',calls),('attempts_D15.csv',attempts)]:
        with (base/f).open('x') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (base/'D15/graph.json').open('x').write(json.dumps(graph,indent=2))
    print(len(calls),len(attempts),sum(x['finished']-x['started'] for x in calls),sum(x['finished']-x['started'] for x in calls[-20:]),graph['scenario_only'])
