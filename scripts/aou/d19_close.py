"""D19 scope-preserving replay on aggregate receipts only."""
import sys,json,csv
from pathlib import Path
from scripts.aou.d18_close import replay as before,sha,load,update_belief
from scripts.aou.d18_lineage import audit,render
from scripts.aou.d19_internal import allow,DEV
from scripts.aou.d19_eval import SUPPORT
from codas.core.d19_loop import proposals,check
from codas.core.design_preflight import PairedPlan
HASH={'support':SUPPORT,'dev':DEV,
      'internal':'856ba700e368bbe8d84e287d930fd3dfbeb881202dc3566fd46bb41fd25fef58',
      'audit':'1d37937d6929e4eb19f8399744a710d5ef941b9ce83758481dca653f5a2910f4',
      'proposals':'b4aa4a5c1e1b6f700697103397dea7382f2a7fe606380df5b47d780e40f83f55'}
def replay(base):
    repo=Path(__file__).resolve().parents[2]
    root=base/'D19'
    for k,h in HASH.items():
        if sha(root/(k+'.json'))!=h:raise ValueError('D19 receipt')
    for name in ['d19_support.py','d19_eval.py','d19_internal.py','d19_audit.py','d19_loop.py']:
        f=Path(__file__).with_name(name) if name!='d19_loop.py' else repo/'codas/core'/name
        if sha(f)!=sha(root/name):raise ValueError('code')
    for name,h in [('d19.md','739f387ced559e97974ecfe9ec3970cd2cdead2898ff7b6968556f23f62e30c9'),
            ('d19_audit.md','b1a0b47fb5d300269de2ed71ad2704d21d880872b1b4116e536204df678ceee0'),
            ('d19_review.json','653e5bfcc0e45f18082a5d17ce49c0d98a50bce4041926095b8afca87ff9bc4d')]:
        if sha(repo/'protocols'/name)!=h or sha(base/'protocols'/name)!=h:raise ValueError('protocol')
    support,dev,internal,extra,reg=[load(root/(k+'.json')) for k in HASH]
    if proposals(root)!=reg:raise ValueError('model replay')
    review=load(repo/'protocols/d19_review.json')
    accepted=check(reg['pool'],review)
    if set(accepted['offers'])!={'P00','P10','P12'}:raise ValueError('eligibility')
    if [v['expression'] for v in accepted['offers'].values()]!=['minutes80','minutes100','late60']:raise ValueError('operator')
    power=PairedPlan(support['people'],1.,0.,.16,30).assess()
    if not (support['ready'] and not support['overlap'] and power['adequate_for_primary'] and dev['n']==support['people'] and allow(dev)):
        raise ValueError('development')
    if not (extra['parity'] and internal['parity'] and internal['passed'] and not internal['associations'] and
            min(internal['main']['ci'][0]+internal['strict']['gap'])>.2):raise ValueError('diagnostic')
    calls,attempts,_=before(base)
    state=dict(outcome_stem='wrist_pulse_time_scales',analyses=[],rounds=[],confounder_columns=['day','coverage','phase','volume'])
    for k,p in reg['pool'].items():
        f=root/'model'/(k+'.json')
        u=load(f)
        r=u['result']
        calls.append(dict(file=str(f.relative_to(base)),sha=sha(f),started=u['start'],finished=u['end'],
              model=r['model'],prompt_tokens=r['prompt_eval_count'],response_tokens=r['eval_count']))
        tested=k in accepted['offers']
        attempts.append(dict(run='D19',id=k,source='model/'+k+'.json',endpoint='pulse_short_up_slow_down',expression=p['expression'],
            direction=p['direction'],decision='review_issue' if not tested else ('slow_uncertain' if k=='P12' else 'volume_reversal'),
            effect_estimated=tested,internal_clinical=False))
        if not tested:continue
        feature='D19_'+k
        result=dev['results'][k]
        failed=[name for name,passed in result['checks'].items() if not passed]
        for status in ('PROPOSED','UNDER_TEST','CHALLENGED'):
            final=status=='CHALLENGED'
            if final:state['analyses'].append(dict(analysis_id=feature,tool='sensitivity_battery',args={'feature':feature},
                result=result,confounders=state['confounder_columns']))
            ans=update_belief(state,feature=feature,new_status=status,refined_scope='Short positive, slow negative, survives volume and timing controls',
                evidence_ref=feature if final else '858867c',actor='aggregate_replay',
                rationale='Failed criteria '+', '.join(failed) if final else p['expression'])
            if 'error' in ans:raise ValueError(ans)
        state['working_hypotheses'][-1].update(direction=1,slow_direction=-1,construct=p['expression'])
    if len(calls)!=137 or len(attempts)!=131 or sum(x['effect_estimated'] for x in attempts)!=48:raise ValueError('counts')
    graph=dict(board=state['working_hypotheses'],analyses=state['analyses'],files=HASH,power=power,review=accepted,
        clinical_promotion=False,model_internal_scoring=False,measurement_repeated=True,
        scope='Aggregate replay only. No clinical targets. Prior exposure to both sensor partitions. Confidence is uncalibrated.')
    return sorted(calls,key=lambda r:r['started']),attempts,graph
if __name__=='__main__':
    base=Path(sys.argv[1])
    calls,attempts,graph=replay(base)
    for name,rows in [('model_calls_D19.csv',calls),('attempts_D19.csv',attempts)]:
        with (base/name).open('x') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (base/'D19/graph.json').open('x').write(json.dumps(graph,indent=2))
    data,stats=audit(base,version='D19',attempt_version='D19',expected=(137,131))
    (base/'D19/lineage.json').open('x').write(json.dumps(stats,indent=2))
    (base/'Trajectory_ko.html').write_text(render(data,stats,version='D19'))
    print(stats,sum(r['finished']-r['started'] for r in calls[-6:]))
