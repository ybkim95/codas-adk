"""D18 aggregate replay. Distinguish transferred contrasts from new model offers."""
from pathlib import Path
import sys,csv,json
from scripts.aou.d17_close import replay as before,sha,load,update_belief
from scripts.aou.d18_internal import DEV,approved
from scripts.aou.d18_eval import gates,SUPPORT
from codas.core.d18_review import review,formal
HASH=dict(support=SUPPORT,dev=DEV,internal='a214e4f8b262065c9001aba8134bf500de4b15dd062a4355ad277910e6953021',
          audit='c23b4107487fad1237088c0288b7a5318d56eac542973c8d27c24b13a2b693c6')
EVENTS=dict(C0='a247e8f17377c330d856e18de182c90997c43153034ca4bc07066f932d4edffb',
    C1='b300e0d1e994aa1ace8eb400ef00f94f4d50042606b601600843c1d810ab93c2',
    R0='7c877935cac0fed8ff4dcbc248328eb346c01d44eb21dd67133c88b4f495c75d',
    R0b='eea854735dfa935a2c69c7866db55c3c7a76038a880260c6b33f86cf28897a3d',
    R1='c58de9e8d49d149fa9ef94898df3a1bd9b0151ce8469df0de23ff002809fc25d')
def replay(base):
    root=base/'D18'
    for k,v in HASH.items():
        if sha(root/(k+'.json'))!=v:raise ValueError('receipt')
    for k in ('map','extract','support','eval','internal','measure'):
        name='d18_'+k
        if sha(Path(__file__).with_name(name+'.py'))!=sha(root/(name+('_v2' if k=='measure' else '')+'.py')):raise ValueError('code')
    for k in ('d18_review.py','design_preflight.py'):
        if sha(root/k)!=sha(Path(__file__).resolve().parents[2]/'codas/core'/k):raise ValueError('review')
    dev,internal,audit=[load(root/(k+'.json')) for k in ['dev','internal','audit']]
    if not approved(dev) or not internal['scored'] or not internal['disjoint'] or internal['passed']:raise ValueError('stage')
    if gates(internal)!=internal['checks'] or [k for k,b in gates(internal).items() if not b]!=['precision']:raise ValueError('gates')
    if audit['main']['n']!=dev['change']['n'] or abs(audit['main']['rho'][2]-dev['change']['rho'])>6e-6:raise ValueError('measurement')
    calls,attempts,_=before(base)
    for k,h in EVENTS.items():
        f=root/'model'/(k+'.json')
        v=load(f)
        r=v['result']
        if sha(f)!=h or v['end']<=v['start']:raise ValueError('lineage')
        calls.append(dict(file=str(f.relative_to(base)),sha=h,started=v['start'],finished=v['end'],
            model=r['model'],prompt_tokens=r['prompt_eval_count'],response_tokens=r['eval_count']))
    prose=review(root/'model')
    tests=formal(root/'model')
    if [k for k,v in tests.items() if v['consistent']]!=['C1'] or tests['C1']['probe']!='reverse':raise ValueError('challenge')
    state=dict(outcome_stem='COPE_PHQ2',analyses=[],rounds=[],confounder_columns=['activity','coverage','age','sex','calendar','sleep'])
    for arm,reason in [('first','gain uncertainty includes zero despite replicated association'),
                       ('change','poor split reliability before score, no incremental value')]:
        feature='D18_'+arm
        for status in ('PROPOSED','UNDER_TEST','CHALLENGED'):
            final=status=='CHALLENGED'
            if final:state['analyses'].append(dict(analysis_id=feature,tool='sensitivity_battery',args={'feature':feature},
              result=dict(dev=dev[arm],internal=internal if arm=='first' else None),confounders=state['confounder_columns']))
            ans=update_belief(state,feature=feature,new_status=status,refined_scope='D17 P12 applied to COPE '+arm,
                evidence_ref=feature if final else 'dd91bca',actor='aggregate_replay',
                rationale=reason if final else 'Transfer of recorded sleep duration SD')
            if 'error' in ans:raise ValueError(ans)
        state['working_hypotheses'][-1].update(direction=1,construct='sleep_sd_'+arm)
    if len(calls)!=131 or len(attempts)!=125 or sum(x['effect_estimated'] for x in attempts)!=45:raise ValueError('counts')
    graph=dict(board=state['working_hypotheses'],analyses=state['analyses'],files=HASH,
        prose=prose,prose_accepted=[],formal=tests,clinical_promotion=False,internal_scored=['first'],
        scope='Aggregate replay of two researcher-defined transfers of D17 P12. Uncalibrated confidence. No external validation.')
    return sorted(calls,key=lambda x:x['started']),attempts,graph
if __name__=='__main__':
    base=Path(sys.argv[1])
    calls,attempts,graph=replay(base)
    with (base/'model_calls_D18.csv').open('x') as fp:
        w=csv.DictWriter(fp,fieldnames=list(calls[0]))
        w.writeheader()
        w.writerows(calls)
    (base/'D18/graph.json').open('x').write(json.dumps(graph,indent=2))
    print(len(calls),len(attempts),sum(x['finished']-x['started'] for x in calls),sum(x['finished']-x['started'] for x in calls[-5:]))
