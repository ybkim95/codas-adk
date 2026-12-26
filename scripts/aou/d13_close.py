"""Replay D13 with separate decisions for the trajectory, incremental and clinical questions."""
from pathlib import Path
import sys,json,csv
from scripts.aou.d12_close import close as prior,sha,load,update_belief
from scripts.aou.d13_plan import sign,screen
from scripts.aou.d13_eval import assess,SUPPORT
from scripts.aou.d13_audit import DEV
from codas.core.d13_loop import run
H={'support':SUPPORT,'dev':DEV,'audit':'7007a1150a5961e7f539b77655c50b2c610c4f0432d038d2bf76e9f6e3fa8f7e',
   'internal':'6bb490d68642b1b2726df1a566f5fe55bc0af9133e7813431e334a89766b22ba'}
def decisions(dev,internal,audit):
    if dev.get('internal') is not None or audit.get('parity') is not True or internal.get('parity') is not True:
        raise ValueError('reproduction')
    ok={}
    for k in ('R','L'):
        for x in [dev[k],internal[k]]:
            checks=assess(x,k)
            if not x['eligible'] or checks!=x['checks'] or x['passed']!=all(checks.values()):raise ValueError('drift')
            if abs(x['primary'][0]+x['rebound'][0]-x['remaining'][0])>2e-6:raise ValueError('trajectory')
            if k=='L' and abs(x['primary'][0]-x['mv'][0]+x['light'][0])>2e-6:raise ValueError('components')
        ok[k]=dev[k]['passed'] and internal[k]['passed']
    v=audit['volume']
    add=v['n']>=75 and abs(v['steps'][0])<.02 and v['matched'][2]<-.05
    if add!=v['qualified'] or add or internal['volume'] is not None:raise ValueError('incremental claim')
    return dict(R=ok['R'],L=ok['L'],volume_independent=False,clinical_promotion=False)
def replay(base):
    root=base/'D13'
    for k,h in H.items():
        if sha(root/(k+'.json'))!=h:raise ValueError(k)
    code={}
    for k in ('extract','support','eval','audit','internal','plan'):
        name='d13_'+k+'.py'
        code[name]=sha(root/name)
        if sha(Path(__file__).with_name(name))!=code[name]:raise ValueError('implementation')
    p=screen(load(root/'support.json'))
    if p!=load(root/'preflight.json') or not all(p[k]['0.35']['ready_for_design_review'] for k in ('R','L')):raise ValueError('design')
    dev,internal,audit=[load(root/(k+'.json')) for k in ('dev','internal','audit')]
    ok=decisions(dev,internal,audit)
    if not (ok['R'] and ok['L']):raise ValueError('unexpected result')
    calls,attempts,_=prior(base)
    for old,folder in [(True,root/'prior_v1'),(False,root)]:
        reg=load(folder/'proposals.json')
        if len(reg['hashes'])!=12 or {f.name:sha(f) for f in (folder/'model').glob('*.json')}!=reg['hashes']:
            raise ValueError('receipts')
        if old and (sha(folder/'proposals.json')!='86f149edbbfa8e20fc9f76a01d95d0090b9bd56045faa626b6750130c2033249'
                    or sha(folder/'d13_loop.py')!='29d1e9e4299f81064584b676fd796641eaeb36f800921efb40d1892fe5d41193'):
            raise ValueError('archived round')
        if not old:
            if sign(root)!='P03':raise ValueError('review')
            run(root/'model')
        for name in reg['hashes']:
            f=folder/'model'/name
            d=load(f)
            r=d['result']
            if not r['done'] or r['done_reason']!='stop' or r['model']!=d['request']['model'] or d['end']<d['start']:
                raise ValueError('call')
            calls.append(dict(file=str(f.relative_to(base)),sha=sha(f),started=d['start'],finished=d['end'],
                       model=r['model'],prompt_tokens=r['prompt_eval_count'],response_tokens=r['eval_count']))
        for k,v in reg['pool'].items():
            selection=(not old and k==reg['winner'])
            reason='prior_corrected' if old else ('trajectory_only' if selection else
                 'unselected' if reg['groups']['eligible'][v['expression']][0]==k else 'duplicate_unscored')
            attempts.append(dict(run='D13',id=('v1_' if old else '')+k,
                source=('prior_v1/model/' if old else 'model/')+k+'.json',endpoint='post_stay',
                expression=v['expression'],direction=v['direction'],decision=reason,effect_estimated=selection,internal_clinical=False))
    if len(attempts)!=89 or sum(x['effect_estimated'] for x in attempts)!=39 or len(calls)!=82:raise ValueError('counts')
    state=dict(outcome_stem='post_stay',analyses=[],rounds=[],confounder_columns=['person','phase'])
    edges=[]
    for k,what in [('R','step volume'),('L','activity ratio'),('volume_independent','ratio with similar step volume')]:
        feature='D13_'+k
        for status in ['PROPOSED','UNDER_TEST','SUPPORTED' if ok[k] else 'CHALLENGED']:
            final=status in ('SUPPORTED','CHALLENGED')
            if final:
                result=dict(development=dev[k],internal=internal[k]) if ok[k] else audit['volume']
                state['analyses'].append(dict(analysis_id=feature,tool='trajectory_analysis' if ok[k] else 'sensitivity_battery',
                      args={'feature':feature},result=result,confounders=state['confounder_columns']))
            x=update_belief(state,feature=feature,new_status=status,refined_scope=what+' among observed participants only',
                evidence_ref=feature if final else ('53d5ba2' if k=='volume_independent' else 'd7597e6'),
                actor='aggregate_replay',rationale=what if not final else 'both trajectory gates passed' if ok[k] else 'matched contrast spans zero')
            if 'error' in x:raise ValueError(x)
        state['working_hypotheses'][-1].update(direction=-1,construct=what)
        edges.append(dict(source=feature,target='clinical_promotion',permitted=False,reason='no clinical endpoint tested'))
    edges.append(dict(source='D13_L',target='D13_volume_independent',permitted=False,reason='failed volume challenge'))
    graph=dict(status=ok,board=state['working_hypotheses'],edges=edges,analyses=state['analyses'],receipts=H,source_hashes=code,
        exposure='D04 split within A, both partitions now used for stay13 sensor contrasts',
        interpretation='Retrospective replay only. Default confidence is not a calibrated probability. No clinical promotion.')
    return sorted(calls,key=lambda x:x['started']),attempts,graph
if __name__=='__main__':
    base=Path(sys.argv[1])
    calls,attempts,graph=replay(base)
    for f,rows in [('model_calls_D13.csv',calls),('attempts_D13.csv',attempts)]:
        with (base/f).open('x') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (base/'D13/graph.json').open('x').write(json.dumps(graph,indent=2))
    print(len(calls),len(attempts),sum(x['finished']-x['started'] for x in calls),sum(x['finished']-x['started'] for x in calls[-24:]))
