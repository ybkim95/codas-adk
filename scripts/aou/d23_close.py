"""D23 aggregate replay. One reference and six correlated offers. Development closed."""
from pathlib import Path
import csv,sys,json
from scripts.aou.d22_close import replay as before,sha,load,update_belief,audit,render
from scripts.aou.d23_route import DEV,decisions,e
from codas.core.d23_loop import propose,verify
from codas.core.interval_evidence import ledger
HASH=dict(support=e.SUPPORT,dev=DEV,audit='c251af8cab97cc77c917d7d226c932701c56021aff7b79510990b03fb39aeccd',
          proposals='c26cc80011b3e88efbe84f27d46f689e582c8231c46da2dd63f497548dba8576')
def replay(base):
    repo=Path(__file__).resolve().parents[2]
    root=base/'D23'
    for f,h in load(repo/'protocols/d23_manifest.json').items():
        if sha(base/f)!=h:raise ValueError(f)
        if f.startswith('protocols/') and sha(repo/f)!=h:raise ValueError('protocol')
    for k,h in HASH.items():
        if sha(root/(k+'.json'))!=h:raise ValueError(k)
    costs=list(csv.DictReader((root/'costs.csv').open()))
    if (set(x['stage'] for x in costs)!=e.a.q.PREV|{'cbc23'} or len(costs)!=16 or
        round(sum(float(r['billed_bytes_list_USD']) for r in costs),6)!=1.977682):raise ValueError('costs')
    p=propose(root)
    if p!=load(root/'proposals.json'):raise ValueError('models')
    review=verify(p['pool'],load(repo/'protocols/d23_review.json'))
    if {k:x['expression'] for k,x in review['offers'].items()}!={k:v for k,v in e.a.SPECS.items() if k!='V'}:
        raise ValueError('review')
    d=load(root/'dev.json')
    z=load(root/'audit.json')
    if not z['parity'] or len(z['shift'])!=7 or len(z['augmented'])!=6:raise ValueError('audit')
    graph=dict(files=HASH,clinical_promotion=False,review=review,development={},reserved=[],audit=z)
    state=dict(outcome_stem='log_NLR',analyses=[],confounder_columns=['d23_locked_adjustment'])
    for item in decisions(root):
        k=item.feature
        row=d['results'][k]
        tests={'main':(row['level'],.04),'timing':(row['timing'],0),'planning_only':(row['level'],.12)}
        if k!='V':tests['increment']=(row['added'],.02)
        g=ledger(item,tests)
        graph['development'][k]=g
        ref='D23:'+DEV+':'+k
        state['analyses'].append(dict(analysis_id=ref,tool='multivariable_model',args=dict(feature=k),
            confounders=state['confounder_columns'],result=row))
        res=update_belief(state,feature=k,new_status=g['status'],rationale=json.dumps(g),
            evidence_ref=ref,refined_scope='D23 dev repeated CBC only',actor='offline audit',
            next_test='No new look. Independent design with verified units, timing and documented collection context.')
        if 'error' in res or not state['working_hypotheses'][-1]['history'][-1]['evidence_key']:raise ValueError('belief')
    graph['beliefs']=state['working_hypotheses']
    calls,attempts,_=before(base)
    for k,x in p['pool'].items():
        f=root/'model'/(k+'.json')
        u=load(f);r=u['result']
        calls.append(dict(file=str(f.relative_to(base)),sha=sha(f),started=u['start'],finished=u['end'],
              model=r['model'],prompt_tokens=r['prompt_eval_count'],response_tokens=r['eval_count']))
        attempts.append(dict(run='D23',id=k,source='model/'+k+'.json',endpoint='log_NLR',
            expression=x['expression'],direction=x['direction'],decision='cbc_dev',effect_estimated=True,internal_clinical=False))
    graph['scope']='Offline, support and post hoc diagnostics retained separately. Confidence defaults are placeholders.'
    if len(calls)!=168 or len(attempts)!=162 or sum(x['effect_estimated'] for x in attempts)!=61:raise ValueError('counts')
    return sorted(calls,key=lambda r:r['started']),attempts,graph
if __name__=='__main__':
    base=Path(sys.argv[1])
    calls,attempts,graph=replay(base)
    for name,rows in [('model_calls_D23.csv',calls),('attempts_D23.csv',attempts)]:
        with (base/name).open('x') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (base/'D23/graph.json').open('x').write(json.dumps(graph,indent=2))
    data,stats=audit(base,version='D23',attempt_version='D23',expected=(168,162))
    (base/'D23/lineage.json').open('x').write(json.dumps(stats,indent=2))
    (base/'Trajectory_ko.html').write_text(render(data,stats,version='D23'))
    print(stats,sum(r['finished']-r['started'] for r in calls[-6:]))
