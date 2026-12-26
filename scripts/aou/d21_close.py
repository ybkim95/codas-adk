"""Aggregate-only closure, no participant access and no new model calls."""
from pathlib import Path
import csv,sys,json
from scripts.aou.d20_close import replay as before,sha,load,update_belief,audit,render
from scripts.aou.d21b_route import b,eligible,DEV
from codas.core.d21_repair import propose,revise,verify
from codas.core.d21b_loop import propose as challenge
from codas.core.family_gate import resolve
HASH=dict(support=b.SUPPORT,b_dev=DEV,b_reserved='80ff827c7a198085a49e0891a52efdbbdf546a5decdf6c1e14c979db22d889ef',
          diag='631995d059b5fa12a1bd8a3dc691a1282978df43ae29cd4afed7b297dac91978',
          units='3be6d623e42b7a1f1cfc8faf7d4c49b65d8399eb982982794f82fe93ffa9018d',
          proposals='3b3e3134d379278b364a4eb11be2851ba41f09d486473efbf469d75df481f91a',
          revised='8e7055a7058f4c408bd1a1676ffaec2c36cfd1116a2a4f41095a141f4f0567c3',
          b_proposals='6cfa2f4a4341a7f5063db8cd82a49cbb1ad51f59672bc096fe22546c74a479bd')
def replay(base):
    repo=Path(__file__).resolve().parents[2]
    root=base/'D21'
    for f,h in load(repo/'protocols/d21_manifest.json').items():
        if sha(base/f)!=h:raise ValueError(f)
        if f.startswith('protocols/') and sha(repo/f)!=h:raise ValueError('protocol')
    for k,h in HASH.items():
        if sha(root/(k+'.json'))!=h:raise ValueError(k)
    if propose(root)!=load(root/'proposals.json') or revise(root)!=load(root/'revised.json') or challenge(root)!=load(root/'b_proposals.json'):raise ValueError('models')
    screen=(root/'screen.txt').read_text().splitlines()
    data=[dict(code=c,vocab=v,n_floor=int(n)) for v,c,n in map(str.split,screen[:-1])]
    if b.hashlib.sha256(json.dumps(data,indent=2).encode()).hexdigest()!=screen[-1].split()[1]:raise ValueError('screen')
    ledger=list(csv.DictReader((root/'costs.csv').open()))
    if len(ledger)!=14 or round(sum(float(r['billed_bytes_list_USD']) for r in ledger),6)!=1.604301:raise ValueError('budget')
    support=load(root/'support.json')
    if support['ready'] or support['support']['main'][1]>=100:raise ValueError('stop')
    keys,parent=eligible(root)
    if keys!=b.KEYS:raise ValueError('receipt')
    internal=load(root/'b_reserved.json')
    record=root/'b_reserved.jsonl'
    if (internal['events']!=sha(record) or b.chain('reserved',parent,internal['q'],internal['results'])!=record.read_text()
        or not internal['q']['ready']):raise ValueError('internal')
    graph=dict(files=HASH,clinical_promotion=False,model_effects=False,development_trigger='poor valid-night availability')
    for stage in ('dev','reserved'):
        rows=load(root/('b_'+stage+'.json'))['results']
        graph[stage]=resolve(rows,primary='V',keys=keys,checks=b.CHECKS,judge=b.checks)
    if any(x['contributes'] for x in graph['reserved'].values()):raise ValueError('closure')
    reg=revise(root)['pool']
    review=verify(reg,load(repo/'protocols/d21_review.json'))
    if set(review['offers'])!={'P00','R11'}:raise ValueError('eligibility')
    graph['review']=review
    graph['rejected']={'B0':'Retained step observations cannot demonstrate general loss','B1':'Outcome switched from missingness to steps'}
    graph['scope']='D21 sleep effects unestimated. D21b researcher-defined observation study. Summary ties not independent.'
    calls,attempts,_=before(base)
    for k,p in {**reg,**challenge(root)['pool']}.items():
        f=root/'model'/(k+'.json')
        u=load(f);r=u['result']
        calls.append(dict(file=str(f.relative_to(base)),sha=sha(f),started=u['start'],finished=u['end'],
              model=r['model'],prompt_tokens=r['prompt_eval_count'],response_tokens=r['eval_count']))
        status='conflict_group' if k in ['P02','P12'] else 'qc_stopped' if k in review['offers'] else 'review_issue'
        attempts.append(dict(run='D21',id=k,source='model/'+k+'.json',endpoint='recording' if k.startswith('B') else 'endoscopy_sleep',
            expression=p['expression'],direction=p['direction'],decision=status,effect_estimated=False,internal_clinical=False))
    if len(calls)!=152 or len(attempts)!=146 or sum(x['effect_estimated'] for x in attempts)!=51:raise ValueError('counts')
    return sorted(calls,key=lambda r:r['started']),attempts,graph
if __name__=='__main__':
    base=Path(sys.argv[1])
    calls,attempts,graph=replay(base)
    for name,rows in [('model_calls_D21.csv',calls),('attempts_D21.csv',attempts)]:
        with (base/name).open('x') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (base/'D21/graph.json').open('x').write(json.dumps(graph,indent=2))
    data,stats=audit(base,version='D21',attempt_version='D21',expected=(152,146))
    (base/'D21/lineage.json').open('x').write(json.dumps(stats,indent=2))
    (base/'Trajectory_ko.html').write_text(render(data,stats,version='D21'))
    print(stats,sum(r['finished']-r['started'] for r in calls[-9:]))
