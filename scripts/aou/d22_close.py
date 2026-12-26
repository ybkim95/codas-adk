"""Aggregate-only review of the D22 instrument audit."""
from pathlib import Path
import csv,sys,json
from scripts.aou.d21_close import replay as before,sha,load,update_belief,audit,render
from scripts.aou.d22_route import DEV,eligible,e
from codas.core.d22_loop import propose,review
from codas.core.d22_transfer import generate
from codas.core.family_gate import resolve
HASH=dict(support=e.SUPPORT,dev=DEV,reserved='c002a2b79aca23a18163b4bc8495d1d36278dab3feef5bab8618029f3ec981a6',
          challenge='916b5f136e4058ce013bec1f3f741d0a8151da2c246c7b9915befb7ccefaab01',
          fixed='a543435f8c6852c10de0bf875811198b3d887e183aadcf4614db20f45306e0f7',
          proposals='b818de8f821e429dfe39417a61d4ee4997302d3d3dedf5939e3fd1706d03eb56',
          transfer='77e2e8b3a5bc3e9d0a5f339291a132761f2f05fcc55697127213edf27f615389')
def replay(base):
    repo=Path(__file__).resolve().parents[2]
    root=base/'D22'
    for f,h in load(repo/'protocols/d22_manifest.json').items():
        if sha(base/f)!=h:raise ValueError(f)
        if f.startswith('protocols/') and sha(repo/f)!=h:raise ValueError('protocol')
    for k,h in HASH.items():
        if sha(root/(k+'.json'))!=h:raise ValueError(k)
    ledger=list(csv.DictReader((root/'costs.csv').open()))
    if len(ledger)!=15 or round(sum(float(r['billed_bytes_list_USD']) for r in ledger),6)!=1.679957:raise ValueError('costs')
    p,t=propose(root),generate(root)
    if p!=load(root/'proposals.json') or t!=load(root/'transfer.json'):raise ValueError('models')
    first=review(p['pool'],load(repo/'protocols/d22_review.json'))
    second=review(t['pool'],load(repo/'protocols/d22_transfer.json'))
    if first['offers'] or {k:x['expression'] for k,x in second['offers'].items()}!={k:v for k,v in e.SPECS.items() if k!='V'}:raise ValueError('review')
    keys,parent=eligible(root)
    r=load(root/'reserved.json')
    log=root/'reserved.jsonl'
    if sha(log)!=r['events'] or e.chain(parent,'reserved',r)!=log.read_text():raise ValueError('events')
    c=load(root/'challenge.json')
    graph=dict(files=HASH,clinical_promotion=False,first=first,second=second,challenge=c)
    for stage,slots in [('dev',tuple(e.SPECS)),('reserved',keys)]:
        d=load(root/(stage+'.json'))
        graph[stage]=resolve(d['results'],primary='V',keys=slots,checks=e.CHECKS,judge=e.checks)
        z=c[stage]
        test=(z['main'][1]>0 and z['horizon'][1]>0 and z['trim']>5 and z['upper'][1]>-4
              and z['upper'][2]<4 and z['steps'][1]>-500 and z['steps'][2]<500)
        if not z['parity'] or z['passed']!=test:raise ValueError('audit')
    if any(v['contributes'] for v in graph['reserved'].values()) or c['reserved']['passed']:raise ValueError('closed')
    calls,attempts,_=before(base)
    for k,x in {**p['pool'],**t['pool']}.items():
        f=root/'model'/(k+'.json')
        u=load(f);r=u['result']
        calls.append(dict(file=str(f.relative_to(base)),sha=sha(f),started=u['start'],finished=u['end'],
              model=r['model'],prompt_tokens=r['prompt_eval_count'],response_tokens=r['eval_count']))
        tested=k in second['offers']
        if not tested:status='conflict_group' if first['excluded'][k]=='opposing_signs' else 'review_issue'
        elif k not in keys:status='zone_dev'
        else:status='blocked_reference' if graph['reserved'][k]['own'] else 'zone_internal'
        attempts.append(dict(run='D22',id=k,source='model/'+k+'.json',endpoint='zone_reclassification',
            expression=x['expression'],direction=x['direction'],decision=status,effect_estimated=tested,internal_clinical=False))
    graph['scope']='Post-development aggregate audit. Deterministic direction for T. No autonomous or clinical claim.'
    if len(calls)!=162 or len(attempts)!=156 or sum(x['effect_estimated'] for x in attempts)!=55:raise ValueError('counts')
    return sorted(calls,key=lambda r:r['started']),attempts,graph
if __name__=='__main__':
    base=Path(sys.argv[1])
    calls,attempts,graph=replay(base)
    for name,rows in [('model_calls_D22.csv',calls),('attempts_D22.csv',attempts)]:
        with (base/name).open('x') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (base/'D22/graph.json').open('x').write(json.dumps(graph,indent=2))
    data,stats=audit(base,version='D22',attempt_version='D22',expected=(162,156))
    (base/'D22/lineage.json').open('x').write(json.dumps(stats,indent=2))
    (base/'Trajectory_ko.html').write_text(render(data,stats,version='D22'))
    print(stats,sum(r['finished']-r['started'] for r in calls[-10:]))
