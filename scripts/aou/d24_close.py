"""Reconcile D24 code, aggregate contrasts and model proposals. No AoU calls."""
from pathlib import Path
import csv,sys,json
from scripts.aou.d23_close import replay as before,sha,load,update_belief,audit,render
from scripts.aou.d24_route import DEV,decide,eligible,e
from scripts.aou.d24_audit import INTERNAL
from codas.core.d24_loop import propose,verify
from codas.core.interval_evidence import compare
HASH=dict(support=e.SUPPORT,dev=DEV,reserved=INTERNAL,
          audit='a8d08f2cb3ccc57efe59b7cef4238a0dbd0fe80eaf2b8cc79c0f167f330ecbeb',
          proposals='22a42350f82af22bcc1ccf30a3ea58517786bc903aef2b8890eb602f0bcf16f5')
def replay(base):
    repo=Path(__file__).resolve().parents[2]
    root=base/'D24'
    for f,h in load(repo/'protocols/d24_manifest.json').items():
        if sha(base/f)!=h:raise ValueError(f)
        if f.startswith('protocols/') and sha(repo/f)!=h:raise ValueError('protocol')
    for k,h in HASH.items():
        if sha(root/(k+'.json'))!=h:raise ValueError(k)
    costs=list(csv.DictReader((root/'costs.csv').open()))
    if (set(x['stage'] for x in costs)!=e.a.q.PREV|{'events24'} or len(costs)!=17 or
        round(sum(float(r['billed_bytes_list_USD']) for r in costs),6)!=2.086216):raise ValueError('costs')
    p=propose(root)
    if p!=load(root/'proposals.json'):raise ValueError('models')
    review=verify(p['pool'],load(repo/'protocols/d24_review.json'))
    if list(review['offers'])!=['P10'] or review['offers']['P10']['expression']!='sleepMinutes_signed':
        raise ValueError('review')
    z=load(root/'audit.json')
    if z['parity'] is not True:raise ValueError('audit')
    graph=dict(files=HASH,clinical_promotion=False,review=review,audit=z)
    if eligible(root)!=(('G',),DEV):raise ValueError('gate')
    for stage,keys,parent in [('dev',e.KEYS,e.SUPPORT),('reserved',('G',),DEV)]:
        d=load(root/(stage+'.json'))
        log=root/(stage+'.jsonl')
        if sha(log)!=d['events'] or log.read_text()!=e.chain(parent,stage,d['qc'],d['results']):raise ValueError('events')
        graph[stage]=decide(d['results'],keys)
        g=d['results']['G']
        if not graph[stage]['G']['eligible'] or z[stage]['ci'][0]!=g['raw']:raise ValueError('group')
        if stage=='dev':
            for k in ['V','P10']:
                graph[stage][k]['magnitude_015']=compare(d['results'][k]['ref']['main'],.15)
                graph[stage][k]['zero']=compare(d['results'][k]['ref']['main'],0)
    calls,attempts,_=before(base)
    for k,x in p['pool'].items():
        f=root/'model'/(k+'.json')
        u=load(f);r=u['result']
        calls.append(dict(file=str(f.relative_to(base)),sha=sha(f),started=u['start'],finished=u['end'],
              model=r['model'],prompt_tokens=r['prompt_eval_count'],response_tokens=r['eval_count']))
        tested=k in review['offers']
        attempts.append(dict(run='D24',id=k,source='model/'+k+'.json',endpoint='second_record_step_deficit',
            expression=x['expression'],direction=x['direction'],decision='paired_dev' if tested else 'review_issue',
            effect_estimated=tested,internal_clinical=False))
    graph['scope']='Group response replicated internally. Investigator benchmark only. Both individual questions closed in development.'
    if len(calls)!=172 or len(attempts)!=166 or sum(x['effect_estimated'] for x in attempts)!=62:raise ValueError('counts')
    return sorted(calls,key=lambda r:r['started']),attempts,graph
if __name__=='__main__':
    base=Path(sys.argv[1])
    calls,attempts,graph=replay(base)
    for name,rows in [('model_calls_D24.csv',calls),('attempts_D24.csv',attempts)]:
        with (base/name).open('x') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (base/'D24/graph.json').open('x').write(json.dumps(graph,indent=2))
    data,stats=audit(base,version='D24',attempt_version='D24',expected=(172,166))
    (base/'D24/lineage.json').open('x').write(json.dumps(stats,indent=2))
    (base/'Trajectory_ko.html').write_text(render(data,stats,version='D24'))
    print(stats,sum(r['finished']-r['started'] for r in calls[-4:]))
