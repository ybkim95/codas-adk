"""Reconcile local, nonparticipant generation receipts to public aggregate rows."""
from pathlib import Path
import csv,json,sys,hashlib
from scripts.aou.d01_close import reconcile
from scripts.aou.d04_eval import registry,BLOCK
def gate(spec,review):
    """Require reviewed measurement, temporal direction and baseline before a future lock."""
    if (not isinstance(spec.get('expression'),str) or not spec['expression'].strip()
        or type(spec.get('direction')) is not int or spec['direction'] not in (-1,1)): return 'invalid'
    if review.get('expression')!=spec['expression']: return 'unreviewed_expression'
    if review.get('source_verified') is not True or review.get('endpoint_verified') is not True: return 'unsupported_prior_or_endpoint'
    if type(review.get('prose_direction')) is not int or review['prose_direction']!=spec['direction']: return 'direction_conflict'
    if review.get('temporal_order') not in ('predictor_before_target','explicit_same_day_summary'): return 'time_ambiguous'
    if review.get('new_relative_to_baseline') is not True: return 'baseline_overlap'
    if review.get('falsifier_logic_verified') is not True: return 'unverified_falsifier'
    return 'eligible_for_lock'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def build(root):
    calls=[]
    for path in sorted(root.glob('D0[134]/model/*.json')):
        d=json.loads(path.read_text())
        r=d['result']
        if not r['done'] or r['done_reason']!='stop' or d['request']['model']!=r['model']:
            raise ValueError('incomplete response')
        calls.append(dict(file=str(path.relative_to(root)),sha=sha(path),started=d['start'],finished=d['end'],
            model=r['model'],prompt_tokens=r['prompt_eval_count'],response_tokens=r['eval_count']))
    if len(calls)!=14: raise ValueError('incomplete call history')
    rows,metrics=reconcile(root/'D01')
    event=[]
    for h in rows:
        k=h['id']
        x=metrics.get(k)
        status=h['decision']
        if x:
            status='baseline_overlap' if x['p'] is None else 'measurement_failed' if not x['dev_pass'] else 'clinical_gate_failed'
        event.append(dict(run='D01',id=k,source=h['source'],endpoint='HbA1c',expression=h['op']+'('+h['a']+
             (','+h['b'] if h['b']!='none' else '')+')',direction=h['sign'],decision=status,
             effect_estimated=bool(x and x['p'] is not None),internal_clinical=False))
    lead=json.loads(json.loads((root/'D03/model/lead.json').read_text())['result']['response'])
    if (lead['steps'],lead['start'],lead['direction'])!=('brisk',18,'higher'): raise ValueError('contrast drift')
    event.append(dict(run='D03',id='time',source='lead.json',endpoint='quiet_HR_change',
        expression='evening_brisk_steps',direction=1,decision='margin_failed',effect_estimated=True,internal_clinical=False))
    q=root/'D04/results.txt'
    if sha(q)!='c46cc45497155885c11d693ccf2cdce8be46a071025205f6da016b94c6d7dc63': raise ValueError('D04 mismatch')
    lines=q.read_text().splitlines()[1:]
    observed=[]
    for path in sorted((root/'D04/model').glob('panel*.json')):
        d=json.loads(path.read_text())
        for t,h in json.loads(d['result']['response']).items():
            observed.append((path.name,dict(trait=t,marker=h['marker'],sign=1 if h['direction']=='higher' else -1)))
    if [h for p,h in observed]!=registry() or len(lines)!=12: raise ValueError('D04 lock')
    for i,((path,h),line) in enumerate(zip(observed,lines),1):
        values=line.split()
        if int(values[0])!=i or float(values[6])<.05: raise ValueError('unreviewed result')
        status=BLOCK.get(i) or ('measurement_failed' if float(values[2])<1/3 else 'clinical_gate_failed')
        event.append(dict(run='D04',id=i,source=path,endpoint=h['trait'],expression=h['marker'],direction=h['sign'],
             decision=status,effect_estimated=True,internal_clinical=False))
    m=root/'M03/report.json'
    if sha(m)!='c999597f9b75f94a79c2be861345fd6f36060d9b3a6784c00a9e1484e45b4a02': raise ValueError('M03 mismatch')
    r=json.loads(m.read_text())
    for sample in [r['dev'],r['internal']]:
        for j,(a,b) in enumerate([(0,2),(1,3),(2,3)]):
            gap=sample['r'][a]-sample['r'][b]
            if abs(gap-sample['diff'][j])>.00002 or sample['ci'][j][0]<=[.20,.20,.10][j] or sample['strict_r'][a]<=sample['strict_r'][b]:
                raise ValueError('M03 decision')
    return sorted(calls,key=lambda a:a['started']),event
def save(root):
    calls,event=build(root)
    for path,data in [('calls.csv',calls),('attempts.csv',event)]:
        with (root/path).open('x') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    print(len(calls),len(event),sum(r['effect_estimated'] for r in event),sum(c['finished']-c['started'] for c in calls))
if __name__=='__main__': save(Path(sys.argv[1]))
