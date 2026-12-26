"""Rebuild D01 through D06 public audit index from fixed sources."""
import csv,json,sys
from pathlib import Path
from scripts.aou.discovery_review import build
from scripts.aou.d06_close import close,load,sha
def index(base):
    calls,attempts=build(base)
    closed=close(base)
    for run,registry in [('D05','tournament'),('D06','selection')]:
        root=base/run
        reg=load(root/(registry+'.json'))
        for f in sorted((root/'model').glob('*.json')):
            x=load(f)
            r=x['result']
            calls.append(dict(file=str(f.relative_to(base)),sha=sha(f),started=x['start'],finished=x['end'],
                model=r['model'],prompt_tokens=r['prompt_eval_count'],response_tokens=r['eval_count']))
        for k,q in reg.get('pool',reg.get('proposals',{})).items():
            if run=='D05':
                expr='_'.join(q[f] for f in ('stat','scale','transform'))
                sign=1 if q['direction']=='higher' else -1
                end='low_activity_day'
                decision='abstained' if k in reg['distinct'] else 'duplicate_abstained'
            else:
                expr=q['expression']
                sign=q['direction']
                end='quiet_pulse_bpm'
                decision=('opposite_signed' if k==reg['selected'] else 'unselected' if k in reg['points'] else 'duplicate_unscored')
            attempts.append(dict(run=run,id=k,source=k+'.json',endpoint=end,expression=expr,direction=sign,
                decision=decision,effect_estimated=decision=='opposite_signed',internal_clinical=False))
    assert len(attempts)==57 and sum(x['effect_estimated'] for x in attempts)==36
    assert len(calls)==len(set(x['file'] for x in calls))==34
    if closed['d06']['advance'] or closed['d05']['advance']: raise ValueError('change')
    return sorted(calls,key=lambda x:x['started']),attempts
if __name__=='__main__':
    base=Path(sys.argv[1])
    calls,attempts=index(base)
    for name,rows in [('model_calls_D06.csv',calls),('attempts_D06.csv',attempts)]:
        with (base/name).open('x') as f:
            out=csv.DictWriter(f,list(rows[0]))
            out.writeheader()
            out.writerows(rows)
    print(len(calls),len(attempts),sum(c['finished']-c['started'] for c in calls))
