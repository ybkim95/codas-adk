"""Restrict secondary interpretation when necessary evidence is missing.

A tied summary does not prove participant-level identity. Report it as a
possible duplicate only. Never alter the individual predeclared test.
"""
from codas.core.stage_receipt import route
def resolve(rows,*,primary,keys,checks,judge):
    if primary not in keys or any(k!=v['name'] for k,v in rows.items()):raise ValueError('identity')
    decisions=route(rows,locked_keys=keys,declared_checks=checks,recalculate=judge)
    ok={t.feature:t.eligible for t in decisions}
    seen=[]
    output={}
    for k in [primary,*[x for x in keys if x!=primary]]:
        evidence={f:v for f,v in rows[k].items() if f not in ('name','passed','checks')}
        if not evidence:raise ValueError('missing estimates')
        tied=next((j for j,t in seen if t==evidence),None)
        seen.append((k,evidence))
        output[k]=dict(own=ok[k],necessary=ok[primary],same_summary_as=tied,
            contributes=ok[k] and ok[primary] and tied is None)
    return output
