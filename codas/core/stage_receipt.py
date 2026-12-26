"""Receipt-bound routing for retrospective checks and future staged workflows."""
from dataclasses import dataclass
from pathlib import Path
from hashlib import sha256
import json

def unique(pairs):
    d={}
    for k,x in pairs:
        if k in d:raise ValueError('duplicate field')
        d[k]=x
    return d

def read_receipt(path,digest):
    raw=Path(path).read_bytes()
    if sha256(raw).hexdigest()!=digest:raise ValueError('receipt mismatch')
    value=json.loads(raw,object_pairs_hook=unique)
    json.dumps(value,allow_nan=False)
    return value

@dataclass(frozen=True)
class Decision:
    feature:str
    eligible:bool
    failed:tuple
    reasons:tuple
def route(results,*,locked_keys,declared_checks,recalculate):
    """Check all slots, including failures. The trusted entrypoint supplies the locked formula."""
    if not locked_keys or len(set(locked_keys))!=len(locked_keys) or set(results)!=set(locked_keys):
        raise ValueError('expected full family')
    if not declared_checks or len(set(declared_checks))!=len(declared_checks):raise ValueError('checks')
    decisions=[]
    for k in locked_keys:
        row=results[k]
        r=recalculate(row)
        if not isinstance(r,dict) or set(r)!=set(declared_checks) or r!=row['checks']:raise ValueError('rule mismatch')
        if any(type(b) is not bool for b in (*r.values(),*row['checks'].values())):raise ValueError('typed checks')
        failed=tuple(name for name in declared_checks if not r[name])
        if row['passed'] is not (not failed):raise ValueError('contradictory decision')
        decisions.append(Decision(k,not failed,failed,('joint_pass',) if not failed else ('failed_development',)))
    return tuple(decisions)
