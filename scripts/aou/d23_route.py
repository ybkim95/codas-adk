"""Fail closed on a missing or inconsistent member, no mandatory reference pass."""
from pathlib import Path
if __package__:
    from . import d23_eval as e
    from codas.core.stage_receipt import route,read_receipt
else:
    import d23_eval as e
    from d23_receipt import route,read_receipt
DEV='b16f3943ac1883516d6a477d64f6c7351b1a3f7022853641271a0c009d524279'
def decisions(root=None):
    if root is None:root=e.a.ROOT
    d=read_receipt(root/'dev.json',DEV)
    qc=read_receipt(root/'support.json',e.SUPPORT)
    qc.pop('elapsed')
    if e.a.q.digest(Path(e.__file__))!='0ed75c6bc90a7a82fc36622420bc091cd5922fb729e6ae5b17a5acef92304d0f':
        raise ValueError('source')
    log=root/'dev.jsonl'
    if (not qc['ready'] or qc!=d['qc'] or d['events']!=e.a.q.digest(log)
        or e.chain('dev',e.SUPPORT,qc,d['results'])!=log.read_text()
        or any(k!=v['name'] for k,v in d['results'].items())):raise ValueError('evidence')
    return route(d['results'],locked_keys=e.KEYS,declared_checks=e.CHECKS,recalculate=e.gates)
def eligible(root=None):
    return tuple(t.feature for t in decisions(root) if t.eligible),DEV
if __name__=='__main__':
    keys,parent=eligible()
    if keys:e.run('reserved',keys,parent)
    else:print('D23_STOP')
