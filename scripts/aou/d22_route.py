"""All development checks and exact source bound before D22 internal measurement."""
from pathlib import Path
if __package__:
    from . import d22_eval as e
    from codas.core.stage_receipt import route,read_receipt
else:
    import d22_eval as e
    from d22_receipt import route,read_receipt
DEV='27c35310488e9212750725b7dab6727a31c7213fd110398ecb2add05415783fc'
def eligible(root=None):
    if root is None:root=e.a.OUT
    d=read_receipt(root/'dev.json',DEV)
    if e.a.q.digest(Path(e.__file__))!='f076375b4ff0324de5bf2aeeda4c707c0fc4cf8a635d508cdb4dc6f0277a391a':raise ValueError('source')
    log=root/'dev.jsonl'
    if (not d['qc']['ready'] or d['events']!=e.a.q.digest(log) or e.chain(e.SUPPORT,'dev',d)!=log.read_text()
        or any(k!=v['name'] for k,v in d['results'].items())):raise ValueError('evidence')
    decisions=route(d['results'],locked_keys=tuple(e.SPECS),declared_checks=e.CHECKS,recalculate=e.checks)
    if not decisions[0].eligible:raise ValueError('primary')
    return tuple(t.feature for t in decisions if t.eligible),DEV
if __name__=='__main__':e.run('reserved',*eligible())
