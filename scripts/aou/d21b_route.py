"""Recompute locked decisions from development evidence before any reserved access."""
from pathlib import Path
if __package__:
    from . import d21b as b
    from codas.core.stage_receipt import read_receipt,route
else:
    import d21b as b
    from d21_receipt import read_receipt,route
DEV='4d1e7b8df6523fc9b73e8d68b28f0193febf476ce5d89f71a14e2d4d7ed7e766'
def eligible(root=None):
    if root is None:root=b.a.OUT
    if b.file_sha(Path(b.__file__))!='91bd8062515d5c83e4ded2320b5062831d08b687eca6bc484018ac251fbe59cc':raise ValueError('engine')
    d=read_receipt(root/'b_dev.json',DEV)
    f=root/'b_dev.jsonl'
    if (d['q']['ready'] is not True or d['q']['n25']<250 or b.file_sha(f)!=d['events']
        or b.chain('dev',b.SUPPORT,d['q'],d['results'])!=f.read_text()
        or any(r['name']!=k for k,r in d['results'].items())):raise ValueError('development')
    ok=route(d['results'],locked_keys=b.KEYS,declared_checks=b.CHECKS,recalculate=b.checks)
    if not ok[0].eligible:raise ValueError('failed primary')
    return tuple(t.feature for t in ok if t.eligible),DEV
if __name__=='__main__':b.run('reserved',*eligible())
