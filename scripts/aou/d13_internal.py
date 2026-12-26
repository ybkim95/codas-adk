"""D13. Evaluate only primary trajectories once after positive development audits."""
from pathlib import Path
import json,time
if __package__:
    from . import d13_audit as valid
else:
    import d13_audit as valid
s=valid.s
def run():
    valid.guard()
    tick=time.monotonic()
    if s.sha(Path(valid.__file__))!='996e4eab761a37258e7819ed336a8fd2d0005fe6814a7a2f81c92c2e039378c3':raise ValueError('audit code')
    f=s.ROOT/'audit13.json'
    if s.sha(f)!='7007a1150a5961e7f539b77655c50b2c610c4f0432d038d2bf76e9f6e3fa8f7e':raise ValueError('audit drift')
    audit=json.loads(f.read_text())
    if audit['parity'] is not True or audit['volume']['qualified'] is not False:raise ValueError('unexpected audit')
    dev=json.loads((s.ROOT/'effects_dev.json').read_text())
    for k in ('R','L'):
        if not dev[k]['passed'] or not all(valid.test.assess(dev[k],k).values()):raise ValueError('no permission')
    dest=s.ROOT/'effects_internal.json'
    if dest.exists():raise ValueError('completed')
    with (s.ROOT/'internal.started').open('x') as fp:fp.write(s.sha(Path(__file__)))
    a,r=s.load('reserved')
    q=s.audit(a,r)
    out={'support':{k:q[k] for k in ('anchors','pre','main','retained','available') if k in q}}
    out.update({k:valid.test.score(a,r,k,True) for k in ('R','L')})
    out.update(parity=valid.verify('reserved',out),volume=None,elapsed=round(time.monotonic()-tick,3))
    s.emit(out,dest)
if __name__=='__main__':run()
