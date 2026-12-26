"""D24 participant partition transition, conditional on the group endpoint."""
from pathlib import Path
if __package__:
    from . import d24_eval as e
    from codas.core.stage_receipt import read_receipt,route
else:
    import d24_eval as e
    from d24_receipt import read_receipt,route
DEV='42b67611d85a3af623c149ee830c9f5e4504aefd565911e6b95e62f129562e09'
def decide(rows,keys):
    if set(rows)!=set(keys) or 'G' not in keys:raise ValueError('family')
    out={}
    for k in keys:
        r=rows[k]
        if r['name']!=k or type(r['ready']) is not bool:raise ValueError('identity')
        checks=('support','level','net','stress','raw')
        if k=='G':checks+=('diff','product','missing')
        if not r['ready']:checks=('support',)
        dec=route({k:r},locked_keys=(k,),declared_checks=checks,recalculate=e.checks)[0]
        out[k]=dict(own=dec.eligible,failed=list(dec.failed),eligible=dec.eligible and rows['G']['passed'] is True)
    return out
def eligible(root=None):
    if root is None:root=e.a.ROOT
    d=read_receipt(root/'dev.json',DEV)
    if e.a.q.digest(Path(e.__file__))!='68361c3f6034a600c3f48f8a189dcd87c76e99229188394a70f2cb715b09b2ab':
        raise ValueError('code')
    log=root/'dev.jsonl'
    if (d['qc']!=read_receipt(root/'support.json',e.SUPPORT)['qc'] or e.a.q.digest(log)!=d['events']
        or e.chain(e.SUPPORT,'dev',d['qc'],d['results'])!=log.read_text()):raise ValueError('evidence')
    z=decide(d['results'],e.KEYS)
    return tuple(k for k in e.KEYS if z[k]['eligible']),DEV
if __name__=='__main__':
    keys,parent=eligible()
    if keys:e.run('reserved',keys,parent)
    else:print('D24_STOP')
