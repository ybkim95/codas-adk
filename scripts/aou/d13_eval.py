"""D13 locked paired estimands. No internal evaluation by default."""
from pathlib import Path
import os,time,json
import numpy as np
from scipy.stats import t
if __package__:
    from . import d13_support as source
else:
    import d13_support as source
SUPPORT='db7220f279f37696a1d16def429e5531e6cbbc535f77e049738a9660aa157673'
SRC='d7abb326f31d2045625d41a2efa54fdd83dd0cf80c89626c011eea94af472b31'
def ci(x):
    if len(x)<50 or not np.isfinite(x).all() or x.std()==0:raise ValueError('support or variance')
    m=x.mean()
    w=x.std(ddof=1)*t.ppf(.9875,len(x)-1)/np.sqrt(len(x))
    return np.round([m,m-w,m+w],6).tolist()
def qualify(a,r,k,internal=False):
    u,keep=source.masks(a,r,'main')
    pre=(u[:,:2].sum(2)>=4).all(1)
    minimum=50 if internal else 75
    enough=keep.sum()>=(100 if internal else 150)
    if not enough:return False
    _,p,f,t=u.mean((0,2))
    return bool(keep.sum()/pre.sum()>=.5 and max(abs(p-f),abs(p-t))<=.12
        and all(source.masks(a,r,n)[1].sum()>=minimum for n in source.PROBES)
        and (k=='R' or all((a[keep,:2,:,j][u[keep,:2]]>0).mean()>=.15 for j in (1,2))))
def assess(x,k):
    # Both selected predictions are lower at F, then higher T versus F.
    checks=dict(primary=x['primary'][2]<-.1,net=x['net'][2]<-.1,
        placebo=abs(x['placebo'][0])<abs(x['primary'][0])/3,rebound=x['rebound'][1]>.05)
    for name in source.PROBES[1:]:
        checks[name]=x[name][0][2]<0 and (name=='first_only' or x[name][1]>0)
    if k=='L':checks['numerator']=x['mv'][2]<0
    return checks
def score(a,r,k,internal=False):
    if k not in ('R','L'):raise ValueError('key')
    if not qualify(a,r,k,internal):return dict(eligible=False,passed=False)
    out=dict(eligible=True)
    for name in source.PROBES:
        u,keep=source.masks(a,r,name)
        m=source.values(a[keep],u[keep])
        s=m[:,:,0] if k=='R' else m[:,:,2]-m[:,:,1]
        main=s[:,2]-s[:,1]
        if name=='first_only':
            out[name]=[ci(main)]
            continue
        later=s[:,3]-s[:,2]
        if name=='main':
            placebo=s[:,1]-s[:,0]
            out.update(primary=ci(main),net=ci(main-placebo),placebo=ci(placebo),rebound=ci(later),
                       remaining=ci(s[:,3]-s[:,1]))
            if k=='L':
                out.update(mv=ci(m[:,2,2]-m[:,1,2]),light=ci(m[:,2,1]-m[:,1,1]))
        else:out[name]=[ci(main),source.rnd(later.mean())]
    out['checks']=assess(out,k)
    out['passed']=all(out['checks'].values())
    return out
def start():
    os.umask(0o077)
    if source.sha(Path(source.__file__))!=SRC or source.sha(source.ROOT/'support.json')!=SUPPORT:
        raise ValueError('gate receipt')
def run():
    start()
    tick=time.monotonic()
    f=source.ROOT/'effects_dev.json'
    if f.exists():raise ValueError('no repeat')
    a,r=source.load('dev')
    meta=json.loads((source.ROOT/'support.json').read_text())
    meta.pop('elapsed')
    if source.audit(a,r)!=meta:raise ValueError('panel drift')
    out={k:score(a,r,k) for k in ('R','L')}
    out.update(elapsed=round(time.monotonic()-tick,3),internal=None)
    source.emit(out,f)
if __name__=='__main__':run()
