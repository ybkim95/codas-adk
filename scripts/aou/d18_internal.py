"""D18 single-use internal transfer. No access to any visit B answers."""
import os,time,json
from pathlib import Path
if __package__:from . import d18_eval as v
else:import d18_eval as v
s=v.s
DEV='1ba1ce0700617d61b12002047345b2620cf7043199ec4ea547a06e20feb877f2'
def approved(a):
    return (a['first']['passed'] and all(v.gates(a['first']).values()) and
        a['first']['checks']==v.gates(a['first']) and not a['change']['passed'] and a['change']['reason']=='measurement')
def score():
    v.check()
    if s.sha(Path(v.__file__))!='a252ec43bfae6a02626b890aac86955c3b64be942b4dfec7c6d3e9212c075811':raise ValueError('eval')
    f=s.ROOT/'dev.json'
    if s.sha(f)!=DEV:raise ValueError('development')
    a=json.loads(f.read_text())
    if not approved(a):raise ValueError('closed')
    dev,m=s.load('dev',False)
    ys=v.labels('dev',dev,m)
    if v.first(dev,ys,a['first']['rho'])!=a['first']:raise ValueError('reproduction')
    train=v.inputs(dev,ys)[:3]
    data,meta=s.load('reserved',False)
    if meta!=m or not set(dev[0][1].pid).isdisjoint(data[0][1].pid):raise ValueError('partition')
    primary=s.align(data,'main')
    n=len(primary[0][1])
    if n<569 or min(len(s.align(data,t)[0][1]) for t in ('strict','dense'))<200:
        return dict(eligible=False,n=s.band(n),scored=False,passed=False)
    x,z,_=s.design(primary)
    s.precheck(['P12'],z[:,[0]],x)
    rho=round(float(s.spearmanr(*z[:,1:].T)[0]),5)
    return dict(v.first(data,v.labels('reserved',data,meta),rho,train),scored=True,disjoint=True)
if __name__=='__main__':
    os.umask(0o077)
    t=time.monotonic()
    (s.ROOT/'first_once').open('x').close()
    s.emit(dict(score(),elapsed=round(time.monotonic()-t,3)),'internal')
