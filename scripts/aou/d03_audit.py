"""One development-only measurement challenge, no external data, no clinical scores."""
import json,os,time
from pathlib import Path
import numpy as np
from scipy.stats import t as student
if __package__:
    from . import d03_run as u
else:
    import d03_run as u
d=u.d

def paired(h,s):
    z,valid,pulse,nq=u.days(h,s,False)
    a=u.design(z,valid,pulse,nq)
    if a is None: return None
    steps=s[:,360:]
    z[:,1]=np.where((steps!=255)&(steps>=100),steps,0).sum(1)/1000
    z[:,2]=np.where(steps!=255,steps,0).sum(1)/1000
    z[:,3]=((steps!=255)&(h[:,360:]!=255)).sum(1)/1000
    b=u.design(z,valid,pulse,nq)
    if b is None or not np.allclose(a[:,[0,5,-1,-2]],b[:,[0,5,-1,-2]]): raise ValueError('rows')
    return a,np.delete(b,[11,12],axis=1)
def check(groups,primary):
    m=np.concatenate(groups)
    x=m[:,:-2]
    y=np.column_stack((m[:,-1]-m[:,-2],m[:,-2:]))
    g=len(groups)
    starts=np.cumsum([0]+[len(a) for a in groups[:-1]])
    def contrast(j,response,net=False):
        xx=x.copy()
        if net: xx[:,5]+=x[:,0]
        z=np.delete(xx,j,axis=1)
        block=np.column_stack([xx[:,j],y[:,response]])
        e=block-z@np.linalg.lstsq(z,block,rcond=None)[0]
        w=e[:,0]
        info=w@w
        beta=w@e[:,1]/info
        mass=np.add.reduceat(w*w,starts)/info
        influence=np.add.reduceat(w*(e[:,1]-beta*w),starts)/info
        margin=student.ppf(.975,g-1)*np.linalg.norm(influence)*np.sqrt(g/(g-1))
        return [beta,beta-margin,beta+margin],float(np.sort(mass)[-int(np.ceil(g*.1)):].sum())
    stats={}
    for name,j,r,net in [('delta',0,0,False),('before',0,1,False),('after',0,2,False),('week',5,0,False),('net',0,0,True)]:
        vals,mass=contrast(j,r,net)
        if primary and not np.allclose(primary[name],vals,rtol=0,atol=1e-7): raise ValueError('parity')
        stats[name]=np.round(vals,5).tolist()
        if name=='delta': stats['top_decile_information']=round(mass,4)
    if primary: return stats
    gram=x.T@x
    cross=x.T@y[:,0]
    loo=[]
    for a in groups:
        tx=a[:,:-2]
        loo.append(np.linalg.solve(gram-tx.T@tx,cross-tx.T@(a[:,-1]-a[:,-2]))[0])
    stats['leave_one_person_out']=np.round([min(loo),max(loo)],5).tolist()
    return stats
def run():
    os.umask(0o077)
    start=time.monotonic()
    dest=d.ROOT.parent/'discovery_d03'
    original=json.loads((dest/'aggregate.json').read_text())
    if original['internal'] is not None or original['development']['gate'] or d.digest(Path(u.__file__))!=original['analysis']:
        raise ValueError('scope')
    for k in ['signals.npy','keys.npz']:
        if d.digest(d.ROOT/k)!=d.load('verified_manifest')[k]: raise ValueError('input')
    dev=d.split(np.load(d.ROOT/'keys.npz')['ids'])
    sig=np.load(d.ROOT/'signals.npy',mmap_mode='r')
    groups=[paired(*sig[i]) for i in np.flatnonzero(dev)]
    a,b=zip(*(v for v in groups if v is not None))
    if len(a)<300: raise ValueError('support')
    report=dict(parity=check(a,original['development']['main']),modified=check(b,None),elapsed=round(time.monotonic()-start,2))
    (dest/'audit.json').open('x').write(json.dumps(report,allow_nan=False))
    print(json.dumps(report))
if __name__=='__main__': run()
