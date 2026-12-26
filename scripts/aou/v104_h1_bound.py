"""M02. Reproduce support, then bound the effect of greedy matching. No labels."""
import json, os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scripts.aou.v104_measure import A, B, HALF, ROOT, digest, bouts, match

def maximum(events,valid):
    day,t,x,_y,sustain=events
    active=valid[day]&sustain
    total=0
    for phase in range(7):
        subset=active&(day%7==phase)
        early=np.flatnonzero(subset&A[day])
        late=np.flatnonzero(subset&B[day])
        if not len(early) or not len(late):
            continue
        h=np.abs(t[early,None]//60-t[late]//60)
        ok=(h<=4)|(h>=20)
        pre=x[:,:5].sum(axis=1)
        ok&=np.abs(pre[early,None]-pre[late])<=25
        for v in x[:,5:10].T:
            ok&=np.abs(v[early,None]-v[late])<=10
        total+=int((maximum_bipartite_matching(csr_matrix(ok),perm_type='column')>=0).sum())
    return total

def person(h,s):
    valid=((h<255)&(s<255)).sum(1)>=600
    out=np.zeros((2,3),bool)
    if min((valid&A).sum(),(valid&B).sum())<14:
        return out
    events=bouts(s,h)
    for j,mask in enumerate([valid,valid&HALF,valid&~HALF]):
        n=1 if j else 2
        if min((mask&A).sum(),(mask&B).sum())<7*n:
            continue
        g=match(events,mask,split=bool(j))['n']
        m=maximum(events,mask)
        if g>m:
            raise ValueError('inconsistent eligibility')
        out[:,j]=[g>=n,m>=n]
    return out

def run():
    os.umask(0o077)
    dst=ROOT/'posthoc_h1bound.json'
    if dst.exists():
        raise FileExistsError(dst.name)
    a=json.loads((ROOT/'minutes_ok.json').read_text())
    q=json.loads((ROOT/'quality.json').read_text())
    for name,expected in [('signals.npy',a['sha']),('keys.npz',a['key_sha']),('features.csv',q['sha'])]:
        if digest(ROOT/name)!=expected:
            raise ValueError('input mismatch')
    z=pd.read_csv(ROOT/'features.csv',usecols=['person_index','H1','H1a','H1b']).set_index('person_index')
    data=np.load(ROOT/'signals.npy',mmap_mode='r')
    if not z.index.is_unique or not np.array_equal(np.load(ROOT/'keys.npz')['ids'],z.index) or len(data)!=len(z):
        raise ValueError('order mismatch')
    flags=np.array([person(h,s) for h,s in data])
    if not np.array_equal(flags[:,0],z[['H1','H1a','H1b']].notna().to_numpy()):
        raise ValueError('greedy support parity failed')
    def band(n):
        return 'below 100' if n<100 else str(n//25*25)+' or more'
    result={'greedy_parity':True,'script':digest(Path(__file__))}
    for name,x in [('full',flags[:,:,0]),('full_and_both_splits',flags.all(axis=2))]:
        g,m=x.sum(0)
        result[name]={'greedy':band(g),'maximum':band(m),'can_reach_gate':bool(m>=100)}
    with dst.open('x') as f:
        json.dump(result,f)
    print(json.dumps(result))

if __name__=='__main__':
    run()
