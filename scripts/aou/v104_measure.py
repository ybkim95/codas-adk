"""Outcome-blind measurement audit. 255 = absent, [0,112) is [-112,0).
Never read clinical values or future labels from this module.
"""
import hashlib, json, os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
if __package__:
    from .v104_live import ROOT,write
else:
    from v104_live import ROOT,write

D=np.arange(112)
A=D<56
B=~A
HALF=(D//7)%2==0
NAN=float('nan')

def rmst(dur,event,min_starts=14):
    if len(dur)<min_starts:
        return NAN
    risk=np.bincount(dur,minlength=11)[::-1].cumsum()[::-1]
    deaths=np.bincount(dur[event],minlength=11)
    total=surv=1.
    for t in range(1,10):
        if not risk[t]:
            return total if surv==0 else NAN
        surv*=1-deaths[t]/risk[t]
        total+=surv
    return total if risk[10] or surv==0 else NAN

def spells(s):
    # Each qualifying start must have two consecutive observed quiet minutes.
    # Read only to tau plus one grace minute, with no midnight wrapping.
    active=(s>=60)&(s<255)
    day,t=np.nonzero((s[:,:-2]<=10)&(s[:,1:-1]<=10)&active[:,2:])
    t+=2
    x=np.pad(s,((0,0),(0,11)),constant_values=255)[day[:,None],t[:,None]+np.arange(11)]
    ok=(x!=255)
    move=(x>=60)&ok
    def lifespan(grace):
        bad=(~move)&ok
        end=(bad[:,:-1]&bad[:,1:]) if grace else bad[:,:-1]
        stops=(~ok[:,:10])|end
        last=np.where(stops.any(axis=1),stops.argmax(axis=1),10)
        evt=end[np.arange(len(day)),np.minimum(last,9)]&(last<10)
        dur=np.max(np.where(move[:,:10]&(np.arange(10)<last[:,None]),np.arange(1,11),0),axis=1)
        # A gap after a single low minute censors at the last active minute.
        return dur,evt
    return day,*lifespan(True),*lifespan(False)

def h2(s,valid,joint,low):
    day,d,e,d0,e0=spells(s)
    def diff(mask,days=14,n=14,zero=False):
        x,y=(d0,e0) if zero else (d,e)
        def part(half):
            v=mask&half
            if v.sum()<days:
                return NAN
            z=v[day]
            return rmst(x[z],y[z],n)
        return part(A)-part(B)
    def phase(mask):
        m=np.zeros(112,bool)
        for j in range(7):
            a,b=[np.where(mask&h&(D%7==j))[0] for h in (A,B)]
            n=min(len(a),len(b))
            m[a[:n]]=True
            m[b[:n]]=True
        return m
    def rate(half):
        z=valid&half
        return z[day].sum()/max(1,z.sum())
    return dict(H2=diff(valid),H2a=diff(valid&HALF,7,7),H2b=diff(valid&~HALF,7,7),
        H2zero=diff(valid,zero=True),H2phase=diff(phase(valid)),H2joint=diff(joint),
        H2low=diff(low),dStarts=rate(B)-rate(A))

def bouts(s,h,quiet=False):
    # One row per compact event. Quiet pseudo-events sampled on a fixed half-hour grid.
    allowed=(h<255)&(s<255)
    before=allowed&(h<=105)&(s<=10)
    walk=allowed&((s<=10) if quiet else (s>=60))
    mask=walk[:,5:-1]&walk[:,6:]
    for j in range(5):
        mask&=before[:,j:j+1434]
    if quiet:
        mask&=(np.arange(1434)%30==0)
    day,t=np.nonzero(mask)
    t+=5
    loc=t[:,None]+np.arange(-5,5)
    xx=np.pad(s.astype(float),((0,0),(0,5)),constant_values=255)[day[:,None],loc]
    yy=np.pad(h.astype(float),((0,0),(0,5)),constant_values=255)[day[:,None],loc]
    sustain=((xx[:,5:]<255)&(yy[:,5:]<255)&((xx[:,5:]<=10) if quiet else (xx[:,5:]>=60))).all(axis=1)
    return day,t,xx,yy,sustain

def match(events,qual,early=False,pre=False,split=False):
    day,t,x,y,sust=events
    valid=qual[day]&(True if early else sust)
    early_idx,late_idx=[np.flatnonzero(valid&k[day]) for k in (A,B)]
    min_n=1 if split else 2
    out=dict(n=0,cost=NAN,rest=NAN,active=NAN,balance=NAN)
    if not len(early_idx) or not len(late_idx):
        return out
    path=x[:,5:7 if early else 10]
    mean=path.mean(axis=1)
    clock=t//60
    pre_steps=x[:,:5].mean(axis=1)
    baseline=np.median(y[:,:5],axis=1)
    post=np.median(y[:,5:7] if early else y[:,7:10],axis=1)
    pairs=[]
    for phase in range(7):
        left=early_idx[day[early_idx]%7==phase]
        right=late_idx[day[late_idx]%7==phase]
        if not len(left) or not len(right):
            continue
        dist=np.abs(clock[right,None]-clock[left])
        dist=np.minimum(dist,24-dist)
        ok=(dist<=4)&(np.abs(pre_steps[right,None]-pre_steps[left])<=5)
        if pre:
            ok&=np.abs(baseline[right,None]-baseline[left])<=6
        for col in path.T:
            ok&=np.abs(col[right,None]-col[left])<=10
        score=np.where(ok,np.abs(mean[right,None]-mean[left])/10+.15*dist,np.inf)
        for j in np.where(ok.any(axis=1))[0]:
            i=score[j].argmin()
            if np.isfinite(score[j,i]):
                pairs.append((left[i],right[j]))
                score[:,i]=np.inf
    out['n']=len(pairs)
    if len(pairs)<min_n:
        return out
    i,j=np.array(pairs).T
    active=post[j]-post[i]
    rest=baseline[j]-baseline[i]
    out.update(cost=np.median(active-rest),active=np.median(active),rest=np.median(rest),
               balance=np.mean(abs(mean[j]-mean[i])))
    return out

def h1(s,h,qual,lo):
    events=bouts(s,h)
    day,_,_,_,sustain=events
    mask=qual[day]
    loss=((mask&sustain&A[day]).sum()>=2 and (mask&sustain&B[day]).sum()<2
          and (mask&B[day]).sum()>=2)
    if min((qual&A).sum(),(qual&B).sum())<14:
        return dict(lost=int(loss),H1=NAN)
    m=match(events,qual)
    def part(idx):
        if min((idx&A).sum(),(idx&B).sum())<7:
            return NAN
        return match(events,idx,split=True)['cost']
    out=dict(H1=m['cost'],pairs=m['n'],balance=m['balance'],dRest=m['rest'],dActive=m['active'],
             lost=int(loss),H1early=match(events,qual,early=True)['cost'],
             H1pre=match(events,qual,pre=True)['cost'],H1low=match(events,lo)['cost'],
             H1a=part(qual&HALF),H1b=part(qual&~HALF))
    if np.isfinite(out['H1']):
        out['H1quiet']=match(bouts(s,h,True),qual)['cost']
        for lag in [-15,15]:
            shifted=np.full_like(h,255)
            if lag<0:
                shifted[:,15:]=h[:,:-15]
            else:
                shifted[:,:-15]=h[:,15:]
            out['H1lag'+str(lag)]=match(bouts(s,shifted),qual)['cost']
    return out

def person(h,s,totals):
    hs=h!=255
    ss=s!=255
    both=hs&ss
    counts=ss.sum(axis=1)
    volume=np.where(ss,s,0).sum(axis=1).astype(float)
    limits=(volume>=100)&(volume<=45000)
    ok=limits&(counts>=600)
    joint=both.sum(axis=1)>=600
    good=ok&(counts>=1200)&np.isfinite(totals)&(totals>=100)
    discord=good&(np.abs(volume-totals)>.2*totals)
    def means(x,mask):
        return [np.mean(x[k&mask]) if (k&mask).any() else NAN for k in (A,B)]
    early,late=means(volume,ok)
    se,sl=means(counts,ok)
    he,hl=means(both.sum(axis=1),joint)
    out=dict(first=early,dSteps=late-early,stepDays=ok.sum(),dDays=int((B&ok).sum()-(A&ok).sum()),
             dMinutes=sl-se,dJoint=hl-he,jointDays=joint.sum(),
             validDays=good.sum(),discord=discord.sum(),joint=both.sum(),zeros=(both&(s==0)).sum(),
             stepsOnly=(ss&~hs).sum(),hrOnly=(hs&~ss).sum())
    out.update(h2(s,ok,ok&joint,limits&(counts>=480)))
    out.update(h1(s,h,joint,both.sum(axis=1)>=480))
    return out

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda:f.read(2**20),b''):
            h.update(buf)
    return h.hexdigest()

def reliability(frame,k):
    a=frame.reindex(columns=[k,k+'a',k+'b']).dropna()
    if len(a)<50 or (a.std()==0).any():
        return dict(n=len(a),rho=None,sb=None,passed=False)
    rho=float(spearmanr(a[k+'a'],a[k+'b'])[0])
    sb=2*rho/(1+rho) if rho>0 else 0.
    return dict(n=len(a),rho=rho,sb=sb,passed=bool(len(a)>=100 and sb>=.5))

def main():
    os.umask(0o077)
    receipt=json.loads((ROOT/'minutes_ok.json').read_text())
    assert digest(ROOT/'signals.npy')==receipt['sha'] and digest(ROOT/'keys.npz')==receipt['key_sha']
    keys=np.load(ROOT/'keys.npz')
    data=np.load(ROOT/'signals.npy',mmap_mode='r')
    rows=[]
    for i,pid in enumerate(keys['ids']):
        rows.append(dict(person_index=pid,**person(*data[i],keys['totals'][i])))
        if i%250==249:
            print('processed',i+1,flush=True)
    f=pd.DataFrame(rows).set_index('person_index')
    f.to_csv(ROOT/'features.csv')
    quality={k:reliability(f,k) for k in ['H1','H2']}
    quality['discordance']=float(f.discord.sum()/f.validDays.sum()) if f.validDays.sum()>0 else None
    quality['sha']=digest(ROOT/'features.csv')
    quality['script']=digest(Path(__file__))
    quality['coverage']={c:int(f[c].notna().sum()) for c in f}
    write(ROOT/'quality.json',quality)
    print('MEASUREMENT_DONE')
if __name__=='__main__':
    from pathlib import Path
    main()
