"""D15 development only. Fixed logistic benchmark and direction, no L."""
if __package__:
    import sys
    from . import d15_support
    sys.modules.setdefault('d15_support',d15_support)
    from .d15_qc import *
else:
    from d15_qc import *
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
def design(a,p,hard=False):
    if len(p)!=len(a) or a.shape[1:]!=(84,4):raise ValueError('time axis')
    use=a[:,:,3]>=(1200 if hard else 900)
    cnt=use.reshape(len(a),3,28).sum(2)
    k=(cnt>=16).all(1)
    a=a[k]
    use=use[k]
    x=p.loc[k]
    ang=x.mo.to_numpy()*np.pi/6
    h=np.column_stack([x.age,x.age**2,x.female,x.female.isna(),x.bmi,x.bmi.isna(),
        *[(x.yr==i).astype(float) for i in range(2018,2024)],np.sin(ang),np.cos(ang),
        np.log1p(x[['rx','vis','recent','hosp','edays','gap']].to_numpy()),
        cnt[k],np.nanmean(np.where(use,a[:,:,3],np.nan),1)])
    r=np.nanmean(np.where(use,np.log1p(a[:,:,0]),np.nan),1)
    if np.isnan(h[:,[i for i in range(h.shape[1]) if i not in (2,4)]]).any():raise ValueError('missing history')
    return np.column_stack([h,r]),k
def scale(x,train):
    z=x.copy()
    for j in (2,4):z[~np.isfinite(z[:,j]),j]=np.nanmedian(z[train,j])
    s=z[train].std(0)
    return (z-z[train].mean(0))/np.where(s<1e-9,1,s)
def solve(z,y,check=False):
    x=np.column_stack([np.ones(len(z)),z])
    penalty=np.diag([0]+[10.]*z.shape[1])
    b=np.zeros(x.shape[1])
    for _ in range(50):
        p=expit(x@b)
        step=np.linalg.solve((x.T*(p*(1-p)))@x+penalty,x.T@(p-y)+penalty@b)
        b-=step
        if np.abs(step).max()<1e-9:break
    else:raise ValueError('convergence')
    if check:
        ref=LogisticRegression(C=.1,solver='lbfgs',max_iter=2000,tol=1e-11).fit(z,y)
        if not np.allclose(b,np.r_[ref.intercept_,ref.coef_[0]],rtol=0,atol=3e-4):raise ValueError('reference fit')
        return b,ref
    return b,None
def oof(x,y,fold,check=False):
    pred=np.full(len(x),np.nan)
    beta=[]
    for j in range(5):
        train=fold!=j
        z=scale(x,train)
        b,ref=solve(z[train],y[train],check)
        pred[~train]=expit(b[0]+z[~train]@b[1:])
        beta.append(b[-1])
        if check and not np.allclose(pred[~train],ref.predict_proba(z[~train])[:,1],rtol=0,atol=2e-4):
            raise ValueError('reference prediction')
    if not np.isfinite(pred).all():raise ValueError('missing prediction')
    return pred,beta
def loss(y,p):
    p=np.clip(p,1e-12,1-1e-12)
    return -y*np.log(p)-(1-y)*np.log1p(-p)
def score(y,v):return [loss(y,v).mean(),np.square(y-v).mean(),roc_auc_score(y,v)]
def rnd(x):return round(float(x),7)
def compare(a,p,boot=4999,perm=99):
    rng=np.random.default_rng(15001)
    fold=rng.permutation(len(p))%5
    x,k=design(a,p)
    if not k.all():raise ValueError('inconsistent eligibility')
    y=p.y.to_numpy()
    base,_=oof(x[:,:-1],y,fold,True)
    plus,bs=oof(x,y,fold,True)
    u,v=score(y,base),score(y,plus)
    d=loss(y,base)-loss(y,plus)
    draws=np.array([d[rng.integers(0,len(d),len(d))].mean() for _ in range(boot)])
    lo,hi=np.quantile(draws,[.0125,.9875])
    stress={}
    for name in ('strict','lagged','broad','late','contact'):
        if name=='strict':z,mask=design(a,p,True)
        else:
            mask=p.late.to_numpy()==1 if name=='late' else k
            z=x[mask]
        t=p[name if name in ('lagged','broad','contact') else 'y'].to_numpy()[mask]
        if not two(t):raise ValueError('support')
        g=[loss(t,oof(m,t,fold[mask])[0]).mean() for m in (z[:,:-1],z)]
        stress[name]=g[0]-g[1]
    null=[]
    z=x.copy()
    for _ in range(perm):
        z[:,-1]=rng.permutation(x[:,-1])
        null.append(u[0]-loss(y,oof(z,y,fold)[0]).mean())
    q=np.quantile(null,.975)
    gates=[d.mean()>=.001,lo>0,max(bs)<0,u[1]>v[1],v[2]>u[2],d.mean()>q,d.mean()>stress['contact'],
           all(stress[k]>0 for k in ['strict','lagged','broad','late'])]
    return dict(H=list(map(rnd,u)),R=list(map(rnd,v)),gain=list(map(rnd,[d.mean(),lo,hi])),
                sd=rnd(d.std(ddof=1)),coef=list(map(rnd,[min(bs),max(bs)])),stress={k:rnd(v) for k,v in stress.items()},
                noise=rnd(q),passed=list(map(bool,gates)),advance=bool(all(gates)),parity=True)
if __name__=='__main__':
    os.umask(0o077)
    t=time.monotonic()
    if sha(ROOT/'covcheck.json')!='16bc8c9e674bed2058048e3081e61cfb372f4eff0b625f8a8bbe55ad0bfb2635':raise ValueError('quality')
    a,p=load('dev')
    p=clean(p)
    if not audit(a,p)['ready']:raise ValueError('support')
    result=compare(a,p)
    emit(dict(result,elapsed=round(time.monotonic()-t,3)),ROOT/'devscore.json')
