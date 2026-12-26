"""Outcome-blind redundancy diagnostic, distinct from inferential multiplicity."""
import numpy as np
def summarize(names,corr,*,n,threshold=.95):
    if type(n)!=int or n<100 or not .5<threshold<1:raise ValueError('support or threshold')
    if not names or not all(type(k)==str and k.strip() for k in names) or len(names)!=len(set(names)):
        raise ValueError('labels')
    c=np.asarray(corr,dtype=float)
    if (c.shape!=(len(names),len(names)) or not np.isfinite(c).all()
        or not np.allclose(c,c.T,atol=1e-8,rtol=0) or not np.allclose(c.diagonal(),1,atol=1e-8,rtol=0)
        or np.linalg.eigvalsh(c).min() < -1e-6):raise ValueError('invalid correlation')
    pairs=[]
    for i,j in zip(*np.triu_indices(len(names),1)):
        if abs(c[i,j])>=threshold:pairs.append([names[i],names[j],round(float(c[i,j]),6)])
    return dict(signals=list(names),n_floor25=n//25*25,threshold=threshold,overlap=pairs,
        participation=round(float(len(names)**2/(c*c).sum()),6),
        multiplicity_reduction=False,promotion=False)
def precheck(names,signals,adjust):
    """Call on identical complete participants, prior to exposing outcomes."""
    s=np.asarray(signals,dtype=float)
    x=np.asarray(adjust,dtype=float)
    if s.ndim!=2 or x.ndim!=2 or len(s)!=len(x) or s.shape[1]!=len(names) or len(x)<100:
        raise ValueError('unaligned')
    if not np.isfinite(s).all() or not np.isfinite(x).all():raise ValueError('missing')
    x=np.column_stack([np.ones(len(s)),x])
    if len(s)-np.linalg.matrix_rank(x)<50:raise ValueError('residual degrees')
    res=s-x@np.linalg.lstsq(x,s,rcond=None)[0]
    if res.std(0).min()<1e-9:raise ValueError('constant or explained by comparator')
    return summarize(names,np.atleast_2d(np.corrcoef(res.T)),n=len(s))
