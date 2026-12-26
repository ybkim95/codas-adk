"""Prevent treating changing vendor zone minutes as fixed-cutpoint exposure."""
import numpy as np

def check_boundaries(minima,maxima,observed,*,claim):
    """Columns in ascending zone order. Test only the three internal edges.
    Detect per-person drift even if no specific cause or nominal BPM formula is known.
    """
    x,y,m=map(np.asarray,[minima,maxima,observed])
    if (x.ndim!=2 or x.shape!=y.shape or x.shape[1]!=4 or x.shape[0]<2 or
        m.shape!=(len(x),) or m.dtype.kind!='b' or m.sum()<2 or
        claim not in ('fixed','as_recorded','transition')):
        raise ValueError('missing or invalid boundary metadata')
    u=x[m,1:].astype(float)
    v=y[m,:3].astype(float)
    if not (np.isfinite(u).all() and np.isfinite(v).all() and
        np.all(np.diff(u,axis=1)>0) and np.all(np.diff(v,axis=1)>0)
        and np.all(v>0) and np.isin(u-v,[0.,1.]).all() and np.all((u-v)==(u-v)[0])):
        raise ValueError('missing or inconsistent zone edges')
    moved=tuple(bool(k) for k in (np.ptp(u,axis=0)!=0))
    if claim=='fixed' and any(moved):raise ValueError('time-varying boundary')
    if claim=='transition' and not any(moved):raise ValueError('no observed change')
    return dict(moved=moved,within_person_constant=not any(moved),exercise_claim=False)
