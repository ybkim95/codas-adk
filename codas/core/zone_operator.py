"""A bounded measurement operator. Never execute model-generated code."""
import numpy as np
from itertools import product
def measure(expr,minutes,activity):
    if expr=='V':return minutes
    mode,anchor,cut=expr.split('_')
    if anchor not in ['mv','lt','halfLT'] or cut not in ['15','30','60']:raise ValueError('scope')
    delta=minutes-activity[anchor]-int(cut)
    if mode=='day':return 100.*(delta>=0)
    if mode=='excess':return np.maximum(0.,delta)
    raise ValueError('mode')
def check(expr):
    # Change only the recorded classification of 1..30 minutes at fixed activity.
    x,u,v=np.array(list(product([0.,14.,15.,29.,30.,59.,60.,120.,180.],[0.,15.,30.],[0.,40.,60.,100.]))).T
    fields={'mv':u,'lt':v,'halfLT':v/2}
    orig=measure(expr,x,fields)
    d=np.stack([measure(expr,x+c,fields)-orig for c in [1,5,30]])
    if not np.isfinite(d).all() or not (np.any(d!=0) and (np.all(d>=0) or np.all(d<=0))):
        raise ValueError('ambiguous sign')
    return 1 if np.all(d>=0) else -1
