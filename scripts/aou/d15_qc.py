"""Strictly decode the same-name BigQuery struct; never print contents or retain keys."""
import ast,math
from d15_support import *
def decode(v):
    if pd.isna(v):return np.nan
    if isinstance(v,str) and v.startswith('{') and len(v)<256:
        obj=ast.literal_eval(v)
        if set(obj)!={'person_id','bmi'}:raise ValueError('schema')
        v=obj['bmi']
    if v is None:return np.nan
    value=float(v)
    if not 12<=value<=80:raise ValueError('range')
    return value
def clean(p):
    vals=p.bmi.map(decode)
    if not (vals.notna().mean()>=.20 and p.female.isin([0,1]).mean()>.75 and p.rx.ge(0).all() and p.rx.gt(0).mean()>.1):
        raise ValueError('history floor')
    return p.assign(bmi=vals).drop(columns=['days_json','na','nc'])
if __name__=='__main__':
    os.umask(0o077)
    t=time.monotonic()
    a,p=load('dev')
    mode='struct' if p.bmi.dropna().astype(str).str.startswith('{').any() else 'numeric'
    p=clean(p)
    emit(dict(audit(a,p),mode=mode,rx=prop(p.rx.gt(0)),elapsed=round(time.monotonic()-t,3)),ROOT/'covcheck.json')
