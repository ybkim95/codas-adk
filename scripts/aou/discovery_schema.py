"""Fail closed on unexpected BigQuery range variables before retaining any rows."""
def require_scalar_fields(job,expected):
    fields=getattr(job,'schema',None)
    if not fields:raise ValueError('missing output schema')
    names=[f.name for f in fields]
    if len(set(names))!=len(names) or set(names)!=set(expected):raise ValueError('output columns')
    for f in fields:
        if f.mode=='REPEATED' or f.fields or f.field_type in ('STRUCT','RECORD','JSON'):
            raise ValueError('nested field: '+f.name)
        if f.field_type not in expected[f.name]:raise ValueError('field type: '+f.name)
    return True
