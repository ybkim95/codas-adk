"""Keep failed tests distinct from evidence against a specific effect magnitude."""
from math import isfinite

def compare(interval,margin):
    point,lo,hi=interval
    if not all(type(v) in (int,float) and isfinite(v) for v in (point,lo,hi,margin)) or not lo<=point<=hi:
        raise ValueError('invalid bounds')
    if hi<margin:return 'below_margin'
    if lo>margin:return 'above_margin'
    return 'unresolved'

def ledger(decision,tests):
    if decision.eligible or not decision.failed or not tests:raise ValueError('requires failed checks')
    return dict(status='CHALLENGED',failed=list(decision.failed),
        margins={name:compare(interval,m) for name,(interval,m) in tests.items()},
        can_retest_same_data=False,automatic_promotion=False)
