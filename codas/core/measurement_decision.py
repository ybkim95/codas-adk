"""Decision helpers for typed, same-quantity contrasts and forecast margins."""
from collections import defaultdict
from math import isfinite

def number(x):
    if type(x) not in (int,float) or not isfinite(x): raise ValueError('non-numeric evidence')
    return x

def interval(v):
    point,lo,hi=map(number,v)
    if not lo<=point<=hi: raise ValueError('inconsistent interval')
    return point,lo,hi

def typed_pool(pool):
    """Never let the first proposal silently settle opposing directions."""
    grouped=defaultdict(list)
    for key,value in sorted(pool.items()):
        if type(value['direction']) is not int or value['direction'] not in (-1,1):
            raise ValueError('sign')
        if not isinstance(value['expression'],str) or not value['expression'].strip(): raise ValueError('expression')
        grouped[value['expression']].append(key)
    conflicts,eligible={},{}
    for expr,ids in grouped.items():
        if len({pool[k]['direction'] for k in ids})!=1:
            conflicts[expr]=ids
        else: eligible[expr]=ids
    return dict(conflicts=conflicts,eligible=eligible)

def contrast_decision(r,sign):
    if type(sign) is not int or sign not in (1,-1): raise ValueError('sign')
    if r.get('time_check') is not True:
        return dict(status='CHALLENGED',reason='missing_support_or_parity',advance=False)
    def oriented(v):
        p,l,h=interval(v)
        return (p,l,h) if sign==1 else (-p,-h,-l)
    a=oriented(r['center'])
    b=oriented(r['net'])
    z=oriented(r['zero'])
    f1,f2=map(number,r['far'])
    n1,n2=map(number,r['near'])
    tests=dict(direction_and_margin=a[1]>1,net_margin=b[1]>1,stress=z[0]>0,
               near=min(sign*n1,sign*n2)>0,far=max(abs(f1),abs(f2))<abs(a[0])/2)
    if all(tests.values())!=r['passed']: raise ValueError('contradictory aggregate')
    opposed=a[2]<0 and z[0]<0 and max(sign*n1,sign*n2)<0
    return dict(status='FALSIFIED' if opposed else 'CHALLENGED',checks=tests,
        reason='opposite_signed_recorded_contrast' if opposed else 'requires_separate_evaluation',
        advance=all(tests.values()))

def forecast_decision(r,margin):
    if number(margin)<=0: raise ValueError('margin')
    point,lo,hi=interval(r['activity']['gain'])
    delta=interval(r['activity']['plus5'])
    lag=interval(r['activity']['lag'])
    checks=dict(gain=point>=margin and lo>0,positive=delta[1]>0,lag=lag[1]>0,
        availability=point>interval(r['unavailable']['gain'])[0],
        stable=interval(r['stable'][2:])[0]>0,strict=interval(r['strict'][2:])[0]>0)
    if all(checks.values())!=r['passed']: raise ValueError('contradictory forecast')
    return dict(status='FALSIFIED' if hi<margin else 'CHALLENGED',checks=checks,
        reason='upper_below_margin' if hi<margin else 'margin_uncertain' if lo<=margin else 'requires_separate_evaluation',
        advance=all(checks.values()))
