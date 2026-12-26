"""Pre-ranking eligibility and order-aware, fail-closed selection for new discovery studies.

A digest binds a review to the exact proposal, including rationale. Semantic
review is a separate step. This code cannot read papers or certify a reviewer.
"""
from hashlib import sha256
import json
from codas.core.measurement_decision import typed_pool

def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,
                             separators=(',',':')).encode()).hexdigest()

def review_card(spec,check):
    if not check:return 'missing_review'
    if check.get('digest')!=digest(spec):return 'stale_review'
    if check.get('decision')!='accept':return 'review_rejected'
    if type(check.get('prose_direction')) is not int or check['prose_direction']!=spec['direction']:
        return 'direction_conflict'
    for name in ('formula','timing','source','falsifier','comparison'):
        if check.get(name) is not True:return 'unverified_'+name
    return None

def prepare(pool,reviews):
    """No candidate is available until its full text has passed review."""
    groups=typed_pool(pool)
    excluded={}
    offers={}
    for name,cards in groups['conflicts'].items():
        for k in cards:excluded[k]='opposing_signs'
    for name,cards in groups['eligible'].items():
        kept=None
        for k in cards:
            status=review_card(pool[k],reviews.get(k))
            if status:excluded[k]=status
            elif kept is not None:excluded[k]='duplicate_of_'+kept
            else:
                kept=k
                offers[k]=pool[k]
    return dict(offers=offers,excluded=excluded,pool_digest=digest(pool),
                review_digest=digest(reviews),can_rank=len(offers)>=2)

def schedule(prepared,models):
    if len(models)!=2 or len(set(models))!=2:raise ValueError('two distinct reviewer models required')
    if not prepared['can_rank']:return []
    seq=list(prepared['offers'])
    identity=digest(prepared)
    return [dict(model=m,order=seq[::sign],round_digest=identity)
            for m in models for sign in (1,-1)]

def decide(prepared,models,ballots):
    expected=schedule(prepared,models)
    if len(ballots)!=len(expected):raise ValueError('incomplete or extra ballot')
    eligible=prepared['offers']
    for item,exp in zip(ballots,expected):
        if any(item.get(k)!=v for k,v in exp.items()):raise ValueError('ballot provenance')
        if item.get('best') not in [*eligible,'abstain']:raise ValueError('ineligible candidate')
        if not all(type(item.get(k)) is str and item[k].strip() for k in ['failure','test']):
            raise ValueError('missing adversarial critique')
    winner=next((k for k in eligible if sum(b['best']==k for b in ballots)>=3),None)
    return dict(winner=winner,abstained=winner is None,review_required=winner is not None,
                promotion_permitted=False,ballot_digest=digest(ballots))
