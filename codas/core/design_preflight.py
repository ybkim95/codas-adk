"""Outcome-blind feasibility calculations for a *new* study, never a relabeling of a result."""
from dataclasses import dataclass
from math import isfinite,ceil,sqrt
from statistics import NormalDist
N=NormalDist()

@dataclass(frozen=True)
class PairedPlan:
    # Counts are people with complete matched contrasts. Margins are magnitudes.
    expected_people:int
    paired_sd:float
    minimum:float
    alternative:float
    family_size:int
    power:float=.8
    alpha:float=.05
    def assess(self):
        if any(type(k) is not int or k<1 for k in [self.expected_people,self.family_size]):
            raise ValueError('positive participant and comparison counts')
        if not (all(type(x) in [float,int] and isfinite(x) for x in
                [self.paired_sd,self.minimum,self.alternative,self.power,self.alpha])
                and self.paired_sd>0 and 0<=self.minimum<self.alternative and .5<self.power<1 and 0<self.alpha<.5):
            raise ValueError('infeasible alternative or scale')
        critical=N.inv_cdf(1-self.alpha/(2*self.family_size))
        effect=(self.alternative-self.minimum)/self.paired_sd
        n=ceil(((critical+N.inv_cdf(self.power))/effect)**2)
        return dict(n_required=n,approximate_power=N.cdf(effect*sqrt(self.expected_people)-critical),
            adequate_for_primary=self.expected_people>=n,
            scope='normal approximation to one paired contrast only')

def feasibility(plan,*,measurement_review,ascertainment_review,variance_source):
    """Require recorded design review. Not proof of scientific validity."""
    stats=plan.assess()
    reasons=[]
    if not stats['adequate_for_primary']: reasons.append('insufficient_primary_precision')
    if measurement_review is not True:reasons.append('unverified_recording')
    if ascertainment_review is not True:reasons.append('unverified_selection')
    if variance_source not in ('external_pilot','outcome_blind_pilot','locked_historical_design'):
        reasons.append('variance_not_independent_of_new_scores')
    return dict(**stats,reasons=reasons,ready_for_design_review=not reasons,claim_permitted=False)
