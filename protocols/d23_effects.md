# D23 pre-score specification

Support only. 850+ people and 2925+ dates in development. Seven correlated
quantities, effective dispersion 2.64 before outcomes does not discount
multiplicity. Candidate P00..P12 exactly as in d23_review, frozen after mask
inspection but before outcome scoring. All six are daily positive parts
of a deficit in log(500+steps), log(15+light) or log(5+MV), averaged across
eligible phases in final 7 or final 3 days. Same operator on displaced
week at identical phases. Exposure is not intensity classified by pulse.
Baseline V is the signed mean log step deficit (7 days), no truncation.
Observed dates only. Windows before the recorded day of blood tests,
not a clinically deployable prediction. Model choices tightly constrained.

First primary question: does a recent deficit associate positively with
log NLR and more strongly than the displaced deficit? Estimate both
coefficients jointly. Secondary necessary condition for any model choice:
does it add information to V? Include recent and displaced V in the
augmented fit. Keep all six choices independent of V passing. This is
a new clinical family with competing predictors, not a prespecified nested
replication claim or an application of the earlier zone test. No after-the-fact
threshold changes. Require better-than-timing for every marker including V.
A simple comparison is always reported and never counted as model-generated.

Within-person demeaning of response and all regressors using complete data
in each analysis set. Weight each row 1/(person dates minus 1) to equalize
expected contribution to within-person variance. Normalize recent and
displaced predictors together by pooled within-person SD. New scaling in
each set for estimation of a standardized association, no trained prognostic
model. Controls include matched phase counts, both coverage levels, baseline
levels for all four channels, year, linear elapsed time, annual sine/cosine,
recorded time category, prior and recent acute encounters, and steroids.
Exclude redundant columns by least squares projection. Participant cluster
sandwich with G/(G-1), normal critical values. Check finite and full-rank
after residualization. Report log NLR coefficients in natural logs. Also
separate log ANC and log ALC using identical rows. Their contrast must equal
log NLR. Never use other target-day blood measurements as predictors.
Use equal applied gates in both partitions. Before opening Y require prior
support code, exact reviewed slots, unit/mask checks, orientation and lag
tests. Approximate planning target 0.12 with SD 1, 21 two-sided comparisons
and 80% power requires 1046 independent people. This is a heuristic, not
a model-specific power calculation. Real design can detect large effects
but cannot exclude small ones based on a failed interval.

Multiplicity 0.05/21 two-sided for seven main, seven timing contrasts and
six augmentations with one unused slot. Require main coefficient >=0.04
and both main and timing lower bounds >0. For model offers require recent
coefficient >=0.02 with lower bound >0 in the V-augmented fit. Prespecified
research margins. Each strict and routine (no recorded prior or current
acute encounter and no recent steroid record) estimate must retain >=40%
of main, in the positive direction. If >=100 people with repeated paired
timestamps and non-midnight hour, require the same there. In repeated MCV
subset require absolute log MCV coefficient <0.01 and positive log NLR
coefficient retaining >=40%. These are diagnostic point checks, not proof
of negative control equivalence. MCV is a slower comparator and may itself
change. No inferential claim on single components. Full precision decision,
round to 6 decimals only after checking gate concordance. No unstated fallback
or threshold relaxation. Advance all and only passing candidates to one
internal evaluation with V as needed comparator, no other exploratory outcome
use. Internal sample not external or historically unexposed. No clinical
claim without independent replication.
