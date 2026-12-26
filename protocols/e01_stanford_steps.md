# E01. External-source challenge of the M01 measurement pattern

Locally frozen before accessing step observations. Reviewed the publications,
HTTP metadata and zip directories only. Not a registry entry. No clinical
endpoints, heart rates, illness metadata, personal identifiers or linkage.
Do not change any closed AoU study. Use just Stanford's phase 2 public archive
from 10.1038/s41591-021-01593-2 (5537624129 bytes, archive MD5 in base64
GcW5agCBOE7a4+Lhj+i/NA==). Use all native Fitbit step files (orig Fitbit ST),
one unique participant directory per series. Ignore system files. Do not pool
with phase 1 because of possible overlap. Keep the data local and temporary.
Verify archive version, member CRCs and uniqueness. Report every exclusion.

Apply the existing M01 rule with the first recorded step date as day 1.
Read local recorded minutes as stored, never compress gaps. Exclude
incompatible files lacking a minute grid, a valid calendar or explicit zero
observations, including non-Fitbit interval totals. No interpolation, never
infer zeros for absent minutes. Deduplicate identical minute values. Count
conflicting minutes as missing. Noninteger or out-of-range values outside
0 through 250 are missing. Do not choose the start around an event.
If zero suppression or an incompatible time scale precludes measurement,
stop and report. Use v104_order.pool without tuning. First 112 days, two
56-day windows, 600+ observed minutes per day, 100 to 45000 steps, 14+ days
and 14+ starts per window, 7+ of each in both alternating-week partitions.
Use the identical H2 10-minute RMST including censoring rules. Compare only
the same participants and days for both metrics. Retain full H2 and both
splits. Outcome-blind. No additional filters based on later data.

Primary test is the paired difference in split Spearman correlations,
change in daily step volume minus change in walking duration. Report direction
as supported in this separate source only if n >= 100 and lower paired
person-bootstrap percentile 95% limit > 0 (2000 draws, seed 104401).
Less than 20 means no estimates, 20 to 99 illustrative only. Keep the
level-minus-change comparison, all individual correlations, and all 35
paired-week order controls as secondary diagnostics. Check the fixed subset
with an observed span through day 112 or later. Report rank without p-value.
Report the duration change Spearman-Brown heuristic against 0.50 separately.
No claim of independent people, instrument accuracy, mechanistic inference,
metabolic prediction, clinical usefulness or novelty. Retain an opposite
result. Do not switch to non-Fitbit data, phase 1, or shorter periods.
