# Measurement follow-up M01, no clinical endpoints
Frozen locally before inspection of LifeSnaps observations and AoU temporal controls.
Neither external registration nor a holdout for H1/H2. Do not alter the HbA1c family.

Use LifeSnaps v4 (Yfantidou et al., Zenodo 7229547, CC BY 4.0), anonymized minute
steps only, completely outside Workbench. No linkage. Report available spans, zero
encoding and attrition. First recorded step day per participant, first 112 calendar
days inclusive of that day, no compression of gaps, filtering or sliding the anchor.
Count observed explicit zeros, mark conflicting minute values or invalid minutes
missing. Match AoU day, start and RMST criteria and 7-day alternating split minima
in v104a_locked.md. Require full H2 support. Report follow-up span through day 112
separately and as a sensitivity subset. No end-date eligibility for the main comparison.
If timing, zeros or resolution are incompatible, stop. For n>=20 show illustrative
paired participant bootstrap (2000 replicates, 95% percentile, seed 104401) of
Spearman level minus change, component correlations and step volume change minus
duration change. Lower bound >0 on first difference is directional consistency only.
Fewer than 100 cannot pass the original advancement gate. No substitution when sparse.

Post hoc specificity diagnostic on AoU discovery and, if supported, LifeSnaps.
Keep each pair of adjacent weeks together. Enumerate every balanced 4 versus 4
partition of 8 pairs with first pair in first group (35 including chronological).
Use the same allocation for even and odd weeks. Re-pool event and risk counts for
each group before computing RMST. Require full support and all split contrasts
evaluable on the same people. Compare chronological split-half Spearman with
median and range of 34 alternatives separately for duration change and step volume
change. Report rank, no exchangeability or formal randomization p-value. Compare
duration vs volume with paired people bootstrap on chronological contrast. Temporal
structure may reflect seasonality, changing wear or behavior. Level minus change can
be positive purely due to stable person differences. No biological or causal claim.
Do not use this exercise to choose a winning partition.
