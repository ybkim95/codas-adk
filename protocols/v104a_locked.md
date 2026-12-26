# V10.4a prospective discovery analysis

Written after cohort coverage checks, before reading prediction results or minute data.
Past selection and existing cohort exposure preclude confirmation. Original share A only.
One primary test per marker. No adaptive reranking or alternative endpoints.

- Clinical timeline from day 90 of wear, HbA1c concept 3004410 with verified percent codes
  8554, 8737, 9225 and range 3–20. Same-day average. First adjacent gap over 14 days,
  two prior 90-day windows with >=30 valid activity days each. Nearest lab 180±30,
  earlier on ties. No later substitution. All clinical histories as of index.
- Observed-label prediction is primary. Estimate observation weighting as sensitivity.
  Report clinical, wear, marker and labeled denominators separately. No individual classification.
- Primary H1 as V10.4. Days [-112,-56), [-56,0), >=14 days per half with >=600
  joint minutes. Preceding five quiet minutes (<=10 steps/min, HR<=105), then five
  minutes >=60 steps/min. Median HR minutes 3–5 minus pre median, late minus early.
  At least two one-to-one pairs. Per-minute cadence difference <=10, mean pre-steps
  difference <=5, circular clock hour difference <=4 and exact relative day modulo seven.
  Controls use quiet events, early response and true within-day +/-15 minute HR shifts.
  Never relabel onset response as sustained cost. Check pre-HR and long-bout support loss.
- Primary H2 as V10.4. Step record >=600 minutes and nontrivial daily volume (100–45000)
  on >=14 days each half. Two observed quiet minutes before a >=60 spm start, one grace
  dip, censor gaps and day end. KM restricted mean up to 10, early minus late. Require
  >=14 starts per half and support to 10 or exhausted survival. Sensitivity no grace,
  HR-overlap days, 480 minutes, day-of-week phase balance and opportunity adjustment.
- For both check reliability with alternating weeks assigned within both halves,
  report overlap, split correlation, and Spearman-Brown reliability. Require >=100 paired
  people, full reliability >=0.50, >=100 evaluable labeled people and usable variability
  for advancement. If unreliable or sparse, retain exploratory estimates only for n>=50.
  Flag potential artifacts when >=10% of high-coverage recorded days disagree with
  corresponding daily steps by >20%. No claim of matching device if metadata sparse.
- Model future level, fixed five-fold paired outer predictions. Clinical M0 and raw model
  covering clinical history, activity, sleep and HR summaries, step change and coverage.
  Equal fold training, median imputation, scaling, ridge alpha 10. Compare to inner-fold
  selected clinical, raw or persistence comparator. Baseline robustness via original
  V10.4 nested tournament. No non-finite predictions. Candidate augmentation one at a time.
  HC3 two-sided tests for standardized marker, adjust both by Holm with missing test p=1.
  Expected coefficient positive. Estimate 95% paired conditional bootstrap intervals (2000).
  Require lower delta R2>0.005 vs selected and >0 vs M0 and raw, MAE gain >=0.01,
  calibration slope 0.85–1.15, stability under controls and same direction at stable
  steps (early >=2000, within 10%). Controls and strata are diagnostic only.
- No significance chase. A failed measurement blocks mechanism inference.
  If upper bound excludes a gain threshold, report against that threshold only.
  No positive claim without independent real replication.
