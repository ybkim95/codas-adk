# V10.4b engineering corrections

Read protocols/v104b_corrections.md (d3d6b48) and docs/V104A_RUN.md first.
This review corrects implementation defects on the same discovery sample.
It is closed to claim promotion. It is neither independent validation nor a
new opportunity to change the hypotheses.

The Workbench deployment uses the original 42dee2c source tree and an
additional zip with just two files, from 5949433. v104b_engine.py is
codas/core/transition_engine.py under a distinct name. v104b_review.py is
scripts/aou/v104b_review.py. Both original sources and the original 25-item
manifest are retained. No BigQuery clients, new extracts, prompts or uploads
of records. Results live in discovery_104a/correction_104b. Never print the
unfiltered daily.json. The private summary may be inspected within Workbench
using its restricted set of approved aggregate fields. Reconstruct the
original from 42dee2c when comparing sources, not from newer development HEAD.

- Daily residuals use log(1 + Fat Burn + Cardio) minus fold-fitted expected
  activity response. Missing zone components leave that residual missing.
  Keep explicit zeros. Do not substitute an unrelated HR transform when
  a regression cannot be fitted. Impute downstream predictors within training
  folds. Available summary means can still cover different sets of days.
- Grouped inner CV now considers no-change and two-feature persistence Ridge
  along with clinical, activity and raw models. The primary V10.4a daily
  tournament considered only the latter three during selection. Its separate
  persistence scores were valid. In the minute scorer the historical label
  "persistence" denotes the unchanged index value, not a fitted slope model.
- The full labeled population fallback comparison now refits M2 only on
  sensor participants within each full-population training fold. The previous
  policy was out-of-person but used different outer assignments for its two
  components. Neither estimates performance on people without a follow-up lab.
- The same-day conflict sensitivity includes only the prior, index and selected
  label dates. It is diagnostic only. The earlier rule could remove people
  for discordance at another date. Neither rule is a prediction feature.
- Explicit collisions with reserved fields are rejected. Column names cannot
  certify actual timing. Source provenance still requires separate verification.
- Conditional intervals resample people and hold predictions fixed. Do not
  interpret a post hoc correction as an independent trial. Retain all original
  failed gates for M2, H1, H2. No additional study charge has been authorized.

The original daily R2 and MAE matched for all six models. Removing post-index
metadata outside label date/value preserved the reconstructed predictor fields.
The H2 coefficient and five R2 scores matched. Source and clinical labels were
retained, no attempt was made to equate cross-study participants. Corrected
M2 minus the training-selected comparator was -0.03569 (conditional 95% interval
-0.08147 to 0.00304). Continue to withhold promotion. Secondary conflict
estimates agreed to five decimal places. H1 still has insufficient support.
