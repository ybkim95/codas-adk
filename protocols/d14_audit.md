# Verification and context after seeing D14 development, before internal

Gate before internal. Require the precommitted H vs R contrast and
sensitivities pass, matching hashes, and independent reconstruction using
row loops with alternate indexing and scikit-learn ridge. Recompute H,R,
in development OOF and compare all frozen coefficients, target, count,
time contract and person folds. The alternative calculation matches
point estimates; it is not independent replication or a second bootstrap.
Internal models must match the stored H and R. Recompute points
with scikit-learn predictions, keeping the frozen coefficients and gates.
Keep fitted models and records inside Workbench.

Nonpromotional interpretability diagnostics on H and R, conditional on
observed outcomes. Express absolute error as the difference in geometric
steps-plus-one levels (exponentiate predicted and observed log summaries
without a lognormal correction). Report MAE and median in these units.
Compare predicted and observed changes relative to the same pooled pre
mean log steps, using R2 with a centered change denominator, and the
mean-squared-error reduction versus no change. The baseline appears on
both sides and error numerators are unchanged. Do not call this an
independent test of biological recovery. Additional skeptical benchmark
S uses only log duration, pooled E/P mean log steps and F mean log steps,
same ridge and folds. Report difference in R2, no selection or alterations
if S wins. For internal, S is trained once on development before opening
internal and stored alongside the original frozen model checks. No
algorithm preference, clinical use, or retuning on the evaluation set.
