# V10.4 discovery contract

Historical work on C2025Q4R6 informed selection. Do not open or inspect protected files, reuse prior
confirmations to steer search, or assume a different salt or later release establishes independence.
A reanalysis requires discovery-only data and separate versioned outputs. Never export records, raw logs,
small cells, or participant-level prompts. No live query or model call is authorized by this document.

1. Freeze the actual first eligible clinical row before label filtering. A missing first label remains
   missing. No column-wise first, future wearable filter, realized gap or future covariates. Never join
   person_index across endpoints or extractions. Report observed, sensor-eligible and clinical denominators.
2. Use codas.aou.discovery_timeline.plan with a verified isolated dataset, release-specific code map
   and confirmed HbA1c percent unit IDs. No cloud execution in this builder. Inspect vocabulary, device
   coverage, lab unit distribution, label flow, and right censoring inside Workbench. The resulting
   discovery-only file v7_hba1c.timeline.csv is separate from the legacy v7_hba1c.panel.csv. Include
   its query, units, source version, split, checksums and row-flow receipt with the internal run.
   No timeline means exploratory legacy estimates only. Record actual M0 columns, including omitted drugs.
3. Pre-index summaries, matched-cadence walking responses and laboratory CPET are distinct.
   Exclude missing step minutes from rest. Compare H2 on an independently wear-qualified step stream
   with the joint HR stream. The 14 days per 56-day window and 600 minutes/day defaults are engineering
   choices requiring outcome-blind sensitivity checks. Relative seven-day phase is not a named weekday.
   Synthetic compact fixtures do not validate the real measurement protocol. Never infer calendar
   transport from time since first wear or perform temporal controls by rolling unrelated rows.
4. Freeze the candidate, family, outcome, horizon, comparator, minimum gains and falsifiers before
   scoring. The HbA1c protocol requires a conditional lower 95% R2 gain above 0.005 versus the
   training-selected comparator, positive lower bounds against M0 and Mraw, MAE gain >=0.01 percentage
   points and acceptable calibration. These are research criteria, not validated clinical thresholds.
   Cluster by person. Fit transformations within each training split. Do not equate conditional
   prediction intervals with refitting uncertainty. H1/H2 form a separate Holm family of two.
5. Use primary papers as bounded priors. Name the studied population, exposure, endpoints, counterevidence,
   transport limits and strongest conventional comparator. Weak indexing is not proof of novelty.
   Link changes to completed checks. A new scope requires a discriminating test and stays in its family.
   Inconclusive and falsified differ. No support across open severe conflicts. Preserve all negative attempts.
   One bounded follow-up is appropriate for an unresolved prior. Stop chasing an uninformative hypothesis.
6. Save all candidates, including rejected ones. Choose lead(s) on development evidence before replication.
   Require an independent, non-overlapping real cohort with the same measurement and frozen protocol.
   Verify analysis IDs, artifact contents and code version. A graph checks consistency, not authenticity.
   Scripted ADK tests, deterministic policy comparisons, generator recovery and live LLM runs are distinct.
   Keep investigator-designed features labeled as such. Document actual calls and candidate spaces.
7. Local validation uses pytest tests/test_v104_integrity.py tests/test_mixed.py and the V10, V6/V7
   scripted regression suites. Use python -m scripts.aou.audit_proxy_specificity for the synthetic
   specificity experiment. Record failed checks and stop promotion when a prerequisite is unavailable.
