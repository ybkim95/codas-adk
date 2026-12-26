# V10.4a HbA1c discovery record

Read protocols/v104a_locked.md first. Treat the C2025Q4R6 results as post-selection discovery.
The source is a mixed table. BigQuery scanned projected columns of both shares. Every participant-bearing
source was restricted by the historical share A predicate before join and materialization. Workbench
receives discovery only. No physical partition claim. The US$40 authorization was one-time for these
jobs only. Do not rescan. Never re-salt, open the protected files or describe these data as independent.

The analysis used the separate scripts in the V10.4 Jupyter root and the transition engine
at 31c5d5e. The locked design is 08672d3. The exact analysis sources are archived under
scripts/aou at 30fc124. The first panel failed birth-sex mapping. The correction, panel2,
is authoritative. Stage sexmap was a distinct aggregate vocabulary check. Stored SQLs
and receipt inside Workbench preserve both failed and successful steps.

The first measurement sources are in ~/codas_v104_31c5d5ef/discovery_104a inside Workbench only.
The directory contains private sensor arrays, participant timeline, unmasked counts and internal IDs.
Do not upload these, display individual rows, materialize prompts, or share screenshots of private artifacts.
Use python -m scripts.aou.v104_summary quality or score from the new source root for size-filtered review.
python -m scripts.aou.v104_receipt verifies hashes and writes a private claim graph and cost record.
It has no cloud calls. query_costs.csv contains internal job IDs. Standard rates are estimates, not invoices.

- M2 daily activity-adjusted zone proxy failed incremental prediction.
- H1 strict matching left insufficient support. No inference on absence of physiology.
- H2 change in 10-minute restricted mean spell duration lacked repeatability and incremental prediction.
  Preserve both in FAM_PRIMARY_H1_H2_HOLM2. Repeated-week splits and leverage diagnostics are post hoc.
  Separate reliability of a level and its change. No label-based revision of measurement filters.
- Devices were sparsely recorded. A step minute (including explicit zero) alone cannot certify wear.
  Check HR coverage and motion artifacts. Multiple records per HR minute do not necessarily indicate
  duplicate observations. Minutes were averaged then rounded. No exact mechanical workload claim.
- EHR has incomplete observation capture, exposures indicate records only. An absent future lab
  can represent administrative censoring. Never impute missing outcomes as unchanged or normal.
- No external validation has been demonstrated. Use a non-overlapping cohort with comparable streams,
  windows, eligibility and labs. Vet release-specific vocabularies, timing, technical replicates and QC
  exclusions before considering omics. No person-level linking across independent studies.
- Future agents must retain all failed hypotheses, attempt counts and measurement gates. Explicitly
  distinguish investigator design, deterministic software evaluation and autonomous model proposals.
  Do not elevate a marker on a post hoc analysis. Do not treat journal prestige as validation.
