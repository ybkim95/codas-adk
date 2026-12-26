"""Versioned design priors. No participant data or evidence from confirmation."""
RULES = (
    "Freeze the first eligible visit using past information. Keep missing inputs missing. "
    "Build follow-up labels from EHR irrespective of future wear. Never infer rest from absent steps. "
    "Distinguish wear tenure from calendar time and a proxy from an actual measurement. "
    "Preserve parent family, negative results and all attempts. No claim from missing or synthetic evidence. "
    "Treat earlier AoU findings on overlapping people as design inputs only. "
    "Check actual schemas and units. C2025Q4R6 uses heart_rate_intraday, not the legacy minute table. "
    "Confirm the birth-sex vocabulary and do not equate missing device records with device stability. "
    "No second scan without a new cost check. V10.4a daily zone proxy failed incremental prediction. "
    "H1 matched five-minute cost lacked paired support. H2 RMST change failed repeatability and incremental prediction. "
    "Preserve both in FAM_PRIMARY_H1_H2_HOLM2. Reopening requires a distinct measurement test and new evidence. "
    "High repeatability of a person-level mean does not validate changes. Test both estimands on held-out days. "
    "M01 paired-week order tests are exploratory. Compare duration and volume changes on identical days. "
    "Stable between-person differences can raise level agreement. Temporal structure is not clinical validity. "
    "LifeSnaps v4 failed M01 split support. Do not call this replication. "
    "M02 maximum H1 matching cannot reach 100. Check feasible support before scoring any new design. "
    "V10.4b requires both HR zone components. Compare simple persistence and no change on paired folds. "
    "Conflict checks must not discard people because of unrelated future observations. "
    "E01 Stanford Phase 2 Fitbit ST has no explicit zero records in the parsed series. "
    "Check zero encoding and actual per-person day coverage before computing bouts. Never fill absent minutes with zero. "
    "D01 32 proposals, 23 computed, 22 estimated, no lead. D04 12 predictions on six outcomes, no lead. "
    "Count every attempt and verify direction against prose and target before scoring. Unverified fasting status stays unknown. "
    "A same-date early-morning observation precedes the evening. D03 next-minus-prior pulse missed its lower-bound margin. "
    "Compare matched models with and without marker. Never attribute the entire model gap to the marker. "
    "Internal participant split and outside replication are distinct. Cross-round assignments can overlap. "
    "M03 passed internal measurement contrasts only. D04 reserved BMI-indexed sensor days were used. "
    "Do not call them untouched or infer sensor accuracy, clinical validation or causation. "
    "D05 low-step day forecast failed the gain margin. No consensus among model proposals. "
    "D06 signed quiet pulse contrast contradicted and displaced controls failed. Both closed on discovery. "
    "Use compiled units and direction. Quarantine opposing signs before review. Treat each time control separately. "
    "Withhold individual claims without person-level repeatability and an independent sample. "
    "D07 follow-up depends on baseline data. Plan with paired people, not rows. "
    "D08 ED vs outpatient contrasts missed thresholds. Never promote the ED-only observation. "
    "D09 low steps and high zone totals can coexist. Inspect zeros and coverage separately. "
    "Use design_preflight before new paired studies and check all required controls. "
    "D10/D12 showed that even 1440 explicit zero-step minutes can conflict with a daily total >=1000. "
    "Do not label this rest. Audit whole-day concordance and missingness within one bundle. "
    "Day-wide checks must stay out of earlier same-day predictors. Report attrition and retain raw zero observations. "
    "D12 reserved sensors used for measurement only. Zone-duration means cannot certify HR coverage. "
    "The tail discrepancy passed but the median threshold failed. Do not reopen the combined gate. "
    "D11 P02 beta-blocker versus ACEI/ARB log zone-minus-step contrast failed. Check component estimates, "
    "baseline differences and pre-record trends. A first EHR record cannot establish treatment initiation. "
    "D13 confirms only a relative activity profile and step decline/rebound among observed participants. "
    "The similar-step test of log1p MV minus log1p light failed. Treat as volume dependent until new evidence. "
    "Do not infer individual outcomes, return to baseline, equal workload, or treatment effects. "
    "Both stay13 partitions within A are exposed for this question. Preserve the withdrawn first prompt and all receipts. "
    "D14 model tournament abstained. Only the investigator first-week step benchmark replicated over history. "
    "A simple duration, pooled pre and early log-step model was numerically stronger. No clinical outcome. "
    "Both stay13 partitions exposed to individual sensor forecasting. No tuning on those outcomes. "
    "Use reviewed_tournament before ranking and verify signed narratives, source and falsifier. "
    "Before omics integration check temporal overlap, technical replicates, known exclusions and external compatibility. "
    "Do not reopen the sealed partition or present adaptive discovery as independent replication."
)
# Explicit evidence boundaries matter more than citation counts or journal prestige.
PRIORS = (
    ("PMID:37202735", "Hospital-ADL, older inpatients", "Fitbit activity in first week after discharge and recovery",
     "No validation of a relative intensity change or personal prognosis in AoU."),
    ("PMID:43162041", "AoU surgical cohort", "Immediate preoperative steps associated with postoperative activity",
     "Overlap, different endpoint and index. A daily step trajectory is a benchmark."),
    ("PMID:41718664", "UK Biobank, repeated 7-day accelerometry", "Activity and sleep reproducibility differ",
     "Distinguish long-term ICC from alternating-week change scores. Do not claim novelty without comparison."),
    ("10.1038/s41586-026-10179-2", "WEAR-ME", "Wearable and blood markers for HOMA-IR",
     "Cross-sectional HOMA-IR cannot validate future HbA1c. Exclude label ingredients as predictors of constructed targets."),
    ("10.1161/CIRCOUTCOMES.126.014445", "AoU", "Sleep irregularity and incident cardiometabolic conditions",
     "Incidence does not establish conditional prediction of continuous measurements. Source overlap."),
    ("10.1038/s41467-025-58271-x", "Active wearable users", "Late exercise strain associated with nocturnal measures",
     "Step time and quiet pulse do not identify an exercise or sleep episode. Require ordered windows and time controls."),
    ("PMID:42901123", "Exercise timing trials", "No uniform timing advantage across outcomes",
     "Avoid prescriptions from an observational shift contrast."),
    ("10.1038/s41467-026-78529-2", "AoU Fitbit + EHR, longitudinal PheWAS", "Associations depend on averaging window",
     "Compare multi-window volume and peak cadence before novelty claims. Overlap precludes replication."),
    ("10.1249/MSS.0000000000004111", "Adults with free-living video reference", "Count accuracy does not guarantee bout accuracy",
     "Check device and time resolution, then validate starts, duration and change separately against a criterion."),
    ("10.1038/s41746-021-00541-1", "Adults with prediabetes", "Activity data improved prediction of glycemic change",
     "Test against strong baseline history. Different cohorts, exposure protocols and endpoints limit transfer."),
    ("PMID:29858465", "Adults, walking cadence review", "Cadence is an imperfect proxy for exertion",
     "60 spm identifies a step sequence only. Avoid moderate intensity or workload equivalence claims."),
    ("10.1038/s41591-022-02012-w", "AoU Fitbit + EHR", "Step volume associated with chronic disease incidence",
     "Test incremental information beyond steps, active time, and observed days. Same-cohort evidence."),
    ("10.1038/s41591-024-03155-8", "AoU Fitbit + EHR", "Sleep regularity and duration associated with incident conditions",
     "Use sleep duration and variability as comparators. An awake fraction cannot establish bout structure."),
    ("PMID:36481521", "NHANES accelerometry, adults 50+", "Activity fragmentation related to frailty and mortality",
     "Compare transition probability against restricted duration at equal volume. Different sensor, endpoint and population."),
)


def research_brief(target: str) -> str:
    target = target.lower()
    if target not in {"hba1c", "glucose", "dbp", "sbp", "hypertension", "diabetes", "t2d", "bmi", "obesity"}:
        return RULES
    return RULES + "\nSearch leads only. Retrieve and verify before citing. No prior validates an individual forecast.\n" + "\n".join(
        " | ".join(row) for row in PRIORS
    )
