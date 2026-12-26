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
    "Before omics integration check temporal overlap, technical replicates, known exclusions and external compatibility. "
    "Do not reopen the sealed partition or present adaptive discovery as independent replication."
)
# Explicit evidence boundaries matter more than citation counts or journal prestige.
PRIORS = (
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
