"""Build a discovery-only HbA1c SQL plan from local CDR metadata. No cloud calls."""
from dataclasses import replace
from . import cohort

CLINICAL = {"bmi_cov", "ehr_visits", "glucose_lowering_use", "beta_blocker_use",
            "antihypertensive_use", "statin_use"}


def plan(spec, dataset, *, isolated, percent_unit_ids, code_map):
    """Requires reviewed metadata and an isolated source. IDs must come from the active vocabulary."""
    dataset = cohort.resolve_cdr(dataset)
    if not isolated or dataset.split(".")[-1].upper() == "C2025Q4R6":
        raise PermissionError("Use a physically isolated discovery dataset, never the mixed CDR")
    if spec.outcome.name != "hba1c" or not percent_unit_ids or not all(type(v) is int and v > 0 for v in percent_unit_ids):
        raise ValueError("Verify HbA1c percent units in this release")
    covs = []
    for c in spec.covariates:
        if c.name not in CLINICAL:
            continue
        ids = set(c.concept_ids)
        for code in c.codes:
            if type(code_map.get(code)) is not int or code_map[code] <= 0:
                raise ValueError(f"Unresolved or ambiguous clinical code {code}")
            ids.add(code_map[code])
        covs.append(replace(c, concept_ids=sorted(ids)))
    if {c.name for c in covs} != CLINICAL:
        raise ValueError("Incomplete pre-index comparator set")
    resolved = replace(spec, covariates=covs,
                       outcome=replace(spec.outcome, unit_concept_ids=list(percent_unit_ids)))
    return cohort.build_panel_sql(resolved, dataset, discovery_timeline=True)


def availability(columns):
    """Accept inventory.schema output. Presence is not sufficient for temporal overlap or fitness."""
    present = set(columns["table_name"])
    groups = {
        "clinical_history": ["measurement","drug_exposure","visit_occurrence","condition_occurrence"],
        "activity_and_wear": ["activity_summary","heart_rate_summary","sleep_daily_summary"],
        "minute_pair": ["heart_rate_intraday" if "heart_rate_intraday" in present else "heart_rate_minute_level","steps_intraday"],
        "context": ["person","observation","survey_conduct","sleep_level"],
    }
    return {role:{name: name in present for name in names} for role,names in groups.items()}
