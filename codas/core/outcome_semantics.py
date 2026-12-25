"""Outcome Semantics Registry for clinically coherent cross-outcome reasoning.

Prevents naive sign comparisons from misclassifying biologically concordant cardiometabolic
improvements (e.g. higher HDL alongside lower triglycerides, HbA1c, and incident disease hazard)
as 'directional contradictions', while preserving nonlinear/bidirectional clinical caveats.
Domain-agnostic (zero imports from ``codas.aou``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any


@dataclass(frozen=True)
class OutcomeSemantics:
    outcome_name: str
    outcome_type: str  # "incident_condition" | "continuous_biomarker"
    clinical_axis: str  # "lipid" | "glycemic" | "inflammatory" | "hemodynamic" | "renal" | "cardiac" | "metabolic" | "neuro_psych" | "respiratory_sleep" | "gi" | "hematologic" | "general"
    adverse_direction: int  # +1: higher value/hazard is generally adverse; -1: higher value is generally protective; 0: bidirectional / U-shaped
    nonlinear_caveat: str = ""
    treatment_sensitivity: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Canonical clinical semantics for standard biomedical outcomes & biomarkers.
_SEMANTICS_TABLE: dict[str, OutcomeSemantics] = {
    "hdl": OutcomeSemantics(
        "hdl", "continuous_biomarker", "lipid", adverse_direction=-1,
        nonlinear_caveat="Higher HDL is cardiometabolically favorable across physiological ranges; extreme high HDL (>90-100 mg/dL) can show paradoxical risk.",
        treatment_sensitivity="lipid-modifying therapy, alcohol, aerobic training",
    ),
    "triglycerides": OutcomeSemantics(
        "triglycerides", "continuous_biomarker", "lipid", adverse_direction=1,
        nonlinear_caveat="Right-skewed fasting/non-fasting sensitivity.",
        treatment_sensitivity="statins, fibrates, omega-3, fasting state",
    ),
    "ldl": OutcomeSemantics(
        "ldl", "continuous_biomarker", "lipid", adverse_direction=1,
        nonlinear_caveat="Statin therapy can invert observational cross-sectional risk in high-risk patients.",
        treatment_sensitivity="statins, ezetimibe, PCSK9 inhibitors",
    ),
    "total_cholesterol": OutcomeSemantics(
        "total_cholesterol", "continuous_biomarker", "lipid", adverse_direction=1,
        nonlinear_caveat="Composite of LDL, HDL, and VLDL; interpret alongside HDL/TG.",
        treatment_sensitivity="statins",
    ),
    "hba1c": OutcomeSemantics(
        "hba1c", "continuous_biomarker", "glycemic", adverse_direction=1,
        nonlinear_caveat="Altered by erythrocyte turnover/anemia.",
        treatment_sensitivity="glucose-lowering agents, insulin",
    ),
    "glucose": OutcomeSemantics(
        "glucose", "continuous_biomarker", "glycemic", adverse_direction=1,
        nonlinear_caveat="Hypoglycemia tail (<70 mg/dL) is also adverse; fasting status varies in EHR.",
        treatment_sensitivity="glucose-lowering agents",
    ),
    "leukocytes": OutcomeSemantics(
        "leukocytes", "continuous_biomarker", "inflammatory", adverse_direction=1,
        nonlinear_caveat="Higher normal-range WBC reflects chronic low-grade systemic inflammation; leukopenia (<3.5) reflects marrow/immune suppression.",
        treatment_sensitivity="corticosteroids, acute infection, smoking",
    ),
    "crp": OutcomeSemantics(
        "crp", "continuous_biomarker", "inflammatory", adverse_direction=1,
        nonlinear_caveat="Acute infection spikes (>10 mg/L) vs chronic vascular inflammation (1-10 mg/L).",
    ),
    "sbp": OutcomeSemantics(
        "sbp", "continuous_biomarker", "hemodynamic", adverse_direction=1,
        nonlinear_caveat="J-curve in frail/advanced heart failure populations.",
        treatment_sensitivity="antihypertensives, beta-blockers",
    ),
    "dbp": OutcomeSemantics(
        "dbp", "continuous_biomarker", "hemodynamic", adverse_direction=1,
        nonlinear_caveat="Low DBP (<60 mmHg) can widen pulse pressure in arterial stiffness.",
        treatment_sensitivity="antihypertensives",
    ),
    "bmi": OutcomeSemantics(
        "bmi", "continuous_biomarker", "metabolic", adverse_direction=1,
        nonlinear_caveat="Underweight (<18.5 kg/m2) carries frailty/cachexia J-curve risk.",
    ),
    "creatinine": OutcomeSemantics(
        "creatinine", "continuous_biomarker", "renal", adverse_direction=1,
        nonlinear_caveat="Higher serum creatinine indicates lower GFR, though very low creatinine can reflect sarcopenia/low muscle mass.",
        treatment_sensitivity="ACEi/ARB, diuretics",
    ),
    "egfr": OutcomeSemantics(
        "egfr", "continuous_biomarker", "renal", adverse_direction=-1,
        nonlinear_caveat="Higher eGFR reflects preserved renal filtration.",
    ),
    "hemoglobin": OutcomeSemantics(
        "hemoglobin", "continuous_biomarker", "hematologic", adverse_direction=-1,
        nonlinear_caveat="Low hemoglobin reflects anemia; extreme polycythemia is also adverse.",
    ),
    "potassium": OutcomeSemantics(
        "potassium", "continuous_biomarker", "renal", adverse_direction=0,
        nonlinear_caveat="Strictly U-shaped homeostasis (both hypokalemia and hyperkalemia are arrhythmogenic).",
        treatment_sensitivity="diuretics, ACEi/ARB, CKD",
    ),
}

_AXIS_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("cardiac", ("heart_failure", "tachycardia", "atrial_fibrillation", "afib", "cad", "coronary", "mi", "arrhythmia")),
    ("hemodynamic", ("hypertension", "hypotension", "sbp", "dbp")),
    ("metabolic", ("t2d", "diabetes", "obesity", "dyslipidemia", "metabolic")),
    ("renal", ("ckd", "kidney", "renal", "creatinine")),
    ("respiratory_sleep", ("sleep_apnea", "insomnia", "asthma", "copd", "dyspnea")),
    ("neuro_psych", ("depression", "anxiety", "bipolar", "neuropathy", "polyneuropathy", "migraine", "fibromyalgia")),
    ("gi", ("gerd", "reflux", "cholelithiasis", "fatty_liver", "nafld")),
    ("hematologic", ("anemia", "iron_deficiency")),
]


def clean_outcome_name(stem_or_name: str) -> str:
    """Strip run prefixes such as ``v7_``, ``v8_``, ``v9_``, ``explore_`` from an outcome stem."""
    raw = str(stem_or_name or "").strip().lower()
    return re.sub(r"^(?:v\d+_|explore_|pilot\d*_)", "", raw)


def get_semantics(stem_or_name: str, *, is_survival: bool | None = None) -> OutcomeSemantics:
    """Lookup clinical semantics for ``stem_or_name``; defaults incident conditions to ``adverse_direction=+1``."""
    name = clean_outcome_name(stem_or_name)
    if name in _SEMANTICS_TABLE:
        return _SEMANTICS_TABLE[name]
    axis = "general"
    for ax_name, keys in _AXIS_KEYWORDS:
        if any(k in name for k in keys):
            axis = ax_name
            break
    otype = "incident_condition" if (is_survival is not False) else "continuous_biomarker"
    return OutcomeSemantics(
        outcome_name=name,
        outcome_type=otype,
        clinical_axis=axis,
        adverse_direction=1,
        nonlinear_caveat="",
        treatment_sensitivity="rate-control / beta-blocker / preventative therapy possible in preclinical disease" if axis == "cardiac" else "",
    )


def align_to_adverse_risk(raw_sign: int, semantics: OutcomeSemantics) -> int:
    """Convert raw association sign (+1/-1) into unified Adverse-Health-Risk polarity:
    +1 means higher exposure aligns with WORSE clinical risk (e.g. higher TG, higher HbA1c, LOWER HDL, higher disease HR);
    -1 means higher exposure aligns with HEALTHIER clinical profile (e.g. HIGHER HDL, lower TG, lower disease HR);
     0 means bidirectional/homeostatic outcome where simple sign inversion is inappropriate."""
    if raw_sign == 0 or semantics.adverse_direction == 0:
        return 0
    return int(raw_sign) * int(semantics.adverse_direction)
