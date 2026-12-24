"""Composable biomedical, wearable & top-tier clinical-journal methodology skills for All of Us runs.

Core CoDaS prompts (``codas/agents/prompts.py``) remain strictly domain-neutral for tabular benchmarks.
In All of Us runs, ``runner.py`` injects this spec- and disease-domain-adaptive methodology skill via
``state["domain_skill"]`` so agents apply Nature Medicine / NEJM / NEJM AI / Lancet investigator standards
(Target Trial Emulation, TRIPOD+AI clinical utility & DCA, E-value & landmark sensitivity, disease-specific
confounding, and temporal/multimodal causal triangulation) without hardcoding any result.
"""

from __future__ import annotations

from typing import Any

_DOMAIN_RULES: dict[str, tuple[tuple[str, ...], str]] = {
    "cardiovascular": (
        ("afib", "atrial", "heart_failure", "cad", "myocardial", "stroke", "tia", "hypertension", "sbp", "dbp",
         "bradycardia", "tachycardia", "arrhythmia", "cardiomyopathy", "aortic", "pvd", "dvt", "pulmonary_embolism",
         "angina", "cardiovascular", "cvd"),
        "Cardiovascular & Arrhythmia Specialist Skill: Beta-blockers and non-dihydropyridine calcium-channel "
        "blockers directly suppress resting/sleep HR and blunt chronotropic response (confounding by indication). "
        "Distinguish autonomic tone & nocturnal HR dipping / HR-sleep reactivity / exertional HR recovery from "
        "general cardiorespiratory fitness (steps). Watch for subclinical exercise intolerance (prodromal drop in "
        "activity 6-18 months pre-diagnosis in HF/CAD) by testing 365-day landmark lags and pre-diagnostic trajectories.",
    ),
    "metabolic": (
        ("hba1c", "t2d", "t1d", "diabetes", "prediabetes", "glucose", "ldl", "hdl", "triglycerides", "cholesterol",
         "bmi", "obesity", "nafld", "metabolic", "gout", "urate", "tsh", "thyroid", "pcos"),
        "Metabolic & Endocrine Specialist Skill: Adiposity (BMI) strongly confounds calories_out, resting HR, and "
        "sleep apnea / nocturnal HR; always adjust for bmi_cov, glucose_lowering_use and statin_use. Look beyond "
        "total step volume toward circadian activity timing (evening/postprandial activity, sleep-activity phase "
        "coupling), sedentary bout fragmentation, and day-to-day glycaemic/sleep regularity.",
    ),
    "neuropsychiatric": (
        ("depression", "anxiety", "insomnia", "sleep_apnea", "dementia", "alzheimer", "parkinson", "bipolar",
         "schizophrenia", "adhd", "ptsd", "ocd", "panic", "eating_disorder", "alcohol", "nicotine", "migraine",
         "epilepsy", "seizure", "restless_legs", "narcolepsy", "multiple_sclerosis", "neuropathy"),
        "Neuropsychiatric & Sleep Specialist Skill: Reverse causation and prodromal behavioural shifts are "
        "paramount — subclinical mood disturbance, neurodegeneration (Parkinson's/dementia), or psychotropic/sedative "
        "initiation (antidepressant_use) alter sleep architecture and circadian rest-activity rhythm years before "
        "formal EHR coding. Prioritise circadian regularity (IS/IV, social jetlag, weekend catch-up, sleep-stage "
        "fragmentation, multi-day recovery kinetics) and rigorously stress-test with 365-day landmark lags, "
        "pre-diagnostic trajectories, and antidepressant/visit-frequency stratification.",
    ),
    "renal_inflammatory": (
        ("ckd", "egfr", "creatinine", "urea", "aki", "acute_kidney", "esrd", "crp", "anemia", "hemoglobin",
         "ferritin", "platelets", "leukocytes", "albumin", "rheumatoid", "lupus", "psoriasis", "crohns",
         "colitis", "cirrhosis", "alt", "ast", "asthma", "copd", "sepsis", "pneumonia", "covid", "cancer"),
        "Renal, Hepatic & Inflammatory Specialist Skill: Lab outcomes (eGFR, CRP, ferritin, liver enzymes) suffer "
        "heavily from informative ascertainment (sicker patients get tested more often -> adjust for ehr_visits) "
        "and frailty/volume confounding. Distinguish acute inflammatory/illness flares (transient HR spikes and "
        "activity drops) from chronic autonomic or circadian baseline shifts using sensitivity lags, winsorised "
        "scales, and within-person mixed models.",
    ),
}


def detect_domain(name: str, label: str | None = None) -> str:
    hay = f"{name or ''} {label or ''}".lower()
    for domain, (keywords, _text) in _DOMAIN_RULES.items():
        if any(kw in hay for kw in keywords):
            return domain
    return "general"


def aou_wearable_skill(spec: Any, label: str | None = None) -> str:
    """Composable clinical-epidemiology, disease-domain & top-tier journal verification skill."""
    from codas.aou import cohort

    outcome_name = getattr(getattr(spec, "outcome", None), "name", "")
    domain = detect_domain(outcome_name, label)

    rules: list[str] = [
        "All of Us Wearable & EHR Methodology Skill (Nature Medicine / NEJM / NEJM AI / Lancet investigator standard):",
        "1. Medication & indication confounding: check declared medication and comorbidity covariates before "
        "treating a physiological signal as independent. Beta-blockers and calcium-channel blockers directly blunt "
        "resting/sleep heart rate and heart-rate variability; CPAP alters sleep architecture; statins, "
        "antidiabetics and antidepressants mark baseline clinical severity. Declare relevant common causes with "
        "declare_confounders rather than leaving them in prose.",
        "2. Wearable measurement & healthy-wearer bias: optical PPG sensors (Fitbit) are affected by BMI, "
        "vascular stiffness and motion artefacts; wear duration / sync counts (*_days) reflect health engagement "
        "and diagnostic ascertainment rather than physiology. Prefer physiological constructs (autonomic tone, "
        "sleep/circadian timing & regularity, activity intensity/fragmentation, day-to-day reactivity via "
        "define_phenotype or novel temporal algorithms via synthesize_phenotype) over volume proxies tied to wear "
        "duration; never divide a physiological feature by a wear-days or binary indicator column.",
        "3. Breakthrough novelty vs reference calibration: distinguish established reference controls (e.g. mean "
        "daily steps, mean resting HR, mean sleep duration) from novel discovery hypotheses. Use synthesize_phenotype "
        "or define_phenotype to test dynamic temporal constructs (recovery kinetics, conditional reactivity, "
        "circadian misalignment, autocorrelation/entropy) and evaluate whether they add independent signal BEYOND "
        "both clinical covariates AND standard wearable incumbents via run_incumbent_benchmark (delta C-index/AUC, "
        "calibration, Decision Curve Analysis net benefit, NRI/IDI).",
        "4. Hypothesis & construct discipline: register one crisp feature per collinear family, covering distinct "
        "physiological domains rather than near-duplicate summaries. Ground expected effect ranges in retrieved "
        "literature when available; treat exploratory ratios sceptically unless the ratio has a clear "
        "physiological unit and mechanism.",
    ]
    if domain in _DOMAIN_RULES:
        rules.append(f"5. {_DOMAIN_RULES[domain][1]}")
    if cohort.is_survival(spec):
        rules.append(
            "6. Prospective time-to-event & Target Trial Emulation rigor: follow-up length varies across "
            "participants, so raw binary event-flag correlations can have the wrong sign. Rely on confounder-adjusted "
            "Cox hazard ratios (run_survival_screen, cox_ridge) and Harrell's C-index (IPCW survival ML), and "
            "stress-test top candidates with run_sensitivity_battery (E-value, 180d/365d landmark lag for reverse "
            "causation, wear attenuation, medication/visit strata) and run_trajectory_analysis (when monthly blocks "
            "exist) to separate true stable predictors from late-prodromal behavioural decline."
        )
    else:
        rules.append(
            "6. Quantitative lab-outcome rigor: watch for mixed measurement units, right-skewed lab scales, "
            "ascertainment bias (frequent lab ordering in sicker patients -> adjust for ehr_visits), and confounding "
            "by body size (BMI). Verify robustness via run_sensitivity_battery (E-value, winsorised/rank-normal scale, "
            "medication strata) and run_incumbent_benchmark."
        )
    if cohort.has_panel(spec):
        rules.append(
            "7. Within-person causal triangulation: a repeated-measures panel is present — run run_mixed_model on top "
            "candidates to separate genuine within-person physiological tracking from stable between-person traits."
        )
    if getattr(spec, "genetics", None) is not None:
        rules.append(
            "8. Genetic triangulation note: Mendelian randomisation runs on the sealed holdout when instruments "
            "exist; interpret any causal hypothesis conservatively given weak-instrument bias and pleiotropy."
        )
    return "\n".join(rules)
