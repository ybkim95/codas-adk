"""Modular biomedical & wearable domain skill for All of Us discovery runs.

Core CoDaS prompts (``codas/agents/prompts.py``) remain strictly domain-neutral for tabular benchmarks.
In All of Us runs, ``runner.py`` injects this concise, spec-adaptive methodology skill via
``state["domain_skill"]`` so the hypothesis designer, interpreters, critic, defender and reviewer apply
real clinical-epidemiology and wearable-sensing rigor without hardcoding any disease or feature result.
"""

from __future__ import annotations

from typing import Any


def aou_wearable_skill(spec: Any, label: str | None = None) -> str:
    """Concise domain-methodology checklist tailored to this All of Us CohortSpec."""
    from codas.aou import cohort

    rules: list[str] = [
        "All of Us Wearable & EHR Methodology Skill (apply across design, critique and interpretation):",
        "1. Medication & indication confounding: check declared medication and comorbidity covariates before "
        "treating a physiological signal as independent. Beta-blockers and calcium-channel blockers directly blunt "
        "resting/sleep heart rate and heart-rate variability; CPAP alters sleep architecture; statins, "
        "antidiabetics and antidepressants mark baseline clinical severity. Declare relevant common causes with "
        "declare_confounders rather than leaving them in prose.",
        "2. Wearable measurement & healthy-wearer bias: optical PPG sensors (Fitbit) are affected by BMI, "
        "vascular stiffness and motion artefacts; wear duration / sync counts (*_days) reflect health engagement "
        "and diagnostic ascertainment rather than physiology. Prefer physiological constructs (autonomic tone, "
        "sleep/circadian timing & regularity, activity intensity/fragmentation, day-to-day reactivity via "
        "define_phenotype) over volume proxies tied to wear duration; never divide a physiological feature by a "
        "wear-days or binary indicator column.",
        "3. Hypothesis & construct discipline: register one crisp feature per collinear family, covering distinct "
        "physiological domains rather than near-duplicate summaries. Ground expected effect ranges in retrieved "
        "literature when available; treat exploratory ratios sceptically unless the ratio has a clear "
        "physiological unit and mechanism.",
    ]
    if cohort.is_survival(spec):
        rules.append(
            "4. Prospective time-to-event rigor: follow-up length varies across participants, so raw binary "
            "event-flag correlations can have the wrong sign. Rely on confounder-adjusted Cox hazard ratios "
            "(run_survival_screen, cox_ridge) and Harrell's C-index (IPCW survival ML), and stress-test for "
            "reverse causation / prodromal behavioural change before diagnosis (sensitivity lag)."
        )
    else:
        rules.append(
            "4. Quantitative lab-outcome rigor: watch for mixed measurement units, right-skewed lab scales, "
            "ascertainment bias (frequent lab ordering in sicker patients), and confounding by body size (BMI)."
        )
    if cohort.has_panel(spec):
        rules.append(
            "5. Within-person triangulation: a repeated-measures panel is present — run run_mixed_model on top "
            "candidates to separate genuine within-person physiological tracking from stable between-person traits."
        )
    if getattr(spec, "genetics", None) is not None:
        rules.append(
            "6. Genetic triangulation note: Mendelian randomisation runs on the sealed holdout when instruments "
            "exist; interpret any causal hypothesis conservatively given weak-instrument bias and pleiotropy."
        )
    return "\n".join(rules)
