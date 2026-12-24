"""All of Us Dataset Capability Registry (Registered vs Controlled Tier date-shift awareness).

Explicitly encodes what temporal and linkage analyses are valid on the active AoU CDR tier so
autonomous agents never propose or claim invalid calendar-seasonality, holiday, or true-weekday
analyses on date-shifted Registered Tier cohorts.
"""

from __future__ import annotations

from typing import Any


def detect_tier(cdr: str | None) -> str:
    """Infer AoU CDR tier ('controlled' vs 'registered') from BigQuery CDR identifier."""
    text = str(cdr or "").upper()
    if ".C20" in text or "CONTROLLED" in text or text.startswith("C20"):
        return "controlled"
    if ".R20" in text or "REGISTERED" in text or text.startswith("R20"):
        return "registered"
    return "registered"  # conservative default when unknown


def capabilities_for(cdr: str | None) -> dict[str, Any]:
    """Return structured temporal & analytical capability flags for ``cdr``."""
    tier = detect_tier(cdr)
    is_ctrl = tier == "controlled"
    return {
        "tier": tier,
        "date_shifted": not is_ctrl,
        "allowed": {
            "within_person_relative_intervals": True,
            "pre_diagnostic_relative_trajectories": True,
            "circadian_hour_of_day": True,
            "true_calendar_weekday_weekend": is_ctrl,
            "calendar_seasonality": is_ctrl,
            "holiday_or_macro_event_alignment": is_ctrl,
            "genomics_plink_mr": is_ctrl,
        },
        "prohibited": (
            []
            if is_ctrl
            else [
                "true_calendar_weekday_weekend (Registered Tier dates are randomly shifted 1-365 days per person)",
                "calendar_seasonality (date-shifted)",
                "holiday_or_macro_event_alignment (date-shifted)",
                "external_weather_or_date_linkage (date-shifted)",
            ]
        ),
    }


def capability_prompt_note(cdr: str | None) -> str:
    """Concise prompt guardrail describing valid vs prohibited temporal analyses on this CDR."""
    cap = capabilities_for(cdr)
    if not cap["date_shifted"]:
        return (
            f"Dataset Capability Registry: All of Us Controlled Tier ({cdr or 'C-tier'}, unshifted dates) — "
            "within-person intervals, 48-bin circadian hour/weekday profiles, seasonality, and Controlled Tier "
            "PLINK Mendelian Randomization are permitted. Always distinguish first EHR diagnosis date from true "
            "biological disease onset."
        )
    return (
        f"Dataset Capability Registry: All of Us Registered Tier ({cdr or 'R-tier'}, 1-365d random date shift) — "
        "ONLY within-person relative time intervals and circadian hour-of-day are valid. NEVER claim or engineer "
        "true calendar weekday/weekend, seasonality, holiday, or calendar-date external linkage effects. "
        "Always distinguish first EHR diagnosis date from true biological disease onset."
    )
