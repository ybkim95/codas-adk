"""Regression and falsification suite for Track B continuous physiological state-space engine."""
from __future__ import annotations

import math
import numpy as np
import pytest
from scipy.signal import lfilter

try:
    from codas.core.physiological_state_space import (
        ContinuousPhysiologySpec,
        apply_outcome_blind_change_operator,
        evaluate_person_windows,
        gap_safe_ewma,
        score_cohort_outcome_blind,
        verify_counterfactual_sign_and_specificity,
    )
except ImportError:
    from physiological_state_space import (  # type: ignore[no-redef]
        ContinuousPhysiologySpec,
        apply_outcome_blind_change_operator,
        evaluate_person_windows,
        gap_safe_ewma,
        score_cohort_outcome_blind,
        verify_counterfactual_sign_and_specificity,
    )


def test_gap_safe_ewma_never_imputes_missing_minutes_as_zero_rest() -> None:
    # A 10-minute brisk walk at 80 spm interrupted by a 5-minute missing sensor gap (255):
    # Right after the missing gap, if 255 were imputed as 0, u_t would collapse near 0.
    # With gap-safe kernel normalization and min_weight=0.70, low-support post-gap minutes
    # are masked NaN rather than contaminated with fake zeros.
    s = np.full((1, 1440), 255, dtype=np.uint8)
    s[0, 100:115] = 60  # steady 60 spm -> transform = 1.0
    s[0, 115:122] = 255  # 7 missing minutes
    s[0, 122] = 60  # first minute back
    u, ok = gap_safe_ewma(s, transform="linear60", tau_min=3.5, min_weight=0.70)

    # During sustained observed 60 spm walk, kernel weight reaches >=0.70 and u == 1.0 (not diluted by pre-100 missing!)
    assert ok[0, 110]
    assert abs(u[0, 110] - 1.0) < 1e-6
    # Immediately after a 7-minute nonwear gap with tau=3.5, kernel weight is <0.70 -> masked NaN!
    assert not ok[0, 122]
    assert np.isnan(u[0, 122])


@pytest.mark.parametrize(
    ("cid", "estimand", "sign", "t_fast", "t_slow"),
    [
        ("C_GAIN", "cardiac_gain", 1, 2.0, 5.0),
        ("C_WALK60", "walk60_hr", 1, 2.0, 5.0),
        ("C_REC", "recovery_overhang_gain", 1, 1.0, 5.0),
        ("C_SEMI", "semi_param_ambulatory_cost", 1, 2.0, 5.0),
        ("C_PERSIST", "active_spell_log_persistence", -1, 2.0, 5.0),
    ],
)
def test_counterfactual_perturbation_gate_separates_mechanisms_and_rejects_flipped_signs(
    cid: str, estimand: str, sign: int, t_fast: float, t_slow: float
) -> None:
    spec = ContinuousPhysiologySpec(
        candidate_id=cid,
        origin="unit_test",
        estimand=estimand,
        workload_transform="log1p60",
        tau_fast_min=t_fast,
        tau_slow_min=t_slow,
        min_kernel_weight=0.70,
        change_operator="eb_shrunk_change",
        expected_hba1c_sign=sign,
        cadence_threshold_spm=30,
    )
    audit = verify_counterfactual_sign_and_specificity(spec)
    assert audit["coherent"] is True, f"Expected coherent=True, got {audit}"

    # Flipping expected sign must immediately fail counterfactual coherence!
    bad_spec = ContinuousPhysiologySpec(
        candidate_id=cid + "_FLIP",
        origin="unit_test",
        estimand=estimand,
        workload_transform="log1p60",
        tau_fast_min=t_fast,
        tau_slow_min=t_slow,
        min_kernel_weight=0.70,
        change_operator="eb_shrunk_change",
        expected_hba1c_sign=-sign,
        cadence_threshold_spm=30,
    )
    assert verify_counterfactual_sign_and_specificity(bad_spec)["coherent"] is False


def test_eb_shrunk_change_improves_split_week_reliability_under_heterogeneous_wear() -> None:
    rng = np.random.default_rng(42)
    n = 400
    true_delta = rng.normal(0.0, 1.5, size=n)
    # Half the cohort has high wear (SE ~ 0.4), half has sparse wear (SE ~ 4.0)
    se_half = np.where(np.arange(n) < n // 2, 0.4, 4.0)

    rows = []
    for i in range(n):
        base = rng.normal(20.0, 4.0)
        eo = base + rng.normal(0.0, se_half[i])
        lo = base + true_delta[i] + rng.normal(0.0, se_half[i])
        ee = base + rng.normal(0.0, se_half[i])
        le = base + true_delta[i] + rng.normal(0.0, se_half[i])
        e_full = 0.5 * (eo + ee)
        l_full = 0.5 * (lo + le)
        rows.append(
            {
                "e_val": e_full,
                "e_se": se_half[i] / math.sqrt(2.0),
                "l_val": l_full,
                "l_se": se_half[i] / math.sqrt(2.0),
                "eo_val": eo,
                "eo_se": se_half[i],
                "lo_val": lo,
                "lo_se": se_half[i],
                "ee_val": ee,
                "ee_se": se_half[i],
                "le_val": le,
                "le_se": se_half[i],
            }
        )

    raw_spec = ContinuousPhysiologySpec(
        candidate_id="RAW",
        origin="test",
        estimand="cardiac_gain",
        workload_transform="linear60",
        tau_fast_min=2.0,
        tau_slow_min=5.0,
        min_kernel_weight=0.70,
        change_operator="raw_change",
        expected_hba1c_sign=1,
    )
    eb_spec = ContinuousPhysiologySpec(
        candidate_id="EB",
        origin="test",
        estimand="cardiac_gain",
        workload_transform="linear60",
        tau_fast_min=2.0,
        tau_slow_min=5.0,
        min_kernel_weight=0.70,
        change_operator="eb_shrunk_change",
        expected_hba1c_sign=1,
    )
    res_raw = score_cohort_outcome_blind(rows, raw_spec)
    res_eb = score_cohort_outcome_blind(rows, eb_spec)
    assert res_eb["fit_stats"]["change_sb"] > res_raw["fit_stats"]["change_sb"] + 0.12


def test_locked_frontier_candidates_manifest_is_unique_and_counterfactually_coherent() -> None:
    import json
    from pathlib import Path

    manifest_path = Path(__file__).resolve().parents[1] / "protocols" / "track_b_locked_candidates.json"
    if not manifest_path.exists():
        pytest.skip("track_b_locked_candidates.json not present in isolated test directory")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    specs = [ContinuousPhysiologySpec(**c) for c in payload["candidates"]]
    assert len(specs) == 5
    sigs = {sp.canonical_signature() for sp in specs}
    assert len(sigs) == 5
    for sp in specs:
        cf = verify_counterfactual_sign_and_specificity(sp)
        assert cf["coherent"] is True, f"{sp.candidate_id} failed counterfactual check: {cf}"
