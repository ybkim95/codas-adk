"""Power-aware confirmation gate for sealed-holdout / online-FDR alpha allocation.

Computes analytical statistical power and Minimum Detectable Effect (MDE) strictly from
discovery-split sample sizes, conservatively shrunk effect estimates, and the allocated
one-sided alpha level (e.g. current LORD++ test level), without ever peeking at holdout data.
Domain-agnostic (no imports from ``codas.aou``).
"""

from __future__ import annotations

import math
from typing import Any

from scipy import stats


def assess_power(
    *,
    kind: str,
    allocated_alpha: float,
    anticipated_n: int,
    anticipated_events: int | None = None,
    discovery_effect: float | None = None,
    n_covariates: int = 0,
    measurement_reliability: float | None = None,
    sign_consistency: float | None = None,
    shrinkage_factor: float = 0.75,
    vif_factor: float = 1.25,
    min_power: float = 0.20,
    min_sign_consistency: float = 0.80,
) -> dict[str, Any]:
    """Compute one-sided confirmation power and MDE (at 80% power) for a candidate biomarker.

    ``kind`` is ``'survival'`` (``discovery_effect`` is log-HR per SD) or ``'continuous'``
    (``discovery_effect`` is partial Spearman rho).
    """
    alpha = max(1e-12, min(0.5, float(allocated_alpha)))
    z_alpha = float(stats.norm.isf(alpha))
    z_80 = float(stats.norm.ppf(0.80))  # ~0.8416

    if kind == "survival":
        ev = max(0, int(anticipated_events or 0))
        if ev < 15:
            return {
                "kind": kind, "allocated_alpha": alpha, "anticipated_n": int(anticipated_n),
                "anticipated_events": ev, "expected_power": 0.0, "minimum_detectable_effect": None,
                "eligible": False, "eligibility_reason": "too_few_anticipated_events",
            }
        # Schoenfeld SE for standardized continuous exposure with conservative covariate VIF.
        se = math.sqrt(float(vif_factor) / float(ev))
        mde_log_hr = (z_alpha + z_80) * se
        mde = round(math.exp(mde_log_hr), 4)
        eff = abs(float(discovery_effect)) if (discovery_effect is not None and math.isfinite(discovery_effect)) else 0.0
        shrunk = eff * float(shrinkage_factor)
        power = float(stats.norm.sf(z_alpha - shrunk / se)) if se > 0 else 0.0
        shrunk_disp = round(math.exp(shrunk), 4)
        scale_name = "hr_per_sd"
    else:
        n_eff = max(0, int(anticipated_n) - int(n_covariates) - 3)
        if n_eff < 30:
            return {
                "kind": kind, "allocated_alpha": alpha, "anticipated_n": int(anticipated_n),
                "expected_power": 0.0, "minimum_detectable_effect": None,
                "eligible": False, "eligibility_reason": "too_few_anticipated_observations",
            }
        se = 1.0 / math.sqrt(float(n_eff))
        mde_z = (z_alpha + z_80) * se
        mde = round(math.tanh(mde_z), 4)
        raw_r = abs(float(discovery_effect)) if (discovery_effect is not None and math.isfinite(discovery_effect)) else 0.0
        raw_r = min(0.999, raw_r)
        shrunk_z = math.atanh(raw_r) * float(shrinkage_factor)
        power = float(stats.norm.sf(z_alpha - shrunk_z / se)) if se > 0 else 0.0
        shrunk_disp = round(math.tanh(shrunk_z), 4)
        scale_name = "partial_rho"

    reasons: list[str] = []
    if sign_consistency is not None and sign_consistency < min_sign_consistency:
        reasons.append(f"unstable_discovery_sign({sign_consistency:.2f}<{min_sign_consistency:.2f})")
    if power < min_power and (sign_consistency is None or sign_consistency < 0.92):
        reasons.append(f"underpowered({power:.2f}<{min_power:.2f}_at_alpha={alpha:.2g})")
    if measurement_reliability is not None and measurement_reliability < 0.40:
        reasons.append(f"low_icc({measurement_reliability:.2f}<0.40)")

    eligible = len(reasons) == 0
    return {
        "kind": kind,
        "scale": scale_name,
        "allocated_alpha": alpha,
        "anticipated_n": int(anticipated_n),
        "anticipated_events": int(anticipated_events) if anticipated_events is not None else None,
        "shrunk_effect": shrunk_disp,
        "minimum_detectable_effect_80pct": mde,
        "expected_power": round(power, 4),
        "measurement_reliability": round(float(measurement_reliability), 4) if measurement_reliability is not None else None,
        "sign_consistency": round(float(sign_consistency), 4) if sign_consistency is not None else None,
        "eligible": eligible,
        "eligibility_reason": "eligible" if eligible else "; ".join(reasons),
    }
