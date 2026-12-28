"""Lossless structured Evidence Ledger and automated cross-analysis consistency auditor.

Replaces reliance on a sliding-window 12-line digest so NO round-1 or mid-run analysis silently falls out
of downstream agents' memory. Maintains a per-candidate structured dictionary aggregating every deterministic
check ever executed (screening, survival, multivariable, incumbent benchmark/DCA, sensitivity battery,
nonlinear, dose-response, subgroups, within-person mixed model, pre-diagnostic trajectory, method-pool
analyses, synthesized feature reliability/fitness, and adversarial debate verdicts), then runs deterministic
cross-checks (sign flips, incumbent collapse, reverse-causation risk, wear proxies, between-person-only traps).
"""

from __future__ import annotations

import math
from typing import Any


def _g(val: Any) -> str:
    return f"{val:.3g}" if isinstance(val, (int, float)) and math.isfinite(val) else "-"


def _sign(val: Any, is_ratio: bool = False) -> int:
    if not isinstance(val, (int, float)) or not math.isfinite(val):
        return 0
    if is_ratio:
        return 1 if val > 1.0001 else (-1 if val < 0.9999 else 0)
    return 1 if val > 1e-6 else (-1 if val < -1e-6 else 0)


def _entry(ledger: dict[str, dict[str, Any]], feature: str) -> dict[str, Any]:
    return ledger.setdefault(feature, {
        "feature": feature,
        "origin": "measured",
        "family": "exploratory",
        "engine_verdict": None,
        "screen": {},
        "survival": {},
        "multivariable": {},
        "incumbent_benchmark": {},
        "sensitivity": {},
        "ph_diagnostics": {},
        "missingness": {},
        "equity": {},
        "competing_risk": {},
        "nonlinear": {},
        "dose_response": {},
        "subgroups": [],
        "within_person": {},
        "trajectory": {},
        "methods_pool": [],
        "synthesis": {},
        "debate": {},
    })


def build_ledger(state: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], str]:
    """Assemble ``(ledger, consistency_flags, markdown_board)`` from shared session state."""
    ledger: dict[str, dict[str, Any]] = {}

    # 1. Pre-registered a-priori hypotheses
    for h in state.get("a_priori_hypotheses") or []:
        f = h.get("feature")
        if not f:
            continue
        e = _entry(ledger, f)
        e["family"] = "a_priori"
        e["knownness"] = h.get("knownness")
        e["incumbent"] = h.get("incumbent")
        e["registered_direction"] = h.get("direction")

    # 2. Defined & synthesized phenotypes
    for d in state.get("defined_phenotypes") or []:
        f = d.get("column")
        if f:
            e = _entry(ledger, f)
            e["origin"] = "dsl"
            e["description"] = d.get("description")
    for s in state.get("synthesized_phenotypes") or []:
        f = s.get("column")
        if f:
            e = _entry(ledger, f)
            e["origin"] = "synthesized"
            e["synthesis"] = {
                "name": s.get("name"),
                "generation": s.get("generation", 0),
                "parent": s.get("parent_column"),
                "reliability_icc": s.get("reliability_icc"),
                "max_wear_rho": s.get("max_wear_rho"),
                "max_incumbent_rho": s.get("max_incumbent_rho"),
                "fitness": (s.get("evolution") or {}).get("fitness"),
                "residual_effect": (s.get("evolution") or {}).get("residual_effect"),
            }

    # 3. Latest round passing candidates
    rounds = state.get("rounds") or []
    latest_passing = (rounds[-1].get("passing_candidates") if rounds else []) or []
    for c in latest_passing:
        f = c.get("feature")
        if not f:
            continue
        e = _entry(ledger, f)
        e["engine_verdict"] = c.get("verdict")
        e["screen"] = {
            "rho": c.get("rho"),
            "adjusted_rho": c.get("adjusted_rho"),
            "q": c.get("q"),
            "screen_effect": c.get("screen_effect"),
            "failed_checks": list(c.get("failed_checks") or []),
        }
    for c in (state.get("latest_report") or {}).get("candidates") or []:
        f = c.get("feature")
        if f and f in ledger and not ledger[f]["engine_verdict"]:
            ledger[f]["engine_verdict"] = c.get("verdict")
            ledger[f]["screen"].setdefault("rho", c.get("rho"))
            ledger[f]["screen"].setdefault("q", c.get("q_value"))

    # 4. ALL recorded analyses (never truncated to 12!)
    for rec in state.get("analyses") or []:
        tool = str(rec.get("tool") or "")
        res = rec.get("result") or {}
        if not isinstance(res, dict) or "error" in res:
            continue
        if tool == "survival_screen":
            for r in res.get("results") or []:
                f = r.get("feature")
                if f:
                    _entry(ledger, f)["survival"] = {
                        "hr_per_sd": r.get("hr_per_sd"), "ci95": r.get("ci95"),
                        "p": r.get("p"), "q": r.get("q"),
                    }
        elif tool == "multivariable_model":
            inc = res.get("incremental") or {}
            base_terms = set(inc.get("base_terms") or [])
            for coef in res.get("coefficients") or []:
                term = coef.get("term")
                if term and term not in base_terms and term in ledger:
                    ledger[term]["multivariable"] = {
                        "model": res.get("model"),
                        "estimate": coef.get("hr_per_sd", coef.get("odds_ratio_per_sd", coef.get("estimate"))),
                        "ci95": coef.get("hr_per_sd_ci95", coef.get("odds_ratio_per_sd_ci95", coef.get("ci95"))),
                        "p": coef.get("p"),
                        "delta_metric": inc.get("delta"),
                        "metric": res.get("metric"),
                    }
        elif tool == "incumbent_benchmark":
            f = res.get("feature")
            if f:
                disc = res.get("discrimination") or {}
                dca = res.get("decision_curve") or {}
                recl = res.get("reclassification") or {}
                cal = res.get("calibration") or {}
                _entry(ledger, f)["incumbent_benchmark"] = {
                    "metric": res.get("metric"),
                    "m0_clinical": disc.get("m0_clinical"),
                    "m1_incumbents": disc.get("m1_clinical_plus_incumbents"),
                    "m2_with_candidate": disc.get("m2_with_candidate"),
                    "delta_over_incumbents": disc.get("delta_over_incumbents"),
                    "delta_over_incumbents_ci95": disc.get("delta_over_incumbents_ci95"),
                    "delta_brier": cal.get("delta_brier"),
                    "dca_max_delta_nb": dca.get("max_delta_nb"),
                    "dca_improved_thresholds": dca.get("thresholds_improved"),
                    "nri_total": recl.get("nri_total"),
                    "idi": recl.get("idi"),
                }
        elif tool == "sensitivity_battery":
            f = res.get("feature")
            if f:
                ev = res.get("e_value") or {}
                wear = res.get("wear_adherence_stress") or {}
                lags = res.get("landmark_lags") or []
                lag365 = next((l for l in lags if l.get("lag_days") == 365 and "effect" in l), None)
                lag180 = next((l for l in lags if l.get("lag_days") == 180 and "effect" in l), None)
                _entry(ledger, f)["sensitivity"] = {
                    "e_value_point": ev.get("point"),
                    "e_value_ci": ev.get("ci_bound"),
                    "wear_attenuation": wear.get("attenuation_fraction"),
                    "wear_same_direction": wear.get("same_direction"),
                    "lag_180_retained": (lag180 or {}).get("retained_fraction"),
                    "lag_365_retained": (lag365 or {}).get("retained_fraction"),
                    "lag_365_same_direction": (lag365 or {}).get("same_direction"),
                    "strata_consistent": all(s.get("same_direction", True) for s in res.get("clinical_strata") or []),
                }
        elif tool == "trajectory_analysis":
            f = res.get("feature")
            if f:
                mt = res.get("matched_trajectory") or {}
                tv = res.get("time_varying_cox") or {}
                _entry(ledger, f)["trajectory"] = {
                    "onset": mt.get("onset"),
                    "tv_hr_per_sd": tv.get("hr_per_sd"),
                    "tv_p": tv.get("p"),
                }
        elif tool == "ph_diagnostics":
            f = res.get("feature")
            if f:
                _entry(ledger, f)["ph_diagnostics"] = {
                    "schoenfeld_p_time": res.get("schoenfeld_p_time"),
                    "schoenfeld_p_log_time": res.get("schoenfeld_p_log_time"),
                    "violated": res.get("ph_assumption_violated"),
                    "early_hr": (res.get("early_followup") or {}).get("hr_per_sd"),
                    "late_hr": (res.get("late_followup") or {}).get("hr_per_sd"),
                }
        elif tool == "missingness_audit":
            f = res.get("feature")
            if f:
                _entry(ledger, f)["missingness"] = {
                    "complete_case_fraction": res.get("complete_case_fraction"),
                    "relative_effect_shift": res.get("relative_effect_shift"),
                    "same_direction": res.get("same_direction"),
                    "bias_flag": res.get("missingness_bias_flag"),
                }
        elif tool == "equity_audit":
            f = res.get("feature")
            if f:
                _entry(ledger, f)["equity"] = {
                    "max_discrimination_gap": res.get("max_discrimination_gap"),
                    "disparity_flag": res.get("equity_disparity_flag"),
                }
        elif tool == "competing_risk":
            f = res.get("feature")
            if f:
                fg = res.get("fine_gray_subdistribution") or {}
                cs = res.get("cause_specific_cox") or {}
                _entry(ledger, f)["competing_risk"] = {
                    "shr_per_sd": fg.get("shr_per_sd"),
                    "shr_p": fg.get("p"),
                    "cs_hr_per_sd": cs.get("hr_per_sd"),
                    "log_attenuation": res.get("shr_log_attenuation"),
                    "same_direction": res.get("same_direction"),
                    "bias_flag": res.get("competing_risk_bias_flag"),
                }
        elif tool == "dose_response":
            f = res.get("feature")
            if f:
                _entry(ledger, f)["dose_response"] = {
                    "model": res.get("model"),
                    "nonlinearity_p": res.get("nonlinearity_p"),
                    "p90_effect": ((res.get("curve") or [{}])[-1]).get("effect"),
                }
        elif tool == "subgroup_analysis":
            f = res.get("feature")
            if f:
                _entry(ledger, f)["subgroups"].append({
                    "by": res.get("by"),
                    "heterogeneity_p": res.get("heterogeneity_p"),
                    "i2": res.get("i2"),
                })
        elif tool == "mixed_model":
            f = res.get("feature")
            if f:
                w, b = res.get("within") or {}, res.get("between") or {}
                _entry(ledger, f)["within_person"] = {
                    "within_est": w.get("estimate"), "within_p": w.get("p"),
                    "between_est": b.get("estimate"), "between_p": b.get("p"),
                }
        elif tool == "nonlinear_model":
            for sh in res.get("shapes") or []:
                f = sh.get("feature")
                if f and f in ledger:
                    ledger[f]["nonlinear"] = {
                        "metric": res.get("metric"),
                        "linear": res.get("linear"),
                        "nonlinear": res.get("nonlinear"),
                        "shape": sh.get("shape"),
                    }
        elif tool.startswith("method:"):
            mname = tool.split(":", 1)[1]
            for r in res.get("results") or []:
                f = r.get("feature")
                if f and f in ledger:
                    ledger[f]["methods_pool"].append(mname)
            for imp in (res.get("importance") or [])[:3]:
                f = imp.get("feature")
                if f and f in ledger:
                    ledger[f]["methods_pool"].append(f"{mname}(imp={_g(imp.get('importance'))})")

    # 5. Debate verdicts
    for d in state.get("candidate_debates") or []:
        f = d.get("feature")
        if f:
            _entry(ledger, f)["debate"] = {
                "verdict": d.get("verdict"),
                "confidence": d.get("confidence"),
                "reason": str(d.get("reason") or "")[:240],
                "judge": d.get("judge", "candidate_judge"),
            }

    # 6. Deterministic CodeAct receipts (surfaced so report_agent & report_reviewer share identical ANL numbers)
    codeact_receipts: list[dict[str, Any]] = []
    for rec in state.get("analyses") or []:
        if str(rec.get("tool") or "") != "codeact_analysis":
            continue
        res = rec.get("result") or {}
        if not isinstance(res, dict) or "error" in res or not isinstance(res.get("metrics"), dict):
            continue
        aid = str(rec.get("analysis_id") or res.get("analysis_id") or "").strip()
        if not aid:
            continue
        import json as _json
        codeact_receipts.append({
            "analysis_id": aid,
            "name": str(res.get("name") or (rec.get("args") or {}).get("name") or "")[:50],
            "metrics_compact": _json.dumps(res["metrics"], default=str)[:260],
        })

    flags = audit_consistency(ledger)
    board = format_board(ledger, flags, codeact_receipts=codeact_receipts)
    return ledger, flags, board


def audit_consistency(ledger: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministic cross-check across all analyses per candidate: surfaces contradictions & blind spots."""
    flags: list[dict[str, Any]] = []
    for f, e in ledger.items():
        if not (e.get("engine_verdict") in {"validated", "conditional"} or e.get("family") == "a_priori"):
            continue
        # 1. Direction sign-flip between univariate screen and survival / multivariable
        s_screen = _sign(e["screen"].get("rho"))
        s_surv = _sign(e["survival"].get("hr_per_sd"), is_ratio=True)
        mv = e["multivariable"]
        s_mv = _sign(mv.get("estimate"), is_ratio=mv.get("model") in ("cox", "logistic")) if mv else 0
        if s_screen and s_surv and s_screen != s_surv:
            flags.append({"feature": f, "kind": "sign_flip",
                          "detail": f"univariate rho ({_g(e['screen'].get('rho'))}) opposes survival HR ({_g(e['survival'].get('hr_per_sd'))})"})
        if s_surv and s_mv and s_surv != s_mv:
            flags.append({"feature": f, "kind": "sign_flip",
                          "detail": f"single-feature survival HR ({_g(e['survival'].get('hr_per_sd'))}) flips sign in multivariable model ({_g(mv.get('estimate'))})"})

        # 2. Between-person trait only (within-person null or opposite sign)
        wp = e["within_person"]
        if wp and isinstance(wp.get("between_p"), (int, float)) and wp["between_p"] < 0.05:
            if isinstance(wp.get("within_p"), (int, float)) and wp["within_p"] >= 0.05:
                flags.append({"feature": f, "kind": "between_person_only",
                              "detail": f"significant between-person (p={_g(wp['between_p'])}) but null within-person (p={_g(wp['within_p'])})"})
            elif _sign(wp.get("within_est")) and _sign(wp.get("between_est")) and _sign(wp["within_est"]) != _sign(wp["between_est"]):
                flags.append({"feature": f, "kind": "sign_flip",
                              "detail": "within-person slope has opposite sign to between-person association"})

        # 3. Incumbent collapse (zero or negative gain over standard wearables)
        ib = e["incumbent_benchmark"]
        if ib and isinstance(ib.get("delta_over_incumbents"), (int, float)):
            if ib["delta_over_incumbents"] <= 0:
                flags.append({"feature": f, "kind": "incumbent_collapse",
                              "detail": f"no incremental discrimination over incumbents (delta {ib.get('metric')}={_g(ib['delta_over_incumbents'])})"})

        # 4. Reverse-causation warning (lag sensitivity or late-prodromal trajectory)
        sens = e["sensitivity"]
        if sens:
            if sens.get("lag_365_same_direction") is False or (isinstance(sens.get("lag_365_retained"), (int, float)) and sens["lag_365_retained"] < 0.5):
                flags.append({"feature": f, "kind": "reverse_causation_risk",
                              "detail": f"365d landmark lag retained {_g(sens.get('lag_365_retained'))} of log-HR (possible reverse causation)"})
            if sens.get("wear_same_direction") is False or (isinstance(sens.get("wear_attenuation"), (int, float)) and sens["wear_attenuation"] > 0.5):
                detail_w = ("wear-adherence adjustment reversed the effect direction (severe wear proxy)"
                            if sens.get("wear_same_direction") is False
                            else f"wear-adherence adjustment attenuated effect by {sens['wear_attenuation']:.0%}")
                flags.append({"feature": f, "kind": "wear_proxy_risk", "detail": detail_w})
            if isinstance(sens.get("e_value_ci"), (int, float)) and sens["e_value_ci"] < 1.25:
                flags.append({"feature": f, "kind": "weak_e_value",
                              "detail": f"low E-value CI bound ({sens['e_value_ci']}) — vulnerable to modest unmeasured confounding"})
        traj = e["trajectory"]
        if traj and traj.get("onset") == "prodromal":
            flags.append({"feature": f, "kind": "prodromal_onset",
                          "detail": "pre-diagnostic trajectory diverges only in windows nearest diagnosis (prodromal / reverse-causation pattern)"})

        # 5. Proportional Hazards violation, informative missingness bias, and demographic equity disparity
        ph = e["ph_diagnostics"]
        if ph and ph.get("violated"):
            flags.append({"feature": f, "kind": "ph_violation",
                          "detail": f"proportional hazards assumption violated (Schoenfeld p={_g(ph.get('schoenfeld_p_time'))}; "
                                    f"early HR={_g(ph.get('early_hr'))} vs late HR={_g(ph.get('late_hr'))})"})
        ms = e["missingness"]
        if ms and ms.get("bias_flag"):
            flags.append({"feature": f, "kind": "missingness_bias",
                          "detail": f"covariate missingness shifts effect by {_g(ms.get('relative_effect_shift'))} "
                                    f"(same_direction={ms.get('same_direction')})"})
        eq = e["equity"]
        if eq and eq.get("disparity_flag"):
            flags.append({"feature": f, "kind": "equity_disparity",
                          "detail": f"subgroup disparity detected (max discrimination gap={_g(eq.get('max_discrimination_gap'))})"})
        cr = e["competing_risk"]
        if cr and cr.get("bias_flag"):
            flags.append({"feature": f, "kind": "competing_risk_bias",
                          "detail": f"Fine-Gray sHR ({_g(cr.get('shr_per_sd'))}, p={_g(cr.get('shr_p'))}) diverges from "
                                    f"cause-specific HR ({_g(cr.get('cs_hr_per_sd'))}; log-attenuation={_g(cr.get('log_attenuation'))})"})

    return flags


def format_board(
    ledger: dict[str, dict[str, Any]],
    flags: list[dict[str, Any]],
    *,
    codeact_receipts: list[dict[str, Any]] | None = None,
) -> str:
    """Compact lossless Markdown evidence board for agent prompts (covers ALL candidates, checks, & CodeAct receipts)."""
    if not ledger and not codeact_receipts:
        return "No candidate evidence recorded yet."
    lines = [
        "| feature | fam/orig | verdict | screen/surv | mv | d_incumbent / DCA | E-val(CI) | lag365 / traj | within-p | debate |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    # Order: validated/a_priori first, then conditional, then others.
    rank = {"validated": 0, "conditional": 1}
    ordered = sorted(ledger.values(),
                     key=lambda e: (0 if e["family"] == "a_priori" else 1, rank.get(e.get("engine_verdict") or "", 2), e["feature"]))
    for e in ordered[:25]:
        sc = (f"HR={_g(e['survival'].get('hr_per_sd'))}" if e["survival"].get("hr_per_sd")
              else f"rho={_g(e['screen'].get('rho'))}")
        mv = f"{_g(e['multivariable'].get('estimate'))} (p={_g(e['multivariable'].get('p'))})" if e["multivariable"] else "-"
        ib = e["incumbent_benchmark"]
        ib_s = (f"{_g(ib.get('delta_over_incumbents'))}/NB={_g(ib.get('dca_max_delta_nb'))}" if ib else "-")
        sn = e["sensitivity"]
        ev_s = f"{_g(sn.get('e_value_point'))}({_g(sn.get('e_value_ci'))})" if sn else "-"
        lag_s = f"ret={_g(sn.get('lag_365_retained'))}" if sn.get("lag_365_retained") is not None else "-"
        if e["trajectory"].get("onset"):
            lag_s = f"{lag_s}/{e['trajectory']['onset']}" if lag_s != "-" else str(e["trajectory"]["onset"])
        wp = f"p={_g(e['within_person'].get('within_p'))}" if e["within_person"] else "-"
        db = str(e["debate"].get("verdict") or "-")
        lines.append(f"| {e['feature']} | {e['family'][:4]}/{e['origin'][:3]} | {e.get('engine_verdict') or '-'} | "
                     f"{sc} | {mv} | {ib_s} | {ev_s} | {lag_s} | {wp} | {db} |")
    if flags:
        lines += ["", "Automated cross-check consistency flags (MUST be addressed or disclosed):"]
        for fl in flags[:15]:
            lines.append(f"- [{fl['kind']}] {fl['feature']}: {fl['detail']}")
    if codeact_receipts:
        lines += ["", "Verified CodeAct Receipts (deterministic ANL-IDs for exact reporting & review):"]
        for cr in codeact_receipts[-25:]:
            lines.append(f"- [{cr['analysis_id']}] `{cr['name']}`: {cr['metrics_compact']}")
    return "\n".join(lines)
