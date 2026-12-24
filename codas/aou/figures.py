"""Deterministic, aggregate-only diagnostic figures for CoDaS discovery reports.

Generates publication-style diagnostic figures strictly from masked aggregate engine outputs
(``evidence_ledger``, ``analyses``, ``confirmation``) — never touching participant-level rows or unmasked
counts 1-20 — and writes a ``<stem>_figures_audit.json`` sidecar recording every plotted figure's provenance.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from codas.aou.privacy import mask_small_counts_in_text


def _has_matplotlib() -> bool:
    try:
        import matplotlib  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def generate_figures(state: dict[str, Any], out_dir: Path, stem: str) -> dict[str, str]:
    """Generate diagnostic PNG figures + provenance sidecar from aggregate state. Never fails a run."""
    if not _has_matplotlib():
        return {}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    audit_entries: list[dict[str, Any]] = []

    ledger = state.get("evidence_ledger") or {}
    analyses = state.get("analyses") or []

    # 1. Forest & sensitivity summary plot (from evidence_ledger / survival / sensitivity analyses)
    forest_rows: list[dict[str, Any]] = []
    for feat, entry in ledger.items():
        if entry.get("engine_verdict") not in {"validated", "conditional"} and entry.get("family") != "a_priori":
            continue
        surv = entry.get("survival") or {}
        if isinstance(surv.get("hr_per_sd"), (int, float)) and isinstance(surv.get("ci95"), list) and len(surv["ci95"]) == 2:
            lo, hi = surv["ci95"]
            if all(isinstance(v, (int, float)) and math.isfinite(v) for v in (surv["hr_per_sd"], lo, hi)):
                forest_rows.append({
                    "feature": feat, "measure": "HR/SD", "est": float(surv["hr_per_sd"]),
                    "lo": float(lo), "hi": float(hi), "null": 1.0,
                    "e_value": (entry.get("sensitivity") or {}).get("e_value_point"),
                })
        elif isinstance((entry.get("sensitivity") or {}).get("base_hr"), (int, float)):
            bh = float(entry["sensitivity"]["base_hr"])
            bci = entry["sensitivity"].get("base_ci95") or [bh, bh]
            if math.isfinite(bh):
                forest_rows.append({
                    "feature": feat, "measure": "HR/SD", "est": bh,
                    "lo": float(bci[0]) if len(bci) == 2 else bh,
                    "hi": float(bci[1]) if len(bci) == 2 else bh, "null": 1.0,
                    "e_value": (entry.get("sensitivity") or {}).get("e_value_point"),
                })
        elif isinstance((entry.get("screen") or {}).get("rho"), (int, float)):
            r = float(entry["screen"]["rho"])
            if math.isfinite(r):
                forest_rows.append({
                    "feature": feat, "measure": "rho", "est": r,
                    "lo": r, "hi": r, "null": 0.0,
                    "e_value": (entry.get("sensitivity") or {}).get("e_value_point"),
                })
    if not forest_rows:
        for h in ((state.get("confirmation") or {}).get("hypotheses") or []):
            hr = h.get("hr_per_sd")
            ci = h.get("ci95")
            if isinstance(hr, (int, float)) and math.isfinite(hr) and isinstance(ci, list) and len(ci) == 2:
                forest_rows.append({
                    "feature": str(h.get("feature") or ""), "measure": "HR/SD", "est": float(hr),
                    "lo": float(ci[0]), "hi": float(ci[1]), "null": 1.0,
                    "e_value": h.get("e_value"),
                })

    if forest_rows:
        forest_rows = forest_rows[:12]
        same_measure = forest_rows[0]["measure"]
        forest_rows = [r for r in forest_rows if r["measure"] == same_measure]
        try:
            fig, ax = plt.subplots(figsize=(7.5, max(3.0, 0.45 * len(forest_rows) + 1.4)), dpi=150)
            y_pos = list(range(len(forest_rows)))[::-1]
            for yp, r in zip(y_pos, forest_rows):
                ax.errorbar(r["est"], yp, xerr=[[max(0.0, r["est"] - r["lo"])], [max(0.0, r["hi"] - r["est"])]],
                            fmt="o", color="#1f5a96", ecolor="#1f5a96", capsize=3, lw=1.6)
                ev = r.get("e_value")
                if isinstance(ev, (int, float)) and math.isfinite(ev):
                    ax.annotate(f"E={ev:.2f}", (r["hi"], yp), xytext=(6, 0), textcoords="offset points",
                                va="center", fontsize=8, color="#444444")
            ax.axvline(forest_rows[0]["null"], color="#999999", linestyle="--", lw=1.0)
            ax.set_yticks(y_pos)
            ax.set_yticklabels([r["feature"][:34] for r in forest_rows], fontsize=8.5)
            ax.set_xlabel(f"Adjusted effect ({same_measure}, 95% CI)")
            ax.set_title(mask_small_counts_in_text(f"Candidate Effects & Sensitivity — {stem}"))
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            fig.tight_layout()
            path = out / f"{stem}_fig_effects.png"
            fig.savefig(path)
            plt.close(fig)
            files["fig_effects"] = str(path)
            audit_entries.append({"file": path.name, "kind": "effects_forest", "plotted_feature_count": len(forest_rows),
                                  "measure": same_measure, "source": "evidence_ledger"})
        except Exception:  # noqa: BLE001
            plt.close("all")

    # 2. Decision Curve Analysis (from the strongest incumbent_benchmark with DCA points)
    dca_rec = next(
        (rec.get("result") for rec in reversed(analyses)
         if rec.get("tool") == "incumbent_benchmark"
         and isinstance((rec.get("result") or {}).get("decision_curve", {}).get("points"), list)
         and len(rec["result"]["decision_curve"]["points"]) >= 3),
        None,
    )
    if dca_rec is not None:
        pts = dca_rec["decision_curve"]["points"]
        try:
            th = [p["threshold"] for p in pts]
            nb1 = [p["nb_incumbents"] for p in pts]
            nb2 = [p["nb_with_candidate"] for p in pts]
            prev = float(dca_rec["decision_curve"].get("prevalence") or 0.0)
            nb_all = [prev - (1.0 - prev) * (t / (1.0 - t)) for t in th]
            fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=150)
            ax.plot(th, nb2, marker="o", lw=2.0, color="#0f766e", label=f"M2: + {dca_rec.get('feature', 'candidate')}")
            ax.plot(th, nb1, marker="s", lw=1.6, color="#64748b", linestyle="--", label="M1: Clinical + Incumbents")
            ax.plot(th, nb_all, lw=1.1, color="#cbd5e1", linestyle=":", label="Treat All")
            ax.axhline(0.0, lw=1.0, color="#94a3b8", linestyle="-.", label="Treat None")
            ax.set_xlabel("Decision risk threshold probability")
            ax.set_ylabel("Net Benefit")
            ax.set_title(mask_small_counts_in_text(f"Decision Curve Analysis — {dca_rec.get('feature', stem)}"))
            ax.legend(frameon=False, fontsize=8.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            fig.tight_layout()
            path = out / f"{stem}_fig_dca.png"
            fig.savefig(path)
            plt.close(fig)
            files["fig_dca"] = str(path)
            audit_entries.append({"file": path.name, "kind": "decision_curve", "feature": dca_rec.get("feature"),
                                  "threshold_grid_size": len(pts), "source": "incumbent_benchmark"})
        except Exception:  # noqa: BLE001
            plt.close("all")

    if audit_entries:
        pass  # continue to additional mandatory TRIPOD+AI / STROBE figures below

    # 3. Restricted Cubic Spline Dose-Response Curve (with 95% CI ribbon)
    dr_rec = next(
        (rec.get("result") for rec in reversed(analyses)
         if rec.get("tool") == "dose_response"
         and isinstance((rec.get("result") or {}).get("curve"), list)
         and len(rec["result"]["curve"]) >= 4),
        None,
    )
    if dr_rec is not None:
        curve = [pt for pt in dr_rec["curve"]
                 if isinstance(pt.get("value", pt.get("x")), (int, float)) and isinstance(pt.get("effect"), (int, float))]
        if len(curve) >= 4:
            try:
                xs = [float(p.get("value", p.get("x"))) for p in curve]
                ys = [float(p["effect"]) for p in curve]
                lo = [float((p.get("ci95") or [p["effect"], p["effect"]])[0]) for p in curve]
                hi = [float((p.get("ci95") or [p["effect"], p["effect"]])[1]) for p in curve]
                fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=150)
                ax.plot(xs, ys, marker="o", lw=2.0, color="#1d4ed8")
                ax.fill_between(xs, lo, hi, color="#93c5fd", alpha=0.35, label="95% CI")
                null_v = 1.0 if dr_rec.get("model") in ("cox", "logistic") else 0.0
                ax.axhline(null_v, color="#94a3b8", linestyle="--", lw=1.0)
                ax.set_xlabel(str(dr_rec.get("feature") or "Exposure"))
                ax.set_ylabel(str(dr_rec.get("measure") or "Effect vs median"))
                nlp = dr_rec.get("nonlinearity_p")
                nl_s = f" (non-linearity p={nlp:.3g})" if isinstance(nlp, (int, float)) and math.isfinite(nlp) else ""
                ax.set_title(mask_small_counts_in_text(f"Dose-Response Spline — {dr_rec.get('feature', stem)}{nl_s}"))
                ax.legend(frameon=False, fontsize=8.5)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                fig.tight_layout()
                path = out / f"{stem}_fig_dose_response.png"
                fig.savefig(path)
                plt.close(fig)
                files["fig_dose_response"] = str(path)
                audit_entries.append({"file": path.name, "kind": "dose_response_spline",
                                      "feature": dr_rec.get("feature"), "spline_grid_points": len(curve),
                                      "source": "dose_response"})
            except Exception:  # noqa: BLE001
                plt.close("all")

    # 4. Out-of-Fold Calibration Plot (from incumbent_benchmark calibration bins)
    cal_rec = next(
        (rec.get("result") for rec in reversed(analyses)
         if rec.get("tool") == "incumbent_benchmark"
         and isinstance(((rec.get("result") or {}).get("calibration") or {}).get("with_candidate", {}).get("bins"), list)
         and len(rec["result"]["calibration"]["with_candidate"]["bins"]) >= 3),
        None,
    )
    if cal_rec is not None:
        cal_m2 = cal_rec["calibration"]["with_candidate"]
        cal_m1 = cal_rec["calibration"].get("incumbents") or {}
        bins2 = cal_m2["bins"]
        bins1 = cal_m1.get("bins") or []
        try:
            fig, ax = plt.subplots(figsize=(5.6, 5.2), dpi=150)
            p2 = [b["predicted"] for b in bins2]
            o2 = [b["observed"] for b in bins2]
            lim = max(max(p2 + o2, default=0.2) * 1.12, 0.05)
            ax.plot([0, lim], [0, lim], color="#94a3b8", linestyle="--", lw=1.1, label="Perfect calibration")
            if len(bins1) >= 3:
                ax.plot([b["predicted"] for b in bins1], [b["observed"] for b in bins1],
                        marker="s", lw=1.4, color="#64748b", linestyle=":", label=f"M1 Incumbents (Brier={cal_m1.get('brier')})")
            ax.plot(p2, o2, marker="o", lw=2.0, color="#0f766e",
                    label=f"M2 +Candidate (Brier={cal_m2.get('brier')}, slope={cal_m2.get('slope')})")
            ax.set_xlim(0, lim)
            ax.set_ylim(0, lim)
            ax.set_xlabel("Predicted event probability (out-of-fold)")
            ax.set_ylabel("Observed event rate")
            ax.set_title(mask_small_counts_in_text(f"Calibration Plot — {cal_rec.get('feature', stem)}"))
            ax.legend(frameon=False, fontsize=8)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            fig.tight_layout()
            path = out / f"{stem}_fig_calibration.png"
            fig.savefig(path)
            plt.close(fig)
            files["fig_calibration"] = str(path)
            audit_entries.append({"file": path.name, "kind": "calibration_curve",
                                  "feature": cal_rec.get("feature"), "calibration_bin_count": len(bins2),
                                  "source": "incumbent_benchmark"})
        except Exception:  # noqa: BLE001
            plt.close("all")

    if audit_entries:
        audit_path = out / f"{stem}_figures_audit.json"
        audit_path.write_text(json.dumps({"figures": audit_entries, "aggregate_only": True}, indent=2),
                              encoding="utf-8")
        files["figures_audit"] = str(audit_path)
    return files


def write_tripod_strobe_checklist(state: dict[str, Any], out_dir: Path, stem: str) -> str:
    """Deterministic TRIPOD+AI / STROBE publication compliance checklist mapped to actual run artifacts."""
    analyses = state.get("analyses") or []
    tools_run = {str(a.get("tool") or "") for a in analyses if isinstance(a.get("result"), dict) and "error" not in a["result"]}
    va = state.get("verification_audit") or {}
    epi = va.get("epistemic_classification") or {}
    conf = state.get("confirmation") or {}
    rows = [
        ("Study design & cohort Table 1", bool(state.get("cohort_table") or (state.get("fact_sheet") or {}).get("rows")),
         f"N={(state.get('fact_sheet') or {}).get('rows', 'n/a')}"),
        ("Outcome-blind pre-registration", bool(state.get("a_priori_hypotheses")),
         f"{len(state.get('a_priori_hypotheses') or [])} pre-registered"),
        ("Living hypothesis belief updates", bool(state.get("working_hypotheses")),
         f"{len(state.get('working_hypotheses') or [])} tracked"),
        ("Confounder adjustment & missingness audit", "missingness_audit" in tools_run or bool(state.get("confounder_columns")),
         f"confounders={len(state.get('confounder_columns') or [])}, missingness_audit={'yes' if 'missingness_audit' in tools_run else 'no'}"),
        ("3-tier incumbent benchmark, calibration & DCA", "incumbent_benchmark" in tools_run,
         "incumbent_benchmark run" if "incumbent_benchmark" in tools_run else "not run"),
        ("Non-linear dose-response spline", "dose_response" in tools_run,
         "dose_response run" if "dose_response" in tools_run else "not run"),
        ("Proportional hazards (Schoenfeld) diagnostics", "ph_diagnostics" in tools_run,
         "ph_diagnostics run" if "ph_diagnostics" in tools_run else "not run / non-survival"),
        ("Sensitivity battery (E-value, landmark lag, wear)", "sensitivity_battery" in tools_run,
         "sensitivity_battery run" if "sensitivity_battery" in tools_run else "not run"),
        ("Demographic equity & calibration fairness audit", "equity_audit" in tools_run,
         "equity_audit run" if "equity_audit" in tools_run else "not run"),
        ("Neutral adversarial adjudication & conflicts", bool(state.get("candidate_debates")),
         f"{len(state.get('candidate_debates') or [])} debates, {len(state.get('open_conflicts') or [])} conflicts logged"),
        ("Sealed holdout confirmation (LORD++ FDR)", bool(conf.get("hypotheses")),
         f"{conf.get('replicated', 0)}/{conf.get('tested', 0)} replicated" if conf else "holdout unopened"),
        ("Tier-1 deterministic numeric & citation audit", bool(va.get("passed")),
         f"score={va.get('score_pct', 'n/a')}%, ungrounded={len(va.get('ungrounded') or [])}, unverified_cites={len(va.get('unverified_citations') or [])}"),
        ("Tier-2 citation-topic alignment check", int(epi.get("tier2_citation_alignment_issues") or 0) == 0,
         f"{epi.get('tier2_citation_alignment_issues', 0)} alignment warning(s)"),
        ("Tier-3 non-verifiable observational boundaries", bool(epi.get("tier3_non_verifiable_boundaries_acknowledged")),
         "acknowledged" if epi.get("tier3_non_verifiable_boundaries_acknowledged") else "missing"),
    ]
    lines = [
        f"# TRIPOD+AI & STROBE Compliance Checklist — {stem}",
        "",
        "| Requirement | Status | Evidence in Run |",
        "|---|---|---|",
        *(f"| {name} | {'PASS' if ok else 'GAP'} | {detail} |" for name, ok, detail in rows),
        "",
    ]
    path = Path(out_dir) / f"{stem}_tripod_strobe_checklist.md"
    path.write_text(mask_small_counts_in_text("\n".join(lines)), encoding="utf-8")
    return str(path)
