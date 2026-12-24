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
        elif isinstance((entry.get("screen") or {}).get("rho"), (int, float)):
            r = float(entry["screen"]["rho"])
            if math.isfinite(r):
                forest_rows.append({
                    "feature": feat, "measure": "rho", "est": r,
                    "lo": r, "hi": r, "null": 0.0,
                    "e_value": (entry.get("sensitivity") or {}).get("e_value_point"),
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
            audit_entries.append({"file": path.name, "kind": "effects_forest", "n_features": len(forest_rows),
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
                                  "n_thresholds": len(pts), "source": "incumbent_benchmark"})
        except Exception:  # noqa: BLE001
            plt.close("all")

    if audit_entries:
        audit_path = out / f"{stem}_figures_audit.json"
        audit_path.write_text(json.dumps({"figures": audit_entries, "aggregate_only": True}, indent=2),
                              encoding="utf-8")
        files["figures_audit"] = str(audit_path)
    return files
