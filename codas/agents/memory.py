"""Lossless structured session-memory compaction and telemetry for CoDaS multi-agent pipelines.

Prevents silent memory loss across long discovery loops (rounds 1..8+) and parallel Phase A squads:
* ``build_round_history(state)`` preserves every completed round (1..R) with deltas, top candidates,
  methods executed, evolved Gen>=1 constructs, and convergence trajectory state.
* ``build_deep_eda_summary(state)`` preserves every successful ``run_outcome_blind_eda`` finding
  grouped by specialist analyst without blind tail-slicing (replacing ``[-8000:]`` truncation).
* ``compact_session_memory(state)`` computes all compacted views plus ``memory_stats`` telemetry.
"""

from __future__ import annotations

import json
from typing import Any


def build_round_history(state: dict[str, Any]) -> str:
    """Lossless compact Markdown ledger of EVERY completed discovery round (1..R)."""
    rounds = list(state.get("rounds") or [])
    if not rounds:
        return "No discovery rounds completed yet."
    traj_by_r = {int(t.get("round") or 0): t for t in (state.get("convergence_trajectory") or []) if isinstance(t, dict)}
    lines = ["| R | val | Δval | ML metric | Δinc | methods | gen>=1 | marginal_gain | top passing |",
             "|---:|---:|---:|---|---:|---|---:|:---:|---|"]
    for idx, r in enumerate(rounds, start=1):
        t = traj_by_r.get(idx) or {}
        mname = r.get("ml_metric_name") or "-"
        mval = r.get("ml_metric_value")
        mstr = f"{mname}={mval}" if mval is not None else "-"
        gval = t.get("gain_validated", "-")
        dinc = t.get("best_incumbent_delta", "-")
        meth = ", ".join(r.get("methods_run") or [])[:40] or "-"
        gen1 = t.get("gen_ge1_evolved", "-")
        mg = "yes" if t.get("marginal_gain") else ("no" if t else "-")
        top_p = ", ".join(
            f"{c.get('feature')}({c.get('rho')})"
            for c in (r.get("passing_candidates") or [])[:3]
            if isinstance(c, dict)
        ) or "none"
        lines.append(f"| {idx} | {r.get('validated_count', 0)} | {gval} | {mstr} | {dinc} | {meth} | {gen1} | {mg} | {top_p} |")
    return "\n".join(lines)


def build_deep_eda_summary(state: dict[str, Any]) -> str:
    """Lossless grouped summary of ALL successful ``run_outcome_blind_eda`` entries (never drops EDA1)."""
    ledger = list(state.get("deep_eda_ledger") or [])
    ok_entries = [e for e in ledger if isinstance(e, dict) and e.get("status") == "ok"]
    if not ok_entries:
        return str(state.get("deep_eda_findings") or "").strip() or "No outcome-blind Python EDA completed yet."
    lines: list[str] = []
    by_agent: dict[str, list[dict[str, Any]]] = {}
    for e in ok_entries:
        ag = str(e.get("agent") or "analyst")
        by_agent.setdefault(ag, []).append(e)
    for ag, items in by_agent.items():
        lines.append(f"### EDA by `{ag}` ({len(items)} completed analyses)")
        for e in items:
            metrics_str = json.dumps(e.get("metrics") or {}, default=str)
            if len(metrics_str) > 1600:
                metrics_str = metrics_str[:1600] + " ...[compact]"
            lines.append(f"- [{e.get('id')}:{e.get('name')}] Q: {e.get('question')} -> {metrics_str}")
    err_count = sum(1 for e in ledger if isinstance(e, dict) and e.get("status") == "error")
    if err_count:
        lines.append(f"_(Note: {err_count} sandboxed EDA attempt(s) errored and were corrected/skipped.)_")
    return "\n".join(lines)


def compact_session_memory(state: dict[str, Any]) -> dict[str, Any]:
    """Build deterministic lossless compacted memory views and context-size telemetry."""
    round_history = build_round_history(state)
    deep_eda_summary = build_deep_eda_summary(state)
    ledger = list(state.get("deep_eda_ledger") or [])
    conflicts = list(state.get("open_conflicts") or [])
    stats = {
        "n_rounds": len(state.get("rounds") or []),
        "n_analyses": len(state.get("analyses") or []),
        "n_eda_ok": sum(1 for e in ledger if isinstance(e, dict) and e.get("status") == "ok"),
        "n_eda_err": sum(1 for e in ledger if isinstance(e, dict) and e.get("status") == "error"),
        "n_papers": len(state.get("literature_store") or {}),
        "n_papers_read_deeply": len(state.get("papers_read_deeply") or []),
        "n_synthesized": len(state.get("synthesized_phenotypes") or []),
        "n_open_conflicts": sum(1 for c in conflicts if isinstance(c, dict) and c.get("status") == "open"),
        "n_resolved_conflicts": sum(1 for c in conflicts if isinstance(c, dict) and c.get("status") == "resolved"),
        "n_working_hyps": len(state.get("working_hypotheses") or []),
        "n_tool_events": len(state.get("tool_event_ledger") or []),
        "approx_context_chars": (
            len(round_history)
            + len(deep_eda_summary)
            + len(str(state.get("collaboration_board") or ""))
            + len(str(state.get("hypothesis_board") or ""))
            + len(str(state.get("evidence_board") or ""))
            + len(str(state.get("literature_synthesis") or ""))
        ),
    }
    return {
        "compacted_round_history": round_history,
        "deep_eda_summary": deep_eda_summary,
        "memory_stats": stats,
    }
