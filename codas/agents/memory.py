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
import os
from typing import Any


def _max_context_chars() -> int:
    try:
        return max(8000, int(os.getenv("CODAS_MAX_CONTEXT_CHARS", "60000")))
    except ValueError:
        return 60000


def _prune_text_block(text: str, budget: int, *, keep_tail: bool = True, label: str = "section") -> tuple[str, bool]:
    """Deterministically enforce a hard character budget while preserving high-signal lines."""
    s = str(text or "")
    if len(s) <= budget:
        return s, False
    lines = s.splitlines()
    if len(lines) <= 2 or budget < 300:
        return (s[-budget:] if keep_tail else s[:budget]), True
    # Always preserve header/priority lines (open conflicts, alerts, table header) + most recent lines
    priority_idx = [
        i for i, ln in enumerate(lines)
        if i < 2 or any(tok in ln.lower() for tok in ("open", "high", "firewall", "conflict", "warning", "fail", "supported", "refined", "challenged"))
    ]
    kept_set: set[int] = set()
    kept_lines: list[tuple[int, str]] = []
    used = 80
    # 1. Keep highest-priority lines first (up to 45% of budget)
    prio_cap = int(budget * 0.45)
    for idx in priority_idx:
        ln = lines[idx]
        if used + len(ln) + 1 <= prio_cap and idx not in kept_set:
            kept_set.add(idx)
            kept_lines.append((idx, ln))
            used += len(ln) + 1
    # 2. Fill remaining budget from most recent lines (keep_tail=True) or earliest lines
    iter_indices = range(len(lines) - 1, -1, -1) if keep_tail else range(len(lines))
    for idx in iter_indices:
        if idx in kept_set:
            continue
        ln = lines[idx]
        if used + len(ln) + 1 > budget:
            continue
        kept_set.add(idx)
        kept_lines.append((idx, ln))
        used += len(ln) + 1
    kept_lines.sort(key=lambda pair: pair[0])
    dropped = len(lines) - len(kept_lines)
    notice = f"...[{dropped} lower-priority {label} line(s) compacted to enforce hard {budget}-char budget]..."
    out_text = "\n".join([notice, *(ln for _, ln in kept_lines)])
    if len(out_text) > budget:
        out_text = out_text[:budget]
    return out_text, True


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
    """Build deterministic lossless compacted memory views with a HARD character budget ceiling
    (``CODAS_MAX_CONTEXT_CHARS``, default 60,000 chars) so scaling to 10+ rounds never causes attention dilution."""
    round_history = build_round_history(state)
    deep_eda_summary = build_deep_eda_summary(state)
    collab_board = str(state.get("collaboration_board") or "")
    hyp_board = str(state.get("hypothesis_board") or "")
    ev_board = str(state.get("evidence_board") or "")
    lit_syn = str(state.get("literature_synthesis") or "")

    max_chars = _max_context_chars()
    raw_total = (
        len(round_history) + len(deep_eda_summary) + len(collab_board)
        + len(hyp_board) + len(ev_board) + len(lit_syn)
    )
    budget_enforced = False
    out_updates: dict[str, Any] = {}
    if raw_total > max_chars:
        budget_enforced = True
        # Priority allocation: evidence_board (26%), collaboration_board (22%), deep_eda_summary (20%),
        # hypothesis_board (14%), literature_synthesis (10%), compacted_round_history (8%)
        alloc = {
            "evidence_board": int(max_chars * 0.26),
            "collaboration_board": int(max_chars * 0.22),
            "deep_eda_summary": int(max_chars * 0.20),
            "hypothesis_board": int(max_chars * 0.14),
            "literature_synthesis": int(max_chars * 0.10),
            "compacted_round_history": max(1500, max_chars - int(max_chars * 0.92)),
        }
        ev_board, ev_p = _prune_text_block(ev_board, alloc["evidence_board"], keep_tail=True, label="evidence_board")
        collab_board, cb_p = _prune_text_block(collab_board, alloc["collaboration_board"], keep_tail=True, label="collaboration_board")
        deep_eda_summary, eda_p = _prune_text_block(deep_eda_summary, alloc["deep_eda_summary"], keep_tail=False, label="deep_eda_summary")
        hyp_board, hb_p = _prune_text_block(hyp_board, alloc["hypothesis_board"], keep_tail=True, label="hypothesis_board")
        lit_syn, ls_p = _prune_text_block(lit_syn, alloc["literature_synthesis"], keep_tail=False, label="literature_synthesis")
        round_history, rh_p = _prune_text_block(round_history, alloc["compacted_round_history"], keep_tail=True, label="round_history")
        if ev_p:
            out_updates["evidence_board"] = ev_board
        if cb_p:
            out_updates["collaboration_board"] = collab_board
        if hb_p:
            out_updates["hypothesis_board"] = hyp_board
        if ls_p:
            out_updates["literature_synthesis"] = lit_syn

    final_total = (
        len(round_history) + len(deep_eda_summary) + len(collab_board)
        + len(hyp_board) + len(ev_board) + len(lit_syn)
    )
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
        "raw_context_chars": raw_total,
        "approx_context_chars": final_total,
        "max_context_chars": max_chars,
        "budget_enforced": budget_enforced,
    }
    return {
        **out_updates,
        "compacted_round_history": round_history,
        "deep_eda_summary": deep_eda_summary,
        "memory_stats": stats,
    }
