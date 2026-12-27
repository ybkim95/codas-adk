"""Small Google ADK runtime boundary for product-facing agent turns.

A turn runs an agent over one session and returns its text plus a per-event trace. The session is the
shared memory: passing ``state`` seeds it (e.g. the dataset path), and passing a persistent
``session_service`` lets a later turn resume the SAME session with all prior state and events intact —
which is how the optional human-feedback re-entry continues a finished discovery instead of restarting
it. With no ``session_service`` the turn is stateless (a fresh in-memory session per call).
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass, field
from typing import Any

from google.adk.agents import BaseAgent
from google.adk.runners import Runner
from google.adk.sessions import BaseSessionService, InMemorySessionService
from google.genai import types

LOGGER = logging.getLogger("codas.agents")


def save_checkpoint(state: dict[str, Any], path: str | Any) -> str:
    """Atomically persist JSON-safe session state so multi-hour discovery runs can resume cleanly."""
    import json
    from pathlib import Path
    from codas.aou.privacy import aou_mode, mask_small_counts, sanitize_shared_state

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    snap = dict(state or {})
    if aou_mode():
        sanitize_shared_state(snap)
        snap = mask_small_counts(snap)

    def _default(obj: Any) -> Any:
        if hasattr(obj, "item"):
            try:
                return obj.item()
            except Exception:
                pass
        return str(obj)

    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(snap, default=_default, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, target)
    return str(target)


def load_checkpoint(path: str | Any) -> dict[str, Any]:
    """Load a previously persisted JSON session-state checkpoint."""
    import json
    from pathlib import Path

    p = Path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}

# Optional wall-clock ceiling for one pipeline run (0 = disabled). Set below the platform request
# timeout to fail gracefully (a clean 504) instead of being hard-killed mid-run.
AGENT_TIMEOUT_SECONDS = float(os.getenv("CODAS_AGENT_TIMEOUT_SECONDS", "0") or 0)


@dataclass
class AdkAgentResult:
    text: str
    events: list[dict[str, Any]] = field(default_factory=list)


def new_session_service() -> BaseSessionService:
    """A process-persistent session store so sessions survive across requests (feedback re-entry).

    Default is in-memory (single instance). In multi-instance production, in-memory sessions live on
    only one instance, so ``/v1/agent/feedback`` would miss a session served by another instance — set
    ``CODAS_SESSION_BACKEND=vertex`` for the managed, cross-instance Vertex AI store. Any construction
    failure falls back to in-memory with a warning, so a misconfiguration degrades rather than crashes.
    """
    backend = os.getenv("CODAS_SESSION_BACKEND", "memory").strip().lower()
    if backend == "vertex":
        project = os.getenv("GOOGLE_CLOUD_PROJECT")
        if not project:
            LOGGER.warning("CODAS_SESSION_BACKEND=vertex but GOOGLE_CLOUD_PROJECT is unset; "
                           "using in-memory sessions.")
        else:
            try:
                from google.adk.sessions import VertexAiSessionService

                return VertexAiSessionService(
                    project=project, location=os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1"))
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("Vertex session backend unavailable (%s); using in-memory sessions.", exc)
    return InMemorySessionService()


def _event_text(event: Any) -> str:
    content = getattr(event, "content", None)
    parts = getattr(content, "parts", None) or []
    return "\n".join(str(getattr(part, "text", "") or "").strip() for part in parts if getattr(part, "text", None)).strip()


def _event_summary(event: Any) -> dict[str, Any]:
    usage = getattr(event, "usage_metadata", None)
    return {
        "author": getattr(event, "author", None),
        "model_version": getattr(event, "model_version", None),
        "has_text": bool(_event_text(event)),
        "finish_reason": str(getattr(event, "finish_reason", "") or ""),
        "token_count": getattr(usage, "total_token_count", None) if usage else None,
    }


async def _ensure_session(
    session_service: BaseSessionService,
    *,
    app_name: str,
    user_id: str,
    session_id: str,
    state: dict[str, Any] | None,
) -> None:
    """Create the session if it does not already exist; otherwise leave it (and its memory) intact."""
    existing = await session_service.get_session(app_name=app_name, user_id=user_id, session_id=session_id)
    if existing is None:
        await session_service.create_session(
            app_name=app_name, user_id=user_id, session_id=session_id, state=state or {}
        )


async def _run_adk_agent_text_async(
    agent: BaseAgent,
    prompt: str,
    *,
    app_name: str,
    user_id: str,
    session_id: str,
    state: dict[str, Any] | None = None,
    session_service: BaseSessionService | None = None,
) -> AdkAgentResult:
    service = session_service or InMemorySessionService()
    await _ensure_session(service, app_name=app_name, user_id=user_id, session_id=session_id, state=state)
    runner = Runner(app_name=app_name, agent=agent, session_service=service)
    message = types.Content(role="user", parts=[types.Part(text=prompt)])
    events: list[dict[str, Any]] = []
    text_parts: list[str] = []
    async for event in runner.run_async(user_id=user_id, session_id=session_id, new_message=message):
        text = _event_text(event)
        if text:
            text_parts.append(text)
        events.append(_event_summary(event))
    return AdkAgentResult(text="\n\n".join(text_parts).strip(), events=events)


def run_adk_agent_text(
    agent: BaseAgent,
    prompt: str,
    *,
    app_name: str,
    user_id: str,
    session_id: str,
    state: dict[str, Any] | None = None,
    session_service: BaseSessionService | None = None,
) -> AdkAgentResult:
    """Run ``agent`` for one turn over ``session_id`` and return its text plus an event trace.

    ``state`` seeds a new session's shared memory (ignored if the session already exists). Pass a
    persistent ``session_service`` to resume an existing session — its prior state and events carry
    over, which is how human-feedback re-entry continues a discovery rather than restarting it.
    """
    coro = _run_adk_agent_text_async(
        agent,
        prompt,
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        state=state,
        session_service=session_service,
    )
    if AGENT_TIMEOUT_SECONDS > 0:
        coro = asyncio.wait_for(coro, timeout=AGENT_TIMEOUT_SECONDS)
    return asyncio.run(coro)
