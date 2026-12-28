"""The Gemini models CoDaS runs on: four tiers, how each falls back, how hard each thinks, Flex support,
and list prices.

One table for every caller (the agent graph, the literature search, the notebook's model probe and the
execution report), so retiring or adding a model is a change in one place.

* ``frontier``: highest-leverage scientific judgment (a-priori hypothesis design, independent hypothesis
  review, adversarial critique, final report review) — ``gemini-4-carbon`` by default.
* ``reasoning``: substantive analytical reasoning, defence, gap finding, deep research, strategy and
  report drafting/revision — ``gemini-4-neon`` by default.
* ``fast``: repeated discovery-loop interpretation and search-grounded context — ``gemini-helium`` by
  default (direct successor to ``gemini-4-hydrogen`` with ~40% fewer output tokens).
* ``lite``: low-risk bookkeeping and schema turns — ``gemini-4-hydrogen`` by default.

Each tier's candidates are listed newest first; the notebook's probe takes the first one that answers in
the workspace project and sets the tier's environment variable. Without a probe the first candidate is used.
CODAS_GEMINI_MODEL forces one model for every tier. Model IDs and prices are from the Vertex AI / Gemini
API pricing pages (Dec 2026); ``gemini-3.1-pro-preview`` and older are superseded and are not candidates.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import os
from typing import Any

TIERS = ("frontier", "reasoning", "fast", "lite")
CANDIDATES: dict[str, tuple[str, ...]] = {
    "frontier": ("gemini-4-carbon", "gemini-4-neon", "gemini-helium"),
    "reasoning": ("gemini-4-neon", "gemini-4-carbon", "gemini-helium"),
    "fast": ("gemini-helium", "gemini-4-hydrogen", "gemini-4-neon"),
    "lite": ("gemini-4-hydrogen", "gemini-helium"),
}
# Strict Gemini-4-only policy: ONLY Gemini 4 generation models are allowed to execute.
GEMINI_4_ALLOWED_PREFIXES: tuple[str, ...] = ("gemini-4-", "gemini-helium")


def is_gemini_4_family(model_id: str | None) -> bool:
    """True iff ``model_id`` belongs to the Gemini 4 generation (``gemini-4-*`` or ``gemini-helium``)."""
    name = str(model_id or "").strip().split("/")[-1].lower()
    return any(name == p or name.startswith(p) for p in GEMINI_4_ALLOWED_PREFIXES)


def assert_gemini_4_only(model_id: str | None) -> str:
    """Fail-closed runtime guard forbidding any pre-Gemini-4 model execution."""
    name = str(model_id or "").strip()
    if not is_gemini_4_family(name):
        raise ValueError(
            f"GEMINI-4-ONLY POLICY VIOLATION: model {name!r} is below Gemini 4 and strictly forbidden. "
            "Use Gemini 4 family models only (gemini-4-carbon, gemini-4-neon, gemini-helium, gemini-4-hydrogen)."
        )
    return name
ENV = {
    "frontier": "CODAS_GEMINI_FRONTIER_MODEL",
    "reasoning": "CODAS_GEMINI_REASONING_MODEL",
    "fast": "CODAS_GEMINI_FAST_MODEL",
    "lite": "CODAS_GEMINI_LITE_MODEL",
}
# Superseded or alias model names and their canonical successors: a setting that still names one runs on
# the successor instead of surfacing a 404.
SUPERSEDED = {
    "gemini-4-helium": "gemini-helium",
    "gemini-3.1-pro-preview": "gemini-4-neon", "gemini-3.1-pro-preview-customtools": "gemini-4-neon",
    "gemini-3-pro-preview": "gemini-4-neon", "gemini-2.5-pro": "gemini-4-neon",
    "gemini-3-flash-preview": "gemini-helium", "gemini-2.5-flash": "gemini-helium",
    "gemini-2.0-flash": "gemini-helium", "gemini-3.1-flash-lite": "gemini-4-hydrogen",
    "gemini-3.1-flash-lite-preview": "gemini-4-hydrogen", "gemini-2.5-flash-lite": "gemini-4-hydrogen",
    "gemini-2.0-flash-lite": "gemini-4-hydrogen",
}
# Gemini thinking_level per tier; an agent may ask for a different level. Thinking tokens bill as output.
# Frontier uses MEDIUM by default: live Vertex benchmarks showed gemini-4-carbon HIGH can exceed 8+ min on
# a single multi-tool turn, whereas MEDIUM responds in ~11s with full structured reasoning.
THINKING = {"frontier": "MEDIUM", "reasoning": "MEDIUM", "fast": "LOW", "lite": "LOW"}
# When a tier's model is out of capacity or not served, the call goes to these tiers' models, in order.
_FALLBACK = {
    "frontier": ("reasoning", "fast", "lite"),
    "reasoning": ("frontier", "fast", "lite"),
    "fast": ("lite", "reasoning", "frontier"),
    "lite": ("fast", "reasoning"),
}
# USD per 1M tokens (input, output), standard pay-as-you-go on the global endpoint (Dec 2026).
# Note: gemini-4-argon introductory 2/10 ended 2026-11-30 (now 4/20); gemini-3.8-flash 0.75/3.75 runs
# through 2026-12-31, then 1.50/7.50 from 2027-01-01 (handled in prices()).
# CODAS_MODEL_PRICES_JSON ({"model": [input, output], ...}) overrides or adds entries.
PRICES: dict[str, tuple[float, float]] = {
    "gemini-4-carbon": (4.00, 20.00),
    "gemini-4-argon": (4.00, 20.00),
    "gemini-4-neon": (3.00, 15.00),
    "gemini-helium": (1.50, 7.50),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.5-flash": (1.50, 9.00),
    "gemini-3.5-flash-lite": (0.30, 2.50),
}
# Implicit / explicit cache reads bill at 5% of the standard input rate on Gemini 4 / Helium;
# Vertex AI Flex PayGo (TrafficType.ON_DEMAND_FLEX) bills at 50% of standard token rates;
# Grounding with Google Search bills $14 / 1,000 executed search queries (beyond 5,000/month free).
CACHED_INPUT_MULTIPLIER = 0.05
FLEX_MULTIPLIER = 0.50
SEARCH_GROUNDING_USD_PER_QUERY = 0.014

# Vertex AI Flex PayGo HTTP headers (global endpoint). Models that do not yet support Flex return 400
# INVALID_ARGUMENT ("Flex API is not supported for model: ..."); callers remember those in NO_FLEX_MODELS
# and retry automatically on standard PayGo without paying repeated 400 round-trips.
FLEX_HEADERS: dict[str, str] = {
    "X-Vertex-AI-LLM-Request-Type": "shared",
    "X-Vertex-AI-LLM-Shared-Request-Type": "flex",
}
NO_FLEX_MODELS: set[str] = set()

LOGGER = logging.getLogger("codas.models")


def current(model_id: str) -> str:
    """``model_id``, upgraded if it is a legacy alias, and strictly verified as Gemini 4 family."""
    name = model_id.strip()
    successor = SUPERSEDED.get(name.split("/")[-1])
    if successor:
        LOGGER.warning("model %s is superseded; using %s", name, successor)
        return assert_gemini_4_only(successor)
    return assert_gemini_4_only(name)


def model(tier: str) -> str:
    """The Gemini-4-family model id serving ``tier``."""
    return assert_gemini_4_only(current(os.getenv("CODAS_GEMINI_MODEL") or os.getenv(ENV[tier]) or CANDIDATES[tier][0]))


class _ModelsProxy(dict):
    """Dynamic read-only tier -> resolved model-id mapping compatible with ``MODELS[tier]`` callers."""

    def __getitem__(self, tier: str) -> str:
        if tier not in ENV:
            raise KeyError(tier)
        return model(tier)

    def get(self, tier: str, default: Any = None) -> Any:
        return model(tier) if tier in ENV else default


MODELS: dict[str, str] = _ModelsProxy({t: CANDIDATES[t][0] for t in TIERS})


def fallback_order(tier: str) -> list[str]:
    """The tier's model, then the other tiers' models, without repeats."""
    return list(dict.fromkeys(model(t) for t in (tier, *_FALLBACK[tier])))


def flex_enabled() -> bool:
    """Whether Vertex AI Flex PayGo headers should be attempted on background calls.

    Explicit ``CODAS_VERTEX_FLEX`` (1/0) wins. Defaults to ``False`` because Vertex Flex queues can
    stall multi-agent runs for 4+ minutes per turn; opt in explicitly with ``CODAS_VERTEX_FLEX=1``."""
    raw = os.getenv("CODAS_VERTEX_FLEX", "").strip().lower()
    if raw:
        return raw not in ("0", "false", "no", "off")
    return False


def is_flex_unsupported_error(exc: Any) -> bool:
    """True when Vertex AI rejects Flex headers for a model that does not yet serve Flex PayGo."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    text = str(exc).lower()
    return (code == 400 or "400" in text or "invalid_argument" in text) and "flex" in text


def is_flex_traffic(traffic_type: Any) -> bool:
    """True when ``usage_metadata.traffic_type`` reports ``ON_DEMAND_FLEX``."""
    if not traffic_type:
        return False
    name = getattr(traffic_type, "name", None) or str(traffic_type)
    return "ON_DEMAND_FLEX" in str(name).upper()


def prices() -> dict[str, tuple[float, float]]:
    table = dict(PRICES)
    if _dt.date.today() >= _dt.date(2027, 1, 1):
        table["gemini-3.8-flash"] = (1.50, 7.50)
    raw = os.getenv("CODAS_MODEL_PRICES_JSON", "").strip()
    if raw:
        try:
            table.update({str(k): (float(v[0]), float(v[1])) for k, v in json.loads(raw).items()})
        except (ValueError, TypeError, IndexError, KeyError, AttributeError):
            pass  # a malformed override leaves the listed prices in place
    return table


def price(model_id: str | None) -> tuple[float, float] | None:
    """(input, output) USD per 1M tokens for a served model id (a dated version such as
    ``gemini-3.8-flash-001`` takes its base model's price), or None when it is not listed."""
    if not model_id:
        return None
    table = prices()
    name = model_id.split("/")[-1]
    return table.get(name) or next((v for k, v in sorted(table.items(), key=lambda kv: -len(kv[0]))
                                    if name.startswith(k)), None)


def cost(model_id: str | None, input_tokens: int, output_tokens: int, *,
         cached_tokens: int = 0, flex: bool = False) -> float | None:
    """Estimated USD at list price; ``output_tokens`` should include thinking tokens.

    ``cached_tokens`` (a subset of ``input_tokens``) is billed at ``CACHED_INPUT_MULTIPLIER`` (5%) of the
    input rate, and ``flex=True`` (served as ``ON_DEMAND_FLEX``) applies ``FLEX_MULTIPLIER`` (50%).
    """
    p = price(model_id)
    if p is None:
        return None
    total_in = max(int(input_tokens or 0), 0)
    cached = min(max(int(cached_tokens or 0), 0), total_in)
    uncached = total_in - cached
    total_out = max(int(output_tokens or 0), 0)
    usd = (uncached * p[0] + cached * p[0] * CACHED_INPUT_MULTIPLIER + total_out * p[1]) / 1e6
    return usd * (FLEX_MULTIPLIER if flex else 1.0)


def search_cost(search_queries: int) -> float:
    """Upper-bound Google Search grounding fee at $14/1,000 queries (ignores the 5,000/month free tier)."""
    return max(int(search_queries or 0), 0) * SEARCH_GROUNDING_USD_PER_QUERY
