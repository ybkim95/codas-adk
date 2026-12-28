"""Multimodal Vision Plot Inspector for CoDaS Phase A EDA & Phase B/D diagnostic figures.

Inspects generated matplotlib PNG plots using:
1. Deterministic image integrity checks (valid PNG header, dimensions, non-blank pixel entropy).
2. Optional real multimodal vision analysis via Vertex AI Gemini (`types.Part.from_bytes(..., mime_type='image/png')`)
   when `CODAS_ENABLE_VISION_PLOTS=1` and Vertex AI credentials are active, returning structured visual findings
   (nonlinearity, bimodality, clusters, outliers, artifact warnings, hypothesis leads).
3. Graceful fallback to deterministic integrity + paired EDA ledger metrics if offline or vision API unavailable.
"""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any


def check_png_integrity(png_path: Path) -> dict[str, Any]:
    """Deterministically verify PNG header, dimensions, file size, and non-blank content."""
    if not png_path.exists():
        return {"ok": False, "reason": "file_not_found"}
    raw = png_path.read_bytes()
    if len(raw) < 24 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        return {"ok": False, "reason": "invalid_png_header", "bytes": len(raw)}
    width, height = struct.unpack(">II", raw[16:24])
    non_blank = len(raw) >= 2000 and width >= 100 and height >= 100
    # Try pixel variance check via PIL/matplotlib if installed
    pixel_std: float | None = None
    try:
        from PIL import Image
        import numpy as np

        with Image.open(png_path) as im:
            arr = np.asarray(im.convert("L"), dtype=float)
            pixel_std = round(float(arr.std()), 2)
            non_blank = bool(pixel_std > 2.0 and width >= 100 and height >= 100)
    except Exception:  # noqa: BLE001
        pass
    return {
        "ok": bool(non_blank),
        "width": int(width),
        "height": int(height),
        "bytes": len(raw),
        "pixel_std": pixel_std,
        "reason": "ok" if non_blank else "blank_or_tiny_png",
    }


def inspect_plot_with_vision(
    png_path: Path,
    *,
    context_note: str = "",
    model: str | None = None,
    vision_fn: Any = None,
) -> dict[str, Any]:
    """Inspect a PNG plot via deterministic integrity + multimodal Vision LLM (or injected ``vision_fn`` for tests)."""
    integrity = check_png_integrity(png_path)
    if not integrity.get("ok"):
        return {
            "filename": png_path.name,
            "integrity": integrity,
            "vision_used": False,
            "visual_summary": f"Plot integrity check failed: {integrity.get('reason')}",
        }

    png_bytes = png_path.read_bytes()
    if callable(vision_fn):
        vis = vision_fn(png_bytes, png_path.name, context_note)
        return {
            "filename": png_path.name,
            "integrity": integrity,
            "vision_used": True,
            "vision_findings": vis,
            "visual_summary": str(vis.get("summary") or json.dumps(vis, default=str)[:400]) if isinstance(vis, dict) else str(vis)[:400],
        }

    from codas.core import model_tiers

    # Enforce strict Gemini-4-only policy BEFORE offline check or try/except so violations ALWAYS raise loudly.
    mdl = model_tiers.assert_gemini_4_only(
        model or os.getenv("CODAS_VISION_MODEL") or model_tiers.model("frontier")
    )

    enabled = os.getenv("CODAS_ENABLE_VISION_PLOTS", "1").strip().lower() not in ("0", "false", "no")
    if not enabled or os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").strip().upper() != "TRUE":
        return {
            "filename": png_path.name,
            "integrity": integrity,
            "vision_used": False,
            "model": mdl,
            "visual_summary": f"PNG verified ({integrity['width']}x{integrity['height']}, std={integrity.get('pixel_std')}); vision API disabled/offline.",
        }

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(
            vertexai=True,
            location=os.environ.get("GOOGLE_CLOUD_LOCATION", "global"),
        )
        prompt = (
            "You are a senior biostatistician and biomarker discovery PI inspecting an OUTCOME-BLIND exploratory plot. "
            "Strictly do NOT invent numbers not visible in the figure. Return STRICT JSON with keys:\n"
            "- 'visual_patterns': list of concise observed geometric patterns (bimodality, skewness, clusters, nonlinearity, thresholds)\n"
            "- 'artifact_or_outlier_warnings': list of visible measurement/wear/ceiling/floor/outlier artifacts\n"
            "- 'hypothesis_leads': list of 1-2 actionable mechanistic questions suggested directly by the visual geometry\n"
            "- 'summary': concise 1-2 sentence synthesis.\n"
            f"Context: {context_note[:400]}"
        )
        resp = client.models.generate_content(
            model=mdl,
            contents=[
                types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
                prompt,
            ],
            config={"response_mime_type": "application/json", "temperature": 0.1},
        )
        parsed = json.loads(resp.text)
        return {
            "filename": png_path.name,
            "integrity": integrity,
            "vision_used": True,
            "model": mdl,
            "vision_findings": parsed,
            "visual_summary": str(parsed.get("summary") or json.dumps(parsed, default=str)[:400]),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "filename": png_path.name,
            "integrity": integrity,
            "vision_used": False,
            "vision_error": f"{type(exc).__name__}: {str(exc)[:180]}",
            "visual_summary": f"PNG verified ({integrity['width']}x{integrity['height']}); vision fallback: {type(exc).__name__}.",
        }
