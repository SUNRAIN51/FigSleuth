"""Optional surgical VLM critic for filtering borderline false positives on flagged pairs.

Runs ONLY on top candidate pairs flagged by the offline geometric engine, keeping
API costs minimal and keeping raw unpublished manuscripts strictly local unless
the user explicitly passes `--vlm`.

Supports:
- `gemini` (Google AI Studio REST API, env: GEMINI_API_KEY)
- `openai` (OpenAI / DeepSeek / OpenRouter / vLLM compatible, env: OPENAI_API_KEY)
- `anthropic` (Anthropic Messages API, env: ANTHROPIC_API_KEY)
- `ollama` (100% local private VLM server at http://localhost:11434)
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import urllib.request
from typing import Any

import cv2
import numpy as np
from PIL import Image

from figsleuth.models import AuditConfig, MatchFinding, Panel, Severity, VlmVerdict

DEFAULT_MODELS = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4.1-mini",
    "anthropic": "claude-sonnet-4-20250514",
    "ollama": "qwen2.5vl:7b",
}

CRITIC_SYSTEM_PROMPT = """You are a forensic biomedical image-integrity reviewer assisting human editors.
You are shown a composite verification image with THREE panels left-to-right:
1) Panel A (with green overlap ROI box)
2) Panel B (with red overlap ROI box)
3) 50/50 Geometric Overlay (Panel B warped into Panel A's frame using recovered affine transform)

Decide whether the overlap represents a LIKELY BIOLOGICAL IMAGE REUSE or a LIKELY FALSE POSITIVE.
False positives include:
- Identical plot axes, legends, schematic icons, scale bars, or journal watermarks
- Two clearly distinct biological fields that only aligned by coincidence on featureless background

Respond strictly with valid JSON only:
{
  "verdict": "likely_reuse" | "likely_false_positive" | "uncertain",
  "confidence": 0.0 to 1.0,
  "explanation": "1-2 concise sentences citing concrete visual evidence."
}
"""


def _build_triptych_jpeg(panel_a: Panel, panel_b: Panel, match: MatchFinding) -> bytes:
    """Create a compact side-by-side + 50/50 warped overlay JPEG for VLM inspection."""
    assert panel_a.rgb is not None and panel_b.rgb is not None
    img_a = panel_a.rgb.copy()
    img_b = panel_b.rgb.copy()
    ha, wa = img_a.shape[:2]

    # Warp B into A using recovered affine matrix
    b_src = cv2.flip(img_b, 1) if match.flipped_horizontal else img_b
    M = np.array(match.affine_matrix, dtype=np.float64)
    warped_b = cv2.warpAffine(b_src, M, (wa, ha), flags=cv2.INTER_LINEAR)
    overlay = cv2.addWeighted(img_a, 0.5, warped_b, 0.5, 0)

    # Draw ROI boxes
    if len(match.roi_polygon_a) == 4:
        pts_a = np.array(match.roi_polygon_a, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(img_a, [pts_a], True, (34, 197, 94), max(2, min(ha, wa) // 90))
    if len(match.roi_polygon_b) == 4:
        pts_b = np.array(match.roi_polygon_b, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(img_b, [pts_b], True, (239, 68, 68), max(2, min(img_b.shape[:2]) // 90))

    target_h = 320
    tiles: list[np.ndarray] = []
    for tile in (img_a, img_b, overlay):
        th, tw = tile.shape[:2]
        new_w = max(64, int(round(tw * (target_h / float(th)))))
        tiles.append(cv2.resize(tile, (new_w, target_h), interpolation=cv2.INTER_AREA))

    sep = np.full((target_h, 8, 3), 240, dtype=np.uint8)
    combined = np.hstack([tiles[0], sep, tiles[1], sep, tiles[2]])
    buf = io.BytesIO()
    Image.fromarray(combined).save(buf, format="JPEG", quality=86)
    return buf.getvalue()


def _http_post_json(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: float = 45.0,
) -> dict[str, Any]:
    try:
        import httpx  # type: ignore

        with httpx.Client(timeout=timeout) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            return resp.json()
    except ImportError:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))


def _parse_verdict_json(text: str, provider: str, model: str) -> VlmVerdict:
    raw = text.strip()
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    candidate = m.group(0) if m else raw
    try:
        parsed = json.loads(candidate)
        verdict = str(parsed.get("verdict", "uncertain")).strip().lower()
        if verdict not in {"likely_reuse", "likely_false_positive", "uncertain"}:
            verdict = "uncertain"
        conf = float(parsed.get("confidence", 0.5))
        conf = max(0.0, min(1.0, conf))
        expl = str(parsed.get("explanation", "")).strip() or "No explanation provided."
        return VlmVerdict(
            provider=provider,
            model=model,
            verdict=verdict,
            confidence=round(conf, 3),
            explanation=expl,
            raw_response=raw[:500],
        )
    except Exception:
        return VlmVerdict(
            provider=provider,
            model=model,
            verdict="uncertain",
            confidence=0.5,
            explanation=f"Could not parse structured VLM response: {raw[:180]}",
            raw_response=raw[:500],
        )


def _call_provider(
    provider: str,
    model: str,
    img_b64: str,
    user_prompt: str,
    api_key: str | None,
    base_url: str | None,
) -> str:
    if provider == "gemini":
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("Missing GEMINI_API_KEY for --vlm gemini")
        endpoint = (
            base_url
            or f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        )
        payload = {
            "system_instruction": {"parts": [{"text": CRITIC_SYSTEM_PROMPT}]},
            "contents": [
                {
                    "parts": [
                        {"text": user_prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}},
                    ]
                }
            ],
            "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
        }
        data = _http_post_json(endpoint, {"Content-Type": "application/json"}, payload)
        return data["candidates"][0]["content"]["parts"][0]["text"]

    if provider == "openai":
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("Missing OPENAI_API_KEY for --vlm openai")
        endpoint = (base_url.rstrip("/") if base_url else "https://api.openai.com/v1") + "/chat/completions"
        payload = {
            "model": model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                        },
                    ],
                },
            ],
        }
        data = _http_post_json(
            endpoint,
            {"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
            payload,
        )
        return data["choices"][0]["message"]["content"]

    if provider == "anthropic":
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("Missing ANTHROPIC_API_KEY for --vlm anthropic")
        endpoint = (base_url.rstrip("/") if base_url else "https://api.anthropic.com") + "/v1/messages"
        payload = {
            "model": model,
            "max_tokens": 350,
            "temperature": 0.0,
            "system": CRITIC_SYSTEM_PROMPT,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": img_b64,
                            },
                        },
                        {"type": "text", "text": user_prompt},
                    ],
                }
            ],
        }
        data = _http_post_json(
            endpoint,
            {
                "Content-Type": "application/json",
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
            },
            payload,
        )
        return data["content"][0]["text"]

    if provider == "ollama":
        endpoint = (base_url.rstrip("/") if base_url else "http://localhost:11434") + "/api/chat"
        payload = {
            "model": model,
            "stream": False,
            "format": "json",
            "messages": [
                {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt, "images": [img_b64]},
            ],
        }
        data = _http_post_json(endpoint, {"Content-Type": "application/json"}, payload)
        return data["message"]["content"]

    raise ValueError(f"Unsupported VLM provider: {provider}")


def critique_matches_with_vlm(
    matches: list[MatchFinding],
    panel_map: dict[str, Panel],
    config: AuditConfig,
    warnings: list[str] | None = None,
) -> list[MatchFinding]:
    """Optionally review top candidate pairs using a VLM critic to reject residual false positives."""
    if not config.vlm_provider or not matches:
        return matches

    provider = config.vlm_provider.strip().lower()
    model = config.vlm_model or DEFAULT_MODELS.get(provider, "")
    if not model:
        raise ValueError(f"No model configured for VLM provider '{provider}'")

    for match in matches[: config.vlm_max_pairs]:
        pa = panel_map.get(match.panel_a_id)
        pb = panel_map.get(match.panel_b_id)
        if pa is None or pb is None:
            continue
        jpeg_bytes = _build_triptych_jpeg(pa, pb, match)
        img_b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        user_prompt = (
            f"Candidate pair {match.finding_id}: {match.panel_a_id} (page {match.page_a}) vs "
            f"{match.panel_b_id} (page {match.page_b}).\n"
            f"Detected transform: {match.transform_label}. "
            f"Geometric inliers: {match.inliers}, Warped ZNCC: {match.warped_zncc:.3f}, "
            f"Gradient NCC: {match.warped_grad_ncc:.3f}, Overlap: {match.overlap_ratio:.2%}.\n"
            "Return JSON verdict."
        )
        try:
            raw_text = _call_provider(
                provider=provider,
                model=model,
                img_b64=img_b64,
                user_prompt=user_prompt,
                api_key=config.vlm_api_key,
                base_url=config.vlm_base_url,
            )
            verdict = _parse_verdict_json(raw_text, provider=provider, model=model)
            match.vlm_verdict = verdict
            # Downgrade confident VLM false-positive rejections on borderline matches
            if (
                verdict.verdict == "likely_false_positive"
                and verdict.confidence >= 0.80
                and match.severity == Severity.MEDIUM
            ):
                match.severity = Severity.LOW
        except Exception as exc:
            if warnings is not None:
                warnings.append(f"VLM review skipped for {match.finding_id}: {exc}")

    return matches
