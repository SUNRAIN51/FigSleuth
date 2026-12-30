"""Optional surgical VLM critic for filtering borderline false positives on flagged pairs.

Runs ONLY on top candidate pairs flagged by the offline geometric engine, keeping
API costs minimal and keeping raw unpublished manuscripts strictly local unless
the user explicitly passes `--vlm`.

Supports:
- `gemini` (Google AI Studio REST API, env: GEMINI_API_KEY)
- `openai` (OpenAI / DeepSeek / OpenRouter / vLLM compatible, env: OPENAI_API_KEY)
- `anthropic` (Anthropic Messages API, env: ANTHROPIC_API_KEY)
- `zhipu` (BigModel OpenAI-compatible Vision API, free `glm-4v-flash`, env: ZHIPU_STANDARD_API_KEY or ZHIPU_API_KEY)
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

from figsleuth.context import is_cross_figure_spatial_multigene_pair
from figsleuth.models import AuditConfig, MatchFinding, Panel, Severity, VlmVerdict

DEFAULT_MODELS = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4.1-mini",
    "anthropic": "claude-sonnet-4-20250514",
    "zhipu": "glm-4v-flash",
    "ollama": "qwen2.5vl:7b",
}

VALID_VLM_VERDICTS = frozenset(
    {
        "likely_unexplained_reuse",
        "legitimate_colocalization",
        "legitimate_multichannel_or_zoom",
        "legitimate_timelapse_or_spatial",
        "likely_false_positive",
        "uncertain",
    }
)

LEGITIMATE_OR_FP_VERDICTS = frozenset(
    {
        "legitimate_colocalization",
        "legitimate_multichannel_or_zoom",
        "legitimate_timelapse_or_spatial",
        "likely_false_positive",
    }
)

CRITIC_SYSTEM_PROMPT = """You are a forensic biomedical image-integrity reviewer assisting human editors.
You are shown a composite verification image with THREE panels left-to-right, plus optional extracted Figure Caption and Nearby Panel Labels from the source PDF:
1) Panel A (with green overlap ROI box)
2) Panel B (with red overlap ROI box)
3) 50/50 Geometric Overlay (Panel B warped into Panel A's frame using recovered affine transform)

Classify the candidate overlap into EXACTLY ONE structured forensic verdict:
- "likely_unexplained_reuse": Biological image content (cells, tissue, Western blot bands) appears reused across different experimental conditions, separate figures, or different papers without legitimate explanation—especially when rotated, mirrored/flipped, shifted/cropped, or labeled with distinct experimental groups.
- "legitimate_colocalization": Same-figure, unrotated, unflipped panels displaying different molecular markers/stains of the same field of view for colocalization (e.g., Phalloidin vs IntAct/FLAG/antibody grayscale or color splits).
- "legitimate_multichannel_or_zoom": Same-figure fluorescence channel split (e.g., DAPI vs GFP vs Merge) or magnified zoom-in inset of an overview panel.
- "legitimate_timelapse_or_spatial": Live-cell time-lapse stills of the same field at sequential time points (e.g., 0 min vs 5 min) OR spatial transcriptomics / Visium / Slide-seq / UMAP multi-gene feature maps showing the SAME tissue section or embedding colored by different genes/clusters (note: spatial/UMAP gene-expression maps of the same biopsy can legitimately appear across different figures of the same paper when unrotated and unflipped).
- "likely_false_positive": Non-biological match (identical plot axes, legends, schematic icons, scale bars, journal watermarks, or coincidental alignment on featureless background).
- "uncertain": Insufficient visual or textual context to decide confidently.

Important forensic rule: Rotated, flipped, partial-crop shifted, Western blot, or cross-paper biological overlaps are almost never legitimate colocalization, multichannel, or time-lapse/spatial views.

Respond strictly with valid JSON only:
{
  "verdict": "likely_unexplained_reuse" | "legitimate_colocalization" | "legitimate_multichannel_or_zoom" | "legitimate_timelapse_or_spatial" | "likely_false_positive" | "uncertain",
  "confidence": 0.0 to 1.0,
  "explanation": "1-2 concise sentences citing concrete visual and caption/label evidence."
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
        if verdict == "likely_reuse":
            verdict = "likely_unexplained_reuse"
        if verdict not in VALID_VLM_VERDICTS:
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
) -> tuple[str, int, int]:
    """Invoke VLM provider and return (raw_text, prompt_tokens, completion_tokens)."""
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
        usage = data.get("usageMetadata") or {}
        return (
            data["candidates"][0]["content"]["parts"][0]["text"],
            int(usage.get("promptTokenCount", 0)),
            int(usage.get("candidatesTokenCount", 0)),
        )

    if provider in {"openai", "zhipu"}:
        if provider == "zhipu":
            key = (
                api_key
                or os.environ.get("ZHIPU_STANDARD_API_KEY")
                or os.environ.get("ZHIPU_API_KEY")
            )
            if not key:
                raise RuntimeError("Missing ZHIPU_STANDARD_API_KEY (or ZHIPU_API_KEY) for --vlm zhipu")
            default_base = "https://open.bigmodel.cn/api/paas/v4"
        else:
            key = api_key or os.environ.get("OPENAI_API_KEY")
            if not key:
                raise RuntimeError("Missing OPENAI_API_KEY for --vlm openai")
            default_base = "https://api.openai.com/v1"
        endpoint = (base_url.rstrip("/") if base_url else default_base) + "/chat/completions"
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
        usage = data.get("usage") or {}
        return (
            data["choices"][0]["message"]["content"],
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
        )

    if provider == "anthropic":
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("Missing ANTHROPIC_API_KEY for --vlm anthropic")
        endpoint = (base_url.rstrip("/") if base_url else "https://api.anthropic.com") + "/v1/messages"
        payload = {
            "model": model,
            "max_tokens": 400,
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
        usage = data.get("usage") or {}
        return (
            data["content"][0]["text"],
            int(usage.get("input_tokens", 0)),
            int(usage.get("output_tokens", 0)),
        )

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
        return (
            data["message"]["content"],
            int(data.get("prompt_eval_count", 0)),
            int(data.get("eval_count", 0)),
        )

    raise ValueError(f"Unsupported VLM provider: {provider}")


def _is_rotated_or_flipped(match: MatchFinding) -> bool:
    if match.flipped_horizontal:
        return True
    norm_rot = ((float(match.rotation_deg) + 180.0) % 360.0) - 180.0
    return abs(norm_rot) > 5.0


def _build_user_prompt(
    match: MatchFinding,
    pa: Panel,
    pb: Panel,
    same_figure: bool,
    panel_contexts: dict[str, dict[str, Any]] | None,
) -> str:
    ctx_a = (panel_contexts or {}).get(match.panel_a_id, {})
    ctx_b = (panel_contexts or {}).get(match.panel_b_id, {})

    caption_a = str(ctx_a.get("caption", "") or "").strip()
    caption_b = str(ctx_b.get("caption", "") or "").strip()
    if not caption_a and not caption_b:
        fallback_cap = str(getattr(match, "caption_excerpt", "") or "").strip()
        if fallback_cap:
            caption_a = fallback_cap

    labels_a = [str(x).strip() for x in (ctx_a.get("nearby_labels") or getattr(match, "labels_a", None) or []) if str(x).strip()]
    labels_b = [str(x).strip() for x in (ctx_b.get("nearby_labels") or getattr(match, "labels_b", None) or []) if str(x).strip()]

    lines = [
        f"Candidate pair {match.finding_id}: {match.panel_a_id} (page {match.page_a}) vs "
        f"{match.panel_b_id} (page {match.page_b}).",
        f"Same figure: {'yes' if same_figure else 'no'} | Cross-paper: {'yes' if match.cross_paper else 'no'}.",
        f"Detected transform: {match.transform_label} "
        f"(rotation={match.rotation_deg:.1f} deg, flipped={match.flipped_horizontal}).",
        f"Geometric inliers: {match.inliers}, Warped ZNCC: {match.warped_zncc:.3f}, "
        f"Gradient NCC: {match.warped_grad_ncc:.3f}, Overlap: {match.overlap_ratio:.2%}.",
    ]

    if labels_a or labels_b:
        lines.append(f"Nearby Panel Labels (Panel A): {', '.join(labels_a) if labels_a else 'none'}")
        lines.append(f"Nearby Panel Labels (Panel B): {', '.join(labels_b) if labels_b else 'none'}")

    if caption_a and caption_b and caption_a != caption_b:
        lines.append(f"Figure Caption (Panel A): {caption_a[:1600]}")
        lines.append(f"Figure Caption (Panel B): {caption_b[:1600]}")
    elif caption_a or caption_b:
        lines.append(f"Figure Caption: {(caption_a or caption_b)[:1800]}")

    context_hint = getattr(match, "context_hint", None)
    if context_hint:
        lines.append(f"Deterministic context cue: {context_hint}")

    lines.append("Return JSON verdict.")
    return "\n".join(lines)


def critique_matches_with_vlm(
    matches: list[MatchFinding],
    panel_map: dict[str, Panel],
    config: AuditConfig,
    warnings: list[str] | None = None,
    panel_contexts: dict[str, dict[str, Any]] | None = None,
) -> list[MatchFinding]:
    """Optionally review top candidate pairs using a VLM critic to filter legitimate overlaps & FPs."""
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

        same_figure = (not match.cross_paper) and (pa.image_id == pb.image_id)
        rotated_or_flipped = _is_rotated_or_flipped(match)
        jpeg_bytes = _build_triptych_jpeg(pa, pb, match)
        img_b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        user_prompt = _build_user_prompt(
            match=match,
            pa=pa,
            pb=pb,
            same_figure=same_figure,
            panel_contexts=panel_contexts,
        )

        try:
            call_res = _call_provider(
                provider=provider,
                model=model,
                img_b64=img_b64,
                user_prompt=user_prompt,
                api_key=config.vlm_api_key,
                base_url=config.vlm_base_url,
            )
            if isinstance(call_res, tuple):
                raw_text, p_tok, c_tok = call_res
            else:
                raw_text, p_tok, c_tok = str(call_res), 0, 0
            verdict = _parse_verdict_json(raw_text, provider=provider, model=model)
            verdict.prompt_tokens = p_tok
            verdict.completion_tokens = c_tok
            match.vlm_verdict = verdict

            # Downgrade confident legitimate_* or likely_false_positive verdicts to Severity.LOW.
            # Guardrails:
            # - MEDIUM severity matches downgrade at >= 0.75 confidence.
            # - HIGH severity matches downgrade ONLY when unrotated, unflipped, non-WB, same-paper,
            #   AND either same-figure OR full-frame (>=0.72 overlap) legitimate spatial/UMAP map.
            if verdict.verdict in LEGITIMATE_OR_FP_VERDICTS and verdict.confidence >= 0.75:
                ctx_a = (panel_contexts or {}).get(match.panel_a_id)
                ctx_b = (panel_contexts or {}).get(match.panel_b_id)
                both_spatial_captions, _ = is_cross_figure_spatial_multigene_pair(ctx_a, ctx_b)
                allow_cross_fig_spatial = (
                    verdict.verdict == "legitimate_timelapse_or_spatial"
                    and verdict.confidence >= 0.80
                    and both_spatial_captions
                    and not match.cross_paper
                    and not rotated_or_flipped
                    and match.detection_method != "wb_dense_ncc"
                    and match.overlap_ratio >= 0.72
                )
                if match.severity == Severity.MEDIUM:
                    match.severity = Severity.LOW
                elif match.severity == Severity.HIGH and (
                    (same_figure and not rotated_or_flipped) or allow_cross_fig_spatial
                ):
                    match.severity = Severity.LOW
        except Exception as exc:
            if warnings is not None:
                warnings.append(f"VLM review skipped for {match.finding_id}: {exc}")

    return matches
