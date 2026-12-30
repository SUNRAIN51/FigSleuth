"""Scholarly PDF context extraction and deterministic pair semantic cue analysis.

Extracts figure captions and positioned nearby panel text labels directly from PDF
pages via PyMuPDF (`page.get_text("blocks")` plus fine-grained line spans for
non-caption label separation), then provides zero-LLM deterministic cues for
legitimate same-figure unrotated overlaps (colocalization, time-lapse, spatial
transcriptomics multi-gene maps, multichannel splits, and zoom insets).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pymupdf

from figsleuth.models import ExtractedImage, Panel

# Matches figure caption starts across PLOS, Nature, Science, Cell, eLife, bioRxiv, etc.
# Examples:
#   "Fig 1. ...", "Fig. 1. ...", "Figure 2: ...", "Figure 3 | ...",
#   "S1 Fig. ...", "Figure S2 ...", "Extended Data Fig. 1 ...", "Supplementary Figure 3."
_CAPTION_START_RE = re.compile(
    r"^(?:"
    r"(?:(?:Extended\s+Data|Supplementary|Supporting|Appendix)\s+)?Fig(?:ure|\.)?\s*S?\d+[A-Za-z]?\s*[.:|\-–—]"
    r"|(?:(?:Extended\s+Data|Supplementary|Supporting|Appendix)\s+)?Fig(?:ure|\.)?\s*S?\d+[A-Za-z]?\s*(?:\n|$)"
    r"|(?:(?:Extended\s+Data|Supplementary|Supporting|Appendix)\s+)?Fig(?:ure|\.)?\s+S\d+[A-Za-z]?\s+[A-Z]"
    r"|S\d+[A-Za-z]?\s+Fig(?:ure|\.)?\s*[.:|\-–—]"
    r")",
    re.IGNORECASE,
)

_DOI_OR_URL_RE = re.compile(r"(?:https?://|doi\s*:|10\.\d{4,9}/)", re.IGNORECASE)

_SECTION_HEADING_RE = re.compile(
    r"^(?:abstract|introduction|results|discussion|methods|materials\s+and\s+methods|"
    r"references|acknowledg(?:e)?ments|supporting\s+information|author\s+summary|"
    r"data\s+availability|funding|competing\s+interests|conclusion|conclusions)$",
    re.IGNORECASE,
)

_BOILERPLATE_RE = re.compile(
    r"^(?:plos\s+(?:biology|one|genetics|pathogens|medicine|computational\s+biology)|"
    r"open\s+access|research\s+article|methods\s+and\s+resources|page\s+\d+|"
    r"\d+\s*/\s*\d+|\d+|a1{5,}|received:|accepted:|published:)",
    re.IGNORECASE,
)

# --- Deterministic semantic cue patterns ---

_SPATIAL_CAPTION_RE = re.compile(
    r"\b(?:"
    r"visium|"
    r"10[x×]\s*genomics|"
    r"spatial\s+(?:transcriptom\w*|mapping|gene\s+expression|expression|projection|correlation|feature\s+plots?|distribution|pattern)|"
    r"slide-?seq|merfish|seqfish|xenium|cosmx|stereo-?seq|"
    r"(?:umap|t-?sne)\s+(?:showing|projection|embedding|plot|plots|maps?|clustering|clusters)|"
    r"(?:umap|t-?sne)[^.]{0,90}\b(?:marker|gene|expression|cluster|spot|spatial|feature)\w*|"
    r"feature\s+plots?[^.]{0,60}\b(?:umap|t-?sne)\b"
    r")\b",
    re.IGNORECASE,
)

_SPATIAL_LABEL_RE = re.compile(r"\b(?:visium|umap|t-?sne|spatial)\b", re.IGNORECASE)

_COLOC_EXPLICIT_RE = re.compile(
    r"\b(?:"
    r"co-?locali[sz](?:ation|ed|es|ing)|"
    r"co-?stain(?:ed|ing)|"
    r"double-?stain(?:ed|ing)|"
    r"dual-?label(?:ed|ing)|"
    r"dual-?channel|"
    r"co-?label(?:ed|ing)|"
    r"pearson[’']?s?\s+(?:correlation\s+)?(?:coefficient|colocali[sz]ation)|"
    r"manders[’']?\s+(?:overlap|coefficient)"
    r")\b",
    re.IGNORECASE,
)

_MICROSCOPY_CONTEXT_RE = re.compile(
    r"\b(?:"
    r"immunofluorescen\w*|fluorescence|fluorescent|confocal|airyscan|widefield|"
    r"microscop\w*|micrograph\w*|stained|staining|stain|labeled|labeling|ifa\b|"
    r"srrf|sted|sim\b|tirf|live-?cell|imaging|imaged|montages?|airyscan"
    r")\b",
    re.IGNORECASE,
)

_COLOR_TAG_RE = re.compile(
    r"\(\s*(?:in\s+)?(?:green|red|blue|magenta|cyan|yellow|white|grey|gray|purple|orange)\s*\)",
    re.IGNORECASE,
)

_COLOC_MARKER_LABEL_RE = re.compile(
    r"\b(?:"
    r"phalloidin|intact(?:[-_\s]?actin)?|f-?actin|lifeact|"
    r"coloc(?:alization)?|merge(?:d)?|overlay|composite|"
    r"dapi|hoechst|gfp|egfp|rfp|yfp|cfp|mcherry|tdtomato|fitc|tritc|cy3|cy5|"
    r"alexa(?:\s*\d+)?|calcofluor|flag|alfa|ha|myc"
    r")\b",
    re.IGNORECASE,
)

_MULTICHANNEL_CAPTION_RE = re.compile(
    r"\b(?:"
    r"separate\s+channels?|split\s+channels?|single\s+channels?|individual\s+channels?|"
    r"multi-?channel|merged?\s+(?:channels?|images?|panels?|views?)|channel\s+merge|"
    r"counter-?stain(?:ed|ing)?\s+(?:of\s+dna\s+)?with\s+(?:dapi|hoechst)|"
    r"maximum-?intensity\s+projection|"
    r"calcofluor\s+white[^.]{0,50}\bfluorescence"
    r")\b",
    re.IGNORECASE,
)

_CHANNEL_LABEL_RE = re.compile(
    r"\b(?:"
    r"dapi|hoechst|gfp|egfp|rfp|yfp|cfp|mcherry|tdtomato|dsred|fitc|tritc|cy3|cy5|"
    r"merge(?:d)?|overlay|composite|brightfield|bf|dic|phase|channel\s*\d+|"
    r"red|green|blue|magenta|cyan|gray|grey"
    r")\b",
    re.IGNORECASE,
)

_TIMELAPSE_EXPLICIT_RE = re.compile(
    r"\b(?:"
    r"time-?lapse|"
    r"live-?cell\s+(?:imaging|microscop\w*|movies?|videos?|recordings?)|"
    r"kymographs?|"
    r"retrograde\s+flow|"
    r"(?:stills?|frames?|snapshots?)\s+(?:at|from|taken\s+at)\s+(?:time\s*points?|t\s*=|different\s+time)|"
    r"wound[\s-]?healing\s+assay|"
    r"scratch\s+(?:assay|induction|wound)"
    r")\b",
    re.IGNORECASE,
)

_TIMELAPSE_TIMEPOINTS_RE = re.compile(
    r"\b(?:"
    r"time\s*points?\s*(?:\d|0\s*(?:ms|s|sec|min|h|hr|d)|post-)|"
    r"different\s+time\s*points?|"
    r"(?:0\s*,?\s*\d+(?:\s*,?\s*(?:and\s+)?\d+)*\s*(?:ms|s|sec|min|mins|h|hr|hrs))|"
    r"(?:0\s*(?:ms|s|sec|min|h|hr)\s+(?:and|to|vs\.?|–|-)\s+\d+\s*(?:ms|s|sec|min|h|hr))|"
    r"t\s*=\s*0\s*(?:ms|s|sec|min|h|hr)?"
    r")\b",
    re.IGNORECASE,
)

_TIME_LABEL_RE = re.compile(
    r"(?:^|\b)(?:t\s*=\s*)?(\d+(?:\.\d+)?)\s*(ms|s|sec|secs|min|mins|m|h|hr|hrs|d|day|days)\b",
    re.IGNORECASE,
)

_ZOOM_CAPTION_RE = re.compile(
    r"\b(?:"
    r"magnified\s+(?:inset|insets|view|views|region|regions|image|images|area|box)|"
    r"enlarged\s+(?:inset|insets|view|views|region|regions|image|images)|"
    r"zoomed(?:-?in)?\s+(?:view|views|region|regions|inset|insets|image|images)|"
    r"zoom\s+images?|"
    r"scale\s+bar\s+zoom|"
    r"in\s+the\s+insets?|"
    r"boxed\s+(?:region|area|areas)\s+(?:is|are)?\s*(?:shown|magnified|enlarged)|"
    r"higher[\s-]magnification"
    r")\b",
    re.IGNORECASE,
)

_ZOOM_LABEL_RE = re.compile(
    r"\b(?:zoom(?:ed)?|inset|enlarged|magnified|high[\s-]?mag|roi|crop)\b",
    re.IGNORECASE,
)

_WB_ONLY_RE = re.compile(r"\b(?:western\s+blots?|immunoblots?)\b", re.IGNORECASE)


def _clean_text(raw: str) -> str:
    """Normalize PDF text: remove soft hyphens, rejoin line-break hyphens, collapse spaces."""
    if not raw:
        return ""
    # Soft hyphen followed by optional whitespace/newline is always an artifact of PDF line wrap
    text = re.sub(r"\u00ad\s*", "", raw)
    # Rejoin explicit hyphen at line break (e.g. "F-\nactin" -> "F-actin")
    text = re.sub(r"-\s*\r?\n\s*", "-", text)
    # Normalize Unicode spaces (en-space, em-space, thin space, NBSP, etc.) and newlines
    text = re.sub(r"[\u00a0\u2000-\u200b\u202f\u205f\u3000\s]+", " ", text)
    return text.strip()


def _is_caption_start(raw_text: str) -> bool:
    """Return True if a raw PDF text block starts a figure caption."""
    stripped = re.sub(r"[\u00a0\u2000-\u200b\u202f\u205f\u3000]+", " ", raw_text.lstrip())
    if not stripped:
        return False
    return bool(_CAPTION_START_RE.match(stripped))


def _is_non_label_text(text: str, y0: float, y1: float, page_height: float) -> bool:
    """Filter out captions, DOIs, running headers/footers, and body prose fragments."""
    if not text:
        return True
    if _is_caption_start(text):
        return True
    if _DOI_OR_URL_RE.search(text):
        return True
    if _SECTION_HEADING_RE.match(text):
        return True
    if _BOILERPLATE_RE.match(text) and (y1 < 65.0 or y0 > page_height - 55.0 or len(text) > 20):
        return True
    # Hyphenated line-wrap fragment from body prose (e.g., "transloca-")
    if text.endswith("-") and len(text) > 6:
        return True
    if len(text) > 56:
        return True
    words = text.split()
    if len(words) > 6:
        return True
    if ". " in text and len(text) > 30:
        return True
    # Sentence fragment ending in a period with multiple lowercase prose words (e.g. "described previously.")
    if text.endswith(".") and len(words) >= 2 and all(w[0].islower() for w in words if w and w[0].isalpha()):
        return True
    return False


def _is_prose_paragraph_block(block: dict[str, Any]) -> bool:
    """Return True if a PyMuPDF dict text block looks like body prose or a long title rather than panel labels."""
    lines = block.get("lines", [])
    if not lines:
        return True
    line_texts: list[str] = []
    for ln in lines:
        txt = _clean_text("".join(str(sp.get("text", "")) for sp in ln.get("spans", [])))
        if txt:
            line_texts.append(txt)
    if not line_texts:
        return True
    full_text = " ".join(line_texts)
    if _is_caption_start(full_text):
        return True
    total_words = len(full_text.split())
    avg_words_per_line = total_words / float(len(line_texts))
    # Multi-line prose paragraphs have long wrapped lines (>= 5.5 words/line)
    if len(line_texts) >= 2 and (
        avg_words_per_line >= 5.5 or (len(full_text) >= 180 and avg_words_per_line >= 3.5)
    ):
        return True
    if len(line_texts) == 1 and (total_words >= 7 or len(full_text) > 60):
        return True
    return False


def _extract_merged_spans(page: pymupdf.Page) -> list[tuple[float, float, float, float, str]]:
    """Extract horizontally merged short text spans so adjacent panel headers stay separate."""
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    page_dict = page.get_text("dict", flags=flags)
    raw_spans: list[tuple[float, float, float, float, str]] = []
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        if _is_prose_paragraph_block(block):
            continue
        for line in block.get("lines", []):
            line_spans = line.get("spans", [])
            if not line_spans:
                continue
            # Sort left-to-right within the line and merge tightly adjacent font spans
            # (e.g., symbol "β" + "-actin"), while keeping distant panel headers distinct.
            ordered = sorted(line_spans, key=lambda s: float(s["bbox"][0]))
            cur_x0, cur_y0, cur_x1, cur_y1 = (float(v) for v in ordered[0]["bbox"])
            cur_parts = [str(ordered[0].get("text", ""))]
            for sp in ordered[1:]:
                sx0, sy0, sx1, sy1 = (float(v) for v in sp["bbox"])
                stxt = str(sp.get("text", ""))
                if not stxt.strip():
                    continue
                gap = sx0 - cur_x1
                y_mid_cur = 0.5 * (cur_y0 + cur_y1)
                y_mid_sp = 0.5 * (sy0 + sy1)
                if abs(y_mid_sp - y_mid_cur) <= 5.0 and -2.0 <= gap <= 10.0:
                    if gap > 2.5 and cur_parts and not cur_parts[-1].endswith(" "):
                        cur_parts.append(" ")
                    cur_parts.append(stxt)
                    cur_x0 = min(cur_x0, sx0)
                    cur_y0 = min(cur_y0, sy0)
                    cur_x1 = max(cur_x1, sx1)
                    cur_y1 = max(cur_y1, sy1)
                else:
                    merged = _clean_text("".join(cur_parts))
                    if merged:
                        raw_spans.append((cur_x0, cur_y0, cur_x1, cur_y1, merged))
                    cur_x0, cur_y0, cur_x1, cur_y1 = sx0, sy0, sx1, sy1
                    cur_parts = [stxt]
            merged = _clean_text("".join(cur_parts))
            if merged:
                raw_spans.append((cur_x0, cur_y0, cur_x1, cur_y1, merged))
    return raw_spans


def _horizontal_overlap_ratio(
    ax0: float, ax1: float, bx0: float, bx1: float
) -> float:
    inter = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    denom = max(1.0, min(ax1 - ax0, bx1 - bx0))
    return inter / denom


def extract_pdf_page_contexts(
    pdf_paths: list[str | Path],
) -> dict[tuple[str, int], dict[str, Any]]:
    """Extract per-page figure captions and positioned text blocks/spans from PDFs.

    Returns a mapping ``{(resolved_pdf_path_str, page_num_1indexed): page_context_dict}``,
    where each page context contains:
    - ``captions``: list of extracted ``Fig. N`` / ``Figure N`` caption strings.
    - ``caption_blocks``: list of ``(x0, y0, x1, y1, text)`` positioned caption blocks.
    - ``blocks``: list of ``(x0, y0, x1, y1, text)`` positioned text blocks from ``page.get_text("blocks")``.
    - ``spans``: list of ``(x0, y0, x1, y1, text)`` fine-grained line spans for panel label attachment.
    - ``page_width`` / ``page_height``: PDF page dimensions in points.
    - ``image_rects``: list of ``(x0, y0, x1, y1)`` raster image rectangles on the page.
    """
    contexts: dict[tuple[str, int], dict[str, Any]] = {}
    seen_paths: set[Path] = set()

    for raw_path in pdf_paths:
        p = Path(raw_path).expanduser()
        if p.suffix.lower() != ".pdf":
            continue
        try:
            resolved = p.resolve()
        except Exception:
            resolved = p
        if resolved in seen_paths or not resolved.exists():
            continue
        seen_paths.add(resolved)

        try:
            doc = pymupdf.open(str(resolved))
        except Exception:
            continue

        try:
            src_key = str(resolved)
            pdf_pages_data: list[tuple[int, dict[str, Any]]] = []
            margin_text_pages: dict[str, set[int]] = {}

            for page_idx in range(len(doc)):
                page = doc[page_idx]
                page_num = page_idx + 1
                rect = page.rect
                page_w, page_h = float(rect.width), float(rect.height)

                raw_blocks = page.get_text("blocks")
                # Sort text blocks in reading order (top-to-bottom, left-to-right)
                text_entries: list[tuple[float, float, float, float, str, str]] = []
                for blk in raw_blocks:
                    if len(blk) < 7 or int(blk[6]) != 0:
                        continue
                    x0, y0, x1, y1 = float(blk[0]), float(blk[1]), float(blk[2]), float(blk[3])
                    raw_txt = str(blk[4])
                    cleaned = _clean_text(raw_txt)
                    if not cleaned:
                        continue
                    text_entries.append((x0, y0, x1, y1, cleaned, raw_txt))

                text_entries.sort(key=lambda b: (round(b[1], 1), round(b[0], 1)))

                blocks: list[tuple[float, float, float, float, str]] = [
                    (x0, y0, x1, y1, cleaned)
                    for x0, y0, x1, y1, cleaned, _ in text_entries
                ]

                caption_blocks: list[tuple[float, float, float, float, str]] = []
                idx = 0
                while idx < len(text_entries):
                    x0, y0, x1, y1, cleaned, raw_txt = text_entries[idx]
                    if _is_caption_start(raw_txt):
                        cx0, cy0, cx1, cy1, ctext = x0, y0, x1, y1, cleaned
                        # Merge immediate continuation block if caption header is standalone/short
                        if len(ctext) < 80 and idx + 1 < len(text_entries):
                            nx0, ny0, nx1, ny1, ncleaned, nraw = text_entries[idx + 1]
                            vgap = ny0 - cy1
                            if (
                                -4.0 <= vgap <= 24.0
                                and not _is_caption_start(nraw)
                                and not _DOI_OR_URL_RE.search(ncleaned)
                                and not _SECTION_HEADING_RE.match(ncleaned)
                                and _horizontal_overlap_ratio(cx0, cx1, nx0, nx1) >= 0.25
                            ):
                                ctext = f"{ctext} {ncleaned}".strip()
                                cx0, cy0 = min(cx0, nx0), min(cy0, ny0)
                                cx1, cy1 = max(cx1, nx1), max(cy1, ny1)
                                idx += 1
                        caption_blocks.append((cx0, cy0, cx1, cy1, ctext))
                    idx += 1

                # Collect raster image rectangles on page (fast lookup, helps next-page caption check)
                image_rects: list[tuple[float, float, float, float]] = []
                page_images = page.get_images(full=False)
                if page_images:
                    seen_xrefs: set[int] = set()
                    for im_info in page_images:
                        xref = int(im_info[0])
                        if xref in seen_xrefs:
                            continue
                        seen_xrefs.add(xref)
                        try:
                            for r in page.get_image_rects(xref):
                                image_rects.append((float(r.x0), float(r.y0), float(r.x1), float(r.y1)))
                        except Exception:
                            continue

                # Extract fine-grained spans when the page has images or concise non-caption blocks
                has_short_blocks = any(len(b[4]) <= 120 for b in blocks)
                spans = _extract_merged_spans(page) if (page_images or has_short_blocks) else blocks

                for _, sy0, _, sy1, stxt in spans:
                    if sy1 < 62.0 or sy0 > page_h - 55.0:
                        margin_text_pages.setdefault(stxt.lower(), set()).add(page_num)

                pdf_pages_data.append(
                    (
                        page_num,
                        {
                            "captions": [cb[4] for cb in caption_blocks],
                            "caption_blocks": caption_blocks,
                            "blocks": blocks,
                            "spans": spans,
                            "page_width": page_w,
                            "page_height": page_h,
                            "image_rects": image_rects,
                        },
                    )
                )

            repeated_margin_texts = {
                txt for txt, pgs in margin_text_pages.items() if len(pgs) >= 2
            }
            for page_num, pdata in pdf_pages_data:
                if repeated_margin_texts:
                    ph = pdata["page_height"]
                    pdata["spans"] = [
                        sp
                        for sp in pdata["spans"]
                        if not (
                            (sp[3] < 62.0 or sp[1] > ph - 55.0)
                            and sp[4].lower() in repeated_margin_texts
                        )
                    ]
                contexts[(src_key, page_num)] = pdata
        finally:
            doc.close()

    return contexts


def _lookup_page_context(
    page_contexts: dict[tuple[str, int], dict[str, Any]],
    source_path: str,
    source_name: str,
    page_num: int,
) -> dict[str, Any] | None:
    """Resolve page context tolerating resolved/raw/basename source keys."""
    if not page_contexts:
        return None
    direct = page_contexts.get((source_path, page_num))
    if direct is not None:
        return direct
    try:
        resolved = str(Path(source_path).expanduser().resolve())
        hit = page_contexts.get((resolved, page_num))
        if hit is not None:
            return hit
    except Exception:
        pass
    by_name = page_contexts.get((source_name, page_num))
    if by_name is not None:
        return by_name
    for (k_src, k_pg), val in page_contexts.items():
        if k_pg == page_num and Path(k_src).name == source_name:
            return val
    return None


def _select_caption_for_image(
    img: ExtractedImage,
    page_ctx: dict[str, Any],
    next_page_ctx: dict[str, Any] | None,
) -> str:
    """Associate an extracted PDF figure with its geometrically nearest caption."""
    caption_blocks: list[tuple[float, float, float, float, str]] = list(
        page_ctx.get("caption_blocks") or []
    )
    page_h = float(page_ctx.get("page_height", 792.0))
    chosen_block: tuple[float, float, float, float, str] | None = None

    if caption_blocks:
        if img.bbox_on_page is None or len(caption_blocks) == 1:
            chosen_block = caption_blocks[0]
        else:
            ix0, iy0, ix1, iy1 = img.bbox_on_page
            best_score = float("inf")
            for cb in caption_blocks:
                cx0, cy0, cx1, cy1, _ = cb
                h_ov = _horizontal_overlap_ratio(ix0, ix1, cx0, cx1)
                if cy0 >= iy1 - 24.0:
                    # Caption directly below image (most common in scientific journals)
                    v_dist = max(0.0, cy0 - iy1)
                    score = v_dist - 180.0 * h_ov
                elif cy1 <= iy0 + 24.0:
                    # Caption directly above image
                    v_dist = max(0.0, iy0 - cy1)
                    score = v_dist + 90.0 - 160.0 * h_ov
                else:
                    # Side-by-side caption
                    h_gap = max(0.0, max(cx0 - ix1, ix0 - cx1))
                    score = h_gap + 60.0
                if score < best_score:
                    best_score = score
                    chosen_block = cb
    elif page_ctx.get("captions"):
        return str(page_ctx["captions"][0])
    elif next_page_ctx is not None:
        # Handle full-page figures whose caption wraps onto the top of the next page (e.g., PMC12716710)
        is_substantial = True
        if img.bbox_on_page is not None:
            _, iy0, _, iy1 = img.bbox_on_page
            is_substantial = (iy1 - iy0) >= 120.0 and iy1 >= 0.45 * page_h
        if is_substantial:
            next_caps = list(next_page_ctx.get("caption_blocks") or [])
            next_h = float(next_page_ctx.get("page_height", 792.0))
            next_imgs = list(next_page_ctx.get("image_rects") or [])
            for ncb in next_caps:
                _, ncy0, _, _, nctext = ncb
                if ncy0 < 0.38 * next_h:
                    has_image_above = any(
                        (ir[3] - ir[1]) >= 80.0 and ir[3] <= ncy0 + 18.0 for ir in next_imgs
                    )
                    if not has_image_above:
                        return nctext
        return ""
    else:
        return ""

    if chosen_block is None:
        return ""

    _, _, _, cy1, caption_text = chosen_block

    # Append caption continuation from top of next page when cut off at page bottom
    if next_page_ctx is not None and cy1 >= 0.84 * page_h:
        same_page_has_doi_below = any(
            _DOI_OR_URL_RE.search(b[4]) and b[1] >= cy1 - 6.0
            for b in (page_ctx.get("blocks") or [])
        )
        if not same_page_has_doi_below:
            next_blocks = list(next_page_ctx.get("blocks") or [])
            doi_blocks = [
                b for b in next_blocks if _DOI_OR_URL_RE.search(b[4]) and b[1] < 320.0
            ]
            if doi_blocks:
                doi_y0 = min(b[1] for b in doi_blocks)
                cont_parts = [
                    b[4]
                    for b in next_blocks
                    if 55.0 <= b[1] < doi_y0
                    and not _is_caption_start(b[4])
                    and not _SECTION_HEADING_RE.match(b[4])
                    and not _BOILERPLATE_RE.match(b[4])
                ]
                if cont_parts:
                    caption_text = f"{caption_text} {' '.join(cont_parts)}".strip()

    return caption_text


def _point_to_rect_dist(
    px: float, py: float, rx0: float, ry0: float, rx1: float, ry1: float
) -> float:
    dx = max(rx0 - px, 0.0, px - rx1)
    dy = max(ry0 - py, 0.0, py - ry1)
    return float((dx * dx + dy * dy) ** 0.5)


def _rect_contains_point(
    px: float, py: float, rx0: float, ry0: float, rx1: float, ry1: float
) -> bool:
    return rx0 <= px <= rx1 and ry0 <= py <= ry1


def _rects_intersect(
    ax0: float, ay0: float, ax1: float, ay1: float,
    bx0: float, by0: float, bx1: float, by1: float,
) -> bool:
    return ax1 >= bx0 and ax0 <= bx1 and ay1 >= by0 and ay0 <= by1


def _overlap_fraction(
    ax0: float, ay0: float, ax1: float, ay1: float,
    bx0: float, by0: float, bx1: float, by1: float,
) -> float:
    ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0.0, min(ay1, by1) - max(ay0, by0))
    area_a = max(1e-6, (ax1 - ax0) * (ay1 - ay0))
    return (ix * iy) / area_a


def attach_panel_context(
    panels: list[Panel],
    extracted_images: list[ExtractedImage],
    page_contexts: dict[tuple[str, int], dict[str, Any]],
    expand_pt: float = 28.0,
) -> dict[str, dict[str, Any]]:
    """Map each panel_id to ``{"caption": str, "nearby_labels": list[str]}``.

    Projects each panel's pixel ``bbox_in_image`` onto ``extracted_image.bbox_on_page``,
    expands by ``expand_pt`` (~28 pt) to capture nearby header/side/overlay labels while
    preventing label bleed across tight multi-panel gutters. Safely returns empty strings
    and lists for standalone images or panels without PDF page geometry.
    """
    result: dict[str, dict[str, Any]] = {
        p.panel_id: {"caption": "", "nearby_labels": []} for p in panels
    }
    if not panels or not page_contexts:
        return result

    img_map = {img.image_id: img for img in extracted_images}
    panels_by_image: dict[str, list[Panel]] = {}
    for panel in panels:
        panels_by_image.setdefault(panel.image_id, []).append(panel)

    for image_id, img_panels in panels_by_image.items():
        img = img_map.get(image_id)
        if img is None:
            continue
        if Path(img.source_path).suffix.lower() != ".pdf":
            continue

        page_ctx = _lookup_page_context(
            page_contexts, img.source_path, img.source_name, img.page_num
        )
        if page_ctx is None:
            continue

        next_page_ctx = _lookup_page_context(
            page_contexts, img.source_path, img.source_name, img.page_num + 1
        )
        caption = _select_caption_for_image(img, page_ctx, next_page_ctx)

        for p in img_panels:
            result[p.panel_id]["caption"] = caption

        if img.bbox_on_page is None or img.width <= 0 or img.height <= 0:
            continue

        ix0, iy0, ix1, iy1 = img.bbox_on_page
        sx = (ix1 - ix0) / float(img.width)
        sy = (iy1 - iy0) / float(img.height)
        page_h = float(page_ctx.get("page_height", 792.0))
        caption_blocks: list[tuple[float, float, float, float, str]] = list(
            page_ctx.get("caption_blocks") or []
        )

        # Project all sibling panels of this figure onto PDF page coordinates
        panel_rects: dict[str, tuple[float, float, float, float]] = {}
        for p in img_panels:
            bx0, by0, bx1, by1 = p.bbox_in_image
            panel_rects[p.panel_id] = (
                ix0 + bx0 * sx,
                iy0 + by0 * sy,
                ix0 + bx1 * sx,
                iy0 + by1 * sy,
            )

        candidate_spans: list[tuple[float, float, float, float, str]] = list(
            page_ctx.get("spans") or page_ctx.get("blocks") or []
        )
        # Filter to clean concise non-caption label spans near the overall figure
        fig_ex0, fig_ey0 = ix0 - expand_pt, iy0 - expand_pt
        fig_ex1, fig_ey1 = ix1 + expand_pt, iy1 + expand_pt

        label_candidates: list[tuple[float, float, float, float, str]] = []
        for lx0, ly0, lx1, ly1, ltext in candidate_spans:
            cleaned = _clean_text(ltext)
            if not cleaned:
                continue
            if not _rects_intersect(lx0, ly0, lx1, ly1, fig_ex0, fig_ey0, fig_ex1, fig_ey1):
                continue
            if _is_non_label_text(cleaned, ly0, ly1, page_h):
                continue
            # Exclude spans lying inside a detected figure caption paragraph
            if any(
                _overlap_fraction(lx0, ly0, lx1, ly1, cx0, cy0, cx1, cy1) >= 0.40
                for cx0, cy0, cx1, cy1, _ in caption_blocks
            ):
                continue
            label_candidates.append((lx0, ly0, lx1, ly1, cleaned))

        # Assign each label to its owning panel(s) cleanly without cross-gutter bleed
        label_candidates.sort(key=lambda s: (round(s[1], 1), round(s[0], 1)))
        for lx0, ly0, lx1, ly1, ltext in label_candidates:
            lcx = 0.5 * (lx0 + lx1)
            lcy = 0.5 * (ly0 + ly1)

            # 1) If label center sits directly inside a specific panel's unexpanded box,
            # assign strictly to that panel (prevents interior overlays from bleeding across gutters).
            containing = [
                pid
                for pid, (px0, py0, px1, py1) in panel_rects.items()
                if _rect_contains_point(lcx, lcy, px0, py0, px1, py1)
            ]
            if containing:
                for pid in containing:
                    labels = result[pid]["nearby_labels"]
                    if ltext not in labels and len(labels) < 12:
                        labels.append(ltext)
                continue

            # 2) Exterior header/side/corner label: measure distance to each sibling panel
            dists: list[tuple[float, str, bool]] = []
            for pid, (px0, py0, px1, py1) in panel_rects.items():
                if not _rects_intersect(
                    lx0, ly0, lx1, ly1,
                    px0 - expand_pt, py0 - expand_pt, px1 + expand_pt, py1 + expand_pt,
                ):
                    continue
                dist = _point_to_rect_dist(lcx, lcy, px0, py0, px1, py1)
                h_aligned = lx1 >= (px0 - 4.0) and lx0 <= (px1 + 4.0)
                v_aligned = ly1 >= (py0 - 4.0) and ly0 <= (py1 + 4.0)
                aligned = h_aligned or v_aligned
                # Require axis alignment (top/bottom header or left/right row label) OR
                # tight corner proximity (<= 18 pt, e.g., top-left panel letter "A").
                if aligned or dist <= min(18.0, expand_pt):
                    dists.append((dist, pid, aligned))

            if not dists:
                continue

            dists.sort(key=lambda item: (0 if item[2] else 1, item[0]))
            min_dist = dists[0][0]
            # Assign to closest aligned panel (and any near-tied panel within 4pt for shared labels)
            for dist, pid, aligned in dists:
                if dist <= min_dist + 4.0 and (aligned or dist == min_dist):
                    labels = result[pid]["nearby_labels"]
                    if ltext not in labels and len(labels) < 12:
                        labels.append(ltext)

    return result


def _make_caption_excerpt(caption: str, max_len: int = 320) -> str:
    cleaned = _clean_text(caption)
    if len(cleaned) <= max_len:
        return cleaned
    cut = cleaned[: max_len - 1].rsplit(" ", 1)[0]
    return (cut if len(cut) >= max_len // 2 else cleaned[: max_len - 1]).rstrip(" ,;:") + "…"


def _extract_time_tokens(labels: list[str]) -> set[str]:
    tokens: set[str] = set()
    for lbl in labels:
        for m in _TIME_LABEL_RE.finditer(lbl):
            val = m.group(1)
            unit = m.group(2).lower()
            tokens.add(f"{val} {unit}")
    return tokens


def infer_pair_context_hint(
    ctx_a: dict[str, Any] | None,
    ctx_b: dict[str, Any] | None,
    same_figure: bool,
    is_rotated_or_flipped: bool,
) -> dict[str, Any]:
    """Deterministic zero-LLM semantic cue analyzer for candidate panel pairs.

    Returns ``{"hint_type": ..., "reason": str, "caption_excerpt": str}`` where
    ``hint_type`` is one of:
    ``"colocalization" | "timelapse" | "spatial_multigene" | "multichannel" | "zoom_inset" | None``.

    Safety invariant: NEVER produces a benign hint when ``same_figure`` is False or
    ``is_rotated_or_flipped`` is True (returns ``hint_type=None, reason=""``).
    """
    ca = ctx_a or {}
    cb = ctx_b or {}
    caption_a = _clean_text(str(ca.get("caption", "") or ""))
    caption_b = _clean_text(str(cb.get("caption", "") or ""))
    labels_a = [_clean_text(str(x)) for x in (ca.get("nearby_labels") or []) if _clean_text(str(x))]
    labels_b = [_clean_text(str(x)) for x in (cb.get("nearby_labels") or []) if _clean_text(str(x))]

    if caption_a and caption_b and caption_a != caption_b:
        excerpt = (
            f"Panel A: {_make_caption_excerpt(caption_a, 150)} | "
            f"Panel B: {_make_caption_excerpt(caption_b, 150)}"
        )
    else:
        excerpt = _make_caption_excerpt(caption_a or caption_b, 320)

    # Hard forensic guardrail: never emit benign hints on rotated, flipped, or cross-figure pairs
    if not same_figure or is_rotated_or_flipped:
        return {"hint_type": None, "reason": "", "caption_excerpt": excerpt}

    caption = caption_a or caption_b
    set_a = {lbl.lower() for lbl in labels_a}
    set_b = {lbl.lower() for lbl in labels_b}
    labels_differ = bool(labels_a or labels_b) and (set_a != set_b)
    only_a = [lbl for lbl in labels_a if lbl.lower() not in set_b]
    only_b = [lbl for lbl in labels_b if lbl.lower() not in set_a]

    # --- Stage 1: Pair-specific nearby panel label cues (highest specificity) ---
    if labels_differ:
        # 1a) Distinct timepoint labels on Panel A vs Panel B (e.g., "0 min" vs "5 min")
        times_a = _extract_time_tokens(labels_a)
        times_b = _extract_time_tokens(labels_b)
        if times_a and times_b and times_a != times_b:
            t_a_str = ", ".join(sorted(times_a))
            t_b_str = ", ".join(sorted(times_b))
            return {
                "hint_type": "timelapse",
                "reason": f"Distinct timepoint panel labels detected ({t_a_str} vs {t_b_str}).",
                "caption_excerpt": excerpt,
            }

        # 1b) Zoom / inset label on one panel vs overview on the other
        zoom_a = any(_ZOOM_LABEL_RE.search(lbl) for lbl in only_a)
        zoom_b = any(_ZOOM_LABEL_RE.search(lbl) for lbl in only_b)
        if zoom_a ^ zoom_b:
            z_lbl = next(
                (lbl for lbl in (only_a if zoom_a else only_b) if _ZOOM_LABEL_RE.search(lbl)),
                "zoom/inset",
            )
            return {
                "hint_type": "zoom_inset",
                "reason": f"Panel label indicates magnified view/inset ('{z_lbl}').",
                "caption_excerpt": excerpt,
            }

        # 1c) Spatial transcriptomics labels (e.g., Visium/UMAP or distinct gene labels with spatial caption)
        all_labels_joined = " ".join(labels_a + labels_b)
        if _SPATIAL_LABEL_RE.search(all_labels_joined) or (
            caption and _SPATIAL_CAPTION_RE.search(caption) and only_a and only_b
        ):
            la_s = ", ".join(only_a[:2] or labels_a[:2])
            lb_s = ", ".join(only_b[:2] or labels_b[:2])
            return {
                "hint_type": "spatial_multigene",
                "reason": f"Spatial multi-gene map cues across panels ({la_s} vs {lb_s}).",
                "caption_excerpt": excerpt,
            }

        # 1d) Distinct colocalization / fluorescence channel labels (e.g., Phalloidin vs IntAct, DAPI vs Merge)
        coloc_hits_a = [lbl for lbl in only_a if _COLOC_MARKER_LABEL_RE.search(lbl)]
        coloc_hits_b = [lbl for lbl in only_b if _COLOC_MARKER_LABEL_RE.search(lbl)]
        chan_hits_a = [lbl for lbl in only_a if _CHANNEL_LABEL_RE.search(lbl)]
        chan_hits_b = [lbl for lbl in only_b if _CHANNEL_LABEL_RE.search(lbl)]

        if (coloc_hits_a and coloc_hits_b) or (
            (coloc_hits_a or coloc_hits_b)
            and caption
            and _COLOC_EXPLICIT_RE.search(caption)
        ):
            la_s = ", ".join((coloc_hits_a or only_a)[:2])
            lb_s = ", ".join((coloc_hits_b or only_b)[:2])
            # Distinguish pure channel/merge splits (e.g., DAPI vs Merge) from dual-marker colocalization
            is_channel_split = bool(chan_hits_a and chan_hits_b) and not any(
                re.search(r"\b(?:phalloidin|intact|f-?actin|lifeact)\b", x, re.IGNORECASE)
                for x in (coloc_hits_a + coloc_hits_b)
            ) and not (caption and _COLOC_EXPLICIT_RE.search(caption))
            if is_channel_split:
                return {
                    "hint_type": "multichannel",
                    "reason": f"Distinct fluorescence channel labels ({la_s} vs {lb_s}).",
                    "caption_excerpt": excerpt,
                }
            return {
                "hint_type": "colocalization",
                "reason": f"Distinct stain/marker panel labels ({la_s} vs {lb_s}).",
                "caption_excerpt": excerpt,
            }

        if chan_hits_a or chan_hits_b:
            # One panel explicitly labeled e.g. DAPI/Merge/GFP/Brightfield while the sibling has another label
            if only_a and only_b:
                la_s = ", ".join(only_a[:2])
                lb_s = ", ".join(only_b[:2])
                return {
                    "hint_type": "multichannel",
                    "reason": f"Distinct fluorescence/channel panel labels ({la_s} vs {lb_s}).",
                    "caption_excerpt": excerpt,
                }

    # --- Stage 2: Figure caption semantic cues ---
    if not caption:
        return {"hint_type": None, "reason": "", "caption_excerpt": excerpt}

    # 2a) Spatial transcriptomics / Visium / UMAP / t-SNE multi-gene feature maps
    m_spatial = _SPATIAL_CAPTION_RE.search(caption)
    if m_spatial:
        return {
            "hint_type": "spatial_multigene",
            "reason": f"Figure caption indicates spatial/multi-gene mapping ('{m_spatial.group(0)}').",
            "caption_excerpt": excerpt,
        }

    # 2b) Time-lapse / live-cell imaging / sequential time-point stills
    m_tl_explicit = _TIMELAPSE_EXPLICIT_RE.search(caption)
    if m_tl_explicit:
        return {
            "hint_type": "timelapse",
            "reason": f"Figure caption indicates time-lapse/dynamic imaging ('{m_tl_explicit.group(0)}').",
            "caption_excerpt": excerpt,
        }
    m_tl_tp = _TIMELAPSE_TIMEPOINTS_RE.search(caption)
    if m_tl_tp and _MICROSCOPY_CONTEXT_RE.search(caption):
        # Guard against Western-blot-only time courses that happen to mention imaging elsewhere
        has_wb = bool(_WB_ONLY_RE.search(caption))
        has_explicit_stills = bool(
            re.search(r"\b(?:stills?|frames?|movies?|widefield|airyscan|confocal|live|immunofluorescen\w*)\b", caption, re.IGNORECASE)
        )
        if not has_wb or has_explicit_stills:
            return {
                "hint_type": "timelapse",
                "reason": f"Figure caption describes microscopy time-series ('{m_tl_tp.group(0)}').",
                "caption_excerpt": excerpt,
            }

    # 2c) Colocalization / dual-color immunofluorescence staining of same specimen
    m_coloc = _COLOC_EXPLICIT_RE.search(caption)
    if m_coloc:
        return {
            "hint_type": "colocalization",
            "reason": f"Figure caption indicates colocalization/co-staining ('{m_coloc.group(0)}').",
            "caption_excerpt": excerpt,
        }

    color_tags = {m.group(0).lower() for m in _COLOR_TAG_RE.finditer(caption)}
    if len(color_tags) >= 2 and _MICROSCOPY_CONTEXT_RE.search(caption):
        return {
            "hint_type": "colocalization",
            "reason": "Figure caption describes multi-color fluorescence co-staining of the same field.",
            "caption_excerpt": excerpt,
        }

    # 2d) Multichannel fluorescence split / counterstain
    m_mc = _MULTICHANNEL_CAPTION_RE.search(caption)
    if m_mc:
        return {
            "hint_type": "multichannel",
            "reason": f"Figure caption indicates multichannel/counterstained views ('{m_mc.group(0)}').",
            "caption_excerpt": excerpt,
        }

    if _MICROSCOPY_CONTEXT_RE.search(caption) and re.search(
        r"\b(?:dapi|hoechst|phalloidin)\b", caption, re.IGNORECASE
    ):
        return {
            "hint_type": "multichannel",
            "reason": "Figure caption describes fluorescence microscopy with nuclear/cytoskeletal counterstain.",
            "caption_excerpt": excerpt,
        }

    # 2e) Magnified zoom-in inset / enlarged view
    m_zoom = _ZOOM_CAPTION_RE.search(caption)
    if m_zoom:
        return {
            "hint_type": "zoom_inset",
            "reason": f"Figure caption describes zoomed/magnified inset panels ('{m_zoom.group(0)}').",
            "caption_excerpt": excerpt,
        }

    return {"hint_type": None, "reason": "", "caption_excerpt": excerpt}


def is_cross_figure_spatial_multigene_pair(
    ctx_a: dict[str, Any] | None,
    ctx_b: dict[str, Any] | None,
) -> tuple[bool, str]:
    """Return (True, reason) when BOTH distinct figures' captions explicitly describe
    spatial transcriptomics / Visium / Slide-seq / UMAP multi-gene feature maps."""
    cap_a = _clean_text(str((ctx_a or {}).get("caption") or ""))
    cap_b = _clean_text(str((ctx_b or {}).get("caption") or ""))
    if not cap_a or not cap_b:
        return False, ""
    ma = _SPATIAL_CAPTION_RE.search(cap_a)
    mb = _SPATIAL_CAPTION_RE.search(cap_b)
    if ma and mb:
        return (
            True,
            f"Both figure captions indicate spatial/multi-gene mapping ('{ma.group(0)}' & '{mb.group(0)}').",
        )
    return False, ""
