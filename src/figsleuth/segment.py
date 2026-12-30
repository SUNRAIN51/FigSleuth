"""Composite multi-panel biomedical figure segmentation.

Splits multi-panel figures (e.g., Fig. 2A-F embedded as a single composite JPEG)
into individual sub-panels using recursive uniform-gutter projection, while
protecting single Western blots and fluorescence micrographs from over-splitting.
"""

from __future__ import annotations

import hashlib

import cv2
import numpy as np

from figsleuth.models import AuditConfig, ExtractedImage, Panel


def _detect_background_polarity(gray: np.ndarray) -> tuple[str, float]:
    """Infer whether figure canvas background is light (white paper) or dark (fluorescence)."""
    h, w = gray.shape
    pad = max(2, min(8, min(h, w) // 20))
    border = np.concatenate(
        [
            gray[:pad, :].ravel(),
            gray[-pad:, :].ravel(),
            gray[:, :pad].ravel(),
            gray[:, -pad:].ravel(),
        ]
    )
    med = float(np.median(border))
    if med >= 215.0:
        return "light", med
    if med <= 28.0:
        return "dark", med
    # Ambiguous border (e.g. full-bleed photo without outer margin): still check bright gutters
    return "mixed", med


def _foreground_mask(rgb: np.ndarray, polarity: str, bg_med: float) -> np.ndarray:
    """Boolean mask of non-background foreground pixels."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    chroma = np.max(rgb, axis=2).astype(np.int16) - np.min(rgb, axis=2).astype(np.int16)
    if polarity == "dark":
        return (gray > max(18.0, bg_med + 14.0)) | (chroma > 22)
    # Light or mixed: treat near-pure-white pixels as background gutter
    white_thresh = min(244.0, max(224.0, bg_med - 14.0)) if polarity == "light" else 242.0
    return (gray < white_thresh) | (chroma > 18)


def _trim_box(
    rgb: np.ndarray,
    fg: np.ndarray,
    box: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    """Tightly trim uniform background margins around a candidate box."""
    x0, y0, x1, y1 = box
    sub = fg[y0:y1, x0:x1]
    if sub.size == 0 or not np.any(sub):
        return box
    row_any = np.mean(sub, axis=1) > 0.012
    col_any = np.mean(sub, axis=0) > 0.012
    if not np.any(row_any) or not np.any(col_any):
        return box
    ry0, ry1 = int(np.argmax(row_any)), int(len(row_any) - np.argmax(row_any[::-1]))
    cx0, cx1 = int(np.argmax(col_any)), int(len(col_any) - np.argmax(col_any[::-1]))
    return (x0 + cx0, y0 + ry0, x0 + cx1, y0 + ry1)


def _find_gutter_runs(
    gray_sub: np.ndarray,
    fg_sub: np.ndarray,
    axis: int,
    polarity: str,
    min_panel_dim: int,
) -> list[tuple[int, int]]:
    """Find clean separator gutter intervals along axis (0=horizontal cuts across rows, 1=vertical cuts across cols)."""
    h, w = gray_sub.shape
    span = h if axis == 0 else w
    if span < min_panel_dim * 2 + 4:
        return []

    if axis == 0:
        occ = np.mean(fg_sub, axis=1)
        line_mean = np.mean(gray_sub, axis=1)
        line_std = np.std(gray_sub, axis=1)
    else:
        occ = np.mean(fg_sub, axis=0)
        line_mean = np.mean(gray_sub, axis=0)
        line_std = np.std(gray_sub, axis=0)

    if polarity == "dark":
        # Strict dark gutter criteria to avoid splitting dark regions inside one fluorescence image
        is_gutter = (occ <= 0.004) & (line_mean <= 14.0) & (line_std <= 7.0)
        min_gutter_px = max(5, int(0.008 * span))
    else:
        # Uniform white/off-white separator strip
        is_gutter = (occ <= 0.018) & (line_mean >= 238.0) & (line_std <= 18.0)
        min_gutter_px = max(3, int(0.005 * span))

    # Extract contiguous True runs strictly inside valid interior
    runs: list[tuple[int, int]] = []
    in_run = False
    start = 0
    for idx, val in enumerate(is_gutter):
        if val and not in_run:
            start = idx
            in_run = True
        elif not val and in_run:
            if idx - start >= min_gutter_px:
                runs.append((start, idx))
            in_run = False
    if in_run and span - start >= min_gutter_px:
        runs.append((start, span))

    # Keep only interior gutters that leave viable panels on both sides
    valid_runs = [
        (s, e)
        for s, e in runs
        if s >= int(min_panel_dim * 0.7) and (span - e) >= int(min_panel_dim * 0.7)
    ]
    return valid_runs


def _strip_caption_bands(
    rgb: np.ndarray,
    fg: np.ndarray,
    box: tuple[int, int, int, int],
    min_panel_dim: int,
) -> tuple[int, int, int, int]:
    """Remove thin outer text caption/label strips separated by a white gap from a main panel."""
    x0, y0, x1, y1 = _trim_box(rgb, fg, box)
    h, w = y1 - y0, x1 - x0
    if h < min_panel_dim or w < min_panel_dim:
        return (x0, y0, x1, y1)

    sub_fg = fg[y0:y1, x0:x1]
    row_occ = np.mean(sub_fg, axis=1)

    # Check top thin band (e.g., panel title/letter strip <= 16% height separated by white gap)
    top_limit = int(h * 0.16)
    zero_rows = np.where(row_occ[:top_limit] <= 0.01)[0]
    if len(zero_rows) >= 3:
        gap_end = int(zero_rows[-1]) + 1
        top_band_density = float(np.mean(row_occ[: max(1, int(zero_rows[0]))]))
        main_density = float(np.mean(row_occ[gap_end:]))
        if top_band_density < 0.35 and main_density > 0.45 and (h - gap_end) >= min_panel_dim:
            y0 = y0 + gap_end

    # Re-evaluate bottom thin band (axis label / caption line)
    h = y1 - y0
    sub_fg = fg[y0:y1, x0:x1]
    row_occ = np.mean(sub_fg, axis=1)
    bot_start = int(h * 0.84)
    zero_bot = np.where(row_occ[bot_start:] <= 0.01)[0]
    if len(zero_bot) >= 3:
        gap_start = bot_start + int(zero_bot[0])
        bot_band_density = float(np.mean(row_occ[gap_start + 3 :])) if gap_start + 3 < h else 0.0
        main_density = float(np.mean(row_occ[:gap_start]))
        if bot_band_density < 0.35 and main_density > 0.45 and gap_start >= min_panel_dim:
            y1 = y0 + gap_start

    # Check left & right thin label columns (e.g., Western blot protein names "c-Myc", "Tubulin")
    w = x1 - x0
    sub_fg = fg[y0:y1, x0:x1]
    col_occ = np.mean(sub_fg, axis=0)
    left_limit = int(w * 0.24)
    zero_left = np.where(col_occ[:left_limit] <= 0.01)[0]
    if len(zero_left) >= 3:
        gap_end = int(zero_left[-1]) + 1
        left_density = float(np.mean(col_occ[: max(1, int(zero_left[0]))]))
        main_density = float(np.mean(col_occ[gap_end:]))
        if left_density < 0.40 and main_density > 0.50 and (w - gap_end) >= min_panel_dim:
            x0 = x0 + gap_end

    w = x1 - x0
    sub_fg = fg[y0:y1, x0:x1]
    col_occ = np.mean(sub_fg, axis=0)
    right_start = int(w * 0.76)
    zero_right = np.where(col_occ[right_start:] <= 0.01)[0]
    if len(zero_right) >= 3:
        gap_start = right_start + int(zero_right[0])
        right_density = float(np.mean(col_occ[gap_start + 3 :])) if gap_start + 3 < w else 0.0
        main_density = float(np.mean(col_occ[:gap_start]))
        if right_density < 0.40 and main_density > 0.50 and gap_start >= min_panel_dim:
            x1 = x0 + gap_start

    return _trim_box(rgb, fg, (x0, y0, x1, y1))


def _connected_component_split(
    rgb: np.ndarray,
    gray: np.ndarray,
    fg: np.ndarray,
    box: tuple[int, int, int, int],
    polarity: str,
    min_panel_dim: int,
) -> list[tuple[int, int, int, int]]:
    """Break T-junction / pinwheel composite figures that guillotine cuts cannot separate.

    Uses connected components on the foreground mask (strictly on light/mixed backgrounds)
    to extract solid rectangular photographic sub-panels (>= min_panel_dim with >= 45% fill),
    then recursively refines each extracted block along internal white gutters.
    """
    if polarity == "dark":
        return [box]
    x0, y0, x1, y1 = box
    h, w = y1 - y0, x1 - x0
    if max(h, w) < max(420, min_panel_dim * 4):
        return [box]

    fg_sub = fg[y0:y1, x0:x1].astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(fg_sub, connectivity=4)
    if num_labels <= 2:
        return [box]

    min_area = float(min_panel_dim * min_panel_dim) * 0.55
    parent_area = float(h * w)
    extracted_boxes: list[tuple[int, int, int, int]] = []
    for label_id in range(1, num_labels):
        cx = int(stats[label_id, cv2.CC_STAT_LEFT])
        cy = int(stats[label_id, cv2.CC_STAT_TOP])
        cw = int(stats[label_id, cv2.CC_STAT_WIDTH])
        ch = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        area = float(stats[label_id, cv2.CC_STAT_AREA])
        if cw < min_panel_dim or ch < min_panel_dim:
            continue
        if area < min_area:
            continue
        # Ignore a single giant connected component covering nearly the whole box
        if (cw * ch) > 0.90 * parent_area:
            continue
        fill_ratio = area / max(float(cw * ch), 1.0)
        # Keep genuine solid image panels or composite grids, skip sparse text/border fragments
        if fill_ratio < 0.38:
            continue
        extracted_boxes.append((x0 + cx, y0 + cy, x0 + cx + cw, y0 + cy + ch))

    if len(extracted_boxes) < 2:
        return [box]

    # Refine each extracted component recursively (e.g., an internal grid inside Panel E)
    refined: list[tuple[int, int, int, int]] = []
    for cb in extracted_boxes:
        refined.extend(
            _recursive_split(rgb, gray, fg, cb, polarity, min_panel_dim, depth=1)
        )
    return refined


def _recursive_split(
    rgb: np.ndarray,
    gray: np.ndarray,
    fg: np.ndarray,
    box: tuple[int, int, int, int],
    polarity: str,
    min_panel_dim: int,
    depth: int = 0,
) -> list[tuple[int, int, int, int]]:
    """Recursively split a figure box along clean horizontal/vertical gutters, with T-junction fallback."""
    box = _trim_box(rgb, fg, box)
    x0, y0, x1, y1 = box
    h, w = y1 - y0, x1 - x0
    if depth >= 5 or h < min_panel_dim or w < min_panel_dim:
        return [box]

    gray_sub = gray[y0:y1, x0:x1]
    fg_sub = fg[y0:y1, x0:x1]

    h_runs = _find_gutter_runs(gray_sub, fg_sub, axis=0, polarity=polarity, min_panel_dim=min_panel_dim)
    v_runs = _find_gutter_runs(gray_sub, fg_sub, axis=1, polarity=polarity, min_panel_dim=min_panel_dim)

    if not h_runs and not v_runs:
        if depth <= 2:
            return _connected_component_split(rgb, gray, fg, box, polarity, min_panel_dim)
        return [box]

    # Prefer the axis with stronger/wider gutters (breaks grid layouts cleanly first)
    h_score = sum(e - s for s, e in h_runs) * (1.0 + 0.25 * len(h_runs))
    v_score = sum(e - s for s, e in v_runs) * (1.0 + 0.25 * len(v_runs))
    chosen_axis = 0 if h_score >= v_score else 1
    chosen_runs = h_runs if chosen_axis == 0 else v_runs

    # Build slices between gutter midpoints
    span = h if chosen_axis == 0 else w
    bounds = [0]
    for s, e in chosen_runs:
        bounds.append(s)
        bounds.append(e)
    bounds.append(span)

    children: list[tuple[int, int, int, int]] = []
    for i in range(0, len(bounds) - 1, 2):
        seg_s, seg_e = bounds[i], bounds[i + 1]
        if seg_e - seg_s < min_panel_dim:
            continue
        if chosen_axis == 0:
            child = (x0, y0 + seg_s, x1, y0 + seg_e)
        else:
            child = (x0 + seg_s, y0, x0 + seg_e, y1)
        child_trimmed = _trim_box(rgb, fg, child)
        ch, cw = child_trimmed[3] - child_trimmed[1], child_trimmed[2] - child_trimmed[0]
        if ch >= min_panel_dim and cw >= min_panel_dim:
            children.append(child_trimmed)

    # If splitting produced <= 1 valid child, keep parent as-is
    if len(children) <= 1:
        return [box]

    results: list[tuple[int, int, int, int]] = []
    for child in children:
        results.extend(
            _recursive_split(rgb, gray, fg, child, polarity, min_panel_dim, depth=depth + 1)
        )
    return results


def segment_image_into_panels(
    extracted: ExtractedImage,
    config: AuditConfig,
) -> list[Panel]:
    """Segment an extracted raster figure into individual sub-panels."""
    assert extracted.rgb is not None
    rgb = extracted.rgb
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    polarity, bg_med = _detect_background_polarity(gray)
    fg = _foreground_mask(rgb, polarity, bg_med)

    raw_boxes = _recursive_split(
        rgb=rgb,
        gray=gray,
        fg=fg,
        box=(0, 0, w, h),
        polarity=polarity,
        min_panel_dim=config.min_panel_dim,
    )

    # Deduplicate identical or nested/overlapping boxes (keep finer leaf sub-panels over giant containers)
    deduped_boxes: list[tuple[int, int, int, int]] = []
    # Sort smaller area first so leaf panels win over duplicate/enclosing boxes
    sorted_raw = sorted(
        raw_boxes,
        key=lambda b: (b[2] - b[0]) * (b[3] - b[1]),
    )
    for box in sorted_raw:
        bx0, by0, bx1, by1 = box
        b_area = max(1, (bx1 - bx0) * (by1 - by0))
        skip = False
        for ex0, ey0, ex1, ey1 in deduped_boxes:
            ix0, iy0 = max(bx0, ex0), max(by0, ey0)
            ix1, iy1 = min(bx1, ex1), min(by1, ey1)
            inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            if inter == 0:
                continue
            e_area = max(1, (ex1 - ex0) * (ey1 - ey0))
            iou = inter / float(b_area + e_area - inter)
            overlap_smaller = inter / float(min(b_area, e_area))
            if iou >= 0.55 or overlap_smaller >= 0.72:
                skip = True
                break
        if not skip:
            deduped_boxes.append(box)

    panels: list[Panel] = []
    for idx, box in enumerate(deduped_boxes, start=1):
        refined = _strip_caption_bands(rgb, fg, box, config.min_panel_dim)
        x0, y0, x1, y1 = refined
        pw, ph = x1 - x0, y1 - y0
        if min(pw, ph) < config.min_panel_dim:
            continue
        aspect = max(pw / max(ph, 1), ph / max(pw, 1))
        if aspect > config.max_aspect_ratio:
            continue

        crop = rgb[y0:y1, x0:x1].copy()
        if float(np.std(crop)) < 4.0:
            continue

        # Sort panels later in reading order (top-to-bottom, left-to-right)
        sha = hashlib.sha256(crop.tobytes()).hexdigest()
        panels.append(
            Panel(
                panel_id=f"{extracted.image_id}#P{idx}",
                image_id=extracted.image_id,
                source_path=extracted.source_path,
                source_name=extracted.source_name,
                page_num=extracted.page_num,
                panel_index=idx,
                bbox_in_image=(x0, y0, x1, y1),
                width=pw,
                height=ph,
                sha256=sha,
                rgb=crop,
            )
        )

    # Reading-order sort (row bands of 48px, then left-to-right) and re-index cleanly
    panels.sort(key=lambda p: (p.bbox_in_image[1] // 48, p.bbox_in_image[0]))
    for new_idx, panel in enumerate(panels, start=1):
        panel.panel_index = new_idx
        panel.panel_id = f"{extracted.image_id}#P{new_idx}"

    # Guarantee at least the full image is returned if splitting dropped everything
    if not panels and min(w, h) >= config.min_panel_dim and float(np.std(rgb)) >= 4.0:
        panels.append(
            Panel(
                panel_id=f"{extracted.image_id}#P1",
                image_id=extracted.image_id,
                source_path=extracted.source_path,
                source_name=extracted.source_name,
                page_num=extracted.page_num,
                panel_index=1,
                bbox_in_image=(0, 0, w, h),
                width=w,
                height=h,
                sha256=extracted.sha256,
                rgb=rgb.copy(),
            )
        )

    return panels
