"""Composite multi-panel biomedical figure segmentation.

Splits multi-panel figures (e.g., Fig. 2A-F embedded as a single composite JPEG)
into individual sub-panels using:
1. Outer thin rectangular frame/border stripping (for boxed figures & sub-figures);
2. Adaptive canvas-polarity & uniform constant-color gutter detection (white,
   uniform gray/tinted canvas, black/dark separator bars, and crisp thin dark lines);
3. Recursive guillotine splitting with T-junction connected-component fallback;
4. Asymmetric outer-margin layout step & chunk-consistent borderless abutting seam
   detection for zero-gutter tiled photography composites;

while strictly protecting single Western blots, single fluorescence micrographs,
wound-healing scratch assays, and single charts from over-splitting.
"""

from __future__ import annotations

import hashlib

import cv2
import numpy as np

from figsleuth.models import AuditConfig, ExtractedImage, Panel


def _detect_background_polarity(
    gray: np.ndarray,
    rgb: np.ndarray | None = None,
) -> tuple[str, float, np.ndarray]:
    """Infer figure canvas polarity: 'light', 'dark', 'uniform_gray', or 'mixed'.

    Returns `(polarity, border_gray_median, border_rgb_median)`.
    """
    h, w = gray.shape
    pad = max(2, min(8, min(h, w) // 20))
    border_g = np.concatenate(
        [
            gray[:pad, :].ravel(),
            gray[-pad:, :].ravel(),
            gray[:, :pad].ravel(),
            gray[:, -pad:].ravel(),
        ]
    )
    med = float(np.median(border_g))
    q25, q75 = np.percentile(border_g, [25, 75])
    iqr = float(q75 - q25)

    if rgb is not None:
        border_rgb = np.concatenate(
            [
                rgb[:pad, :, :].reshape(-1, 3),
                rgb[-pad:, :, :].reshape(-1, 3),
                rgb[:, :pad, :].reshape(-1, 3),
                rgb[:, -pad:, :].reshape(-1, 3),
            ],
            axis=0,
        )
        rgb_med = np.median(border_rgb, axis=0).astype(np.float32)
        rgb_q25 = np.percentile(border_rgb, 25, axis=0)
        rgb_q75 = np.percentile(border_rgb, 75, axis=0)
        max_ch_iqr = float(np.max(rgb_q75 - rgb_q25))
        ufrac = float(np.mean(np.max(np.abs(border_rgb.astype(np.float32) - rgb_med), axis=1) <= 10.0))
    else:
        rgb_med = np.array([med, med, med], dtype=np.float32)
        max_ch_iqr = iqr
        ufrac = float(np.mean(np.abs(border_g.astype(np.float32) - med) <= 10.0))

    if med >= 215.0:
        return "light", med, rgb_med
    if med <= 28.0 and iqr <= 22.0:
        return "dark", med, rgb_med
    # Genuine uniform non-white/non-black canvas (e.g., gray slide / PowerPoint canvas),
    # strictly excluding noisy Western blot membranes (iqr >= 10, ufrac < 0.75).
    if 28.0 < med < 215.0 and max_ch_iqr <= 6.0 and ufrac >= 0.82:
        return "uniform_gray", med, rgb_med
    # Ambiguous / full-bleed photo border
    return "mixed", med, rgb_med


def _foreground_mask(
    rgb: np.ndarray,
    gray: np.ndarray,
    polarity: str,
    bg_med: float,
    bg_rgb: np.ndarray,
) -> np.ndarray:
    """Boolean mask of non-background foreground pixels."""
    chroma = np.max(rgb, axis=2).astype(np.int16) - np.min(rgb, axis=2).astype(np.int16)
    if polarity == "dark":
        return (gray > max(18.0, bg_med + 14.0)) | (chroma > 22)
    if polarity == "uniform_gray":
        rgb_diff = np.max(np.abs(rgb.astype(np.float32) - bg_rgb[None, None, :]), axis=2)
        return rgb_diff > 12.0
    # Light or mixed: treat near-pure-white pixels as background gutter
    white_thresh = min(244.0, max(224.0, bg_med - 14.0)) if polarity == "light" else 242.0
    return (gray < white_thresh) | (chroma > 18)


def _trim_box(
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


def _detect_side_border_thickness(
    strip: np.ndarray,
    max_frame: int,
) -> tuple[int, float, float]:
    """Measure uniform outer frame line thickness along one oriented edge (axis 0 = inward).

    Returns `(thickness, frame_median, interior_median)`. Returns `(0, 0, 0)` if no crisp
    thin border line is present.
    """
    n_lines = strip.shape[0]
    if n_lines <= max_frame + 6:
        return 0, 0.0, 0.0

    line0 = strip[0].astype(np.float32)
    med0 = float(np.median(line0))
    # Require >= 82% of the outer line to be consistent with a uniform frame stroke
    inlier0 = float(np.mean(np.abs(line0 - med0) <= 24.0))
    if inlier0 < 0.82:
        return 0, 0.0, 0.0

    thickness = 1
    for k in range(1, max_frame):
        lk = strip[k].astype(np.float32)
        mk = float(np.median(lk))
        if abs(mk - med0) <= 18.0 and float(np.mean(np.abs(lk - med0) <= 26.0)) >= 0.80:
            thickness = k + 1
        else:
            break

    if thickness >= max_frame:
        # Thick uniform band is likely real background/canvas, not a thin rectangular frame
        return 0, 0.0, 0.0

    # Check interior immediately past the thin border (skipping 1px antialias transition)
    int_start = min(n_lines - 1, thickness + 1)
    int_end = min(n_lines, thickness + 6)
    interior = strip[int_start:int_end].astype(np.float32)
    int_med = float(np.median(interior))
    if abs(int_med - med0) < 22.0:
        return 0, 0.0, 0.0

    # Verify a large fraction of the span actually transitions away from the frame color
    jump_frac = float(np.mean(np.abs(np.median(interior, axis=0) - med0) >= 16.0))
    if jump_frac < 0.72:
        return 0, 0.0, 0.0

    return thickness, med0, int_med


def _strip_outer_frame(
    gray: np.ndarray,
    box: tuple[int, int, int, int],
    min_panel_dim: int,
    allow_partial_black: bool = True,
) -> tuple[int, int, int, int]:
    """Strip a single thin rectangular border frame (or partial solid-black edge bars) from a box."""
    x0, y0, x1, y1 = box
    h, w = y1 - y0, x1 - x0
    if min(h, w) < min_panel_dim + 16:
        return box

    sub = gray[y0:y1, x0:x1]
    max_f = max(4, min(14, min(h, w) // 25))

    t_top, m_top, i_top = _detect_side_border_thickness(sub[: max_f + 8, :], max_f)
    t_bot, m_bot, i_bot = _detect_side_border_thickness(sub[-(max_f + 8) :, :][::-1, :], max_f)
    t_left, m_left, i_left = _detect_side_border_thickness(sub[:, : max_f + 8].T, max_f)
    t_right, m_right, i_right = _detect_side_border_thickness(sub[:, -(max_f + 8) :][:, ::-1].T, max_f)

    # Case A: Complete 4-sided rectangular border frame with consistent stroke intensity
    if t_top > 0 and t_bot > 0 and t_left > 0 and t_right > 0:
        meds = [m_top, m_bot, m_left, m_right]
        if max(meds) - min(meds) <= 38.0:
            nx0, ny0 = x0 + t_left, y0 + t_top
            nx1, ny1 = x1 - t_right, y1 - t_bot
            if (nx1 - nx0) >= min_panel_dim and (ny1 - ny0) >= min_panel_dim:
                return (nx0, ny0, nx1, ny1)

    # Case B: Solid pitch-black outer border bars on individual sides of a non-dark figure
    # (e.g., black-gutter composite with black outer frame on left/right only)
    if allow_partial_black:
        nx0, ny0, nx1, ny1 = x0, y0, x1, y1
        if t_top > 0 and m_top <= 18.0 and i_top >= 55.0:
            ny0 += t_top
        if t_bot > 0 and m_bot <= 18.0 and i_bot >= 55.0:
            ny1 -= t_bot
        if t_left > 0 and m_left <= 18.0 and i_left >= 55.0:
            nx0 += t_left
        if t_right > 0 and m_right <= 18.0 and i_right >= 55.0:
            nx1 -= t_right
        if (nx0, ny0, nx1, ny1) != box and (nx1 - nx0) >= min_panel_dim and (ny1 - ny0) >= min_panel_dim:
            return (nx0, ny0, nx1, ny1)

    return box


def _extract_valid_runs(
    mask: np.ndarray,
    min_gutter_px: int,
    span: int,
    min_panel_dim: int,
) -> list[tuple[int, int]]:
    """Convert a 1D boolean gutter mask into interior contiguous `(start, end)` intervals."""
    runs: list[tuple[int, int]] = []
    in_run = False
    start = 0
    for idx, val in enumerate(mask):
        if val and not in_run:
            start = idx
            in_run = True
        elif not val and in_run:
            if idx - start >= min_gutter_px:
                runs.append((start, idx))
            in_run = False
    if in_run and span - start >= min_gutter_px:
        runs.append((start, span))

    margin = int(min_panel_dim * 0.7)
    return [(s, e) for s, e in runs if s >= margin and (span - e) >= margin]


def _bilateral_content_discontinuity(
    rgb_sub: np.ndarray,
    axis: int,
    s: int,
    e: int,
) -> tuple[float, float, float]:
    """Measure RGB step, step-to-local-baseline ratio, and correlation flanking `[s, e)`."""
    arr = rgb_sub.astype(np.float32)
    if axis == 1:
        arr = np.transpose(arr, (1, 0, 2))
    h = arr.shape[0]
    a0, a1 = max(0, s - 4), max(1, s - 1)
    b0, b1 = min(h - 1, e + 1), min(h, e + 4)
    if a1 <= a0 or b1 <= b0:
        return 0.0, 1.0, 1.0
    strip_a = np.mean(arr[a0:a1, :, :], axis=0)
    strip_b = np.mean(arr[b0:b1, :, :], axis=0)
    step = float(np.mean(np.abs(strip_a - strip_b)))

    # Local baseline step at the exact same separation distance inside flanking regions
    sep = max(3, (b0 + b1) // 2 - (a0 + a1) // 2)
    ref_steps: list[float] = []
    for offset in (6, 10, 14):
        if a0 - offset - sep >= 0:
            p1 = np.mean(arr[a0 - offset - sep : a1 - offset - sep, :, :], axis=0)
            p2 = np.mean(arr[a0 - offset : a1 - offset, :, :], axis=0)
            ref_steps.append(float(np.mean(np.abs(p1 - p2))))
        if b1 + offset + sep <= h:
            q1 = np.mean(arr[b0 + offset : b1 + offset, :, :], axis=0)
            q2 = np.mean(arr[b0 + offset + sep : b1 + offset + sep, :, :], axis=0)
            ref_steps.append(float(np.mean(np.abs(q1 - q2))))
    local_base = max(float(np.median(ref_steps)) if ref_steps else 10.0, 3.0)
    step_ratio = step / local_base

    va = strip_a.ravel()
    vb = strip_b.ravel()
    va_c = va - float(np.mean(va))
    vb_c = vb - float(np.mean(vb))
    denom = float(np.sqrt(np.sum(va_c * va_c) * np.sum(vb_c * vb_c)))
    corr = float(np.sum(va_c * vb_c) / denom) if denom > 1e-3 else 1.0
    return step, step_ratio, corr


def _find_gutter_runs(
    rgb_sub: np.ndarray,
    gray_sub: np.ndarray,
    fg_sub: np.ndarray,
    axis: int,
    polarity: str,
    bg_med: float,
    bg_rgb: np.ndarray,
    min_panel_dim: int,
) -> list[tuple[int, int]]:
    """Find clean separator gutter intervals along axis (0=horizontal cuts, 1=vertical cuts).

    Handles white/off-white gutters (on any polarity, including dark fluorescence composites),
    uniform gray/tinted canvas gutters, solid black gutters, crisp thin dark divider lines,
    and sharp constant-color internal separator bars.
    """
    h, w = gray_sub.shape
    span = h if axis == 0 else w
    if span < min_panel_dim * 2 + 4:
        return []

    reduce_axis = 1 if axis == 0 else 0
    occ = np.mean(fg_sub, axis=reduce_axis)
    line_mean = np.mean(gray_sub, axis=reduce_axis)
    line_std = np.std(gray_sub, axis=reduce_axis)
    chroma_sub = np.max(rgb_sub, axis=2).astype(np.int16) - np.min(rgb_sub, axis=2).astype(np.int16)

    # 1) White / off-white separator strip (checked across ALL polarities!)
    if polarity == "dark":
        white_frac = np.mean((gray_sub >= 228) & (chroma_sub <= 18), axis=reduce_axis)
        is_white = (white_frac >= 0.96) & (line_mean >= 236.0) & (line_std <= 16.0)
        white_runs = _extract_valid_runs(is_white, max(3, int(0.005 * span)), span, min_panel_dim)
    else:
        white_occ = np.mean((gray_sub < 228) | (chroma_sub > 18), axis=reduce_axis)
        is_white = (white_occ <= 0.018) & (line_mean >= 238.0) & (line_std <= 18.0)
        if polarity == "light":
            is_white = is_white | ((occ <= 0.018) & (line_mean >= 238.0) & (line_std <= 18.0))
        white_runs = _extract_valid_runs(is_white, max(3, int(0.005 * span)), span, min_panel_dim)
    if white_runs:
        return white_runs

    # 2) Uniform gray / tinted canvas gutter when the figure canvas itself is uniform non-white
    if polarity == "uniform_gray":
        is_canvas = (
            (occ <= 0.018)
            & (line_std <= 9.0)
            & (np.abs(line_mean - bg_med) <= 12.0)
        )
        canvas_runs = _extract_valid_runs(is_canvas, max(3, int(0.005 * span)), span, min_panel_dim)
        if canvas_runs:
            return canvas_runs

    # 3) Dark / black separator gutter
    if polarity == "dark":
        # Strict dark gutter criteria to avoid splitting dark empty space inside one fluorescence panel
        is_dark = (occ <= 0.004) & (line_mean <= 14.0) & (line_std <= 7.0)
        dark_runs = _extract_valid_runs(is_dark, max(5, int(0.008 * span)), span, min_panel_dim)
        if dark_runs:
            return dark_runs
    else:
        # On light/mixed/uniform_gray figures, detect both thick black gutters (e.g. Fig 2a-d)
        # AND crisp 1-3px dark divider lines (robust to a perpendicular white gutter crossing!).
        dark_frac = np.mean(gray_sub <= 38, axis=reduce_axis)
        white_cross_frac = np.mean(gray_sub >= 242, axis=reduce_axis)
        # Either >=90% pure dark, or >=86% dark + rest is perpendicular white gutter
        is_dark_line = (
            ((dark_frac >= 0.90) | ((dark_frac >= 0.85) & ((dark_frac + white_cross_frac) >= 0.96)))
            | ((line_mean <= 18.0) & (line_std <= 10.0))
        )
        cand_dark = _extract_valid_runs(is_dark_line, 1, span, min_panel_dim)
        if cand_dark:
            # Verify bilateral contrast and (for ultra-thin 1-3px lines) photographic discontinuity
            g_ds = gray_sub[::2, ::2] if min(h, w) >= 200 else gray_sub
            gx = cv2.Sobel(g_ds, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(g_ds, cv2.CV_32F, 0, 1, ksize=3)
            flat_ratio = float(np.mean(np.sqrt(gx * gx + gy * gy) < 3.0))
            verified_dark: list[tuple[int, int]] = []
            for s, e in cand_dark:
                b0, b1 = max(0, s - 24), max(1, s - 3)
                a0, a1 = min(span - 1, e + 3), min(span, e + 24)
                pre_mean = float(np.mean(line_mean[b0:b1])) if b1 > b0 else 0.0
                post_mean = float(np.mean(line_mean[a0:a1])) if a1 > a0 else 0.0
                if pre_mean < 60.0 or post_mean < 60.0:
                    continue
                if e - s <= 3:
                    # Guard against chart axes / table borders & 1px wound-healing scratch lines
                    if flat_ratio > 0.65:
                        continue
                    step, step_ratio, corr = _bilateral_content_discontinuity(rgb_sub, axis, s, e)
                    if step_ratio < 1.55 or (step < 18.0 and corr > 0.45):
                        continue
                verified_dark.append((s, e))
            if verified_dark:
                return verified_dark

    # 4) Internal constant-color gray/tinted separator strip on non-uniform/mixed figures
    # Strict flatness (per-channel std <= 3.5) + bilateral contrast step so Western blots never split
    if polarity != "dark":
        rgb_line_std = np.max(np.std(rgb_sub.astype(np.float32), axis=reduce_axis), axis=1)
        is_flat_bar = (rgb_line_std <= 3.5) & (line_mean >= 30.0) & (line_mean <= 237.0)
        cand_flat = _extract_valid_runs(is_flat_bar, max(4, int(0.006 * span)), span, min_panel_dim)
        if cand_flat:
            verified_flat: list[tuple[int, int]] = []
            for s, e in cand_flat:
                bar_mean = float(np.mean(line_mean[s:e]))
                b0, b1 = max(0, s - 20), max(1, s - 4)
                a0, a1 = min(span - 1, e + 4), min(span, e + 20)
                pre_slice = gray_sub[b0:b1, :] if axis == 0 else gray_sub[:, b0:b1]
                post_slice = gray_sub[a0:a1, :] if axis == 0 else gray_sub[:, a0:a1]
                if pre_slice.size == 0 or post_slice.size == 0:
                    continue
                pre_diff = float(np.mean(np.abs(pre_slice.astype(np.float32) - bar_mean)))
                post_diff = float(np.mean(np.abs(post_slice.astype(np.float32) - bar_mean)))
                pre_std = float(np.std(pre_slice))
                post_std = float(np.std(post_slice))
                if pre_diff >= 16.0 and post_diff >= 16.0 and pre_std >= 12.0 and post_std >= 12.0:
                    verified_flat.append((s, e))
            if verified_flat:
                return verified_flat

    return []


def _find_margin_step_cuts(
    rgb_sub: np.ndarray,
    gray_sub: np.ndarray,
    axis: int,
    polarity: str,
    bg_rgb: np.ndarray,
    min_panel_dim: int,
) -> list[tuple[int, int]]:
    """Detect T-junction layout row/col transitions via outer-margin occupancy steps.

    For asymmetric zero-gutter layouts (e.g., 2+2+1 figures where the bottom panel is
    centered with wide white/gray outer margins while the upper rows span full width),
    detects sustained abrupt jumps in outer canvas margin backed by a crisp seam gradient
    and dense photographic interior fill (strictly rejecting bar charts/diagrams).
    """
    if polarity == "dark":
        return []
    arr = rgb_sub if axis == 0 else np.transpose(rgb_sub, (1, 0, 2))
    g = gray_sub if axis == 0 else gray_sub.T
    h, w = g.shape
    if h < max(300, min_panel_dim * 2 + 40) or w < max(240, min_panel_dim * 2):
        return []

    if polarity == "uniform_gray":
        is_bg = np.max(np.abs(arr.astype(np.float32) - bg_rgb[None, None, :]), axis=2) <= 12.0
    else:
        chroma = np.max(arr, axis=2).astype(np.int16) - np.min(arr, axis=2).astype(np.int16)
        is_bg = (g >= 243) & (chroma <= 15)

    # Outer contiguous background runs from left and right edges of each row
    non_bg = ~is_bg
    has_fg = np.any(non_bg, axis=1)
    left_run = np.where(has_fg, np.argmax(non_bg, axis=1), w)
    right_run = np.where(has_fg, np.argmax(non_bg[:, ::-1], axis=1), w)
    margin_frac = (left_run + right_run).astype(np.float32) / float(w)
    # Interior fill density inside the active span [left_run .. w - right_run]
    active_w = np.maximum(1, w - left_run - right_run)
    interior_fill = np.sum(non_bg, axis=1).astype(np.float32) / active_w.astype(np.float32)

    # Compare sustained 40px window before vs 40px window after each row
    win = 40
    gap = 4
    margin_lim = max(min_panel_dim, int(min_panel_dim * 0.9))
    if h < 2 * (margin_lim + win):
        return []

    d1 = np.mean(np.abs(arr[1:].astype(np.float32) - arr[:-1].astype(np.float32)), axis=(1, 2))
    med_d1 = max(float(np.median(d1)), 2.5)

    candidates: list[tuple[float, int]] = []
    # Scan coarsely then refine to exact jump row
    step_scan = 4
    for y in range(margin_lim, h - margin_lim, step_scan):
        pre = margin_frac[max(0, y - win - gap) : max(1, y - gap)]
        post = margin_frac[min(h - 1, y + gap) : min(h, y + gap + win)]
        if pre.size < 25 or post.size < 25:
            continue
        m_pre = float(np.median(pre))
        m_post = float(np.median(post))
        delta = abs(m_post - m_pre)
        if delta < 0.22:
            continue
        # Both sides must be stable rectangular blocks, not a sloped/irregular contour
        iqr_pre = float(np.percentile(pre, 75) - np.percentile(pre, 25))
        iqr_post = float(np.percentile(post, 75) - np.percentile(post, 25))
        if iqr_pre > 0.07 or iqr_post > 0.07:
            continue
        # Both sides must have dense photographic interior (rejects charts & schematics)
        fill_pre = float(np.median(interior_fill[max(0, y - win - gap) : max(1, y - gap)]))
        fill_post = float(np.median(interior_fill[min(h - 1, y + gap) : min(h, y + gap + win)]))
        if fill_pre < 0.85 or fill_post < 0.85:
            continue

        # Refine exact seam coordinate inside [y - 6 .. y + 6] by max margin jump + d1 peak
        r0, r1 = max(margin_lim, y - 6), min(h - margin_lim, y + 7)
        best_y = y
        best_score = -1.0
        for ry in range(r0, r1):
            mjump = abs(float(margin_frac[min(h - 1, ry + 2)]) - float(margin_frac[max(0, ry - 2)]))
            local_d1 = float(np.max(d1[max(0, ry - 2) : min(len(d1), ry + 3)]))
            sc = mjump * 100.0 + local_d1
            if sc > best_score:
                best_score = sc
                best_y = ry

        # CRITICAL T-JUNCTION GUARD: verify the seam discontinuity ALSO holds inside the
        # overlapping foreground span (pixels that are foreground on BOTH sides of the cut!).
        # This rejects slicing vertically through the upper panels along the left/right edges
        # of a narrower bottom panel (where the upper panels are continuous with zero seam!).
        pre_fg = np.mean(non_bg[max(0, best_y - 12) : max(1, best_y - 3), :], axis=0) > 0.5
        post_fg = np.mean(non_bg[min(h - 1, best_y + 4) : min(h, best_y + 13), :], axis=0) > 0.5
        ov_mask = pre_fg & post_fg
        if int(np.sum(ov_mask)) < max(40, int(min_panel_dim * 0.5)):
            continue
        ov_arr = arr[:, ov_mask, :].astype(np.float32)
        ov_d1 = np.mean(np.abs(ov_arr[1:] - ov_arr[:-1]), axis=(1, 2))
        ov_pk = float(np.max(ov_d1[max(0, best_y - 3) : min(len(ov_d1), best_y + 4)]))
        b_lo = ov_d1[max(0, best_y - 26) : max(0, best_y - 6)]
        b_hi = ov_d1[min(len(ov_d1), best_y + 7) : min(len(ov_d1), best_y + 27)]
        ov_base_arr = np.concatenate([b_lo, b_hi]) if (b_lo.size + b_hi.size) > 0 else ov_d1
        ov_base = max(float(np.median(ov_base_arr)), 2.5)
        if ov_pk < max(14.0, ov_base * 2.4):
            continue

        pk_d1 = float(np.max(d1[max(0, best_y - 3) : min(len(d1), best_y + 4)]))
        if pk_d1 >= max(14.0, med_d1 * 2.2):
            candidates.append((delta * ov_pk, best_y))

    if not candidates:
        return []

    # Non-maximum suppression
    candidates.sort(reverse=True)
    selected: list[int] = []
    for _, cy in candidates:
        if all(abs(cy - prev) >= min_panel_dim for prev in selected):
            selected.append(cy)
    selected.sort()
    return [(max(0, cy - 1), min(h, cy + 2)) for cy in selected]


def _find_abutting_seam_cuts(
    rgb_sub: np.ndarray,
    gray_sub: np.ndarray,
    axis: int,
    min_panel_dim: int,
    n_chunks: int = 5,
) -> list[tuple[int, int]]:
    """Detect zero-gutter straight abutting photographic seams via chunk-consistent sharpness.

    Divides the orthogonal span into `n_chunks` equal segments and measures exact ±1px
    localized edge sharpness against BOTH immediate shoulders (±3..±8px, rejecting wavy/blurry
    biological tissue boundaries) AND wide local baselines (±6..±24px), combined with
    bilateral cross-seam step/decorrelation and tiled-panel geometry guards.
    """
    arr = rgb_sub.astype(np.float32) if axis == 0 else np.transpose(rgb_sub, (1, 0, 2)).astype(np.float32)
    g = gray_sub if axis == 0 else gray_sub.T
    h, w, _ = arr.shape
    # Restrict zero-gutter abutting seam splitting to large unsplit composite blocks
    # (never already-segmented single leaf micrographs like 289x386 fluorescence panels).
    min_child_span = max(min_panel_dim * 2, 220)
    if h < max(520, min_panel_dim * 5) or w < max(240, min_panel_dim * 3):
        return []

    # Reject white-canvas charts / diagrams (handled by white gutters + connected components)
    if float(np.mean(g >= 242)) > 0.42:
        return []
    # Reject dark-field single fluorescence micrographs (multi-panel fluorescence grids use white/black gutters)
    if float(np.median(g)) <= 45.0 and float(np.percentile(g, 75)) <= 90.0:
        return []
    # Reject flat vector graphics (e.g., Kaplan-Meier / bar plots on gray canvas)
    g_ds = g[::2, ::2] if min(h, w) >= 240 else g
    gx = cv2.Sobel(g_ds, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_ds, cv2.CV_32F, 0, 1, ksize=3)
    if float(np.mean(np.sqrt(gx * gx + gy * gy) < 3.0)) > 0.62:
        return []

    # Fast Stage 4a: compute ONLY 1px gradient impulse sharpness per chunk first.
    # >99% of lines fail this fast pre-filter, avoiding expensive 3D cross-seam correlation.
    d_gap = 7  # 3px before vs 3px after across a 4px seam gap (bridges 0-3px dividers)
    n = (h - 2) - d_gap  # index i corresponds to candidate seam row y = i + 5
    edge_frac = 0.16 if (h / float(max(w, 1))) >= 2.2 else 0.22
    margin = max(min_child_span, int(h * edge_frac))
    if n <= margin * 2 + 10:
        return []

    d1_map = np.mean(np.abs(arr[1:] - arr[:-1]), axis=2)  # (h - 1, w)
    edges = np.linspace(0, w, n_chunks + 1, dtype=int)
    chunk_sh_ratio = np.zeros((n, n_chunks), dtype=np.float32)
    chunk_wb_ratio = np.zeros((n, n_chunks), dtype=np.float32)
    chunk_core_val = np.zeros((n, n_chunks), dtype=np.float32)

    idx = np.arange(n)
    sl0, sl1 = np.clip(idx - 8, 0, n), np.clip(idx - 2, 0, n)
    sr0, sr1 = np.clip(idx + 3, 0, n), np.clip(idx + 9, 0, n)
    s_cnt = np.maximum((sl1 - sl0) + (sr1 - sr0), 1)

    def _robust_flank_median(vec: np.ndarray, pad: int = 24, gap_px: int = 6) -> np.ndarray:
        """Rolling median over flanking windows [i-pad..i-gap] U [i+gap+1..i+pad] (immune to nearby label boxes)."""
        padded = np.pad(vec, (pad, pad), mode="edge")
        win = np.lib.stride_tricks.sliding_window_view(padded, 2 * pad + 1)
        flanks = np.concatenate([win[:, : pad - gap_px], win[:, pad + gap_px + 1 :]], axis=1)
        return np.median(flanks, axis=1).astype(np.float32)

    for c in range(n_chunks):
        c0, c1 = int(edges[c]), int(edges[c + 1])
        if c1 <= c0:
            continue
        d1_c = d1_map[:, c0:c1].mean(axis=1)
        d1_aligned = d1_c[4 : 4 + n]
        core = np.maximum(d1_c[3 : 3 + n], np.maximum(d1_aligned, d1_c[5 : 5 + n]))
        d1_cs = np.concatenate([[0.0], np.cumsum(d1_aligned)])
        sh_base = ((d1_cs[sl1] - d1_cs[sl0]) + (d1_cs[sr1] - d1_cs[sr0])) / s_cnt
        wb_base = _robust_flank_median(d1_aligned, pad=24, gap_px=6)
        chunk_core_val[:, c] = core
        chunk_sh_ratio[:, c] = core / np.maximum(sh_base, 1.5)
        chunk_wb_ratio[:, c] = core / np.maximum(wb_base, 1.5)

    s_sh = np.sort(chunk_sh_ratio, axis=1)
    s_wb = np.sort(chunk_wb_ratio, axis=1)
    s_core = np.sort(chunk_core_val, axis=1)
    sh_4, sh_med = s_sh[:, 1], s_sh[:, 2]
    wb_4, wb_med = s_wb[:, 1], s_wb[:, 2]
    core_4 = s_core[:, 1]

    valid = np.zeros(n, dtype=bool)
    valid[margin : n - margin] = True
    is_elongated = (h / float(max(w, 1))) >= 1.28

    pre_sharp = (sh_4 >= 1.65) & (sh_med >= 2.05) & (wb_4 >= 2.00) & (core_4 >= 5.0)
    pre_bisect = (
        is_elongated
        & (sh_4 >= 1.32)
        & (sh_med >= 1.85)
        & (wb_4 >= 1.80)
        & (wb_med >= 2.30)
        & (core_4 >= 5.0)
    )
    cand_indices = np.where(valid & (pre_sharp | pre_bisect))[0]
    if cand_indices.size == 0:
        return []

    # Stage 4b: evaluate bilateral cross-seam step & RGB correlation ONLY on surviving candidates!
    cs = np.concatenate([np.zeros((1, w, 3), dtype=np.float32), np.cumsum(arr, axis=0)], axis=0)
    s3 = (cs[3:] - cs[:-3]) / 3.0  # shape (h - 2, w, 3)

    scored_cands: list[tuple[float, int]] = []
    for ci in cand_indices:
        i = int(ci)
        # Local neighborhood [i-22 .. i+22] for step baseline
        lo = max(0, i - 22)
        hi = min(n, i + 23)
        sub_a = s3[lo:hi]
        sub_b = s3[lo + d_gap : hi + d_gap]
        sub_diff = np.mean(np.abs(sub_a - sub_b), axis=2)  # (hi - lo, w)
        rel_i = i - lo

        srs: list[float] = []
        svs: list[float] = []
        cvs: list[float] = []
        for c in range(n_chunks):
            c0, c1 = int(edges[c]), int(edges[c + 1])
            if c1 <= c0:
                continue
            prof = sub_diff[:, c0:c1].mean(axis=1)
            flank_l = prof[: max(0, rel_i - 6)]
            flank_r = prof[min(len(prof), rel_i + 7) :]
            flanks = np.concatenate([flank_l, flank_r]) if (flank_l.size + flank_r.size) > 0 else prof
            base_s = max(float(np.median(flanks)), 2.5)
            sv = float(np.max(prof[max(0, rel_i - 1) : min(len(prof), rel_i + 2)]))
            svs.append(sv)
            srs.append(sv / base_s)

            # Min RGB correlation over ±1px around candidate i
            c_min = 1.0
            for k in range(max(0, i - 1), min(n, i + 2)):
                ac = s3[k, c0:c1, :].ravel()
                bc = s3[k + d_gap, c0:c1, :].ravel()
                ac_m = ac - float(np.mean(ac))
                bc_m = bc - float(np.mean(bc))
                den = float(np.sqrt(np.sum(ac_m * ac_m) * np.sum(bc_m * bc_m)))
                corr = float(np.sum(ac_m * bc_m) / den) if den > 100.0 else 0.5
                if corr < c_min:
                    c_min = corr
            cvs.append(c_min)

        if len(srs) < n_chunks:
            continue
        srs.sort()
        svs.sort()
        cvs.sort()
        sr_4_v, sr_med_v = srs[1], srs[2]
        sv_4_v = svs[1]
        cv_4_v = cvs[-2]

        ok_sharp = bool(
            pre_sharp[i]
            and sv_4_v >= 10.0
            and ((sr_4_v >= 1.45 and sr_med_v >= 1.65) or (cv_4_v <= 0.45 and float(core_4[i]) >= 12.0))
        )
        ok_bisect = bool(
            pre_bisect[i]
            and sv_4_v >= 22.0
            and (cv_4_v <= 0.42 or float(wb_4[i]) >= 2.00)
        )
        if ok_sharp or ok_bisect:
            sc = float(sh_med[i] * wb_med[i] + sh_4[i] * wb_4[i])
            scored_cands.append((sc, i))

    if not scored_cands:
        return []

    scored_cands.sort(reverse=True)
    cuts: list[int] = []
    min_sep = max(min_child_span, 120)
    parent_aspect = max(h / float(max(w, 1)), w / float(max(h, 1)))
    max_child_aspect = max(3.2, parent_aspect * 1.15)
    used_idx: list[int] = []

    for _, best_i in scored_cands:
        if any(abs(best_i - prev) <= min_sep for prev in used_idx):
            continue
        y_center = best_i + 5
        d1_full = d1_map[max(0, y_center - 2) : min(h - 1, y_center + 3), :].mean(axis=1)
        y_exact = max(0, y_center - 2) + int(np.argmax(d1_full)) + 1
        # Verify straight-line collinearity across chunks inside a tight ±5px band
        # (rejects tilted biological vessels / channels without getting pulled by label boxes 6-9px away).
        w_lo, w_hi = max(0, y_exact - 5), min(h - 1, y_exact + 5)
        aligned_chunks = 0
        for c in range(n_chunks):
            c0, c1 = int(edges[c]), int(edges[c + 1])
            if c1 <= c0 or w_hi <= w_lo:
                continue
            loc = d1_map[w_lo:w_hi, c0:c1].mean(axis=1)
            pk_y = w_lo + int(np.argmax(loc)) + 1
            if abs(pk_y - y_exact) <= 2:
                aligned_chunks += 1
        if aligned_chunks < 2:
            continue
        # Verify genuine content discontinuity strictly outside the 1-2px stroke at y_exact
        # (rejects 1px black annotation/wound-healing lines drawn on a single continuous photo)
        b_step, b_ratio, b_corr = _bilateral_content_discontinuity(
            rgb_sub, axis, max(0, y_exact - 1), min(h, y_exact + 1)
        )
        if b_ratio < 1.35 and b_corr > 0.35 and b_step < 24.0:
            continue
        left_h = y_exact
        right_h = h - y_exact
        if min(left_h, right_h) >= min_child_span:
            asp_l = max(left_h / float(max(w, 1)), w / float(max(left_h, 1)))
            asp_r = max(right_h / float(max(w, 1)), w / float(max(right_h, 1)))
            if asp_l <= max_child_aspect and asp_r <= max_child_aspect:
                cuts.append(y_exact)
                used_idx.append(best_i)
                if len(cuts) >= 5:
                    break

    cuts.sort()
    return [(max(0, y - 1), min(h, y + 1)) for y in cuts]


def _strip_caption_bands(
    fg: np.ndarray,
    box: tuple[int, int, int, int],
    min_panel_dim: int,
) -> tuple[int, int, int, int]:
    """Remove thin outer text caption/label strips separated by a clean gap from a main panel."""
    x0, y0, x1, y1 = _trim_box(fg, box)
    h, w = y1 - y0, x1 - x0
    if h < min_panel_dim or w < min_panel_dim:
        return (x0, y0, x1, y1)

    sub_fg = fg[y0:y1, x0:x1]
    row_occ = np.mean(sub_fg, axis=1)

    # Top thin band (e.g., panel title/letter strip <= 16% height separated by clean gap)
    top_limit = int(h * 0.16)
    zero_rows = np.where(row_occ[:top_limit] <= 0.01)[0]
    if len(zero_rows) >= 3:
        gap_end = int(zero_rows[-1]) + 1
        top_band_density = float(np.mean(row_occ[: max(1, int(zero_rows[0]))]))
        main_density = float(np.mean(row_occ[gap_end:]))
        if top_band_density < 0.35 and main_density > 0.45 and (h - gap_end) >= min_panel_dim:
            y0 = y0 + gap_end

    # Bottom thin band (axis label / caption line)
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

    # Left & right thin label columns (e.g., Western blot protein names "c-Myc", "Tubulin")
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

    return _trim_box(fg, (x0, y0, x1, y1))


def _connected_component_split(
    rgb: np.ndarray,
    gray: np.ndarray,
    fg: np.ndarray,
    box: tuple[int, int, int, int],
    polarity: str,
    bg_med: float,
    bg_rgb: np.ndarray,
    min_panel_dim: int,
) -> list[tuple[int, int, int, int]]:
    """Break T-junction / pinwheel composite figures that guillotine cuts cannot separate.

    Uses connected components on the foreground mask (strictly on light/uniform_gray/mixed
    backgrounds) to extract solid rectangular photographic sub-panels (>= min_panel_dim with
    >= 38% fill), then recursively refines each extracted block.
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

    refined: list[tuple[int, int, int, int]] = []
    for cb in extracted_boxes:
        refined.extend(
            _recursive_split(rgb, gray, fg, cb, polarity, bg_med, bg_rgb, min_panel_dim, depth=1)
        )
    return refined


def _split_box_along_runs(
    fg: np.ndarray,
    box: tuple[int, int, int, int],
    axis: int,
    runs: list[tuple[int, int]],
    min_panel_dim: int,
) -> list[tuple[int, int, int, int]]:
    """Slice a box between separator runs along `axis` and trim resulting child boxes."""
    x0, y0, x1, y1 = box
    span = (y1 - y0) if axis == 0 else (x1 - x0)
    bounds = [0]
    for s, e in runs:
        bounds.append(s)
        bounds.append(e)
    bounds.append(span)

    children: list[tuple[int, int, int, int]] = []
    for i in range(0, len(bounds) - 1, 2):
        seg_s, seg_e = bounds[i], bounds[i + 1]
        if seg_e - seg_s < min_panel_dim:
            continue
        if axis == 0:
            child = (x0, y0 + seg_s, x1, y0 + seg_e)
        else:
            child = (x0 + seg_s, y0, x0 + seg_e, y1)
        child_trimmed = _trim_box(fg, child)
        ch, cw = child_trimmed[3] - child_trimmed[1], child_trimmed[2] - child_trimmed[0]
        if ch >= min_panel_dim and cw >= min_panel_dim:
            children.append(child_trimmed)
    return children


def _recursive_split(
    rgb: np.ndarray,
    gray: np.ndarray,
    fg: np.ndarray,
    box: tuple[int, int, int, int],
    polarity: str,
    bg_med: float,
    bg_rgb: np.ndarray,
    min_panel_dim: int,
    depth: int = 0,
) -> list[tuple[int, int, int, int]]:
    """Recursively split a figure box along gutters, T-junctions, layout steps, and abutting seams."""
    box = _trim_box(fg, box)
    # Strip any thin rectangular border frame wrapping a figure or boxed sub-figure
    unframed = _strip_outer_frame(
        gray,
        box,
        min_panel_dim=min_panel_dim,
        allow_partial_black=(polarity != "dark"),
    )
    if unframed != box:
        box = _trim_box(fg, unframed)

    x0, y0, x1, y1 = box
    h, w = y1 - y0, x1 - x0
    if depth >= 5 or h < min_panel_dim or w < min_panel_dim:
        return [box]

    rgb_sub = rgb[y0:y1, x0:x1]
    gray_sub = gray[y0:y1, x0:x1]
    fg_sub = fg[y0:y1, x0:x1]

    # Stage 1: Clean uniform gutters (white, uniform gray canvas, black, crisp thin dark lines)
    h_runs = _find_gutter_runs(
        rgb_sub, gray_sub, fg_sub, axis=0, polarity=polarity, bg_med=bg_med, bg_rgb=bg_rgb, min_panel_dim=min_panel_dim
    )
    v_runs = _find_gutter_runs(
        rgb_sub, gray_sub, fg_sub, axis=1, polarity=polarity, bg_med=bg_med, bg_rgb=bg_rgb, min_panel_dim=min_panel_dim
    )

    if h_runs or v_runs:
        h_score = sum(e - s for s, e in h_runs) * (1.0 + 0.25 * len(h_runs))
        v_score = sum(e - s for s, e in v_runs) * (1.0 + 0.25 * len(v_runs))
        chosen_axis = 0 if h_score >= v_score else 1
        chosen_runs = h_runs if chosen_axis == 0 else v_runs
        children = _split_box_along_runs(fg, box, chosen_axis, chosen_runs, min_panel_dim)
        if len(children) > 1:
            results: list[tuple[int, int, int, int]] = []
            for child in children:
                results.extend(
                    _recursive_split(rgb, gray, fg, child, polarity, bg_med, bg_rgb, min_panel_dim, depth=depth + 1)
                )
            return results

    # Stage 2: T-junction / pinwheel connected-component fallback (white or uniform_gray canvas)
    if depth <= 2:
        cc_boxes = _connected_component_split(
            rgb, gray, fg, box, polarity, bg_med, bg_rgb, min_panel_dim
        )
        if len(cc_boxes) > 1:
            return cc_boxes

    # Stage 3: Asymmetric outer-margin layout step (breaks zero-gutter 2+2+1 / 2+1 T-junctions)
    if depth <= 3:
        h_steps = _find_margin_step_cuts(rgb_sub, gray_sub, axis=0, polarity=polarity, bg_rgb=bg_rgb, min_panel_dim=min_panel_dim)
        v_steps = _find_margin_step_cuts(rgb_sub, gray_sub, axis=1, polarity=polarity, bg_rgb=bg_rgb, min_panel_dim=min_panel_dim)
        if h_steps or v_steps:
            chosen_axis = 0 if len(h_steps) >= len(v_steps) else 1
            chosen_runs = h_steps if chosen_axis == 0 else v_steps
            children = _split_box_along_runs(fg, box, chosen_axis, chosen_runs, min_panel_dim)
            if len(children) > 1:
                results = []
                for child in children:
                    results.extend(
                        _recursive_split(rgb, gray, fg, child, polarity, bg_med, bg_rgb, min_panel_dim, depth=depth + 1)
                    )
                return results

    # Stage 4: Chunk-consistent straight borderless abutting seam fallback (zero-gutter tiled photos)
    if depth <= 3:
        h_seams = _find_abutting_seam_cuts(rgb_sub, gray_sub, axis=0, min_panel_dim=min_panel_dim)
        v_seams = _find_abutting_seam_cuts(rgb_sub, gray_sub, axis=1, min_panel_dim=min_panel_dim)
        if h_seams or v_seams:
            chosen_axis = 0 if len(h_seams) >= len(v_seams) else 1
            chosen_runs = h_seams if chosen_axis == 0 else v_seams
            children = _split_box_along_runs(fg, box, chosen_axis, chosen_runs, min_panel_dim)
            if len(children) > 1:
                results = []
                for child in children:
                    results.extend(
                        _recursive_split(rgb, gray, fg, child, polarity, bg_med, bg_rgb, min_panel_dim, depth=depth + 1)
                    )
                return results

    return [box]


def segment_image_into_panels(
    extracted: ExtractedImage,
    config: AuditConfig,
) -> list[Panel]:
    """Segment an extracted raster figure into individual sub-panels."""
    assert extracted.rgb is not None
    rgb = extracted.rgb
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Strip any full-image outer rectangular border frame BEFORE inferring canvas polarity,
    # so a thin dark outer box around a light/gray canvas doesn't distort background detection.
    init_box = _strip_outer_frame(
        gray,
        (0, 0, w, h),
        min_panel_dim=config.min_panel_dim,
        allow_partial_black=False,
    )
    ix0, iy0, ix1, iy1 = init_box
    polarity, bg_med, bg_rgb = _detect_background_polarity(
        gray[iy0:iy1, ix0:ix1],
        rgb[iy0:iy1, ix0:ix1],
    )
    fg = _foreground_mask(rgb, gray, polarity, bg_med, bg_rgb)

    raw_boxes = _recursive_split(
        rgb=rgb,
        gray=gray,
        fg=fg,
        box=init_box,
        polarity=polarity,
        bg_med=bg_med,
        bg_rgb=bg_rgb,
        min_panel_dim=config.min_panel_dim,
    )

    # Deduplicate identical or nested/overlapping boxes (keep finer leaf sub-panels over giant containers)
    deduped_boxes: list[tuple[int, int, int, int]] = []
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

    def _project_to_page(
        box_xyxy: tuple[int, int, int, int],
    ) -> tuple[float, float, float, float] | None:
        if extracted.bbox_on_page is None or w <= 0 or h <= 0:
            return None
        ex0, ey0, ex1, ey1 = extracted.bbox_on_page
        sx = (ex1 - ex0) / float(w)
        sy = (ey1 - ey0) / float(h)
        bx0, by0, bx1, by1 = box_xyxy
        return (
            round(ex0 + bx0 * sx, 2),
            round(ey0 + by0 * sy, 2),
            round(ex0 + bx1 * sx, 2),
            round(ey0 + by1 * sy, 2),
        )

    panels: list[Panel] = []
    for idx, box in enumerate(deduped_boxes, start=1):
        refined = _strip_caption_bands(fg, box, config.min_panel_dim)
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
                bbox_on_page=_project_to_page((x0, y0, x1, y1)),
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
                bbox_on_page=_project_to_page((0, 0, w, h)),
                width=w,
                height=h,
                sha256=extracted.sha256,
                rgb=rgb.copy(),
            )
        )

    return panels
