"""Deterministic biomedical figure modality classifier (bio-photo vs chart/diagram).

Charts (bar plots, line graphs, Kaplan-Meier curves, schematics) share identical
axes, fonts, and legends across figures and cause massive false positives in
naive duplicate detectors. This module separates genuine biological photography
and Western blots from charts using fast, zero-weight visual descriptors.
"""

from __future__ import annotations

import cv2
import numpy as np

from figsleuth.models import ModalityClass, Panel


def classify_panel_modality(panel: Panel) -> Panel:
    """Classify a panel in-place as bio_photo, western_blot, chart_or_diagram, or low_info."""
    assert panel.rgb is not None
    rgb = panel.rgb
    h, w = rgb.shape[:2]

    # Downsample for fast, scale-consistent statistics
    scale = min(1.0, 320.0 / float(max(h, w)))
    if scale < 1.0:
        small = cv2.resize(
            rgb,
            (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = rgb

    sh, sw = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)

    white_ratio = float(np.mean(gray >= 242))
    bright_text_bg = float(np.mean(gray >= 225))
    dark_ink_ratio = float(np.mean(gray <= 80))
    midtone_ratio = float(np.mean((gray > 80) & (gray < 225)))
    near_black_ratio = float(np.mean(gray <= 15))
    mean_sat = float(np.mean(hsv[:, :, 1]))
    std_gray = float(np.std(gray))

    # Quantized 32-bin gray histogram concentration (charts have spiky flat fills + white canvas)
    hist, _ = np.histogram(gray, bins=32, range=(0, 256))
    hist_norm = hist.astype(np.float64) / max(float(gray.size), 1.0)
    top3_gray_mass = float(np.sum(np.sort(hist_norm)[-3:]))
    nonzero_hist = hist_norm[hist_norm > 0]
    gray_entropy = float(-np.sum(nonzero_hist * np.log2(nonzero_hist)))

    # Foreground entropy (excluding pure white background)
    non_white = gray[gray < 242]
    if non_white.size >= 64:
        fg_hist, _ = np.histogram(non_white, bins=32, range=(0, 242))
        fg_norm = fg_hist.astype(np.float64) / float(non_white.size)
        fg_nz = fg_norm[fg_norm > 0]
        fg_entropy = float(-np.sum(fg_nz * np.log2(fg_nz)))
    else:
        fg_entropy = 0.0

    # Continuous gradient texture vs sharp flat-fill edges
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    # Continuous subtle texture (characteristic of real photography, microscopy, gel grain)
    soft_texture_ratio = float(np.mean((grad_mag >= 6.0) & (grad_mag <= 65.0)))
    flat_pixel_ratio = float(np.mean(grad_mag < 3.0))
    sharp_edge_ratio = float(np.mean(grad_mag > 120.0))

    # Long strictly horizontal or vertical crisp lines (plot axes / gridlines / table borders)
    edges = cv2.Canny(gray, 60, 160)
    min_line_len = int(min(sh, sw) * 0.28)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=max(30, min_line_len // 2),
        minLineLength=max(20, min_line_len),
        maxLineGap=6,
    )
    hv_lines = 0
    if lines is not None:
        for line in np.asarray(lines).reshape(-1, 4):
            x1, y1, x2, y2 = line
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if angle < 2.5 or abs(angle - 90.0) < 2.5 or abs(angle - 180.0) < 2.5:
                hv_lines += 1

    aspect = max(w / max(h, 1), h / max(w, 1))

    metrics = {
        "white_ratio": white_ratio,
        "bright_text_bg": bright_text_bg,
        "dark_ink_ratio": dark_ink_ratio,
        "midtone_ratio": midtone_ratio,
        "near_black_ratio": near_black_ratio,
        "mean_sat": mean_sat,
        "std_gray": std_gray,
        "top3_gray_mass": top3_gray_mass,
        "gray_entropy": gray_entropy,
        "fg_entropy": fg_entropy,
        "soft_texture_ratio": soft_texture_ratio,
        "flat_pixel_ratio": flat_pixel_ratio,
        "sharp_edge_ratio": sharp_edge_ratio,
        "hv_lines": float(hv_lines),
        "aspect": aspect,
    }

    # Decision tree (explicit, transparent, zero hidden magic)
    if std_gray < 6.0 or (white_ratio > 0.94 and soft_texture_ratio < 0.03):
        modality = ModalityClass.LOW_INFO
        conf = 0.95
    elif (
        # Pure black-on-white printed text labels (e.g. rotated Y-axis titles, legends, tables)
        (
            mean_sat < 12.0
            and bright_text_bg >= 0.40
            and dark_ink_ratio >= 0.10
            and (bright_text_bg + dark_ink_ratio) >= 0.72
            and midtone_ratio <= 0.28
        )
        # Classic vector plot / bar chart / line graph / schematic on white background
        or (white_ratio >= 0.56 and top3_gray_mass >= 0.72 and soft_texture_ratio < 0.24)
        or (white_ratio >= 0.48 and hv_lines >= 4 and soft_texture_ratio < 0.22 and fg_entropy < 3.6)
        or (white_ratio >= 0.65 and sharp_edge_ratio > soft_texture_ratio * 0.45 and soft_texture_ratio < 0.18)
        # Colored vector illustrations / BioRender cartoons / dot plots (flat solid fills + crisp outlines, non-dark)
        or (
            near_black_ratio < 0.10
            and white_ratio >= 0.20
            and flat_pixel_ratio >= 0.64
            and soft_texture_ratio < 0.22
            and (sharp_edge_ratio >= 0.04 or hv_lines >= 3 or top3_gray_mass >= 0.68)
        )
    ):
        modality = ModalityClass.CHART_OR_DIAGRAM
        conf = min(0.98, 0.65 + 0.35 * white_ratio)
    elif (
        # Western blot / gel strip: low saturation, moderate-to-high light/gray canvas, soft blurred bands
        mean_sat < 14.0
        and soft_texture_ratio >= 0.12
        and sharp_edge_ratio < 0.10
        and (aspect >= 1.35 or (gray_entropy >= 2.2 and gray_entropy <= 4.3))
        and near_black_ratio < 0.35
    ):
        modality = ModalityClass.WESTERN_BLOT
        conf = 0.80
    else:
        modality = ModalityClass.BIO_PHOTO
        conf = min(0.96, 0.60 + 0.40 * min(1.0, soft_texture_ratio * 2.0 + (1.0 - white_ratio) * 0.5))

    panel.modality = modality
    panel.modality_confidence = conf
    panel.modality_metrics = metrics
    return panel
