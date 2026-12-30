"""Keypoint-free dense Western blot strip matcher for low-texture grayscale gels.

Smooth grayscale Western blot strips (~700x100 px) yield very few reliable SIFT/ORB
corners after white-background protein label text is masked out. This module
complements RootSIFT geometric matching with fast, pure-CPU sliding dense correlation
across 4 strip orientations (0 deg, 180 deg, horizontal flip, vertical flip) and
isotropic scale neighborhoods.

Anti-false-positive safeguards:
1. Horizontal multi-lane strip gating (excludes tall single-lane cutouts and square
   brightfield micrographs with scale bars/text).
2. Margin & box-border trimming + printed-text and vector-ruling-line masking so
   protein labels ("Tubulin", "60-50-40") and stacked box borders never drive matches.
3. Joint multi-signal verification strictly inside valid non-text gel pixels:
   - Raw intensity ZNCC
   - Row-mean detrended 2D ZNCC (removes the shared 1D horizontal dark-band prior)
   - High-pass illumination-detrended ZNCC (removes uneven illumination ramps)
   - Directional horizontal Sobel (Gx) & gradient magnitude ZNCC (verifies lane shapes)
   - Fine micro-contour & membrane grain ZNCC (isolates band micro-shapes & speckles)
   - Horizontal multi-band lane profile ZNCC
4. Self-calibrating orientation null-margin check: requires the winning orientation
   to significantly outperform the 3 null orientations, suppressing coincidental
   matches between unrelated periodic loading-control strips.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from figsleuth.models import (
    AuditConfig,
    MatchFinding,
    ModalityClass,
    Panel,
    Severity,
)

# Normalized strip working width for fast CPU template correlation
_WORK_TARGET_WIDTH = 360


@dataclass
class _PreparedStrip:
    """Preprocessed, margin-trimmed Western blot strip ready for dense comparison."""

    panel: Panel
    orig_w: int
    orig_h: int
    trim_x0: int
    trim_y0: int
    trim_w: int
    trim_h: int
    scale_to_work: float
    work_w: int
    work_h: int
    gray_f32: np.ndarray  # (work_h, work_w) float32
    valid_mask: np.ndarray  # (work_h, work_w) bool (non-text, non-ruling-line)


@dataclass
class _OrientationMetrics:
    """Dense correlation metrics evaluated for one orientation/scale alignment."""

    orientation: str  # "0" | "hflip" | "vflip" | "rot180"
    work_scale: float
    nw: int
    nh: int
    dx: int
    dy: int
    ox0: int
    oy0: int
    ox1: int
    oy1: int
    overlap_width_frac: float
    overlap_height_frac: float
    valid_gel_frac: float
    z_raw: float
    z_row_detrend: float
    z_highpass: float
    z_fine: float
    z_gx: float
    z_gm: float
    z_profile: float
    raw_mean_diff: float
    combined: float


def _fallback_strip_metrics(rgb: np.ndarray) -> dict[str, float]:
    """Compute minimal modality metrics if caller did not run classify_panel_modality."""
    h, w = rgb.shape[:2]
    scale = min(1.0, 320.0 / float(max(h, w)))
    if scale < 1.0:
        small = cv2.resize(
            rgb,
            (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = rgb
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)
    return {
        "mean_sat": float(np.mean(hsv[:, :, 1])),
        "near_black_ratio": float(np.mean(gray <= 15)),
        "white_ratio": float(np.mean(gray >= 242)),
        "sharp_edge_ratio": float(np.mean(gmag > 120.0)),
        "std_gray": float(np.std(gray)),
    }


def is_wb_strip_candidate(panel: Panel) -> bool:
    """Return True if panel is an eligible horizontal Western blot strip candidate."""
    if panel.rgb is None:
        return False
    h, w = panel.rgb.shape[:2]
    if w < 100 or h < 40:
        return False

    # Require horizontal multi-lane strip geometry (reject vertical 1-lane & square panels)
    wh_ratio = float(w) / max(float(h), 1.0)
    if wh_ratio < 1.80:
        return False

    metrics = panel.modality_metrics or _fallback_strip_metrics(panel.rgb)
    mean_sat = metrics.get("mean_sat", 99.0)
    near_black = metrics.get("near_black_ratio", 1.0)
    white_ratio = metrics.get("white_ratio", 1.0)
    sharp_edge = metrics.get("sharp_edge_ratio", 1.0)
    std_gray = metrics.get("std_gray", 0.0)

    if std_gray < 9.0 or sharp_edge > 0.35:
        return False

    if panel.modality == ModalityClass.WESTERN_BLOT:
        return mean_sat < 18.0 and near_black < 0.35 and white_ratio <= 0.95

    if panel.modality == ModalityClass.BIO_PHOTO:
        return mean_sat < 16.0 and wh_ratio >= 2.20 and near_black < 0.25 and white_ratio <= 0.70

    return False


def _trim_wb_margins(rgb: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Trim detached side protein-label columns, pure-white canvas padding, and thin box frames."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    x0, y0, x1, y1 = 0, 0, w, h

    # 1) Strip detached left/right printed label columns (e.g., "Tubulin", "anti-TgTom40", "60-50-40")
    #    Only trim when the main kept gel region has solid non-white density (> 0.45),
    #    avoiding false chops on heavily overexposed white-background blots.
    col_nonwhite = np.mean(gray < 244, axis=0)
    right_start = int(w * 0.62)
    zero_r = np.where(col_nonwhite[right_start:] <= 0.015)[0]
    if len(zero_r) >= 3:
        gap = right_start + int(zero_r[0])
        if (
            gap >= 48
            and float(np.mean(col_nonwhite[:gap])) > 0.45
            and float(np.mean(col_nonwhite[gap:])) < 0.45
            and float(np.mean(gray[:, gap:] >= 246)) > 0.65
        ):
            x1 = gap

    sub = gray[:, x0:x1]
    sw = x1 - x0
    col_nonwhite = np.mean(sub < 244, axis=0)
    left_lim = int(sw * 0.35)
    zero_l = np.where(col_nonwhite[:left_lim] <= 0.015)[0]
    if len(zero_l) >= 3:
        gap_end = int(zero_l[-1]) + 1
        if (
            (sw - gap_end) >= 48
            and float(np.mean(col_nonwhite[gap_end:])) > 0.45
            and float(np.mean(col_nonwhite[:gap_end])) < 0.45
            and float(np.mean(sub[:, :gap_end] >= 246)) > 0.65
        ):
            x0 = x0 + gap_end

    # 2) Peel thin uniform outer dark/gray box borders and extreme digital white margins
    def _is_outer_border(line: np.ndarray) -> bool:
        std_v = float(np.std(line))
        mean_v = float(np.mean(line))
        is_dark_frame = std_v < 20.0 and mean_v < 115.0
        is_pure_pad = int(np.min(line)) >= 252 and mean_v >= 254.5
        return is_dark_frame or is_pure_pad

    max_py = min(8, max(0, (y1 - y0 - 24) // 2))
    max_px = min(8, max(0, (x1 - x0 - 48) // 2))
    for _ in range(max_py):
        if _is_outer_border(gray[y0, x0:x1]):
            y0 += 1
        else:
            break
    for _ in range(max_py):
        if _is_outer_border(gray[y1 - 1, x0:x1]):
            y1 -= 1
        else:
            break
    for _ in range(max_px):
        if _is_outer_border(gray[y0:y1, x0]):
            x0 += 1
        else:
            break
    for _ in range(max_px):
        if _is_outer_border(gray[y0:y1, x1 - 1]):
            x1 -= 1
        else:
            break

    return gray[y0:y1, x0:x1], x0, y0


def _build_valid_gel_mask(gray_u8: np.ndarray) -> np.ndarray:
    """Boolean mask of genuine blot membrane/band pixels, excluding text overlays & box dividers."""
    h, w = gray_u8.shape
    gx = cv2.Sobel(gray_u8, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_u8, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)

    # 1) Crisp black-on-white printed text overlays (requires sharp font stroke edges so
    #    soft blurred bands on brightened/overexposed membranes are preserved)
    white = (gray_u8 >= 246).astype(np.float32)
    sharp_ink = ((gray_u8 <= 110) & (gmag >= 95.0)).astype(np.float32)
    midtone = ((gray_u8 > 110) & (gray_u8 < 246)).astype(np.float32)
    k = (13, 13)
    is_text = (
        (cv2.blur(white, k) >= 0.40)
        & (cv2.blur(sharp_ink, k) >= 0.025)
        & (cv2.blur(midtone, k) <= 0.30)
    )
    if np.any(is_text):
        is_text = cv2.dilate(is_text.astype(np.uint8), np.ones((9, 9), dtype=np.uint8)) > 0

    # 2) Artificial vector box divider lines (e.g., stacked framed blots) + adjacent gap
    row_std = np.std(gray_u8, axis=1)
    row_mean = np.mean(gray_u8, axis=1)
    is_h_dark = (row_std < 20.0) & (row_mean < 75.0)
    col_std = np.std(gray_u8, axis=0)
    col_mean = np.mean(gray_u8, axis=0)
    is_v_dark = (col_std < 20.0) & (col_mean < 75.0)

    rule_mask = np.zeros((h, w), dtype=np.uint8)
    if np.any(is_h_dark):
        rule_mask[is_h_dark, :] = 1
    if np.any(is_v_dark):
        rule_mask[:, is_v_dark] = 1
    if np.any(rule_mask):
        rule_mask = cv2.dilate(rule_mask, np.ones((11, 11), dtype=np.uint8))

    return (~is_text) & (rule_mask == 0)


def _prepare_strip(panel: Panel) -> _PreparedStrip | None:
    """Trim margins, scale to work resolution, and compute valid gel mask."""
    assert panel.rgb is not None
    orig_h, orig_w = panel.rgb.shape[:2]
    cropped, ox, oy = _trim_wb_margins(panel.rgb)
    ch, cw = cropped.shape
    if cw < 48 or ch < 20 or (float(cw) / max(float(ch), 1.0)) < 1.50:
        return None

    scale = min(1.0, float(_WORK_TARGET_WIDTH) / float(cw))
    nw = max(48, int(round(cw * scale)))
    nh = max(20, int(round(ch * scale)))
    gray_u8 = cv2.resize(cropped, (nw, nh), interpolation=cv2.INTER_AREA)
    valid_mask = _build_valid_gel_mask(gray_u8)
    if float(np.mean(valid_mask)) < 0.45:
        return None

    return _PreparedStrip(
        panel=panel,
        orig_w=orig_w,
        orig_h=orig_h,
        trim_x0=ox,
        trim_y0=oy,
        trim_w=cw,
        trim_h=ch,
        scale_to_work=scale,
        work_w=nw,
        work_h=nh,
        gray_f32=gray_u8.astype(np.float32),
        valid_mask=valid_mask,
    )


def _masked_zncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    """Zero-mean normalized cross-correlation strictly over valid boolean mask."""
    va = a[mask].astype(np.float64)
    vb = b[mask].astype(np.float64)
    if va.size < 128:
        return 0.0
    va -= float(np.mean(va))
    vb -= float(np.mean(vb))
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom < 1e-6:
        return 0.0
    return float(np.dot(va, vb) / denom)


def _masked_ssim(img_a: np.ndarray, img_b: np.ndarray, mask: np.ndarray) -> float:
    """Local structural similarity (SSIM) over valid overlap mask."""
    if int(np.count_nonzero(mask)) < 256:
        return 0.0
    a = img_a.astype(np.float32)
    b = img_b.astype(np.float32)
    mu_a = cv2.GaussianBlur(a, (7, 7), 1.5)
    mu_b = cv2.GaussianBlur(b, (7, 7), 1.5)
    sigma_a2 = np.maximum(0.0, cv2.GaussianBlur(a * a, (7, 7), 1.5) - mu_a * mu_a)
    sigma_b2 = np.maximum(0.0, cv2.GaussianBlur(b * b, (7, 7), 1.5) - mu_b * mu_b)
    sigma_ab = cv2.GaussianBlur(a * b, (7, 7), 1.5) - mu_a * mu_b

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * sigma_ab + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (sigma_a2 + sigma_b2 + c2)
    ssim_map = num / np.maximum(den, 1e-6)
    return float(np.mean(ssim_map[mask]))


def _evaluate_alignment(
    host: _PreparedStrip,
    gb_ori: np.ndarray,
    vb_ori: np.ndarray,
    ori_name: str,
    work_scale: float,
) -> _OrientationMetrics | None:
    """Slide oriented & scaled query strip over host strip and compute full dense metrics."""
    ga = host.gray_f32
    va = host.valid_mask
    ha, wa = ga.shape
    hb, wb = gb_ori.shape

    nw = max(28, int(round(wb * work_scale)))
    nh = max(16, int(round(hb * work_scale)))
    if max(ha, nh) / max(min(ha, nh), 1) > 2.2:
        return None

    tb = cv2.resize(gb_ori, (nw, nh), interpolation=cv2.INTER_AREA)
    tvb = cv2.resize(vb_ori.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0

    # Inner template crop from query strip so sliding handles border crops cleanly
    th = min(int(round(nh * 0.78)), int(round(ha * 0.88)))
    tw = min(int(round(nw * 0.76)), int(round(wa * 0.88)))
    if th < 14 or tw < 32 or th > ha or tw > wa:
        return None

    ty0 = (nh - th) // 2
    tx0 = (nw - tw) // 2
    templ = tb[ty0 : ty0 + th, tx0 : tx0 + tw]
    if float(np.std(templ)) < 5.0:
        return None

    res = cv2.matchTemplate(ga, templ, cv2.TM_CCOEFF_NORMED)
    _, _, _, max_loc = cv2.minMaxLoc(res)
    ax, ay = max_loc
    dx = ax - tx0
    dy = ay - ty0

    ox0, oy0 = max(0, dx), max(0, dy)
    ox1, oy1 = min(wa, dx + nw), min(ha, dy + nh)
    ov_w, ov_h = ox1 - ox0, oy1 - oy0
    min_w = float(min(wa, nw))
    min_h = float(min(ha, nh))
    ov_w_frac = float(ov_w) / max(min_w, 1.0)
    ov_h_frac = float(ov_h) / max(min_h, 1.0)
    if ov_w < 48 or ov_h < 14 or ov_w_frac < 0.55 or ov_h_frac < 0.55:
        return None

    pa = ga[oy0:oy1, ox0:ox1]
    pb = tb[oy0 - dy : oy1 - dy, ox0 - dx : ox1 - dx]
    ma = va[oy0:oy1, ox0:ox1]
    mb = tvb[oy0 - dy : oy1 - dy, ox0 - dx : ox1 - dx]

    # Trim outer 3-4 px rim inside overlap to avoid border-edge artifacts
    py = min(3, ov_h // 8)
    px = min(4, ov_w // 12)
    ia = pa[py : ov_h - py, px : ov_w - px]
    ib = pb[py : ov_h - py, px : ov_w - px]
    mask = ma[py : ov_h - py, px : ov_w - px] & mb[py : ov_h - py, px : ov_w - px]

    valid_gel_frac = float(np.mean(mask))
    if valid_gel_frac < 0.55 or int(np.count_nonzero(mask)) < 256:
        return None
    if float(np.std(ia[mask])) < 6.0 or float(np.std(ib[mask])) < 6.0:
        return None

    # 1) Dense intensity ZNCC
    z_raw = _masked_zncc(ia, ib, mask)

    # 2) Row-mean detrended 2D ZNCC (eliminates generic 1D horizontal dark-band correlation)
    rm_a = ia.copy()
    rm_b = ib.copy()
    for r in range(ia.shape[0]):
        mr = mask[r]
        if np.any(mr):
            rm_a[r] -= float(np.mean(ia[r, mr]))
            rm_b[r] -= float(np.mean(ib[r, mr]))
    z_rd = _masked_zncc(rm_a, rm_b, mask)

    # 3) High-pass illumination-detrended ZNCC (removes slow background ramps)
    kh = min(41, max(11, (ia.shape[0] // 2) * 2 + 1))
    kw = min(61, max(15, (ia.shape[1] // 4) * 2 + 1))
    hp_a = ia - cv2.GaussianBlur(ia, (kw, kh), 0)
    hp_b = ib - cv2.GaussianBlur(ib, (kw, kh), 0)
    z_hp = _masked_zncc(hp_a, hp_b, mask)

    # 4) Fine micro-contour & membrane grain ZNCC
    fn_a = ia - cv2.GaussianBlur(ia, (9, 9), 2.0)
    fn_b = ib - cv2.GaussianBlur(ib, (9, 9), 2.0)
    z_fine = _masked_zncc(fn_a, fn_b, mask)

    # 5) Directional horizontal Sobel (Gx) & gradient magnitude ZNCC
    if ia.shape[0] <= 6 or ia.shape[1] <= 6:
        return None
    gxa = cv2.Sobel(ia, cv2.CV_32F, 1, 0, ksize=3)[2:-2, 2:-2]
    gya = cv2.Sobel(ia, cv2.CV_32F, 0, 1, ksize=3)[2:-2, 2:-2]
    gxb = cv2.Sobel(ib, cv2.CV_32F, 1, 0, ksize=3)[2:-2, 2:-2]
    gyb = cv2.Sobel(ib, cv2.CV_32F, 0, 1, ksize=3)[2:-2, 2:-2]
    gm_mask = mask[2:-2, 2:-2]
    gma = np.sqrt(gxa * gxa + gya * gya)
    gmb = np.sqrt(gxb * gxb + gyb * gyb)
    if int(np.count_nonzero(gm_mask)) < 128:
        return None
    # Reject overlaps dominated by crisp binary vector/text strokes instead of soft gel gradients
    soft_a = float(np.mean((gma[gm_mask] >= 4.0) & (gma[gm_mask] <= 85.0)))
    sharp_a = float(np.mean(gma[gm_mask] > 120.0))
    if sharp_a > 0.06 and sharp_a > soft_a * 1.2:
        return None
    z_gx = _masked_zncc(gxa, gxb, gm_mask)
    z_gm = _masked_zncc(gma, gmb, gm_mask)

    # 6) Horizontal multi-band lane profile ZNCC
    col_counts = np.sum(mask, axis=0)
    col_valid = col_counts >= max(3, ia.shape[0] // 4)
    if int(np.count_nonzero(col_valid)) < 24:
        return None
    valid_cols = np.where(col_valid)[0]
    prof_a = np.array([float(np.mean(ia[mask[:, c], c])) for c in valid_cols], dtype=np.float64)
    prof_b = np.array([float(np.mean(ib[mask[:, c], c])) for c in valid_cols], dtype=np.float64)
    if float(np.std(prof_a)) < 4.5 or float(np.std(prof_b)) < 4.5:
        return None
    prof_a -= float(np.mean(prof_a))
    prof_b -= float(np.mean(prof_b))
    prof_den = float(np.linalg.norm(prof_a) * np.linalg.norm(prof_b))
    z_prof = float(np.dot(prof_a, prof_b) / prof_den) if prof_den > 1e-6 else 0.0

    raw_mean_diff = abs(float(np.mean(ia[mask])) - float(np.mean(ib[mask]))) / 255.0
    combined = 0.20 * z_raw + 0.20 * z_rd + 0.20 * z_gx + 0.20 * z_gm + 0.20 * z_fine

    return _OrientationMetrics(
        orientation=ori_name,
        work_scale=work_scale,
        nw=nw,
        nh=nh,
        dx=dx,
        dy=dy,
        ox0=ox0,
        oy0=oy0,
        ox1=ox1,
        oy1=oy1,
        overlap_width_frac=ov_w_frac,
        overlap_height_frac=ov_h_frac,
        valid_gel_frac=valid_gel_frac,
        z_raw=z_raw,
        z_row_detrend=z_rd,
        z_highpass=z_hp,
        z_fine=z_fine,
        z_gx=z_gx,
        z_gm=z_gm,
        z_profile=z_prof,
        raw_mean_diff=raw_mean_diff,
        combined=combined,
    )


def _build_original_affine(
    host: _PreparedStrip,
    query: _PreparedStrip,
    m: _OrientationMetrics,
) -> tuple[np.ndarray, bool, float, float, float]:
    """Build exact 2x3 affine matrix mapping query (h-flipped if needed) -> host in original pixels."""
    rx_a = float(host.trim_w) / float(host.work_w)
    ry_a = float(host.trim_h) / float(host.work_h)
    rx_b = float(query.trim_w) / float(m.nw)
    ry_b = float(query.trim_h) / float(m.nh)

    sx_orig = rx_a / max(rx_b, 1e-6)
    sy_orig = ry_a / max(ry_b, 1e-6)

    ax_anchor = float(host.trim_x0) + float(m.dx) * rx_a
    ay_anchor = float(host.trim_y0) + float(m.dy) * ry_a

    if m.orientation == "0":
        flipped = False
        rot_deg = 0.0
        tx = ax_anchor - sx_orig * float(query.trim_x0)
        ty = ay_anchor - sy_orig * float(query.trim_y0)
        mat = np.array([[sx_orig, 0.0, tx], [0.0, sy_orig, ty]], dtype=np.float64)
    elif m.orientation == "rot180":
        flipped = False
        rot_deg = 180.0
        tx = ax_anchor + sx_orig * float(query.trim_x0 + query.trim_w - 1)
        ty = ay_anchor + sy_orig * float(query.trim_y0 + query.trim_h - 1)
        mat = np.array([[-sx_orig, 0.0, tx], [0.0, -sy_orig, ty]], dtype=np.float64)
    elif m.orientation == "hflip":
        flipped = True
        rot_deg = 0.0
        # In cv2.flip(img_b, 1), trimmed strip starts at x = orig_w - trim_x0 - trim_w
        oxb_f = float(query.orig_w - query.trim_x0 - query.trim_w)
        tx = ax_anchor - sx_orig * oxb_f
        ty = ay_anchor - sy_orig * float(query.trim_y0)
        mat = np.array([[sx_orig, 0.0, tx], [0.0, sy_orig, ty]], dtype=np.float64)
    else:  # "vflip" = horizontal flip + 180 deg rotation (matches report.py convention)
        flipped = True
        rot_deg = 180.0
        tx = ax_anchor + sx_orig * float(query.orig_w - 1 - query.trim_x0)
        ty = ay_anchor + sy_orig * float(query.trim_y0 + query.trim_h - 1)
        mat = np.array([[-sx_orig, 0.0, tx], [0.0, -sy_orig, ty]], dtype=np.float64)

    return mat, flipped, rot_deg, sx_orig, sy_orig


def _describe_wb_transform(
    orientation: str,
    scale_x: float,
    scale_y: float,
    overlap_ratio: float,
    raw_mean_diff: float,
) -> str:
    tags: list[str] = []
    if orientation == "hflip":
        tags.append("Horizontally Flipped")
    elif orientation == "vflip":
        tags.append("Vertically Flipped")
    elif orientation == "rot180":
        tags.append("Rotated 180°")

    avg_scale = 0.5 * (scale_x + scale_y)
    if abs(avg_scale - 1.0) > 0.12:
        tags.append(f"Scaled {avg_scale:.2f}×")
    if overlap_ratio < 0.78:
        tags.append(f"Cropped ({int(round(overlap_ratio * 100))}% overlap)")
    if raw_mean_diff > 0.08:
        tags.append("Contrast/Gamma Adjusted")

    if not tags:
        return "Dense WB · Exact / Near-Exact Reuse"
    return "Dense WB · " + " + ".join(tags)


def _match_prepared_pair(
    strip_a: _PreparedStrip,
    strip_b: _PreparedStrip,
    config: AuditConfig,
    finding_idx: int,
) -> MatchFinding | None:
    """Compare two prepared Western blot strips via multi-orientation sliding dense NCC."""
    # Place wider trimmed strip as search host so sub-strip crops (left/center/right) align cleanly
    if strip_a.trim_w >= strip_b.trim_w:
        host, query = strip_a, strip_b
    else:
        host, query = strip_b, strip_a

    ga = host.gray_f32
    gb = query.gray_f32
    vb = query.valid_mask
    ha, wa = ga.shape
    hb, wb = gb.shape

    # Deduplicated isotropic scale hypotheses mapping query_work -> host_work:
    # 1) width-matched (handles full strips with different vertical crop margins or DPI rescale)
    # 2) native 1:1 pixel ratio (handles cropped sub-strips from same figure/gel)
    # 3) height-matched (handles cropped sub-strips that were also DPI-rescaled)
    raw_bases = [
        float(wa) / max(float(wb), 1.0),
        host.scale_to_work / max(query.scale_to_work, 1e-6),
        float(ha) / max(float(hb), 1.0),
    ]
    base_scales: list[float] = []
    for bs in raw_bases:
        s_orig = bs * query.scale_to_work / max(host.scale_to_work, 1e-6)
        if not (0.50 <= s_orig <= 2.0):
            continue
        if not any(abs(bs - prev) / max(prev, 1e-6) < 0.04 for prev in base_scales):
            base_scales.append(bs)

    scales: list[float] = []
    for bs in base_scales:
        for mul in (0.95, 1.0, 1.05):
            s = bs * mul
            if not any(abs(s - prev) / max(prev, 1e-6) < 0.025 for prev in scales):
                scales.append(s)
    if not scales:
        return None

    # Stage 1: Fast coarse template correlation across all 4 orientations x scale grid
    orientations: list[tuple[str, int | None]] = [
        ("0", None),
        ("hflip", 1),
        ("vflip", 0),
        ("rot180", -1),
    ]
    coarse_best_per_ori: dict[str, tuple[float, float, int | None]] = {}
    for ori_name, fc in orientations:
        gb_ori = gb if fc is None else cv2.flip(gb, fc)
        best_c: tuple[float, float] | None = None
        for s in scales:
            nw = max(28, int(round(wb * s)))
            nh = max(16, int(round(hb * s)))
            if max(ha, nh) / max(min(ha, nh), 1) > 2.2:
                continue
            tb = cv2.resize(gb_ori, (nw, nh), interpolation=cv2.INTER_AREA)
            th = min(int(round(nh * 0.78)), int(round(ha * 0.88)))
            tw = min(int(round(nw * 0.76)), int(round(wa * 0.88)))
            if th < 14 or tw < 32 or th > ha or tw > wa:
                continue
            ty0 = (nh - th) // 2
            tx0 = (nw - tw) // 2
            templ = tb[ty0 : ty0 + th, tx0 : tx0 + tw]
            if float(np.std(templ)) < 5.0:
                continue
            res = cv2.matchTemplate(ga, templ, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(res)
            if best_c is None or max_val > best_c[0]:
                best_c = (float(max_val), s)
        if best_c is not None:
            coarse_best_per_ori[ori_name] = (best_c[0], best_c[1], fc)

    if not coarse_best_per_ori:
        return None
    top_ori_name, (top_coarse_val, _, _) = max(
        coarse_best_per_ori.items(), key=lambda kv: kv[1][0]
    )
    if top_coarse_val < 0.72:
        return None

    # Stage 2: Full multi-signal evaluation across all 4 orientations (fine +/-3% scale refinement on top)
    ori_results: list[_OrientationMetrics] = []
    for ori_name, (_, s0, fc) in coarse_best_per_ori.items():
        gb_ori = gb if fc is None else cv2.flip(gb, fc)
        vb_ori = vb if fc is None else (cv2.flip(vb.astype(np.uint8), fc) > 0)
        fine_muls = (0.97, 0.985, 1.0, 1.015, 1.03) if ori_name == top_ori_name else (1.0,)
        best_m: _OrientationMetrics | None = None
        for mul in fine_muls:
            m = _evaluate_alignment(host, gb_ori, vb_ori, ori_name, s0 * mul)
            if m is not None and (best_m is None or m.combined > best_m.combined):
                best_m = m
        if best_m is not None:
            ori_results.append(best_m)

    if not ori_results:
        return None

    ori_results.sort(key=lambda m: m.combined, reverse=True)
    best = ori_results[0]
    null_results = ori_results[1:]
    second_comb = null_results[0].combined if null_results else 0.0
    second_fine = max((m.z_fine for m in null_results), default=0.0)
    margin_comb = best.combined - second_comb
    margin_fine = best.z_fine - second_fine

    # Stage 3: Strict multi-metric anti-false-positive gating
    if (
        best.z_raw < 0.86
        or best.z_row_detrend < 0.80
        or best.z_highpass < 0.75
        or best.z_gx < 0.62
        or best.z_gm < 0.70
        or best.z_fine < 0.50
        or best.z_profile < 0.80
    ):
        return None

    # Self-calibrating null-orientation margin (suppresses periodic uniform loading-control pills),
    # with ultra-near-exact bypass for rare genuinely symmetric exact duplicates.
    ultra_exact = (
        best.z_raw >= 0.99
        and best.z_row_detrend >= 0.95
        and best.z_fine >= 0.92
        and best.z_gx >= 0.92
    )
    if not ultra_exact and (margin_comb < 0.12 or margin_fine < 0.16):
        return None

    # Stage 4: Build exact original-coordinate affine matrix & verify warped SSIM / polygons
    mat_orig, flipped, rot_deg, sx_orig, sy_orig = _build_original_affine(host, query, best)

    panel_a = host.panel
    panel_b = query.panel
    assert panel_a.rgb is not None and panel_b.rgb is not None

    # Compute warped SSIM directly using the exact report.py warp convention (capped for speed)
    ha_orig, wa_orig = host.orig_h, host.orig_w
    hb_orig, wb_orig = query.orig_h, query.orig_w
    ver_scale = min(1.0, 512.0 / float(max(wa_orig, ha_orig, wb_orig, hb_orig)))
    va_w = max(32, int(round(wa_orig * ver_scale)))
    va_h = max(16, int(round(ha_orig * ver_scale)))
    vb_w = max(32, int(round(wb_orig * ver_scale)))
    vb_h = max(16, int(round(hb_orig * ver_scale)))

    gray_a_v = cv2.cvtColor(
        cv2.resize(panel_a.rgb, (va_w, va_h), interpolation=cv2.INTER_AREA),
        cv2.COLOR_RGB2GRAY,
    )
    b_rgb_src = cv2.flip(panel_b.rgb, 1) if flipped else panel_b.rgb
    gray_b_v = cv2.cvtColor(
        cv2.resize(b_rgb_src, (vb_w, vb_h), interpolation=cv2.INTER_AREA),
        cv2.COLOR_RGB2GRAY,
    )
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    clahe_a_v = clahe.apply(gray_a_v)
    clahe_b_v = clahe.apply(gray_b_v)

    mat_ver = mat_orig.copy()
    mat_ver[:, 2] *= ver_scale
    warped_clahe_b = cv2.warpAffine(clahe_b_v, mat_ver, (va_w, va_h), flags=cv2.INTER_LINEAR)
    ones_b = np.full((vb_h, vb_w), 255, dtype=np.uint8)
    wmask_u8 = cv2.warpAffine(ones_b, mat_ver, (va_w, va_h), flags=cv2.INTER_NEAREST)
    wmask = cv2.erode(wmask_u8, np.ones((3, 3), dtype=np.uint8), iterations=1) > 200
    ssim_val = _masked_ssim(clahe_a_v, warped_clahe_b, wmask)

    # ROI bounding polygons in original panel coordinates (matches report.py convention)
    rx_a = float(host.trim_w) / float(host.work_w)
    ry_a = float(host.trim_h) / float(host.work_h)
    ax0 = float(np.clip(host.trim_x0 + best.ox0 * rx_a, 0.0, float(wa_orig - 1)))
    ay0 = float(np.clip(host.trim_y0 + best.oy0 * ry_a, 0.0, float(ha_orig - 1)))
    ax1 = float(np.clip(host.trim_x0 + best.ox1 * rx_a, 0.0, float(wa_orig - 1)))
    ay1 = float(np.clip(host.trim_y0 + best.oy1 * ry_a, 0.0, float(ha_orig - 1)))
    poly_a_arr = np.array(
        [[ax0, ay0], [ax1, ay0], [ax1, ay1], [ax0, ay1]],
        dtype=np.float64,
    )

    mat_inv = cv2.invertAffineTransform(mat_orig)
    ones_col = np.ones((4, 1), dtype=np.float64)
    poly_b_arr = np.hstack([poly_a_arr, ones_col]) @ mat_inv.T
    poly_b_arr[:, 0] = np.clip(poly_b_arr[:, 0], 0.0, float(wb_orig - 1))
    poly_b_arr[:, 1] = np.clip(poly_b_arr[:, 1], 0.0, float(hb_orig - 1))
    if flipped:
        poly_b_arr[:, 0] = float(wb_orig - 1) - poly_b_arr[:, 0]

    ov_area_a = max(0.0, (ax1 - ax0) * (ay1 - ay0))
    frac_a = min(1.0, ov_area_a / max(float(wa_orig * ha_orig), 1.0))
    det = max(abs(float(np.linalg.det(mat_orig[:, :2]))), 1e-6)
    frac_b = min(1.0, (ov_area_a / det) / max(float(wb_orig * hb_orig), 1.0))
    overlap_ratio = min(1.0, min(frac_a, frac_b))

    score = round(
        min(
            1.0,
            0.25 * max(0.0, best.z_raw)
            + 0.20 * max(0.0, best.z_row_detrend)
            + 0.20 * max(0.0, best.z_gm)
            + 0.20 * max(0.0, best.z_fine)
            + 0.15 * max(0.0, ssim_val),
        ),
        4,
    )

    if (
        best.z_raw >= 0.92
        and best.z_row_detrend >= 0.88
        and best.z_gm >= 0.80
        and best.z_fine >= 0.65
    ):
        severity = Severity.HIGH
    else:
        severity = Severity.MEDIUM

    sev_rank = {Severity.LOW: 0, Severity.MEDIUM: 1, Severity.HIGH: 2}
    if sev_rank[severity] < sev_rank[config.min_severity]:
        return None

    transform_label = _describe_wb_transform(
        orientation=best.orientation,
        scale_x=sx_orig,
        scale_y=sy_orig,
        overlap_ratio=overlap_ratio,
        raw_mean_diff=best.raw_mean_diff,
    )

    return MatchFinding(
        finding_id=f"WB-{finding_idx:03d}",
        panel_a_id=panel_a.panel_id,
        panel_b_id=panel_b.panel_id,
        source_a=panel_a.source_name,
        source_b=panel_b.source_name,
        page_a=panel_a.page_num,
        page_b=panel_b.page_num,
        cross_paper=(panel_a.source_path != panel_b.source_path),
        severity=severity,
        score=score,
        transform_label=transform_label,
        flipped_horizontal=flipped,
        rotation_deg=round(rot_deg, 2),
        scale_x=round(sx_orig, 3),
        scale_y=round(sy_orig, 3),
        inliers=0,
        total_matches=0,
        inlier_ratio=0.0,
        spatial_spread_a=round(frac_a, 4),
        spatial_spread_b=round(frac_b, 4),
        overlap_ratio=round(overlap_ratio, 4),
        warped_zncc=round(best.z_raw, 4),
        warped_grad_ncc=round(best.z_gm, 4),
        warped_ssim=round(ssim_val, 4),
        affine_matrix=[[round(float(v), 6) for v in row] for row in mat_orig],
        roi_polygon_a=poly_a_arr.round(1).tolist(),
        roi_polygon_b=poly_b_arr.round(1).tolist(),
        inlier_points_a=[],
        inlier_points_b=[],
        alert_tier="tier1_anomaly",
        detection_method="wb_dense_ncc",
    )


def verify_wb_strip_pair(
    panel_a: Panel,
    panel_b: Panel,
    config: AuditConfig,
    finding_idx: int = 1,
) -> MatchFinding | None:
    """Verify a single pair of candidate Western blot strips with dense multi-orientation matching."""
    if not is_wb_strip_candidate(panel_a) or not is_wb_strip_candidate(panel_b):
        return None
    sa = _prepare_strip(panel_a)
    sb = _prepare_strip(panel_b)
    if sa is None or sb is None:
        return None
    return _match_prepared_pair(sa, sb, config, finding_idx=finding_idx)


def find_wb_dense_matches(
    panels: list[Panel],
    existing_pairs: set[tuple[str, str]],
    config: AuditConfig,
) -> list[MatchFinding]:
    """Run fast, pure-CPU dense Western blot strip matching across all eligible panels.

    Skips any panel pair already detected by RootSIFT (`existing_pairs`, checked symmetrically).
    Returns standard `MatchFinding` objects with `detection_method="wb_dense_ncc"` and
    `alert_tier="tier1_anomaly"` ready for `report.py` Blink/Wipe visualization.
    """
    if not getattr(config, "enable_wb_dense", True):
        return []

    prepared: list[_PreparedStrip] = []
    for p in panels:
        if not is_wb_strip_candidate(p):
            continue
        strip = _prepare_strip(p)
        if strip is not None:
            prepared.append(strip)

    n = len(prepared)
    if n < 2:
        return []

    pair_indices: list[tuple[int, int]] = []
    for i in range(n):
        id_i = prepared[i].panel.panel_id
        for j in range(i + 1, n):
            id_j = prepared[j].panel.panel_id
            if id_i == id_j:
                continue
            if (id_i, id_j) in existing_pairs or (id_j, id_i) in existing_pairs:
                continue
            pair_indices.append((i, j))

    if not pair_indices:
        return []

    workers = config.max_workers if config.max_workers > 0 else min(8, os.cpu_count() or 1)
    findings: list[MatchFinding] = []

    if workers <= 1 or len(pair_indices) < 20:
        for i, j in pair_indices:
            res = _match_prepared_pair(
                prepared[i], prepared[j], config=config, finding_idx=len(findings) + 1
            )
            if res is not None:
                findings.append(res)
    else:
        def _eval(pair: tuple[int, int]) -> MatchFinding | None:
            i, j = pair
            return _match_prepared_pair(prepared[i], prepared[j], config=config, finding_idx=0)

        with ThreadPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_eval, pair_indices):
                if res is not None:
                    findings.append(res)

    sev_order = {Severity.HIGH: 2, Severity.MEDIUM: 1, Severity.LOW: 0}
    findings.sort(
        key=lambda f: (sev_order[f.severity], f.score, f.warped_zncc, f.panel_a_id, f.panel_b_id),
        reverse=True,
    )
    for idx, f in enumerate(findings, start=1):
        f.finding_id = f"WB-{idx:03d}"
    return findings
