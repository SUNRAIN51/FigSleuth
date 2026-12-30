"""Deterministic geometric verification matcher & experimental high-texture copy-move detector.

Key anti-false-positive safeguards:
1. Exact reflection coverage: tests normal and horizontally flipped B against A,
   covering the full 2D similarity + reflection group (crop, scale, arbitrary rotation, H/V flip).
2. Well-conditioned 2D similarity/affine USAC_MAGSAC fitting (rejects degenerate homographies).
3. Unique spatial spread & non-collinearity check (blocks single-corner / scale-bar matches).
4. Warped ROI intensity ZNCC + Sobel gradient ZNCC + local SSIM verification (brightness/gamma invariant).
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from figsleuth.features import PanelFeatures, coarse_hash_distance
from figsleuth.models import (
    AuditConfig,
    CopyMoveFinding,
    MatchFinding,
    ModalityClass,
    Panel,
    Severity,
)


@dataclass
class _GeoFit:
    flipped: bool
    matrix: np.ndarray  # 2x3 float64 mapping B (possibly h-flipped) -> A in work coords
    inlier_pts_a: np.ndarray  # (K, 2)
    inlier_pts_b: np.ndarray  # (K, 2) in possibly h-flipped B work coords
    total_matches: int
    scale_x: float
    scale_y: float
    rotation_deg: float
    anisotropy: float


def _dedup_match_pairs(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    min_dist: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep spatially distinct keypoint pairs so duplicate SIFT orientations at one pixel don't inflate counts."""
    if len(pts_a) == 0:
        return pts_a, pts_b
    kept_a: list[np.ndarray] = []
    kept_b: list[np.ndarray] = []
    grid_seen: set[tuple[int, int]] = set()
    cell = max(1.0, min_dist)
    for pa, pb in zip(pts_a, pts_b, strict=False):
        key = (int(pa[0] // cell), int(pa[1] // cell))
        if key not in grid_seen:
            grid_seen.add(key)
            kept_a.append(pa)
            kept_b.append(pb)
    return np.asarray(kept_a, dtype=np.float32), np.asarray(kept_b, dtype=np.float32)


def _match_descriptors(
    pts_a: np.ndarray,
    desc_a: np.ndarray | None,
    pts_b: np.ndarray,
    desc_b: np.ndarray | None,
    norm_type: int = cv2.NORM_L2,
    ratio: float = 0.76,
) -> tuple[np.ndarray, np.ndarray]:
    if desc_a is None or desc_b is None or len(desc_a) < 8 or len(desc_b) < 8:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 2), dtype=np.float32)

    bf = cv2.BFMatcher(norm_type)
    knn = bf.knnMatch(desc_b, desc_a, k=2)
    good_b: list[np.ndarray] = []
    good_a: list[np.ndarray] = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            good_b.append(pts_b[m.queryIdx])
            good_a.append(pts_a[m.trainIdx])

    if not good_a:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 2), dtype=np.float32)
    return _dedup_match_pairs(
        np.asarray(good_a, dtype=np.float32),
        np.asarray(good_b, dtype=np.float32),
    )


def _decompose_affine(M: np.ndarray) -> tuple[float, float, float, float, float]:
    """Return (scale_x, scale_y, anisotropy, rotation_deg, det) from 2x3 affine matrix."""
    A = M[:, :2].astype(np.float64)
    det = float(np.linalg.det(A))
    _, s, _ = np.linalg.svd(A)
    s_max = float(max(s[0], 1e-8))
    s_min = float(max(s[1], 1e-8))
    anisotropy = s_max / s_min
    scale_x = float(np.linalg.norm(A[:, 0]))
    scale_y = float(np.linalg.norm(A[:, 1]))
    rot_deg = float(math.degrees(math.atan2(A[1, 0], A[0, 0])))
    return scale_x, scale_y, anisotropy, rot_deg, det


def _fit_geometry(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    flipped: bool,
    config: AuditConfig,
) -> _GeoFit | None:
    if len(pts_a) < 8:
        return None

    # 1) Primary: 4-DOF similarity transform (crop + uniform scale + arbitrary rotation + translation)
    M_part, mask_part = cv2.estimateAffinePartial2D(
        pts_b,
        pts_a,
        method=cv2.RANSAC,
        ransacReprojThreshold=4.5,
        maxIters=3000,
        confidence=0.995,
    )
    # 2) Fallback: 6-DOF affine (handles mild non-uniform aspect-ratio stretching)
    M_full, mask_full = cv2.estimateAffine2D(
        pts_b,
        pts_a,
        method=cv2.RANSAC,
        ransacReprojThreshold=4.5,
        maxIters=3000,
        confidence=0.995,
    )

    candidates: list[tuple[np.ndarray, np.ndarray]] = []
    if M_part is not None and mask_part is not None:
        candidates.append((M_part, mask_part.ravel().astype(bool)))
    if M_full is not None and mask_full is not None:
        candidates.append((M_full, mask_full.ravel().astype(bool)))

    best_fit: _GeoFit | None = None
    for idx, (M, inlier_mask) in enumerate(candidates):
        sx, sy, aniso, rot_deg, det = _decompose_affine(M)
        if det <= 0.0:
            continue
        if min(sx, sy) < 0.22 or max(sx, sy) > 4.5:
            continue
        if aniso > config.max_scale_anisotropy:
            continue
        in_a = pts_a[inlier_mask]
        in_b = pts_b[inlier_mask]
        in_a, in_b = _dedup_match_pairs(in_a, in_b, min_dist=4.0)
        if len(in_a) < 8:
            continue

        # Only override Partial2D with full Affine if it meaningfully increases inliers
        if best_fit is not None and idx == 1:
            if len(in_a) < int(len(best_fit.inlier_pts_a) * 1.25):
                continue

        best_fit = _GeoFit(
            flipped=flipped,
            matrix=M.astype(np.float64),
            inlier_pts_a=in_a,
            inlier_pts_b=in_b,
            total_matches=len(pts_a),
            scale_x=sx,
            scale_y=sy,
            rotation_deg=rot_deg,
            anisotropy=aniso,
        )

    return best_fit


def _spatial_spread(pts: np.ndarray, h: int, w: int) -> tuple[float, float]:
    """Return (bbox_area_fraction, pca_isotropy) to reject collinear or corner-only matches."""
    if len(pts) < 4:
        return 0.0, 0.0
    xs, ys = pts[:, 0], pts[:, 1]
    bw = float(np.max(xs) - np.min(xs))
    bh = float(np.max(ys) - np.min(ys))
    area_frac = (bw * bh) / max(float(w * h), 1.0)
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    cov = np.cov(centered.T)
    if cov.shape != (2, 2) or not np.all(np.isfinite(cov)):
        return area_frac, 0.0
    eigvals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 0.0))
    isotropy = float(eigvals[0] / max(eigvals[1], 1e-6))
    return area_frac, isotropy


def _zncc(a: np.ndarray, b: np.ndarray) -> float:
    """Zero-mean normalized cross-correlation (linear brightness/contrast invariant)."""
    if a.size < 64:
        return 0.0
    fa = a.astype(np.float64) - float(np.mean(a))
    fb = b.astype(np.float64) - float(np.mean(b))
    denom = float(np.linalg.norm(fa) * np.linalg.norm(fb))
    if denom < 1e-6:
        return 0.0
    return float(np.dot(fa, fb) / denom)


def _masked_ssim(img_a: np.ndarray, img_b: np.ndarray, mask: np.ndarray) -> float:
    """Compute local structural similarity (SSIM) over valid overlap mask."""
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


def _verify_warped_overlap(
    feat_a: PanelFeatures,
    feat_b: PanelFeatures,
    fit: _GeoFit,
) -> tuple[float, float, float, float, list[list[float]], list[list[float]]]:
    """Warp panel B into panel A's frame and verify pixel-level ZNCC, grad-NCC, and SSIM."""
    ha, wa = feat_a.work_h, feat_a.work_w
    hb, wb = feat_b.work_h, feat_b.work_w

    gray_b = cv2.flip(feat_b.gray_clahe, 1) if fit.flipped else feat_b.gray_clahe
    raw_b = cv2.flip(feat_b.gray_work, 1) if fit.flipped else feat_b.gray_work
    grad_b = cv2.flip(feat_b.grad_mag, 1) if fit.flipped else feat_b.grad_mag

    warped_clahe_b = cv2.warpAffine(gray_b, fit.matrix, (wa, ha), flags=cv2.INTER_LINEAR)
    warped_raw_b = cv2.warpAffine(raw_b, fit.matrix, (wa, ha), flags=cv2.INTER_LINEAR)
    warped_grad_b = cv2.warpAffine(grad_b, fit.matrix, (wa, ha), flags=cv2.INTER_LINEAR)

    ones_b = np.full((hb, wb), 255, dtype=np.uint8)
    warped_mask = cv2.warpAffine(ones_b, fit.matrix, (wa, ha), flags=cv2.INTER_NEAREST)
    kernel = np.ones((5, 5), dtype=np.uint8)
    eroded_mask = cv2.erode(warped_mask, kernel, iterations=1) > 200

    valid_px = int(np.count_nonzero(eroded_mask))
    frac_a = valid_px / max(float(ha * wa), 1.0)
    det = max(abs(float(np.linalg.det(fit.matrix[:, :2]))), 1e-6)
    frac_b = min(1.0, (valid_px / det) / max(float(hb * wb), 1.0))
    overlap_ratio = min(1.0, min(frac_a, frac_b))
    if valid_px < 400 or max(frac_a, frac_b) < 0.05:
        return overlap_ratio, 0.0, 0.0, 0.0, [], []

    # Take the higher of raw ZNCC and CLAHE ZNCC (CLAHE rescues extreme gamma/contrast edits)
    zncc_raw = _zncc(feat_a.gray_work[eroded_mask], warped_raw_b[eroded_mask])
    zncc_clahe = _zncc(feat_a.gray_clahe[eroded_mask], warped_clahe_b[eroded_mask])
    zncc_val = max(zncc_raw, zncc_clahe)
    grad_ncc = _zncc(feat_a.grad_mag[eroded_mask], warped_grad_b[eroded_mask])
    ssim_val = _masked_ssim(feat_a.gray_clahe, warped_clahe_b, eroded_mask)

    # Extract bounding polygon of overlap in A, and invert back into original B coordinates
    ys, xs = np.where(eroded_mask)
    ax0, ay0, ax1, ay1 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
    poly_a_work = np.array(
        [[ax0, ay0], [ax1, ay0], [ax1, ay1], [ax0, ay1]], dtype=np.float64
    )

    M_inv = cv2.invertAffineTransform(fit.matrix)
    ones = np.ones((4, 1), dtype=np.float64)
    poly_b_work = (np.hstack([poly_a_work, ones]) @ M_inv.T)
    poly_b_work[:, 0] = np.clip(poly_b_work[:, 0], 0.0, float(wb - 1))
    poly_b_work[:, 1] = np.clip(poly_b_work[:, 1], 0.0, float(hb - 1))
    if fit.flipped:
        poly_b_work[:, 0] = (float(wb - 1)) - poly_b_work[:, 0]

    # Convert back to original unscaled panel pixel coordinates
    poly_a_orig = (poly_a_work / feat_a.scale_to_work).round(1).tolist()
    poly_b_orig = (poly_b_work / feat_b.scale_to_work).round(1).tolist()

    return overlap_ratio, zncc_val, grad_ncc, ssim_val, poly_a_orig, poly_b_orig


def _describe_transform(
    flipped: bool,
    rotation_deg: float,
    scale_x: float,
    scale_y: float,
    overlap_ratio: float,
    zncc_raw_diff: float,
) -> str:
    tags: list[str] = []
    # M maps B -> A, so B's clockwise rotation relative to A is -rotation_deg
    norm_rot = (-rotation_deg) % 360.0
    if norm_rot > 180.0:
        norm_rot -= 360.0

    # Recognize vertical flip = horizontal flip + 180 deg rotation
    if flipped and abs(abs(norm_rot) - 180.0) <= 6.0:
        tags.append("Vertically Flipped")
    elif flipped:
        tags.append("Horizontally Flipped")
        if abs(norm_rot) > 5.0:
            tags.append(f"Rotated {round(norm_rot)}°")
    else:
        if abs(abs(norm_rot) - 180.0) <= 5.0:
            tags.append("Rotated 180°")
        elif abs(norm_rot - 90.0) <= 5.0:
            tags.append("Rotated 90°")
        elif abs(norm_rot + 90.0) <= 5.0:
            tags.append("Rotated 270°")
        elif abs(norm_rot) > 4.0:
            tags.append(f"Rotated {round(norm_rot)}°")

    avg_scale = 0.5 * (scale_x + scale_y)
    aniso = max(scale_x, scale_y) / max(min(scale_x, scale_y), 1e-6)
    if aniso >= 1.20:
        tags.append(f"Aspect-Stretched ({aniso:.2f}×)")
    if abs(avg_scale - 1.0) > 0.12:
        tags.append(f"Scaled {avg_scale:.2f}×")

    if overlap_ratio < 0.78:
        tags.append(f"Cropped ({int(round(overlap_ratio * 100))}% overlap)")

    if zncc_raw_diff > 0.08:
        tags.append("Contrast/Gamma Adjusted")

    if not tags:
        return "Exact / Near-Exact Reuse"
    return " + ".join(tags)


def _is_legitimate_multichannel_fluorescence(
    panel_a: Panel,
    feat_a: PanelFeatures,
    panel_b: Panel,
    feat_b: PanelFeatures,
    fit: _GeoFit,
) -> bool:
    """Detect legitimate same-figure fluorescence channel splits (e.g., GFP vs Merge, R+G+B vs R+G).

    Compares normalized RGB channel energy specifically inside the geometrically aligned
    overlap ROI (excluding pure white title banners and pitch-black background). When one
    fluorescence channel is turned off/on between two unrotated, unflipped panels of the
    same figure, the normalized RGB energy vector shifts sharply or an active channel
    disappears (>45% relative drop).
    """
    if panel_a.image_id != panel_b.image_id:
        return False
    if fit.flipped:
        return False
    norm_rot = abs(((fit.rotation_deg + 180.0) % 360.0) - 180.0)
    if norm_rot > 5.0:
        return False
    if panel_a.rgb is None or panel_b.rgb is None:
        return False

    # Require fluorescence-like dark background & meaningful color saturation
    dark_a = panel_a.modality_metrics.get("near_black_ratio", 0.0)
    dark_b = panel_b.modality_metrics.get("near_black_ratio", 0.0)
    sat_a = panel_a.modality_metrics.get("mean_sat", 0.0)
    sat_b = panel_b.modality_metrics.get("mean_sat", 0.0)
    if max(dark_a, dark_b) < 0.16 or max(sat_a, sat_b) < 40.0:
        return False

    # Resize RGBs to work resolution and warp B into A's frame
    rgb_a = cv2.resize(panel_a.rgb, (feat_a.work_w, feat_a.work_h), interpolation=cv2.INTER_AREA)
    rgb_b = cv2.resize(panel_b.rgb, (feat_b.work_w, feat_b.work_h), interpolation=cv2.INTER_AREA)
    warped_b = cv2.warpAffine(rgb_b, fit.matrix, (feat_a.work_w, feat_a.work_h), flags=cv2.INTER_LINEAR)
    ones = np.full((feat_b.work_h, feat_b.work_w), 255, dtype=np.uint8)
    wmask = cv2.warpAffine(ones, fit.matrix, (feat_a.work_w, feat_a.work_h), flags=cv2.INTER_NEAREST) > 200

    # Evaluate only genuine fluorescent signal pixels (exclude pure white title bars & near-black bg)
    a_max = np.max(rgb_a, axis=2)
    b_max = np.max(warped_b, axis=2)
    a_min = np.min(rgb_a, axis=2)
    b_min = np.min(warped_b, axis=2)
    not_white = ~((a_min > 215) | (b_min > 215))
    has_signal = (a_max > 28) | (b_max > 28)
    sig_mask = wmask & not_white & has_signal
    if int(np.count_nonzero(sig_mask)) < 200:
        return False

    pa_sig = rgb_a[sig_mask].astype(np.float64)
    pb_sig = warped_b[sig_mask].astype(np.float64)
    ma = np.mean(pa_sig, axis=0)
    mb = np.mean(pb_sig, axis=0)

    va = ma / (float(np.sum(ma)) + 1e-6)
    vb = mb / (float(np.sum(mb)) + 1e-6)
    l1_diff = float(np.sum(np.abs(va - vb)))

    # Check if any active fluorescence channel (>18% share in one panel) drops sharply in the other
    channel_drop = False
    for c in range(3):
        hi = max(va[c], vb[c])
        lo = min(va[c], vb[c])
        if hi >= 0.16 and (lo / max(hi, 1e-6)) <= 0.58:
            channel_drop = True
            break

    return l1_diff >= 0.14 or channel_drop


def _is_legitimate_same_figure_zoom_inset(
    panel_a: Panel,
    panel_b: Panel,
    fit: _GeoFit,
    overlap_ratio: float,
) -> bool:
    """Detect legitimate same-figure magnified zoom-in inset panels (unrotated, unflipped, strong scale jump).

    In cell biology and spatial transcriptomics figures, authors routinely show an overview
    field alongside a 1.5x-4x magnified inset box of the same region inside the same figure.
    """
    if panel_a.image_id != panel_b.image_id:
        return False
    if fit.flipped:
        return False
    norm_rot = abs(((fit.rotation_deg + 180.0) % 360.0) - 180.0)
    if norm_rot > 4.5:
        return False
    avg_scale = 0.5 * (fit.scale_x + fit.scale_y)
    # Require clear magnification/minification ratio (not 1:1 reuse) and partial overview overlap
    is_zoom = avg_scale <= 0.70 or avg_scale >= 1.45
    return is_zoom and overlap_ratio <= 0.72


def _refine_anisotropic_fit(
    feat_a: PanelFeatures,
    feat_b: PanelFeatures,
    fit: _GeoFit,
    config: AuditConfig,
) -> _GeoFit | None:
    """2-pass aspect-rectification refinement (Lite-ASIFT) for non-uniformly stretched figures.

    When an author stretches/squashes a figure panel's aspect ratio (e.g., 1.3x-1.6x in PowerPoint),
    isotropic RootSIFT loses most raw matches. Warping Panel B into Panel A's isotropic frame
    using the Pass-1 affine estimate restores dense RootSIFT correspondences while keeping zero
    impact on unrelated pairs (only triggered when preliminary ZNCC & grad-NCC are already strong).
    """
    if feat_a.desc is None or len(feat_a.kp_pts) < 12:
        return None
    ha, wa = feat_a.work_h, feat_a.work_w
    hb, wb = feat_b.work_h, feat_b.work_w
    src_b = cv2.flip(feat_b.gray_clahe, 1) if fit.flipped else feat_b.gray_clahe
    warped_b = cv2.warpAffine(src_b, fit.matrix, (wa, ha), flags=cv2.INTER_LINEAR)
    ones_b = np.full((hb, wb), 255, dtype=np.uint8)
    valid_mask = cv2.warpAffine(ones_b, fit.matrix, (wa, ha), flags=cv2.INTER_NEAREST)
    valid_mask = cv2.erode(valid_mask, np.ones((7, 7), dtype=np.uint8), iterations=1)

    sift = cv2.SIFT_create(nfeatures=1200)
    kps_wb, desc_wb = sift.detectAndCompute(warped_b, valid_mask)
    if desc_wb is None or len(kps_wb) < 12:
        return None
    desc_wb = desc_wb.astype(np.float32)
    desc_wb /= desc_wb.sum(axis=1, keepdims=True) + 1e-7
    desc_wb = np.sqrt(desc_wb)
    pts_wb = np.array([kp.pt for kp in kps_wb], dtype=np.float32)

    pts_a, pts_w = _match_descriptors(feat_a.kp_pts, feat_a.desc, pts_wb, desc_wb, cv2.NORM_L2, 0.76)
    if len(pts_a) < 10:
        return None

    M_delta, mask_delta = cv2.estimateAffine2D(
        pts_w,
        pts_a,
        method=cv2.RANSAC,
        ransacReprojThreshold=4.0,
        maxIters=2500,
        confidence=0.995,
    )
    if M_delta is None or mask_delta is None:
        return None
    inl_mask = mask_delta.ravel().astype(bool)
    in_a = pts_a[inl_mask]
    in_w = pts_w[inl_mask]
    in_a, in_w = _dedup_match_pairs(in_a, in_w, min_dist=4.0)
    if len(in_a) <= len(fit.inlier_pts_a):
        return None

    # Compose refined affine M_ref = M_delta @ M_pass1 and map inliers back to B work coords
    M1_3 = np.vstack([fit.matrix, [0.0, 0.0, 1.0]])
    Md_3 = np.vstack([M_delta.astype(np.float64), [0.0, 0.0, 1.0]])
    M_ref = (Md_3 @ M1_3)[:2, :]
    sx, sy, aniso, rot_deg, det = _decompose_affine(M_ref)
    if det <= 0.0 or min(sx, sy) < 0.22 or max(sx, sy) > 4.5 or aniso > config.max_scale_anisotropy:
        return None

    M1_inv = cv2.invertAffineTransform(fit.matrix)
    ones = np.ones((len(in_w), 1), dtype=np.float64)
    in_b = (np.hstack([in_w.astype(np.float64), ones]) @ M1_inv.T).astype(np.float32)
    return _GeoFit(
        flipped=fit.flipped,
        matrix=M_ref,
        inlier_pts_a=in_a,
        inlier_pts_b=in_b,
        total_matches=len(pts_a),
        scale_x=sx,
        scale_y=sy,
        rotation_deg=rot_deg,
        anisotropy=aniso,
    )


def verify_panel_pair(
    panel_a: Panel,
    feat_a: PanelFeatures,
    panel_b: Panel,
    feat_b: PanelFeatures,
    config: AuditConfig,
    finding_idx: int,
) -> MatchFinding | None:
    """Verify whether two panels share a geometrically consistent duplicated region."""
    # Exact identical pixel hash shortcut (still verify geometry for uniform output schema)
    fits: list[_GeoFit] = []
    for flipped, b_pts, b_desc in [
        (False, feat_b.kp_pts, feat_b.desc),
        (True, feat_b.kp_pts_hflip, feat_b.desc_hflip),
    ]:
        pts_a, pts_b = _match_descriptors(feat_a.kp_pts, feat_a.desc, b_pts, b_desc, cv2.NORM_L2, 0.76)
        fit = _fit_geometry(pts_a, pts_b, flipped=flipped, config=config)
        if fit is not None:
            fits.append(fit)

    # Relaxed RootSIFT probe for aspect-ratio-stretched panel pairs (e.g., PowerPoint edge-drag)
    ar_a = panel_a.width / max(float(panel_a.height), 1.0)
    ar_b = panel_b.width / max(float(panel_b.height), 1.0)
    ar_mismatch = max(ar_a / max(ar_b, 1e-6), ar_b / max(ar_a, 1e-6))
    best_raw_inl = max((len(f.inlier_pts_a) for f in fits), default=0)
    if best_raw_inl < config.min_inliers_medium and ar_mismatch >= 1.15:
        for flipped, b_pts, b_desc in [
            (False, feat_b.kp_pts, feat_b.desc),
            (True, feat_b.kp_pts_hflip, feat_b.desc_hflip),
        ]:
            pts_a, pts_b = _match_descriptors(
                feat_a.kp_pts, feat_a.desc, b_pts, b_desc, cv2.NORM_L2, 0.80
            )
            fit = _fit_geometry(pts_a, pts_b, flipped=flipped, config=config)
            if fit is not None and fit.anisotropy >= 1.15:
                fits.append(fit)

    # AKAZE fallback if RootSIFT had weak support (helps low-texture Western blots)
    if not fits and feat_a.akaze_desc is not None and feat_b.akaze_desc is not None:
        for flipped, b_pts, b_desc in [
            (False, feat_b.akaze_pts, feat_b.akaze_desc),
            (True, feat_b.akaze_pts_hflip, feat_b.akaze_desc_hflip),
        ]:
            if b_pts is None or b_desc is None:
                continue
            pts_a, pts_b = _match_descriptors(
                feat_a.akaze_pts, feat_a.akaze_desc, b_pts, b_desc, cv2.NORM_HAMMING, 0.78
            )
            fit = _fit_geometry(pts_a, pts_b, flipped=flipped, config=config)
            if fit is not None:
                fits.append(fit)

    if not fits:
        return None

    # Choose orientation branch with strongest inlier count
    best_fit = max(fits, key=lambda f: len(f.inlier_pts_a))
    inliers = len(best_fit.inlier_pts_a)

    # Suppress legitimate same-figure fluorescence channel split/merge (DAPI / GFP / RFP / Merged)
    if not config.include_multichannel_splits and _is_legitimate_multichannel_fluorescence(
        panel_a, feat_a, panel_b, feat_b, best_fit
    ):
        return None

    # Check spatial spread and non-collinearity in both panels
    spread_a, iso_a = _spatial_spread(best_fit.inlier_pts_a, feat_a.work_h, feat_a.work_w)
    spread_b, iso_b = _spatial_spread(best_fit.inlier_pts_b, feat_b.work_h, feat_b.work_w)
    if min(spread_a, spread_b) < config.min_spread or min(iso_a, iso_b) < 0.012:
        return None

    overlap_ratio, zncc_val, grad_ncc, ssim_val, poly_a, poly_b = _verify_warped_overlap(
        feat_a, feat_b, best_fit
    )
    if not poly_a or not poly_b:
        return None

    # 2-pass Lite-ASIFT refinement when aspect-ratio stretching weakened Pass-1 keypoint count
    if (
        best_fit.anisotropy >= 1.18
        and inliers < config.min_inliers_high
        and zncc_val >= 0.55
        and grad_ncc >= 0.30
    ):
        refined = _refine_anisotropic_fit(feat_a, feat_b, best_fit, config)
        if refined is not None:
            r_sp_a, r_iso_a = _spatial_spread(refined.inlier_pts_a, feat_a.work_h, feat_a.work_w)
            r_sp_b, r_iso_b = _spatial_spread(refined.inlier_pts_b, feat_b.work_h, feat_b.work_w)
            if min(r_sp_a, r_sp_b) >= config.min_spread and min(r_iso_a, r_iso_b) >= 0.012:
                r_ov, r_zncc, r_grad, r_ssim, r_pa, r_pb = _verify_warped_overlap(
                    feat_a, feat_b, refined
                )
                if r_pa and r_pb and r_zncc >= zncc_val - 0.05:
                    best_fit = refined
                    inliers = len(best_fit.inlier_pts_a)
                    spread_a, spread_b = r_sp_a, r_sp_b
                    overlap_ratio, zncc_val, grad_ncc, ssim_val, poly_a, poly_b = (
                        r_ov,
                        r_zncc,
                        r_grad,
                        r_ssim,
                        r_pa,
                        r_pb,
                    )

    # Suppress legitimate same-figure magnified zoom-in insets unless explicitly enabled
    if not config.include_zoom_insets and _is_legitimate_same_figure_zoom_inset(
        panel_a, panel_b, best_fit, overlap_ratio
    ):
        return None

    # Extra-strict anti-FP gating for low-texture Western blots
    is_wb = (
        panel_a.modality == ModalityClass.WESTERN_BLOT
        or panel_b.modality == ModalityClass.WESTERN_BLOT
    )
    req_inliers_med = config.min_inliers_medium + (2 if is_wb else 0)
    req_inliers_high = config.min_inliers_high + (4 if is_wb else 0)
    req_zncc_med = config.min_zncc_medium + (0.10 if is_wb else 0.0)
    req_zncc_high = config.min_zncc_high + (0.08 if is_wb else 0.0)
    req_grad_med = config.min_grad_ncc_medium + (0.08 if is_wb else 0.0)

    # Extra guard for non-cardinal arbitrary rotations (more prone to coincidental dot matches on dense IHC)
    norm_rot = abs(((-best_fit.rotation_deg + 180.0) % 360.0) - 180.0)
    is_non_cardinal = min(
        abs(norm_rot - 0.0),
        abs(norm_rot - 90.0),
        abs(norm_rot - 180.0),
    ) > 8.0
    if is_non_cardinal and (zncc_val < 0.72 or grad_ncc < 0.56 or inliers < 24):
        return None

    # Allow slightly lower inlier count if pixel-level alignment is extraordinarily strong (e.g., small crop)
    ultra_strong_pixel = zncc_val >= 0.84 and grad_ncc >= 0.72 and inliers >= 9

    if not ultra_strong_pixel:
        if inliers < req_inliers_med:
            return None
        if zncc_val < req_zncc_med or grad_ncc < req_grad_med:
            return None

    # Composite forensic confidence score (0..1)
    inlier_term = min(1.0, inliers / 45.0)
    pixel_term = 0.55 * max(0.0, zncc_val) + 0.30 * max(0.0, grad_ncc) + 0.15 * max(0.0, ssim_val)
    spread_term = min(1.0, min(spread_a, spread_b) / 0.18)
    score = round(min(1.0, 0.35 * inlier_term + 0.55 * pixel_term + 0.10 * spread_term), 4)

    if (inliers >= req_inliers_high and zncc_val >= req_zncc_high and grad_ncc >= 0.42) or (
        zncc_val >= 0.82 and grad_ncc >= 0.68 and inliers >= 12
    ):
        severity = Severity.HIGH
    elif inliers >= req_inliers_med and zncc_val >= req_zncc_med and grad_ncc >= req_grad_med:
        severity = Severity.MEDIUM
    elif ultra_strong_pixel:
        severity = Severity.MEDIUM
    else:
        severity = Severity.LOW

    sev_rank = {Severity.LOW: 0, Severity.MEDIUM: 1, Severity.HIGH: 2}
    if sev_rank[severity] < sev_rank[config.min_severity]:
        return None

    # Scale affine matrix from work coordinates to original panel coordinates:
    # p_a_orig = (1/s_a) * M_work * (s_b * p_b_orig)
    sa, sb = feat_a.scale_to_work, feat_b.scale_to_work
    M_orig = best_fit.matrix.copy()
    M_orig[:, :2] *= sb / sa
    M_orig[:, 2] /= sa

    # Also compute raw vs CLAHE delta to detect contrast/gamma edits for label
    gray_b_raw = cv2.flip(feat_b.gray_work, 1) if best_fit.flipped else feat_b.gray_work
    warped_raw = cv2.warpAffine(gray_b_raw, best_fit.matrix, (feat_a.work_w, feat_a.work_h))
    ones_b = np.full((feat_b.work_h, feat_b.work_w), 255, dtype=np.uint8)
    wm = cv2.warpAffine(ones_b, best_fit.matrix, (feat_a.work_w, feat_a.work_h), flags=cv2.INTER_NEAREST) > 200
    raw_mean_diff = (
        abs(float(np.mean(feat_a.gray_work[wm])) - float(np.mean(warped_raw[wm]))) / 255.0
        if np.any(wm)
        else 0.0
    )

    transform_label = _describe_transform(
        flipped=best_fit.flipped,
        rotation_deg=best_fit.rotation_deg,
        scale_x=best_fit.scale_x,
        scale_y=best_fit.scale_y,
        overlap_ratio=overlap_ratio,
        zncc_raw_diff=raw_mean_diff,
    )

    # Convert inlier coordinates to original panel coordinates (and unflip B x-coords)
    in_a_orig = (best_fit.inlier_pts_a / sa).round(1)
    in_b_work = best_fit.inlier_pts_b.copy()
    if best_fit.flipped:
        in_b_work[:, 0] = (float(feat_b.work_w - 1)) - in_b_work[:, 0]
    in_b_orig = (in_b_work / sb).round(1)

    # Keep up to 40 representative inlier points for crisp visualization
    step = max(1, len(in_a_orig) // 40)
    in_a_list = in_a_orig[::step].tolist()
    in_b_list = in_b_orig[::step].tolist()

    finding = MatchFinding(
        finding_id=f"M-{finding_idx:03d}",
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
        flipped_horizontal=best_fit.flipped,
        rotation_deg=round(best_fit.rotation_deg, 2),
        scale_x=round(best_fit.scale_x, 3),
        scale_y=round(best_fit.scale_y, 3),
        inliers=inliers,
        total_matches=best_fit.total_matches,
        inlier_ratio=round(inliers / max(best_fit.total_matches, 1), 4),
        spatial_spread_a=round(spread_a, 4),
        spatial_spread_b=round(spread_b, 4),
        overlap_ratio=round(overlap_ratio, 4),
        warped_zncc=round(zncc_val, 4),
        warped_grad_ncc=round(grad_ncc, 4),
        warped_ssim=round(ssim_val, 4),
        affine_matrix=[[round(float(v), 6) for v in row] for row in M_orig],
        roi_polygon_a=poly_a,
        roi_polygon_b=poly_b,
        inlier_points_a=in_a_list,
        inlier_points_b=in_b_list,
        detection_method="rootsift_affine",
    )
    finding.alert_tier = classify_alert_tier(finding, panel_a, panel_b)
    return finding


def classify_alert_tier(
    match: MatchFinding,
    panel_a: Panel | None = None,
    panel_b: Panel | None = None,
) -> str:
    """Classify a verified match into Tier 1 (Anomaly) vs Tier 2 (Same-Figure Review).

    Tier 1 (`tier1_anomaly` — High-Suspicion Anomaly):
      - Keypoint-free Western blot dense match (`detection_method == "wb_dense_ncc"`)
      - Cross-paper reuse (`cross_paper == True`)
      - Cross-figure reuse (`panel_a.image_id != panel_b.image_id`)
      - Horizontally or vertically flipped (`flipped_horizontal == True`)
      - Rotated (`|norm_rot| > 5.0` deg)
      - Partial / cropped / shifted overlap (`overlap_ratio < 0.78`)
      - Scale outside near-1:1 bounds (`avg_scale < 0.85` or `avg_scale > 1.18`)

    Tier 2 (`tier2_same_field_review` — Same-Figure Identical Field, Verify Caption):
      - Same figure (`panel_a.image_id == panel_b.image_id`), not cross-paper, unrotated
        (`|norm_rot| <= 5.0` deg), unflipped, near-1:1 full-frame overlap
        (`overlap_ratio >= 0.78` and `0.85 <= avg_scale <= 1.18`), RootSIFT match.
    """
    if match.detection_method == "wb_dense_ncc":
        return "tier1_anomaly"
    if match.cross_paper:
        return "tier1_anomaly"
    if panel_a is not None and panel_b is not None and panel_a.image_id != panel_b.image_id:
        return "tier1_anomaly"
    if match.flipped_horizontal:
        return "tier1_anomaly"
    norm_rot = abs(((match.rotation_deg + 180.0) % 360.0) - 180.0)
    if norm_rot > 5.0:
        return "tier1_anomaly"
    avg_scale = 0.5 * (match.scale_x + match.scale_y)
    if match.overlap_ratio < 0.78 or avg_scale < 0.85 or avg_scale > 1.18:
        return "tier1_anomaly"
    return "tier2_same_field_review"


def find_cross_panel_matches(
    panels: list[Panel],
    features: dict[str, PanelFeatures],
    config: AuditConfig,
) -> list[MatchFinding]:
    """Run coarse retrieval (if needed) + fine deterministic geometric verification across all eligible panels."""
    eligible = [p for p in panels if p.panel_id in features]
    n = len(eligible)
    if n < 2:
        return []

    total_pairs = n * (n - 1) // 2
    pair_indices: list[tuple[int, int]] = []

    if total_pairs <= config.max_pairs_exact:
        for i in range(n):
            for j in range(i + 1, n):
                pair_indices.append((i, j))
    else:
        # Large multi-PDF folder: coarse dihedral + quadrant hash shortlist per panel
        seen_pairs: set[tuple[int, int]] = set()
        for i in range(n):
            fi = features[eligible[i].panel_id]
            scored: list[tuple[int, int]] = []
            for j in range(n):
                if i == j:
                    continue
                fj = features[eligible[j].panel_id]
                dist = coarse_hash_distance(fi, fj)
                scored.append((dist, j))
            scored.sort(key=lambda x: x[0])
            for _, j in scored[: config.coarse_top_k]:
                a, b = (i, j) if i < j else (j, i)
                if (a, b) not in seen_pairs:
                    seen_pairs.add((a, b))
                    pair_indices.append((a, b))

    workers = config.max_workers if config.max_workers > 0 else min(8, os.cpu_count() or 1)
    findings: list[MatchFinding] = []

    if workers <= 1 or len(pair_indices) < 24:
        for i, j in pair_indices:
            pa, pb = eligible[i], eligible[j]
            res = verify_panel_pair(
                pa,
                features[pa.panel_id],
                pb,
                features[pb.panel_id],
                config=config,
                finding_idx=len(findings) + 1,
            )
            if res is not None:
                findings.append(res)
    else:
        def _eval_pair(pair: tuple[int, int]) -> MatchFinding | None:
            i, j = pair
            pa, pb = eligible[i], eligible[j]
            return verify_panel_pair(
                pa,
                features[pa.panel_id],
                pb,
                features[pb.panel_id],
                config=config,
                finding_idx=0,
            )

        with ThreadPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_eval_pair, pair_indices):
                if res is not None:
                    findings.append(res)

    # Sort deterministically: Tier 1 anomalies first, then severity (HIGH first), score, inliers, panel IDs
    tier_order = {"tier1_anomaly": 1, "tier2_same_field_review": 0}
    sev_order = {Severity.HIGH: 2, Severity.MEDIUM: 1, Severity.LOW: 0}
    findings.sort(
        key=lambda f: (
            tier_order.get(f.alert_tier, 0),
            sev_order[f.severity],
            f.score,
            f.inliers,
            f.panel_a_id,
            f.panel_b_id,
        ),
        reverse=True,
    )
    for idx, f in enumerate(findings, start=1):
        f.finding_id = f"M-{idx:03d}"
    return findings


def detect_intra_panel_copy_move(
    panel: Panel,
    feat: PanelFeatures,
    config: AuditConfig,
    finding_idx: int,
) -> CopyMoveFinding | None:
    """Experimental intra-panel copy-move detection strictly gated to high-texture bio_photo panels."""
    if panel.modality != ModalityClass.BIO_PHOTO:
        return None
    if panel.modality_metrics.get("soft_texture_ratio", 0.0) < 0.14:
        return None
    if panel.modality_metrics.get("std_gray", 0.0) < 16.0:
        return None
    if feat.desc is None or len(feat.kp_pts) < 40:
        return None

    min_disp = max(28.0, 0.11 * float(min(feat.work_h, feat.work_w)))
    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn = bf.knnMatch(feat.desc, feat.desc, k=6)

    src_pts: list[np.ndarray] = []
    dst_pts: list[np.ndarray] = []
    for neigh in knn:
        if len(neigh) < 3:
            continue
        q_idx = neigh[0].queryIdx
        q_pt = feat.kp_pts[q_idx]
        # Filter out self and spatially collocated neighbors
        far = [
            m
            for m in neigh
            if m.trainIdx != q_idx and float(np.linalg.norm(feat.kp_pts[m.trainIdx] - q_pt)) >= min_disp
        ]
        if len(far) < 2:
            continue
        if far[0].distance < 0.68 * far[1].distance:
            p1 = q_pt
            p2 = feat.kp_pts[far[0].trainIdx]
            # Canonical direction (avoid symmetric duplicate pairs reversing p1 <-> p2)
            if (p1[0], p1[1]) < (p2[0], p2[1]):
                src_pts.append(p1)
                dst_pts.append(p2)

    if len(src_pts) < 10:
        return None

    pts_src, pts_dst = _dedup_match_pairs(
        np.asarray(src_pts, dtype=np.float32),
        np.asarray(dst_pts, dtype=np.float32),
        min_dist=4.0,
    )
    if len(pts_src) < 10:
        return None

    M, mask = cv2.estimateAffinePartial2D(
        pts_src,
        pts_dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=4.0,
        maxIters=2500,
        confidence=0.995,
    )
    if M is None or mask is None:
        return None

    in_mask = mask.ravel().astype(bool)
    in_src, in_dst = _dedup_match_pairs(pts_src[in_mask], pts_dst[in_mask], min_dist=4.0)
    if len(in_src) < 10:
        return None

    sx, sy, aniso, rot_deg, det = _decompose_affine(M)
    if det <= 0.0 or min(sx, sy) < 0.72 or max(sx, sy) > 1.38 or aniso > 1.25:
        return None

    disps = np.linalg.norm(in_dst - in_src, axis=1)
    mean_disp = float(np.mean(disps))
    if mean_disp < min_disp:
        return None

    # Compute source & destination bounding boxes and ensure they are distinct non-identical patches
    pad = 10
    ax0 = max(0, int(np.min(in_src[:, 0])) - pad)
    ay0 = max(0, int(np.min(in_src[:, 1])) - pad)
    ax1 = min(feat.work_w, int(np.max(in_src[:, 0])) + pad)
    ay1 = min(feat.work_h, int(np.max(in_src[:, 1])) + pad)

    bx0 = max(0, int(np.min(in_dst[:, 0])) - pad)
    by0 = max(0, int(np.min(in_dst[:, 1])) - pad)
    bx1 = min(feat.work_w, int(np.max(in_dst[:, 0])) + pad)
    by1 = min(feat.work_h, int(np.max(in_dst[:, 1])) + pad)

    if (ax1 - ax0) < 28 or (ay1 - ay0) < 28 or (bx1 - bx0) < 28 or (by1 - by0) < 28:
        return None

    # Reject heavy self-overlap (>55% IoU) which happens on periodic textures
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    if inter / max(float(union), 1.0) > 0.55:
        return None

    # Verify pixel-level warped patch ZNCC and gradient ZNCC
    src_mask = np.zeros((feat.work_h, feat.work_w), dtype=np.uint8)
    src_mask[ay0:ay1, ax0:ax1] = 255
    warped_img = cv2.warpAffine(feat.gray_clahe, M, (feat.work_w, feat.work_h), flags=cv2.INTER_LINEAR)
    warped_grad = cv2.warpAffine(feat.grad_mag, M, (feat.work_w, feat.work_h), flags=cv2.INTER_LINEAR)
    warped_mask = cv2.warpAffine(src_mask, M, (feat.work_w, feat.work_h), flags=cv2.INTER_NEAREST) > 200
    # Exclude source region pixels from verification mask so we only score genuinely duplicated target pixels
    valid_target = warped_mask & (src_mask == 0)
    if int(np.count_nonzero(valid_target)) < 350:
        valid_target = warped_mask

    patch_zncc = _zncc(feat.gray_clahe[valid_target], warped_img[valid_target])
    patch_grad_ncc = _zncc(feat.grad_mag[valid_target], warped_grad[valid_target])
    if patch_zncc < 0.68 or patch_grad_ncc < 0.45:
        return None

    sev = Severity.HIGH if (len(in_src) >= 16 and patch_zncc >= 0.78) else Severity.MEDIUM
    sev_rank = {Severity.LOW: 0, Severity.MEDIUM: 1, Severity.HIGH: 2}
    if sev_rank[sev] < sev_rank[config.min_severity]:
        return None

    s = feat.scale_to_work
    score = round(min(1.0, 0.4 * min(1.0, len(in_src) / 30.0) + 0.6 * patch_zncc), 4)
    M_orig = M.copy()
    M_orig[:, 2] /= s

    return CopyMoveFinding(
        finding_id=f"CM-{finding_idx:03d}",
        panel_id=panel.panel_id,
        source_name=panel.source_name,
        page_num=panel.page_num,
        severity=sev,
        score=score,
        inliers=len(in_src),
        displacement_px=round(mean_disp / s, 1),
        rotation_deg=round(rot_deg, 2),
        flipped_horizontal=False,
        patch_zncc=round(patch_zncc, 4),
        region_a_bbox=[int(round(v / s)) for v in (ax0, ay0, ax1, ay1)],
        region_b_bbox=[int(round(v / s)) for v in (bx0, by0, bx1, by1)],
        affine_matrix=[[round(float(v), 6) for v in row] for row in M_orig],
        points_a=(in_src / s).round(1).tolist()[:30],
        points_b=(in_dst / s).round(1).tolist()[:30],
    )
