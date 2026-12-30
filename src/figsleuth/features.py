"""Coarse dihedral-invariant descriptors and local feature extraction (RootSIFT + AKAZE)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from figsleuth.models import AuditConfig, Panel


@dataclass
class PanelFeatures:
    """Cached multi-scale descriptors for fast deterministic pairwise matching."""

    panel_id: str
    work_h: int
    work_w: int
    scale_to_work: float  # work_coord = orig_coord * scale_to_work
    gray_work: np.ndarray
    gray_clahe: np.ndarray
    grad_mag: np.ndarray
    dihedral_hashes: np.ndarray  # shape (8, 64) bool
    quadrant_hashes: np.ndarray  # shape (4, 8, 64) bool for partial-crop recall
    kp_pts: np.ndarray  # (N, 2) float32 in work coords
    desc: np.ndarray | None  # (N, D) float32 RootSIFT
    kp_pts_hflip: np.ndarray  # (M, 2) float32 in h-flipped work coords
    desc_hflip: np.ndarray | None
    akaze_pts: np.ndarray | None = None
    akaze_desc: np.ndarray | None = None
    akaze_pts_hflip: np.ndarray | None = None
    akaze_desc_hflip: np.ndarray | None = None


def _dhash_64(gray: np.ndarray) -> np.ndarray:
    """64-bit difference hash (8x8) as flat boolean array."""
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    return diff.ravel()


def _dihedral_dhashes(gray: np.ndarray) -> np.ndarray:
    """Compute 8 dihedral orientation dHashes (0/90/180/270 deg x normal/flipped)."""
    hashes = []
    cur = gray
    for _ in range(4):
        hashes.append(_dhash_64(cur))
        hashes.append(_dhash_64(cv2.flip(cur, 1)))
        cur = cv2.rotate(cur, cv2.ROTATE_90_CLOCKWISE)
    return np.stack(hashes, axis=0)


def _quadrant_dhashes(gray: np.ndarray) -> np.ndarray:
    """Compute dihedral hashes on 4 overlapping 60% quadrants to recall partial crops."""
    h, w = gray.shape
    qh, qw = max(16, int(h * 0.6)), max(16, int(w * 0.6))
    quads = [
        gray[:qh, :qw],
        gray[:qh, w - qw :],
        gray[h - qh :, :qw],
        gray[h - qh :, w - qw :],
    ]
    return np.stack([_dihedral_dhashes(q) for q in quads], axis=0)


def _to_rootsift(desc: np.ndarray | None) -> np.ndarray | None:
    """Convert standard SIFT descriptors to RootSIFT (L1 normalize + sqrt)."""
    if desc is None or len(desc) == 0:
        return None
    d = desc.astype(np.float32)
    l1 = np.sum(np.abs(d), axis=1, keepdims=True) + 1e-7
    return np.sqrt(d / l1)


def _build_non_text_mask(rgb_work: np.ndarray, gray_work: np.ndarray) -> np.ndarray:
    """Create a 255-valid mask suppressing printed label overlays on both light and dark canvases.

    Handles:
    1) Black-on-white labels (e.g., Western blot protein names 'c-Myc', 'Tubulin', axis titles).
    2) Pure achromatic white-on-black fluorescence overlay text (e.g., 'Phase', 'Merge', 'DAPI',
       'IMC6', scale bars) while preserving colored fluorescent cells and smooth tissue gradients.
    """
    chroma = np.max(rgb_work, axis=2).astype(np.int16) - np.min(rgb_work, axis=2).astype(np.int16)
    achromatic = chroma <= 28

    # 1) Black ink on pure white canvas
    white = ((gray_work >= 238) & achromatic).astype(np.float32)
    dark_ink = (gray_work <= 115).astype(np.float32)
    midtone_light = ((gray_work > 115) & (gray_work < 238)).astype(np.float32)

    k = (17, 17)
    white_frac = cv2.blur(white, k)
    ink_frac = cv2.blur(dark_ink, k)
    mid_light_frac = cv2.blur(midtone_light, k)
    is_light_bg_text = (white_frac >= 0.42) & (ink_frac >= 0.04) & (mid_light_frac <= 0.32)

    # 2) Pure achromatic white text on dark fluorescence background
    dark_bg = (gray_work <= 35).astype(np.float32)
    white_ink = ((gray_work >= 210) & achromatic).astype(np.float32)
    midtone_dark = ((gray_work > 35) & (gray_work < 210)).astype(np.float32)

    dark_bg_frac = cv2.blur(dark_bg, k)
    white_ink_frac = cv2.blur(white_ink, k)
    mid_dark_frac = cv2.blur(midtone_dark, k)
    is_dark_bg_text = (dark_bg_frac >= 0.32) & (white_ink_frac >= 0.04) & (mid_dark_frac <= 0.36)

    is_text = is_light_bg_text | is_dark_bg_text
    text_u8 = cv2.dilate(is_text.astype(np.uint8) * 255, np.ones((9, 9), dtype=np.uint8), iterations=1)
    valid = (text_u8 == 0).astype(np.uint8) * 255
    # Safety: never suppress > 80% of an entire panel
    if float(np.mean(valid > 0)) < 0.20:
        return np.full(gray_work.shape, 255, dtype=np.uint8)
    return valid


def _extract_rootsift(
    gray: np.ndarray,
    mask: np.ndarray | None = None,
    nfeatures: int = 900,
) -> tuple[np.ndarray, np.ndarray | None]:
    sift = cv2.SIFT_create(
        nfeatures=nfeatures,
        contrastThreshold=0.02,
        edgeThreshold=12.0,
    )
    kps, desc = sift.detectAndCompute(gray, mask)
    if not kps or desc is None:
        return np.zeros((0, 2), dtype=np.float32), None
    pts = np.array([kp.pt for kp in kps], dtype=np.float32)
    return pts, _to_rootsift(desc)


def _extract_low_contrast_rootsift(
    gray: np.ndarray,
    mask: np.ndarray | None = None,
    nfeatures: int = 1200,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Low-contrast sensitive RootSIFT fallback for smooth Western blots (OpenCV 4 & 5 safe)."""
    sift = cv2.SIFT_create(
        nfeatures=nfeatures,
        contrastThreshold=0.008,
        edgeThreshold=18.0,
    )
    kps, desc = sift.detectAndCompute(gray, mask)
    if not kps or desc is None:
        return np.zeros((0, 2), dtype=np.float32), None
    pts = np.array([kp.pt for kp in kps], dtype=np.float32)
    return pts, _to_rootsift(desc)


def _extract_orb_fallback(
    gray: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Binary ORB fallback (available across all OpenCV 4.x and 5.x builds)."""
    if not hasattr(cv2, "ORB_create"):
        return np.zeros((0, 2), dtype=np.float32), None
    orb = cv2.ORB_create(nfeatures=1000, fastThreshold=8)
    kps, desc = orb.detectAndCompute(gray, mask)
    if not kps or desc is None:
        return np.zeros((0, 2), dtype=np.float32), None
    pts = np.array([kp.pt for kp in kps], dtype=np.float32)
    return pts, desc


def extract_panel_features(panel: Panel, config: AuditConfig) -> PanelFeatures:
    """Compute cached CLAHE grayscale, dihedral hashes, RootSIFT, and fallback AKAZE features."""
    assert panel.rgb is not None
    h, w = panel.rgb.shape[:2]
    longest = max(h, w)
    scale = min(1.0, float(config.max_panel_side) / float(longest))
    if scale < 1.0:
        work_w = max(32, int(round(w * scale)))
        work_h = max(32, int(round(h * scale)))
        rgb_work = cv2.resize(panel.rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)
    else:
        work_w, work_h = w, h
        rgb_work = panel.rgb

    gray_work = cv2.cvtColor(rgb_work, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    gray_clahe = clahe.apply(gray_work)

    gx = cv2.Sobel(gray_clahe, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_clahe, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)

    d_hashes = _dihedral_dhashes(gray_clahe)
    q_hashes = _quadrant_dhashes(gray_clahe)

    if config.suppress_text_keypoints:
        valid_mask = _build_non_text_mask(rgb_work, gray_work)
        valid_mask_hflip = cv2.flip(valid_mask, 1)
    else:
        valid_mask = None
        valid_mask_hflip = None

    kp_pts, desc = _extract_rootsift(gray_clahe, mask=valid_mask)
    gray_hflip = cv2.flip(gray_clahe, 1)
    kp_pts_hflip, desc_hflip = _extract_rootsift(gray_hflip, mask=valid_mask_hflip)

    if len(kp_pts) < 40:
        kp_pts, desc = _extract_low_contrast_rootsift(gray_clahe, mask=valid_mask)
        kp_pts_hflip, desc_hflip = _extract_low_contrast_rootsift(gray_hflip, mask=valid_mask_hflip)

    akaze_pts = akaze_desc = akaze_pts_hflip = akaze_desc_hflip = None
    if len(kp_pts) < 35:
        akaze_pts, akaze_desc = _extract_orb_fallback(gray_clahe, mask=valid_mask)
        akaze_pts_hflip, akaze_desc_hflip = _extract_orb_fallback(gray_hflip, mask=valid_mask_hflip)

    return PanelFeatures(
        panel_id=panel.panel_id,
        work_h=work_h,
        work_w=work_w,
        scale_to_work=scale,
        gray_work=gray_work,
        gray_clahe=gray_clahe,
        grad_mag=grad_mag,
        dihedral_hashes=d_hashes,
        quadrant_hashes=q_hashes,
        kp_pts=kp_pts,
        desc=desc,
        kp_pts_hflip=kp_pts_hflip,
        desc_hflip=desc_hflip,
        akaze_pts=akaze_pts,
        akaze_desc=akaze_desc,
        akaze_pts_hflip=akaze_pts_hflip,
        akaze_desc_hflip=akaze_desc_hflip,
    )


def coarse_hash_distance(feat_a: PanelFeatures, feat_b: PanelFeatures) -> int:
    """Minimum Hamming distance across full dihedral hashes and quadrant-to-full hashes."""
    # Full-to-full (orientation & flip invariant): compare A[0] against all 8 orientations of B
    full_dist = int(np.min(np.count_nonzero(feat_a.dihedral_hashes[0] != feat_b.dihedral_hashes, axis=1)))
    # Partial-crop check: compare each quadrant of A against all 8 orientations of B, and vice versa
    qa = feat_a.quadrant_hashes[:, 0, :]  # (4, 64)
    qb = feat_b.quadrant_hashes[:, 0, :]
    d_ab = int(np.min(np.count_nonzero(qa[:, None, :] != feat_b.dihedral_hashes[None, :, :], axis=2)))
    d_ba = int(np.min(np.count_nonzero(qb[:, None, :] != feat_a.dihedral_hashes[None, :, :], axis=2)))
    return min(full_dist, d_ab, d_ba)
