"""Unit tests for geometric verification matcher and intra-panel copy-move detection."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from synthetic_suite import (  # noqa: E402
    ATTACK_TYPES,
    apply_attack,
    generate_microscopy_panel,
    inject_copy_move,
)

from figsleuth.features import extract_panel_features  # noqa: E402
from figsleuth.matcher import (  # noqa: E402
    classify_alert_tier,
    detect_intra_panel_copy_move,
    verify_panel_pair,
)
from figsleuth.modality import classify_panel_modality  # noqa: E402
from figsleuth.models import AuditConfig, Panel  # noqa: E402


def _make_panel(rgb: np.ndarray, pid: str) -> Panel:
    h, w = rgb.shape[:2]
    p = Panel(
        panel_id=pid,
        image_id=pid,
        source_path=f"{pid}.pdf",
        source_name=f"{pid}.pdf",
        page_num=1,
        panel_index=1,
        bbox_in_image=(0, 0, w, h),
        width=w,
        height=h,
        sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
        rgb=rgb,
    )
    return classify_panel_modality(p)


@pytest.mark.parametrize("attack", ATTACK_TYPES)
def test_detects_all_controlled_reuse_transforms(attack: str):
    cfg = AuditConfig()
    base = generate_microscopy_panel(301, style="fluorescence")
    edited = apply_attack(base, attack)

    pa = _make_panel(base, "A")
    pb = _make_panel(edited, "B")
    fa = extract_panel_features(pa, cfg)
    fb = extract_panel_features(pb, cfg)

    finding = verify_panel_pair(pa, fa, pb, fb, cfg, finding_idx=1)
    assert finding is not None, f"Failed to detect attack: {attack}"
    assert finding.warped_zncc >= 0.55
    assert finding.inliers >= 12


def test_rejects_distinct_same_style_microscopy_panels():
    cfg = AuditConfig()
    pa = _make_panel(generate_microscopy_panel(401, style="fluorescence"), "A")
    pb = _make_panel(generate_microscopy_panel(402, style="fluorescence"), "B")
    fa = extract_panel_features(pa, cfg)
    fb = extract_panel_features(pb, cfg)
    assert verify_panel_pair(pa, fa, pb, fb, cfg, finding_idx=1) is None


def test_detects_intra_panel_copy_move_and_rejects_clean_panel():
    cfg = AuditConfig(enable_copy_move=True)
    clean_rgb = generate_microscopy_panel(501, h=380, w=420, style="histology")
    tampered_rgb = inject_copy_move(clean_rgb)

    clean_p = _make_panel(clean_rgb, "clean")
    tampered_p = _make_panel(tampered_rgb, "tampered")

    assert detect_intra_panel_copy_move(clean_p, extract_panel_features(clean_p, cfg), cfg, 1) is None
    hit = detect_intra_panel_copy_move(tampered_p, extract_panel_features(tampered_p, cfg), cfg, 1)
    assert hit is not None
    assert hit.patch_zncc >= 0.68


def test_suppresses_legitimate_same_figure_fluorescence_channel_split():
    """Same-figure GFP (green-only) vs Merged fluorescence channels must not false-positive by default."""
    cfg = AuditConfig()
    merged = generate_microscopy_panel(611, style="fluorescence")
    # Build monochromatic green GFP channel from the exact same field
    gfp_only = np.zeros_like(merged)
    gfp_only[:, :, 1] = merged[:, :, 1]

    pa = _make_panel(merged, "fig1::P1")
    pb = _make_panel(gfp_only, "fig1::P2")
    # Same figure (image_id)
    pa.image_id = "paper::p2_img1"
    pb.image_id = "paper::p2_img1"

    fa = extract_panel_features(pa, cfg)
    fb = extract_panel_features(pb, cfg)

    assert verify_panel_pair(pa, fa, pb, fb, cfg, 1) is None
    # Opting into --include-multichannel surfaces it
    cfg_inc = AuditConfig(include_multichannel_splits=True)
    assert verify_panel_pair(pa, fa, pb, fb, cfg_inc, 1) is not None


def test_suppresses_legitimate_same_figure_zoom_inset():
    """Unrotated same-figure magnified zoom-in inset should be suppressed by default."""
    import cv2

    cfg = AuditConfig()
    overview = generate_microscopy_panel(622, h=420, w=460, style="histology")
    crop = overview[80:290, 100:330]
    zoomed = cv2.resize(crop, (460, 420), interpolation=cv2.INTER_LINEAR)

    pa = _make_panel(overview, "fig2::P1")
    pb = _make_panel(zoomed, "fig2::P2")
    pa.image_id = "paper::p4_img1"
    pb.image_id = "paper::p4_img1"

    fa = extract_panel_features(pa, cfg)
    fb = extract_panel_features(pb, cfg)

    assert verify_panel_pair(pa, fa, pb, fb, cfg, 1) is None
    assert verify_panel_pair(pa, fa, pb, fb, AuditConfig(include_zoom_insets=True), 1) is not None
    # Reverse order (zoomed inset as Panel A, overview as Panel B) must also be suppressed
    assert verify_panel_pair(pb, fb, pa, fa, cfg, 1) is None
    rev = verify_panel_pair(pb, fb, pa, fa, AuditConfig(include_zoom_insets=True), 1)
    assert rev is not None
    assert rev.overlap_ratio <= 1.0


def test_two_tier_triage_classification():
    """Verify Tier 1 (anomaly) vs Tier 2 (same-figure identical field) classification rules."""
    cfg = AuditConfig()
    base = generate_microscopy_panel(633, style="histology")

    # 1) Same-figure exact unrotated reuse -> Tier 2 Same-Field Review
    pa = _make_panel(base, "paper::p1_img1_P1")
    pb = _make_panel(base.copy(), "paper::p1_img1_P2")
    pa.source_path = pb.source_path = "paper.pdf"
    pa.image_id = pb.image_id = "paper::p1_img1"
    fa, fb = extract_panel_features(pa, cfg), extract_panel_features(pb, cfg)

    same_fig_exact = verify_panel_pair(pa, fa, pb, fb, cfg, 1)
    assert same_fig_exact is not None
    assert same_fig_exact.alert_tier == "tier2_same_field_review"
    assert same_fig_exact.detection_method == "rootsift_affine"

    # 2) Same-figure WB dense detection -> ALWAYS Tier 1 Anomaly
    same_fig_exact.detection_method = "wb_dense_ncc"
    assert classify_alert_tier(same_fig_exact, pa, pb) == "tier1_anomaly"
    same_fig_exact.detection_method = "rootsift_affine"

    # 3) Near-zero wrap-around angle (-4.5 deg / 358 deg) remains Tier 2; >5 deg -> Tier 1
    same_fig_exact.rotation_deg = 358.0
    assert classify_alert_tier(same_fig_exact, pa, pb) == "tier2_same_field_review"
    same_fig_exact.rotation_deg = 7.5
    assert classify_alert_tier(same_fig_exact, pa, pb) == "tier1_anomaly"
    same_fig_exact.rotation_deg = 0.0

    # 4) Scale divergence outside [0.85, 1.18] -> Tier 1
    same_fig_exact.scale_x = same_fig_exact.scale_y = 1.25
    assert classify_alert_tier(same_fig_exact, pa, pb) == "tier1_anomaly"
    same_fig_exact.scale_x = same_fig_exact.scale_y = 1.0

    # 5) Cross-figure (same PDF, different image_id) -> Tier 1 Anomaly
    pb_other_fig = _make_panel(base.copy(), "paper::p3_img2_P1")
    pb_other_fig.source_path = "paper.pdf"
    pb_other_fig.image_id = "paper::p3_img2"
    cross_fig = verify_panel_pair(
        pa, fa, pb_other_fig, extract_panel_features(pb_other_fig, cfg), cfg, 1
    )
    assert cross_fig is not None
    assert cross_fig.alert_tier == "tier1_anomaly"

    # 6) Same-figure rotated, flipped, or partially cropped -> Tier 1 Anomaly
    for attack in ("rot_90", "flip_horizontal", "crop_55pct"):
        attacked = apply_attack(base, attack)
        pb_att = _make_panel(attacked, f"paper::p1_img1_{attack}")
        pb_att.source_path = "paper.pdf"
        pb_att.image_id = "paper::p1_img1"
        hit = verify_panel_pair(pa, fa, pb_att, extract_panel_features(pb_att, cfg), cfg, 1)
        assert hit is not None, f"Expected match for {attack}"
        assert hit.alert_tier == "tier1_anomaly", f"Expected Tier 1 for {attack}"


def test_detects_aspect_ratio_stretched_reuse_via_lite_asift():
    """2-pass Lite-ASIFT refinement must catch 1.45x non-uniformly stretched figure reuse."""
    import cv2

    cfg = AuditConfig()
    base = generate_microscopy_panel(644, h=420, w=360, style="histology")
    # Crop 78% region and squash height/stretch width by ~1.45x (simulates PowerPoint edge-drag)
    crop = base[30:360, 20:320]
    stretched = cv2.resize(crop, (420, 310), interpolation=cv2.INTER_AREA)

    pa = _make_panel(base, "paperA::p4_P1")
    pb = _make_panel(stretched, "paperB::p11_P2")
    pa.source_path = "paperA.pdf"
    pb.source_path = "paperB.pdf"

    hit = verify_panel_pair(
        pa, extract_panel_features(pa, cfg), pb, extract_panel_features(pb, cfg), cfg, 1
    )
    assert hit is not None
    assert hit.cross_paper is True
    assert hit.alert_tier == "tier1_anomaly"
    assert "Aspect-Stretched" in hit.transform_label
    assert hit.warped_zncc >= 0.70
