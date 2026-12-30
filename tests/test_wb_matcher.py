"""Unit and integration tests for the keypoint-free dense Western blot matcher."""

from __future__ import annotations

import hashlib
import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from synthetic_suite import (  # noqa: E402
    apply_attack,
    generate_western_blot_panel,
)

from figsleuth.ingest import ingest_paths  # noqa: E402
from figsleuth.modality import classify_panel_modality  # noqa: E402
from figsleuth.models import AuditConfig, MatchFinding, ModalityClass, Panel, Severity  # noqa: E402
from figsleuth.report import render_match_visuals  # noqa: E402
from figsleuth.segment import segment_image_into_panels  # noqa: E402
from figsleuth.wb_matcher import (  # noqa: E402
    find_wb_dense_matches,
    is_wb_strip_candidate,
    verify_wb_strip_pair,
)


def _make_panel(
    rgb: np.ndarray,
    pid: str,
    image_id: str | None = None,
    source_name: str = "paper.pdf",
) -> Panel:
    h, w = rgb.shape[:2]
    panel = Panel(
        panel_id=pid,
        image_id=image_id or pid,
        source_path=source_name,
        source_name=source_name,
        page_num=1,
        panel_index=1,
        bbox_in_image=(0, 0, w, h),
        width=w,
        height=h,
        sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
        rgb=rgb,
    )
    return classify_panel_modality(panel)


def _assert_render_alignment_valid(
    panel_a: Panel,
    panel_b: Panel,
    finding: MatchFinding,
    min_aligned_zncc: float = 0.80,
) -> None:
    """Verify affine_matrix and flipped_horizontal align B onto A in report.render_match_visuals."""
    # Resolve panels in finding's (panel_a_id, panel_b_id) order
    pmap = {panel_a.panel_id: panel_a, panel_b.panel_id: panel_b}
    pa = pmap[finding.panel_a_id]
    pb = pmap[finding.panel_b_id]
    vis = render_match_visuals(pa, pb, finding)
    assert vis["panel_a"].shape == vis["warped_b"].shape
    assert len(finding.roi_polygon_a) == 4
    assert len(finding.roi_polygon_b) == 4

    # Check pixel ZNCC inside valid warped region
    assert pa.rgb is not None and pb.rgb is not None
    ha, wa = pa.rgb.shape[:2]
    hb, wb = pb.rgb.shape[:2]
    b_src = cv2.flip(pb.rgb, 1) if finding.flipped_horizontal else pb.rgb
    mat = np.array(finding.affine_matrix, dtype=np.float64)
    warped_b = cv2.warpAffine(b_src, mat, (wa, ha), flags=cv2.INTER_LINEAR)
    ones = np.full((hb, wb), 255, dtype=np.uint8)
    mask = cv2.erode(
        cv2.warpAffine(ones, mat, (wa, ha), flags=cv2.INTER_NEAREST),
        np.ones((5, 5), dtype=np.uint8),
    ) > 200
    assert int(np.count_nonzero(mask)) >= 500
    ga = cv2.cvtColor(pa.rgb, cv2.COLOR_RGB2GRAY)[mask].astype(np.float64)
    gb = cv2.cvtColor(warped_b, cv2.COLOR_RGB2GRAY)[mask].astype(np.float64)
    ga -= ga.mean()
    gb -= gb.mean()
    zncc = float(np.dot(ga, gb) / max(float(np.linalg.norm(ga) * np.linalg.norm(gb)), 1e-6))
    assert zncc >= min_aligned_zncc, f"Aligned render ZNCC too low: {zncc:.3f}"


def test_detects_exact_wb_duplication():
    cfg = AuditConfig()
    base = generate_western_blot_panel(1001, h=140, w=480)
    pa = _make_panel(base, "fig1#P1")
    pb = _make_panel(base.copy(), "fig2#P1")

    findings = find_wb_dense_matches([pa, pb], existing_pairs=set(), config=cfg)
    assert len(findings) == 1
    hit = findings[0]
    assert hit.detection_method == "wb_dense_ncc"
    assert hit.alert_tier == "tier1_anomaly"
    assert hit.severity == Severity.HIGH
    assert hit.flipped_horizontal is False
    assert abs(hit.rotation_deg) < 1.0
    assert hit.warped_zncc >= 0.98
    assert hit.warped_grad_ncc >= 0.95
    assert hit.warped_ssim >= 0.90
    _assert_render_alignment_valid(pa, pb, hit, min_aligned_zncc=0.98)


def test_detects_horizontal_flip_with_asymmetric_label_margins():
    cfg = AuditConfig()
    base = generate_western_blot_panel(1002, h=130, w=460)
    flipped = cv2.flip(base, 1)

    # Add detached white protein-label margin on the right of Panel B
    padded_b = np.full((130, 560, 3), 255, dtype=np.uint8)
    padded_b[:, :460] = flipped
    cv2.putText(padded_b, "Tubulin", (475, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2)

    pa = _make_panel(base, "wbA")
    pb = _make_panel(padded_b, "wbB")
    hit = verify_wb_strip_pair(pa, pb, cfg)
    assert hit is not None
    assert hit.flipped_horizontal is True
    assert abs(hit.rotation_deg) < 1.0
    assert "Horizontally Flipped" in hit.transform_label
    assert hit.warped_zncc >= 0.95
    _assert_render_alignment_valid(pa, pb, hit, min_aligned_zncc=0.92)


def test_detects_vertical_flip_and_180_rotation():
    cfg = AuditConfig()
    base = generate_western_blot_panel(1003, h=135, w=470)

    # 180-degree rotation
    pa = _make_panel(base, "wb_base")
    pb_rot = _make_panel(cv2.rotate(base, cv2.ROTATE_180), "wb_rot180")
    hit_rot = verify_wb_strip_pair(pa, pb_rot, cfg)
    assert hit_rot is not None
    assert hit_rot.flipped_horizontal is False
    assert abs(hit_rot.rotation_deg - 180.0) < 1.0
    assert "Rotated 180" in hit_rot.transform_label
    _assert_render_alignment_valid(pa, pb_rot, hit_rot, min_aligned_zncc=0.95)

    # Vertical flip (represented as hflip + 180 deg rotation for report.py compatibility)
    pb_vf = _make_panel(cv2.flip(base, 0), "wb_vflip")
    hit_vf = verify_wb_strip_pair(pa, pb_vf, cfg)
    assert hit_vf is not None
    assert hit_vf.flipped_horizontal is True
    assert abs(hit_vf.rotation_deg - 180.0) < 1.0
    assert "Vertically Flipped" in hit_vf.transform_label
    _assert_render_alignment_valid(pa, pb_vf, hit_vf, min_aligned_zncc=0.95)


def test_detects_brightness_contrast_gamma_and_jpeg_shifts():
    cfg = AuditConfig()
    base = generate_western_blot_panel(1004, h=140, w=460)
    pa = _make_panel(base, "wb_orig")

    # Bright exposure/gamma-shifted blot (realistic Western blot overexposure)
    f = base.astype(np.float32) / 255.0
    gamma_bright = (np.clip(np.power(np.clip(f, 1e-4, 1.0), 0.78) * 1.08 + 0.04, 0.0, 1.0) * 255.0).astype(
        np.uint8
    )
    pb_bright = _make_panel(gamma_bright, "wb_gamma")
    hit_bright = verify_wb_strip_pair(pa, pb_bright, cfg)
    assert hit_bright is not None
    assert hit_bright.warped_zncc >= 0.90
    assert "Contrast/Gamma Adjusted" in hit_bright.transform_label

    # Extreme highlight-clipped synthetic gamma attack (from synthetic_suite)
    extreme_gamma = apply_attack(base, "brightness_contrast_gamma")
    pb_ext = _make_panel(extreme_gamma, "wb_ext_gamma")
    pb_ext.modality = ModalityClass.WESTERN_BLOT
    hit_ext = verify_wb_strip_pair(pa, pb_ext, cfg)
    assert hit_ext is not None
    assert hit_ext.warped_zncc >= 0.88

    # Darkened contrast-shifted blot
    dark = np.clip(base.astype(np.float32) * 0.65 - 20.0, 0, 255).astype(np.uint8)
    pb_dark = _make_panel(dark, "wb_dark")
    hit_dark = verify_wb_strip_pair(pa, pb_dark, cfg)
    assert hit_dark is not None
    assert hit_dark.severity == Severity.HIGH
    assert hit_dark.warped_zncc >= 0.95

    # Mild scale (0.95x) + JPEG Q45 compression
    scaled = cv2.resize(base, (int(460 * 0.95), int(140 * 0.95)), interpolation=cv2.INTER_AREA)
    buf = io.BytesIO()
    Image.fromarray(scaled).save(buf, format="JPEG", quality=45)
    buf.seek(0)
    jpeg_rgb = np.array(Image.open(buf).convert("RGB"), dtype=np.uint8)
    pb_jpg = _make_panel(jpeg_rgb, "wb_jpg")
    hit_jpg = verify_wb_strip_pair(pa, pb_jpg, cfg)
    assert hit_jpg is not None
    assert hit_jpg.warped_zncc >= 0.95


@pytest.mark.parametrize("crop_slice", [(8, 132, 0, 320), (6, 134, 70, 390), (8, 132, 140, 460)])
def test_detects_cropped_substrip_in_either_panel_order(crop_slice: tuple[int, int, int, int]):
    cfg = AuditConfig()
    base = generate_western_blot_panel(1005, h=140, w=460)
    y0, y1, x0, x1 = crop_slice
    substrip = base[y0:y1, x0:x1].copy()

    p_full = _make_panel(base, "full_wb")
    p_crop = _make_panel(substrip, "crop_wb")

    # Works regardless of whether cropped strip is passed first or second
    hit1 = verify_wb_strip_pair(p_full, p_crop, cfg)
    hit2 = verify_wb_strip_pair(p_crop, p_full, cfg)
    assert hit1 is not None
    assert hit2 is not None
    assert hit1.warped_zncc >= 0.95
    assert hit2.warped_zncc >= 0.95
    _assert_render_alignment_valid(p_full, p_crop, hit1, min_aligned_zncc=0.92)
    _assert_render_alignment_valid(p_crop, p_full, hit2, min_aligned_zncc=0.92)


def test_zero_false_positives_on_10_distinct_clean_synthetic_wbs():
    cfg = AuditConfig()
    panels = [
        _make_panel(generate_western_blot_panel(2000 + i, h=140, w=440), f"clean_wb_{i}")
        for i in range(10)
    ]
    findings = find_wb_dense_matches(panels, existing_pairs=set(), config=cfg)
    assert findings == []


def test_rejects_pure_printed_text_and_respects_existing_pairs_and_config_flag():
    cfg = AuditConfig()

    # Pure printed text labels on white background MUST NOT match
    text_strip = np.full((110, 420, 3), 255, dtype=np.uint8)
    cv2.putText(text_strip, "Control  WT  KO  Rescue", (18, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (15, 15, 15), 2)
    pt1 = _make_panel(text_strip, "txt1")
    pt2 = _make_panel(text_strip.copy(), "txt2")
    pt1.modality = ModalityClass.WESTERN_BLOT
    pt2.modality = ModalityClass.WESTERN_BLOT
    assert verify_wb_strip_pair(pt1, pt2, cfg) is None

    # Square panel and tall single-lane panel are rejected by candidate filter
    tall_single = generate_western_blot_panel(3001, h=220, w=110)
    assert not is_wb_strip_candidate(_make_panel(tall_single, "tall_1lane"))

    # existing_pairs deduplication (both forward and reverse order) + enable_wb_dense=False
    base = generate_western_blot_panel(3002, h=130, w=460)
    pa = _make_panel(base, "P1")
    pb = _make_panel(base.copy(), "P2")
    assert find_wb_dense_matches([pa, pb], existing_pairs={("P1", "P2")}, config=cfg) == []
    assert find_wb_dense_matches([pa, pb], existing_pairs={("P2", "P1")}, config=cfg) == []
    assert find_wb_dense_matches([pa, pb], existing_pairs=set(), config=AuditConfig(enable_wb_dense=False)) == []


def _extract_pdf_panels(pdf_path: Path, cfg: AuditConfig) -> list[Panel]:
    _, imgs = ingest_paths([pdf_path], cfg)
    panels: list[Panel] = []
    for im in imgs:
        for pan in segment_image_into_panels(im, cfg):
            classify_panel_modality(pan)
            panels.append(pan)
    return panels


def test_real_pmc3595257_retracted_wb_detected():
    pdf_path = ROOT / "benchmarks" / "pmc_downloads" / "retracted_positive_PMC3595257.pdf"
    if not pdf_path.exists():
        pytest.skip("Real CC-BY benchmark PDF PMC3595257 not downloaded locally")

    cfg = AuditConfig()
    panels = _extract_pdf_panels(pdf_path, cfg)
    findings = find_wb_dense_matches(panels, existing_pairs=set(), config=cfg)
    assert len(findings) >= 1, "Failed to detect retracted WB duplication in PMC3595257"

    # Must catch Figure 9 (page 7) H1 vs Tubulin duplication(s) with high confidence
    p7_hits = [f for f in findings if f.page_a == 7 and f.page_b == 7]
    assert len(p7_hits) >= 1
    assert all(h.severity == Severity.HIGH for h in p7_hits)
    assert all(h.detection_method == "wb_dense_ncc" for h in p7_hits)
    assert all(h.alert_tier == "tier1_anomaly" for h in p7_hits)

    pmap = {p.panel_id: p for p in panels}
    for hit in p7_hits:
        _assert_render_alignment_valid(pmap[hit.panel_a_id], pmap[hit.panel_b_id], hit, min_aligned_zncc=0.90)


@pytest.mark.parametrize(
    "pdf_name",
    [
        "clean_control_PMC12416842.pdf",
        "clean_control_PMC11530026.pdf",
        "clean_control_PMC12674569.pdf",
    ],
)
def test_real_clean_control_wbs_zero_false_positives(pdf_name: str):
    pdf_path = ROOT / "benchmarks" / "pmc_downloads" / pdf_name
    if not pdf_path.exists():
        pytest.skip(f"Real CC-BY clean control {pdf_name} not downloaded locally")

    cfg = AuditConfig()
    panels = _extract_pdf_panels(pdf_path, cfg)
    findings = find_wb_dense_matches(panels, existing_pairs=set(), config=cfg)
    assert findings == [], f"Unexpected clean-control WB false positives in {pdf_name}: {findings}"
