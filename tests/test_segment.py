"""Unit tests for composite multi-panel figure segmentation."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from synthetic_suite import (  # noqa: E402
    compose_figure_grid,
    generate_bar_chart_panel,
    generate_microscopy_panel,
    generate_western_blot_panel,
)

from figsleuth.models import AuditConfig, ExtractedImage  # noqa: E402
from figsleuth.segment import segment_image_into_panels  # noqa: E402


def _make_extracted(rgb: np.ndarray) -> ExtractedImage:
    h, w = rgb.shape[:2]
    return ExtractedImage(
        image_id="test::p1_img1",
        source_path="test.pdf",
        source_name="test.pdf",
        page_num=1,
        xref=1,
        width=w,
        height=h,
        sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
        rgb=rgb,
    )


def test_segments_2x2_composite_light_background():
    panels_in = [
        generate_microscopy_panel(1, style="fluorescence"),
        generate_microscopy_panel(2, style="histology"),
        generate_western_blot_panel(3),
        generate_bar_chart_panel(4),
    ]
    composite = compose_figure_grid(panels_in, cols=2, gutter=18, bg_value=255)
    out = segment_image_into_panels(_make_extracted(composite), AuditConfig())
    assert len(out) == 4
    # Verify reading-order indexing P1..P4
    assert [p.panel_index for p in out] == [1, 2, 3, 4]


def test_does_not_oversplit_single_western_blot():
    wb = generate_western_blot_panel(42, h=180, w=400)
    out = segment_image_into_panels(_make_extracted(wb), AuditConfig())
    assert len(out) == 1


def test_does_not_oversplit_tall_western_blot_or_chart():
    wb_tall = generate_western_blot_panel(43, h=360, w=420)
    chart = generate_bar_chart_panel(44, h=360, w=420)
    assert len(segment_image_into_panels(_make_extracted(wb_tall), AuditConfig())) == 1
    assert len(segment_image_into_panels(_make_extracted(chart), AuditConfig())) == 1


def test_does_not_oversplit_single_fluorescence_panel():
    fl = generate_microscopy_panel(77, h=340, w=380, style="fluorescence")
    out = segment_image_into_panels(_make_extracted(fl), AuditConfig())
    assert len(out) == 1


def test_does_not_oversplit_single_photo_with_thin_annotation_line():
    """A 1px vertical wound-healing boundary line drawn over one continuous micrograph must not split it."""
    panel = generate_microscopy_panel(88, h=380, w=420, style="histology")
    panel[:, 208:209, :] = 15  # 1px crisp black annotation line over continuous tissue
    out = segment_image_into_panels(_make_extracted(panel), AuditConfig())
    assert len(out) == 1


def test_does_not_oversplit_fluorescence_with_bright_midline_channel():
    """A single green fluorescence micrograph with a bright horizontal tissue channel must stay 1 panel."""
    # Mirrors PMC4658131 p17_img10 (289x386) and larger 600x520 tilted glowing-channel cases
    rng = np.random.default_rng(91)
    for h, w in [(386, 289), (600, 520)]:
        img = np.zeros((h, w, 3), dtype=np.float32)
        img[:, :, 1] = rng.normal(52.0, 14.0, (h, w))
        img[:, :, 0] = rng.normal(24.0, 8.0, (h, w))
        img[:, :, 2] = rng.normal(10.0, 5.0, (h, w))
        # Draw a bright slightly tilted horizontal glowing green vessel/channel across the middle
        yy = np.arange(h, dtype=np.float32)[:, None]
        xx = np.arange(w, dtype=np.float32)[None, :]
        center = (h / 2.0) + 6.0 * (xx / max(w, 1) - 0.5)
        dist = np.abs(yy - center)
        band = np.exp(-0.5 * (dist / 8.0) ** 2)
        img[:, :, 1] += 185.0 * band
        img[:, :, 0] += 110.0 * band
        # Slight dark lumen crease along the tilted centerline
        crease = np.exp(-0.5 * (dist / 1.6) ** 2)
        img[:, :, 1] -= 45.0 * crease
        rgb = np.clip(img, 0, 255).astype(np.uint8)
        out = segment_image_into_panels(_make_extracted(rgb), AuditConfig())
        assert len(out) == 1


def test_segments_t_junction_pinwheel_composite_figure():
    """Pinwheel / T-junction layouts block full-span guillotine cuts and require connected-component splitting."""
    canvas = np.full((640, 760, 3), 255, dtype=np.uint8)
    p1 = generate_microscopy_panel(101, h=180, w=200, style="histology")
    p2 = generate_microscopy_panel(102, h=180, w=200, style="histology")
    tall_right = generate_microscopy_panel(103, h=390, w=240, style="fluorescence")
    wide_bottom = generate_microscopy_panel(104, h=180, w=460, style="histology")

    canvas[20:200, 20:220] = p1
    canvas[220:400, 20:220] = p2
    canvas[20:410, 250:490] = tall_right
    canvas[430:610, 20:480] = wide_bottom
    canvas[20:610, 510:740] = generate_microscopy_panel(105, h=590, w=230, style="fluorescence")

    out = segment_image_into_panels(_make_extracted(canvas), AuditConfig())
    assert len(out) >= 5


def test_segments_gray_canvas_2x2_composite():
    """Uniform non-white gray canvas composites (e.g. bg=170) should split just as cleanly as white ones."""
    panels_in = [
        generate_microscopy_panel(201, style="fluorescence"),
        generate_microscopy_panel(202, style="histology"),
        generate_microscopy_panel(203, style="histology"),
        generate_western_blot_panel(204, h=340, w=380),
    ]
    composite = compose_figure_grid(panels_in, cols=2, gutter=16, bg_value=170)
    out = segment_image_into_panels(_make_extracted(composite), AuditConfig())
    assert len(out) == 4
    assert [p.panel_index for p in out] == [1, 2, 3, 4]


def test_segments_black_gutter_composite_with_outer_frame():
    """Full-bleed 2x2 histology composites separated by thick black gutters + outer black frame."""
    panels_in = [
        generate_microscopy_panel(211, h=280, w=340, style="histology"),
        generate_microscopy_panel(212, h=280, w=340, style="histology"),
        generate_microscopy_panel(213, h=280, w=340, style="histology"),
        generate_microscopy_panel(214, h=280, w=340, style="histology"),
    ]
    # Thick 12px black cross gutters and 4px left/right black bars (top/bottom full-bleed)
    canvas = np.zeros((572, 700, 3), dtype=np.uint8)
    canvas[0:280, 4:344] = panels_in[0]
    canvas[0:280, 356:696] = panels_in[1]
    canvas[292:572, 4:344] = panels_in[2]
    canvas[292:572, 356:696] = panels_in[3]

    out = segment_image_into_panels(_make_extracted(canvas), AuditConfig())
    assert len(out) == 4


def test_segments_outer_framed_composite_and_boxed_blots():
    """A thin rectangular border frame wrapping a composite (or stacked Western blots) must be stripped first."""
    blots = [
        generate_western_blot_panel(221, h=110, w=360),
        generate_western_blot_panel(222, h=110, w=360),
        generate_western_blot_panel(223, h=110, w=360),
    ]
    inner = compose_figure_grid(blots, cols=1, gutter=14, bg_value=255)
    # Wrap the entire composite in a crisp 4px black rectangular border frame
    framed = cv2.copyMakeBorder(inner, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    out = segment_image_into_panels(_make_extracted(framed), AuditConfig())
    assert len(out) == 3

    # Also test a 2x2 grid wrapped in a 3px dark-gray border frame on a gray canvas
    grid = compose_figure_grid(
        [generate_microscopy_panel(230 + i, h=220, w=240, style="histology") for i in range(4)],
        cols=2,
        gutter=14,
        bg_value=185,
    )
    framed_grid = cv2.copyMakeBorder(grid, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(25, 25, 25))
    out_grid = segment_image_into_panels(_make_extracted(framed_grid), AuditConfig())
    assert len(out_grid) == 4


def test_segments_dark_polarity_fluorescence_with_white_gutter():
    """Two stacked dark fluorescence micrographs separated by a pure-white horizontal gutter."""
    p_top = generate_microscopy_panel(241, h=220, w=240, style="fluorescence")
    p_bot = generate_microscopy_panel(242, h=220, w=240, style="fluorescence")
    canvas = np.full((452, 240, 3), 255, dtype=np.uint8)
    canvas[0:220, :] = p_top
    canvas[232:452, :] = p_bot
    out = segment_image_into_panels(_make_extracted(canvas), AuditConfig())
    assert len(out) == 2


def test_segments_borderless_abutting_2plus2plus1_t_junction():
    """Zero-gutter 2+2+1 abutting microscopy composite (with centered bottom panel) splits into 5 panels."""
    p1 = generate_microscopy_panel(301, h=300, w=360, style="histology")
    p2 = generate_microscopy_panel(302, h=300, w=360, style="fluorescence")
    p3 = generate_microscopy_panel(303, h=300, w=360, style="fluorescence")
    p4 = generate_microscopy_panel(304, h=300, w=360, style="histology")
    p5 = generate_microscopy_panel(305, h=300, w=360, style="histology")

    canvas = np.full((900, 720, 3), 255, dtype=np.uint8)
    canvas[0:300, 0:360] = p1
    canvas[0:300, 360:720] = p2
    canvas[300:600, 0:360] = p3
    canvas[300:600, 360:720] = p4
    canvas[600:900, 180:540] = p5  # centered bottom T-junction touching row 2 with zero gutter

    out = segment_image_into_panels(_make_extracted(canvas), AuditConfig())
    assert len(out) == 5
