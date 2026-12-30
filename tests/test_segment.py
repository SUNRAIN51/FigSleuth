"""Unit tests for composite multi-panel figure segmentation."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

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


def _make_extracted(rgb) -> ExtractedImage:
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


def test_does_not_oversplit_single_fluorescence_panel():
    fl = generate_microscopy_panel(77, h=340, w=380, style="fluorescence")
    out = segment_image_into_panels(_make_extracted(fl), AuditConfig())
    assert len(out) == 1
