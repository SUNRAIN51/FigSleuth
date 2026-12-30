"""Unit tests for deterministic bio-photo vs chart/diagram modality classifier."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from synthetic_suite import (  # noqa: E402
    generate_bar_chart_panel,
    generate_microscopy_panel,
    generate_western_blot_panel,
)

from figsleuth.modality import classify_panel_modality  # noqa: E402
from figsleuth.models import ModalityClass, Panel  # noqa: E402


def _wrap(rgb: np.ndarray) -> Panel:
    h, w = rgb.shape[:2]
    return Panel(
        panel_id="p::1",
        image_id="p",
        source_path="p.pdf",
        source_name="p.pdf",
        page_num=1,
        panel_index=1,
        bbox_in_image=(0, 0, w, h),
        width=w,
        height=h,
        sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
        rgb=rgb,
    )


def test_classifies_bar_chart_as_chart():
    chart = generate_bar_chart_panel(11)
    p = classify_panel_modality(_wrap(chart))
    assert p.modality == ModalityClass.CHART_OR_DIAGRAM


def test_classifies_fluorescence_and_histology_as_bio_photo():
    fl = classify_panel_modality(_wrap(generate_microscopy_panel(12, style="fluorescence")))
    he = classify_panel_modality(_wrap(generate_microscopy_panel(13, style="histology")))
    assert fl.modality == ModalityClass.BIO_PHOTO
    assert he.modality == ModalityClass.BIO_PHOTO


def test_classifies_western_blot():
    wb = classify_panel_modality(_wrap(generate_western_blot_panel(14)))
    assert wb.modality in {ModalityClass.WESTERN_BLOT, ModalityClass.BIO_PHOTO}


def test_classifies_blank_as_low_info():
    blank = np.full((200, 200, 3), 250, dtype=np.uint8)
    p = classify_panel_modality(_wrap(blank))
    assert p.modality == ModalityClass.LOW_INFO


def test_classifies_rotated_axis_text_label_as_chart():
    import cv2

    canvas = np.full((260, 120, 3), 255, dtype=np.uint8)
    cv2.putText(canvas, "Relative", (8, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(canvas, "Level", (14, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(canvas, "(% Ctrl)", (6, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (0, 0, 0), 3, cv2.LINE_AA)
    p = classify_panel_modality(_wrap(canvas))
    assert p.modality == ModalityClass.CHART_OR_DIAGRAM
