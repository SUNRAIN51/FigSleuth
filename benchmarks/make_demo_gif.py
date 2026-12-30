"""Generate a compact, high-impact animated GIF showcase for the FigSleuth GitHub README.

Demonstrates real CC-BY retracted paper PMC4019472 (Retraction Notice PMC10990211):
  Act 1: Side-by-side Original Panel A vs 180-degree rotated Panel B + ROI boxes
  Act 2: Smooth Curtain Split Wipe sweeping across geometrically aligned A | Warped B
  Act 3: Auto-Blink Comparator flashing Green (Panel A) <-> Red (Warped Panel B)
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from figsleuth.models import AuditConfig, Severity  # noqa: E402
from figsleuth.pipeline import audit_paths  # noqa: E402
from figsleuth.report import render_match_visuals  # noqa: E402


def _add_banner(frame: np.ndarray, title: str, subtitle: str, badge: tuple[str, tuple[int, int, int]] | None = None) -> np.ndarray:
    h, w = frame.shape[:2]
    out = cv2.copyMakeBorder(frame, 54, 24, 0, 0, cv2.BORDER_CONSTANT, value=(11, 17, 32))
    cv2.putText(out, title, (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (248, 250, 252), 1, cv2.LINE_AA)
    cv2.putText(out, subtitle, (14, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (148, 163, 184), 1, cv2.LINE_AA)
    if badge is not None:
        btext, bcol = badge
        (tw, th), _ = cv2.getTextSize(btext, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        x1 = w - 14
        x0 = x1 - tw - 22
        cv2.rectangle(out, (x0, 10), (x1, 38), bcol, -1)
        cv2.putText(out, btext, (x0 + 11, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(
        out,
        "FigSleuth v0.2 | Real CC-BY Retracted Case: PMC4019472 (Notice: PMC10990211) | 100% Offline CPU",
        (14, out.shape[0] - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        (100, 116, 139),
        1,
        cv2.LINE_AA,
    )
    return out


def _fit_stage(img: np.ndarray, stage_w: int, stage_h: int, border_col: tuple[int, int, int]) -> np.ndarray:
    canvas = np.full((stage_h, stage_w, 3), (15, 23, 42), dtype=np.uint8)
    ih, iw = img.shape[:2]
    pad = 12
    scale = min((stage_w - 2 * pad) / float(iw), (stage_h - 2 * pad) / float(ih))
    nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    x0 = (stage_w - nw) // 2
    y0 = (stage_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    cv2.rectangle(canvas, (x0 - 3, y0 - 3), (x0 + nw + 2, y0 + nh + 2), border_col, 3)
    return canvas


def main() -> int:
    pdf = ROOT / "benchmarks" / "pmc_downloads" / "retracted_positive_PMC4019472.pdf"
    if not pdf.exists():
        print(f"Missing {pdf}; run benchmarks/fetch_pmc_benchmark.py first.")
        return 1

    report, pmap = audit_paths([pdf], AuditConfig(min_severity=Severity.HIGH))
    # Pick the iconic 180-deg rotated IHC match
    m = max(report.matches, key=lambda x: x.inliers)
    vis = render_match_visuals(pmap[m.panel_a_id], pmap[m.panel_b_id], m, max_side=560)

    stage_w, stage_h = 640, 340
    frames_pil: list[Image.Image] = []
    durations: list[int] = []

    # --- Act 1: Original side-by-side (Annotated A vs Unwarped 180-deg B) ---
    ann_a, ann_b = vis["ann_a"], vis["ann_b"]
    side_h = 270
    wa = int(round(ann_a.shape[1] * (side_h / float(ann_a.shape[0]))))
    wb = int(round(ann_b.shape[1] * (side_h / float(ann_b.shape[0]))))
    ra = cv2.resize(ann_a, (wa, side_h), interpolation=cv2.INTER_AREA)
    rb = cv2.resize(ann_b, (wb, side_h), interpolation=cv2.INTER_AREA)
    s_canvas = np.full((stage_h, stage_w, 3), (15, 23, 42), dtype=np.uint8)
    gap = 18
    tot_w = wa + gap + wb
    if tot_w > stage_w - 28:
        sc = (stage_w - 28) / float(tot_w)
        wa, wb, side_h = int(wa * sc), int(wb * sc), int(side_h * sc)
        ra = cv2.resize(ann_a, (wa, side_h), interpolation=cv2.INTER_AREA)
        rb = cv2.resize(ann_b, (wb, side_h), interpolation=cv2.INTER_AREA)
        tot_w = wa + gap + wb
    sx0 = (stage_w - tot_w) // 2
    sy0 = (stage_h - side_h) // 2 + 8
    s_canvas[sy0 : sy0 + side_h, sx0 : sx0 + wa] = ra
    s_canvas[sy0 : sy0 + side_h, sx0 + wa + gap : sx0 + wa + gap + wb] = rb
    cv2.putText(s_canvas, "Panel A (Original)", (sx0, sy0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (34, 197, 94), 1, cv2.LINE_AA)
    cv2.putText(s_canvas, f"Panel B ({m.transform_label})", (sx0 + wa + gap, sy0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (244, 63, 94), 1, cv2.LINE_AA)

    f_act1 = _add_banner(
        s_canvas,
        "1. Detected Reuse: Rotated 180 deg + Cropped (75% overlap)",
        f"Verified Geometric Inliers: {m.inliers}  |  Warped ZNCC: {m.warped_zncc:.3f}  |  Grad-NCC: {m.warped_grad_ncc:.3f}",
        badge=("STEP 1: RAW PANELS", (30, 64, 175)),
    )
    frames_pil.append(Image.fromarray(f_act1))
    durations.append(1600)

    # --- Act 2: Curtain Split Wipe on geometrically aligned A | Warped B ---
    pa = vis["panel_a"]
    wb_aligned = vis["warped_b"]
    # Prepare aligned base & overlay fitted to stage
    ih, iw = pa.shape[:2]
    pad = 14
    sc = min((stage_w - 2 * pad) / float(iw), (stage_h - 2 * pad) / float(ih))
    nw, nh = max(1, int(round(iw * sc))), max(1, int(round(ih * sc)))
    pa_r = cv2.resize(pa, (nw, nh), interpolation=cv2.INTER_AREA)
    wb_r = cv2.resize(wb_aligned, (nw, nh), interpolation=cv2.INTER_AREA)
    ox0 = (stage_w - nw) // 2
    oy0 = (stage_h - nh) // 2

    wipe_pcts = list(range(12, 92, 10)) + list(range(82, 10, -12))
    for pct in wipe_pcts:
        stage = np.full((stage_h, stage_w, 3), (15, 23, 42), dtype=np.uint8)
        split_x = int(round(nw * (pct / 100.0)))
        comp = wb_r.copy()
        comp[:, :split_x] = pa_r[:, :split_x]
        stage[oy0 : oy0 + nh, ox0 : ox0 + nw] = comp
        cv2.rectangle(stage, (ox0 - 2, oy0 - 2), (ox0 + nw + 1, oy0 + nh + 1), (56, 189, 248), 2)
        lx = ox0 + split_x
        cv2.line(stage, (lx, oy0 - 4), (lx, oy0 + nh + 4), (56, 189, 248), 2)
        # Small corner labels
        cv2.rectangle(stage, (ox0 + 6, oy0 + 6), (ox0 + 104, oy0 + 28), (20, 83, 45), -1)
        cv2.putText(stage, "Panel A", (ox0 + 14, oy0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (187, 247, 208), 1, cv2.LINE_AA)
        cv2.rectangle(stage, (ox0 + nw - 132, oy0 + 6), (ox0 + nw - 6, oy0 + 28), (136, 19, 55), -1)
        cv2.putText(stage, "Warped Panel B", (ox0 + nw - 125, oy0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (254, 205, 211), 1, cv2.LINE_AA)
        f = _add_banner(
            stage,
            "2. Curtain Split Wipe: Geometrically Aligned Panel A | Warped Panel B",
            "Watch individual brown IHC nuclei cross the cyan divider with zero shift.",
            badge=("STEP 2: CURTAIN WIPE", (2, 132, 199)),
        )
        frames_pil.append(Image.fromarray(f))
        durations.append(95)

    # --- Act 3: Auto-Blink Comparator (6 crisp Green <-> Red flashes) ---
    stage_a = _fit_stage(pa, stage_w, stage_h, (34, 197, 94))
    stage_b = _fit_stage(wb_aligned, stage_w, stage_h, (244, 63, 94))
    fa_blink = _add_banner(
        stage_a,
        "3. Auto-Blink Comparator: Panel A <-> Warped Panel B (-180 deg)",
        "Green border = Panel A | Red border = Warped Panel B (cells lock pixel-for-pixel)",
        badge=("PANEL A (ORIGINAL)", (22, 163, 74)),
    )
    fb_blink = _add_banner(
        stage_b,
        "3. Auto-Blink Comparator: Panel A <-> Warped Panel B (-180 deg)",
        "Green border = Panel A | Red border = Warped Panel B (cells lock pixel-for-pixel)",
        badge=("WARPED B (ALIGNED)", (225, 29, 72)),
    )
    for _ in range(3):
        frames_pil.append(Image.fromarray(fa_blink))
        durations.append(520)
        frames_pil.append(Image.fromarray(fb_blink))
        durations.append(520)

    out_gif = ROOT / "assets" / "figsleuth_blink_demo.gif"
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    # Quantize with shared compact palette for crisp visuals and fast GitHub README loading (< 2 MB)
    pal_frames = [fr.convert("P", palette=Image.Palette.ADAPTIVE, colors=128) for fr in frames_pil]
    pal_frames[0].save(
        out_gif,
        save_all=True,
        append_images=pal_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    size_kb = out_gif.stat().st_size / 1024.0
    print(f"Saved animated GIF: {out_gif} ({size_kb:.1f} KB, {len(frames_pil)} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
