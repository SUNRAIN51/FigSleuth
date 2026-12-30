"""Self-contained offline interactive HTML forensic report, CSV, and showcase visual exporter.

Highlights:
- Zero external CDN dependencies (100% air-gapped & private).
- Geometric Blink Comparator + live Opacity Overlay Slider + False-Color Diff view.
- Annotated side-by-side ROI bounding polygons and MAGSAC keypoint match lines.
- Built-in JSON / CSV export directly from the browser.
"""

from __future__ import annotations

import base64
import csv
import html
import io
import json
import os
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
import pymupdf
from PIL import Image

from figsleuth.ingest import IMAGE_EXTENSIONS, MAX_INGEST_SIDE
from figsleuth.models import AuditReport, CopyMoveFinding, MatchFinding, Panel


def _encode_png_b64(rgb: np.ndarray, max_side: int = 640, fmt: str = "JPEG") -> str:
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest > max_side:
        scale = max_side / float(longest)
        rgb = cv2.resize(
            rgb,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    buf = io.BytesIO()
    im = Image.fromarray(rgb)
    if fmt.upper() == "PNG":
        im.save(buf, format="PNG", optimize=True)
        mime = "image/png"
    else:
        im.save(buf, format="JPEG", quality=88)
        mime = "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_match_visuals(
    panel_a: Panel,
    panel_b: Panel,
    match: MatchFinding,
    max_side: int = 640,
) -> dict[str, np.ndarray]:
    """Generate aligned RGB arrays for interactive Blink/Overlay, Side-by-Side, Diff, and Keypoint Lines."""
    assert panel_a.rgb is not None and panel_b.rgb is not None
    img_a = panel_a.rgb.copy()
    img_b = panel_b.rgb.copy()
    ha, wa = img_a.shape[:2]
    hb, wb = img_b.shape[:2]

    # Warp Panel B into Panel A's exact pixel coordinate frame
    b_src = cv2.flip(img_b, 1) if match.flipped_horizontal else img_b
    M = np.array(match.affine_matrix, dtype=np.float64)
    warped_b = cv2.warpAffine(
        b_src,
        M,
        (wa, ha),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(15, 23, 42),
    )

    # Pixel difference heatmap inside valid warped overlap
    ones = np.full((hb, wb), 255, dtype=np.uint8)
    wmask = cv2.warpAffine(ones, M, (wa, ha), flags=cv2.INTER_NEAREST) > 128
    ga = cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gb = cv2.cvtColor(warped_b, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Normalize mean/std inside mask so pure brightness shifts appear clean in structural diff
    if np.count_nonzero(wmask) > 64:
        ga_n = (ga - float(np.mean(ga[wmask]))) / (float(np.std(ga[wmask])) + 1e-5)
        gb_n = (gb - float(np.mean(gb[wmask]))) / (float(np.std(gb[wmask])) + 1e-5)
        diff_norm = np.clip(np.abs(ga_n - gb_n) * 64.0, 0, 255).astype(np.uint8)
    else:
        diff_norm = np.abs(ga - gb).astype(np.uint8)
    diff_bgr = cv2.applyColorMap(diff_norm, cv2.COLORMAP_INFERNO)
    diff_rgb = cv2.cvtColor(diff_bgr, cv2.COLOR_BGR2RGB)
    diff_rgb[~wmask] = np.array([15, 23, 42], dtype=np.uint8)

    # Annotated A and B with ROI polygons
    ann_a = img_a.copy()
    ann_b = img_b.copy()
    thick_a = max(2, min(ha, wa) // 90)
    thick_b = max(2, min(hb, wb) // 90)
    if len(match.roi_polygon_a) >= 3:
        pts_a = np.array(match.roi_polygon_a, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(ann_a, [pts_a], True, (34, 197, 94), thick_a)
    if len(match.roi_polygon_b) >= 3:
        pts_b = np.array(match.roi_polygon_b, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(ann_b, [pts_b], True, (244, 63, 94), thick_b)

    # Keypoint correspondence canvas (normalize both panels to same height)
    target_h = min(420, max(ha, hb))
    sa = target_h / float(ha)
    sb = target_h / float(hb)
    wa_r = max(48, int(round(wa * sa)))
    wb_r = max(48, int(round(wb * sb)))
    ra = cv2.resize(ann_a, (wa_r, target_h), interpolation=cv2.INTER_AREA)
    rb = cv2.resize(ann_b, (wb_r, target_h), interpolation=cv2.INTER_AREA)
    gap = 24
    canvas = np.full((target_h, wa_r + gap + wb_r, 3), 15, dtype=np.uint8)
    canvas[:, :wa_r] = ra
    canvas[:, wa_r + gap :] = rb

    for pa, pb in zip(match.inlier_points_a, match.inlier_points_b, strict=False):
        x1, y1 = int(round(pa[0] * sa)), int(round(pa[1] * sa))
        x2, y2 = wa_r + gap + int(round(pb[0] * sb)), int(round(pb[1] * sb))
        cv2.circle(canvas, (x1, y1), 3, (34, 197, 94), -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (x2, y2), 3, (244, 63, 94), -1, lineType=cv2.LINE_AA)
        cv2.line(canvas, (x1, y1), (x2, y2), (56, 189, 248), 1, lineType=cv2.LINE_AA)

    # Resize A & warped B identically so Blink/Overlay CSS stacking is exact
    if max(ha, wa) > max_side:
        s = max_side / float(max(ha, wa))
        nw, nh = max(1, int(round(wa * s))), max(1, int(round(ha * s)))
        disp_a = cv2.resize(img_a, (nw, nh), interpolation=cv2.INTER_AREA)
        disp_wb = cv2.resize(warped_b, (nw, nh), interpolation=cv2.INTER_AREA)
        disp_diff = cv2.resize(diff_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        disp_a, disp_wb, disp_diff = img_a, warped_b, diff_rgb

    return {
        "panel_a": disp_a,
        "warped_b": disp_wb,
        "diff": disp_diff,
        "ann_a": ann_a,
        "ann_b": ann_b,
        "matches_canvas": canvas,
    }


def render_copy_move_visual(panel: Panel, finding: CopyMoveFinding) -> np.ndarray:
    """Draw source/target bounding boxes and displacement arrows on a copy-move panel."""
    assert panel.rgb is not None
    vis = panel.rgb.copy()
    ax0, ay0, ax1, ay1 = finding.region_a_bbox
    bx0, by0, bx1, by1 = finding.region_b_bbox
    thick = max(2, min(vis.shape[:2]) // 100)
    cv2.rectangle(vis, (ax0, ay0), (ax1, ay1), (34, 197, 94), thick)
    cv2.rectangle(vis, (bx0, by0), (bx1, by1), (244, 63, 94), thick)
    for pa, pb in zip(finding.points_a, finding.points_b, strict=False):
        p1 = (int(round(pa[0])), int(round(pa[1])))
        p2 = (int(round(pb[0])), int(round(pb[1])))
        cv2.line(vis, p1, p2, (56, 189, 248), 1, lineType=cv2.LINE_AA)
    return vis


def _format_context_hint(hint: str) -> str:
    labels = {
        "colocalization": "Colocalization",
        "timelapse": "Time-Lapse",
        "spatial_multigene": "Spatial Multi-Gene",
        "multichannel": "Multichannel",
        "zoom_inset": "Zoom Inset",
    }
    return labels.get(hint, hint.replace("_", " ").title())


def _render_panel_labels(labels: list[str]) -> str:
    cleaned = [lbl.strip() for lbl in labels if lbl and lbl.strip()]
    if not cleaned:
        return ""
    chips = "".join(
        f'<span class="label-chip">{html.escape(lbl)}</span>' for lbl in cleaned[:6]
    )
    return f' <span class="label-group" title="Nearby PDF panel labels">{chips}</span>'


def export_csv_report(report: AuditReport, out_path: str | Path) -> Path:
    """Write cross-panel findings to a flat CSV spreadsheet for editors/reviewers."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "finding_id",
        "alert_tier",
        "severity",
        "score",
        "detection_method",
        "context_hint",
        "cross_paper",
        "source_a",
        "page_a",
        "panel_a_id",
        "source_b",
        "page_b",
        "panel_b_id",
        "transform_label",
        "inliers",
        "warped_zncc",
        "warped_grad_ncc",
        "warped_ssim",
        "overlap_ratio",
        "vlm_verdict",
        "vlm_explanation",
    ]
    with p.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for m in report.matches:
            writer.writerow(
                {
                    "finding_id": m.finding_id,
                    "alert_tier": m.alert_tier,
                    "severity": m.severity.value,
                    "score": m.score,
                    "detection_method": m.detection_method,
                    "context_hint": m.context_hint or "",
                    "cross_paper": m.cross_paper,
                    "source_a": m.source_a,
                    "page_a": m.page_a,
                    "panel_a_id": m.panel_a_id,
                    "source_b": m.source_b,
                    "page_b": m.page_b,
                    "panel_b_id": m.panel_b_id,
                    "transform_label": m.transform_label,
                    "inliers": m.inliers,
                    "warped_zncc": m.warped_zncc,
                    "warped_grad_ncc": m.warped_grad_ncc,
                    "warped_ssim": m.warped_ssim,
                    "overlap_ratio": m.overlap_ratio,
                    "vlm_verdict": m.vlm_verdict.verdict if m.vlm_verdict else "",
                    "vlm_explanation": m.vlm_verdict.explanation if m.vlm_verdict else "",
                }
            )
    return p


def _pdf_jump_uri(
    source_path: str,
    page_num: int,
    report_dir: Path | None = None,
) -> str | None:
    """Return a relative POSIX URL (preferred for Chrome/Edge local HTML) or file:// URI to #page=N."""
    if not source_path:
        return None
    p = Path(source_path)
    if p.suffix.lower() != ".pdf":
        return None
    page_anchor = f"#page={max(1, int(page_num))}"
    try:
        resolved = p.expanduser().resolve()
        if report_dir is not None:
            try:
                rel = os.path.relpath(resolved, report_dir.expanduser().resolve())
                rel_posix = Path(rel).as_posix()
                return f"{quote(rel_posix, safe='/:@!$&()*+,;=.-_~')}{page_anchor}"
            except ValueError:
                pass  # Different Windows drive letters -> fall back to file:// URI
        return f"{resolved.as_uri()}{page_anchor}"
    except Exception:
        return None


def _collect_pdf_page_previews(
    report: AuditReport,
    panel_map: dict[str, Panel],
    report_dir: Path | None = None,
    max_side: int = 1600,
) -> tuple[dict[str, str], dict[tuple[str, int], dict[str, object]]]:
    """Render each unique matched PDF page (and companion composite figure images) once as JPEG.

    Returns:
        pdf_pages_b64: mapping ``page_key -> data:image/jpeg;base64,...`` (embedded once in JS)
        page_meta: mapping ``(source_path, page_num) -> {key, rect, uri, path, page_num, is_pdf}``
    """
    pages_by_file: dict[str, set[int]] = {}
    image_sources: set[str] = set()

    def _register_pdf(panel: Panel | None) -> bool:
        if panel is None or not panel.source_path:
            return False
        p = Path(panel.source_path)
        if p.suffix.lower() == ".pdf" and p.is_file():
            pages_by_file.setdefault(panel.source_path, set()).add(int(panel.page_num))
            return True
        return False

    def _maybe_register_image(panel: Panel | None, force_companion: bool = False) -> None:
        if panel is None or not panel.source_path:
            return
        p = Path(panel.source_path)
        if p.suffix.lower() not in IMAGE_EXTENSIONS or not p.is_file():
            return
        if force_companion:
            image_sources.add(panel.source_path)
            return
        # Also include standalone multi-panel composite figures (where panel is a sub-crop)
        if panel.panel_index > 1:
            image_sources.add(panel.source_path)

    for m in report.matches:
        pa = panel_map.get(m.panel_a_id)
        pb = panel_map.get(m.panel_b_id)
        a_is_pdf = _register_pdf(pa)
        b_is_pdf = _register_pdf(pb)
        if not a_is_pdf:
            _maybe_register_image(pa, force_companion=b_is_pdf)
        if not b_is_pdf:
            _maybe_register_image(pb, force_companion=a_is_pdf)
    for cm in report.copy_moves:
        _register_pdf(panel_map.get(cm.panel_id))

    pdf_pages_b64: dict[str, str] = {}
    page_meta: dict[tuple[str, int], dict[str, object]] = {}
    key_counter = 0

    for src_path in sorted(pages_by_file):
        page_nums = sorted(pages_by_file[src_path])
        try:
            doc = pymupdf.open(src_path)
        except Exception:
            continue
        resolved_str = str(Path(src_path).expanduser().resolve())
        try:
            for page_num in page_nums:
                if page_num < 1 or page_num > len(doc):
                    continue
                try:
                    page = doc[page_num - 1]
                    rect = page.rect
                    longest = max(float(rect.width), float(rect.height), 1.0)
                    zoom = min(2.4, max(0.8, float(max_side) / longest))
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
                    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                        pix.height, pix.width, pix.n
                    )[:, :, :3]
                    buf = io.BytesIO()
                    Image.fromarray(rgb).save(buf, format="JPEG", quality=85, optimize=True)
                    b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(
                        "ascii"
                    )
                    key_counter += 1
                    page_key = f"pdf_{key_counter}"
                    pdf_pages_b64[page_key] = b64
                    page_meta[(src_path, page_num)] = {
                        "key": page_key,
                        "rect": (
                            float(rect.x0),
                            float(rect.y0),
                            float(rect.width),
                            float(rect.height),
                        ),
                        "uri": _pdf_jump_uri(src_path, page_num, report_dir=report_dir),
                        "path": resolved_str,
                        "page_num": page_num,
                        "is_pdf": True,
                    }
                except Exception:
                    continue
        finally:
            doc.close()

    for src_path in sorted(image_sources):
        try:
            with Image.open(src_path) as im:
                rgb_im = im.convert("RGB")
                orig_w, orig_h = rgb_im.size
                # Match ingest.py MAX_INGEST_SIDE coordinate space so bbox_in_image aligns 1:1
                longest_orig = max(orig_w, orig_h, 1)
                if longest_orig > MAX_INGEST_SIDE:
                    sc = MAX_INGEST_SIDE / float(longest_orig)
                    coord_w = max(1, int(round(orig_w * sc)))
                    coord_h = max(1, int(round(orig_h * sc)))
                else:
                    coord_w, coord_h = orig_w, orig_h
                disp_longest = max(coord_w, coord_h, 1)
                if disp_longest > max_side:
                    ds = max_side / float(disp_longest)
                    disp_im = rgb_im.resize(
                        (max(1, int(round(coord_w * ds))), max(1, int(round(coord_h * ds)))),
                        Image.Resampling.LANCZOS,
                    )
                else:
                    disp_im = rgb_im
                buf = io.BytesIO()
                disp_im.save(buf, format="JPEG", quality=86, optimize=True)
                b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            key_counter += 1
            page_key = f"pdf_{key_counter}"
            pdf_pages_b64[page_key] = b64
            page_meta[(src_path, 1)] = {
                "key": page_key,
                "rect": (0.0, 0.0, float(coord_w), float(coord_h)),
                "uri": None,
                "path": str(Path(src_path).expanduser().resolve()),
                "page_num": 1,
                "is_pdf": False,
            }
        except Exception:
            continue

    return pdf_pages_b64, page_meta


def _build_pdf_overlay_svg(
    page_rect: tuple[float, float, float, float],
    highlights: list[dict[str, object]],
) -> str:
    """Build crisp vector SVG callouts locating Panel A/B and matched ROIs on a PDF page."""
    rx0, ry0, rw, rh = page_rect
    unit = max(rw, rh, 1.0) / 800.0
    stroke_panel = 2.0 * unit
    stroke_roi = 2.8 * unit
    halo_w = 5.2 * unit
    font_size = 11.5 * unit
    pill_h = 18.0 * unit
    pill_pad_x = 6.0 * unit

    elems: list[str] = []
    centers: list[tuple[float, float]] = []

    for h_item in highlights:
        panel = h_item.get("panel")
        if not isinstance(panel, Panel):
            continue
        if panel.bbox_on_page is not None:
            px0, py0, px1, py1 = panel.bbox_on_page
        else:
            bx0, by0, bx1, by1 = panel.bbox_in_image
            px0, py0, px1, py1 = float(bx0), float(by0), float(bx1), float(by1)
        role = str(h_item.get("role", "A"))
        label_text = str(h_item.get("label", f"Panel {role}"))
        roi_poly = h_item.get("roi_polygon") or []

        pw_pt = max(1.0, px1 - px0)
        ph_pt = max(1.0, py1 - py0)
        centers.append((0.5 * (px0 + px1), 0.5 * (py0 + py1)))

        if role == "A":
            stroke_hex = "#22c55e"
            fill_rgba = "rgba(34,197,94,0.16)"
            pill_bg = "#15803d"
        else:
            stroke_hex = "#f43f5e"
            fill_rgba = "rgba(244,63,94,0.16)"
            pill_bg = "#be123c"

        # Panel bounding rectangle with white contrast halo + dashed colored border
        elems.append(
            f'<rect x="{px0:.2f}" y="{py0:.2f}" width="{pw_pt:.2f}" height="{ph_pt:.2f}" '
            f'fill="{fill_rgba}" stroke="#ffffff" stroke-opacity="0.85" '
            f'stroke-width="{stroke_panel + 1.6 * unit:.2f}" rx="{2.5 * unit:.2f}" />'
        )
        elems.append(
            f'<rect x="{px0:.2f}" y="{py0:.2f}" width="{pw_pt:.2f}" height="{ph_pt:.2f}" '
            f'fill="none" stroke="{stroke_hex}" stroke-width="{stroke_panel:.2f}" '
            f'stroke-dasharray="{5.5 * unit:.1f},{3.0 * unit:.1f}" rx="{2.5 * unit:.2f}" />'
        )

        # Matched ROI polygon projected precisely inside the panel rectangle
        if isinstance(roi_poly, list) and len(roi_poly) >= 3 and panel.width > 0 and panel.height > 0:
            pts_str_parts: list[str] = []
            for pt in roi_poly:
                if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                    continue
                vx = max(0.0, min(float(panel.width), float(pt[0])))
                vy = max(0.0, min(float(panel.height), float(pt[1])))
                mx = px0 + (vx / float(panel.width)) * pw_pt
                my = py0 + (vy / float(panel.height)) * ph_pt
                pts_str_parts.append(f"{mx:.2f},{my:.2f}")
            if len(pts_str_parts) >= 3:
                pts_attr = " ".join(pts_str_parts)
                elems.append(
                    f'<polygon points="{pts_attr}" fill="none" stroke="#ffffff" '
                    f'stroke-opacity="0.82" stroke-width="{halo_w:.2f}" stroke-linejoin="round" />'
                )
                elems.append(
                    f'<polygon points="{pts_attr}" fill="none" stroke="{stroke_hex}" '
                    f'stroke-width="{stroke_roi:.2f}" stroke-linejoin="round" />'
                )

        # Floating pill tag above panel (or inside top-left if close to page top)
        pill_w = max(54.0 * unit, len(label_text) * font_size * 0.62 + 2.0 * pill_pad_x)
        tx = max(rx0 + 4.0 * unit, min(px0, rx0 + rw - pill_w - 4.0 * unit))
        ty = py0 - pill_h - 4.0 * unit
        if ty < ry0 + 4.0 * unit:
            ty = min(ry0 + rh - pill_h - 4.0 * unit, py0 + 4.0 * unit)

        elems.append(
            f'<rect x="{tx:.2f}" y="{ty:.2f}" width="{pill_w:.2f}" height="{pill_h:.2f}" '
            f'rx="{4.0 * unit:.2f}" fill="{pill_bg}" stroke="#ffffff" '
            f'stroke-width="{1.2 * unit:.2f}" />'
        )
        elems.append(
            f'<text x="{tx + pill_pad_x:.2f}" y="{ty + pill_h * 0.72:.2f}" '
            f'fill="#ffffff" font-family="system-ui, -apple-system, Segoe UI, sans-serif" '
            f'font-size="{font_size:.2f}" font-weight="700">{html.escape(label_text)}</text>'
        )

    # Dashed connector linking Panel A & Panel B when both reside on the same PDF page
    if len(centers) == 2:
        (cx1, cy1), (cx2, cy2) = centers
        dist = ((cx2 - cx1) ** 2 + (cy2 - cy1) ** 2) ** 0.5
        if dist >= 16.0 * unit:
            connector = (
                f'<line x1="{cx1:.2f}" y1="{cy1:.2f}" x2="{cx2:.2f}" y2="{cy2:.2f}" '
                f'stroke="#ffffff" stroke-opacity="0.75" stroke-width="{3.4 * unit:.2f}" '
                f'stroke-dasharray="{7.0 * unit:.1f},{4.5 * unit:.1f}" />'
                f'<line x1="{cx1:.2f}" y1="{cy1:.2f}" x2="{cx2:.2f}" y2="{cy2:.2f}" '
                f'stroke="#0ea5e9" stroke-width="{1.8 * unit:.2f}" '
                f'stroke-dasharray="{7.0 * unit:.1f},{4.5 * unit:.1f}" />'
                f'<circle cx="{cx1:.2f}" cy="{cy1:.2f}" r="{3.6 * unit:.2f}" fill="#22c55e" stroke="#ffffff" stroke-width="{1.2 * unit:.2f}" />'
                f'<circle cx="{cx2:.2f}" cy="{cy2:.2f}" r="{3.6 * unit:.2f}" fill="#f43f5e" stroke="#ffffff" stroke-width="{1.2 * unit:.2f}" />'
            )
            elems.insert(0, connector)

    return (
        f'<svg class="pdf-overlay-svg" viewBox="{rx0:.2f} {ry0:.2f} {rw:.2f} {rh:.2f}" '
        f'preserveAspectRatio="none" aria-hidden="true">{"".join(elems)}</svg>'
    )


def _render_pdf_figure_box(
    meta: dict[str, object],
    title_html: str,
    svg_overlay: str,
    zoom_title: str,
    role_tag: str = "both",
) -> str:
    """Wrap a PDF page image + vector SVG overlay into a clickable zoomable figure."""
    page_key = str(meta["key"])
    rx0, ry0, rw, rh = meta["rect"]  # type: ignore[misc]
    pdf_path = str(meta.get("path") or "")
    page_num = int(meta.get("page_num", 1))
    copy_btn_html = (
        f' <button type="button" class="pdf-jump" '
        f'data-copy-path="{html.escape(pdf_path)}" data-copy-page="{page_num}" '
        f'onclick="event.stopPropagation(); copyPdfPath(this.dataset.copyPath, this.dataset.copyPage, this)" '
        f'data-i18n="btn_copy_pdf_path" '
        f'title="Copy local PDF file path to clipboard (browsers block direct file:// links)">'
        f'&#128203; Copy PDF Path</button>'
        if pdf_path
        else ""
    )
    zoom_btn_html = (
        ' <button type="button" class="pdf-jump" '
        'onclick="event.stopPropagation(); openPdfLightbox(this.closest(\'.pdf-page-card\').querySelector(\'.pdf-canvas-box\'))" '
        'data-i18n="btn_fullscreen_pdf" '
        'title="Open full-screen zoomable PDF page viewer">'
        '&#128269; Full-Screen</button>'
    )
    return (
        f'<figure class="pdf-page-card">'
        f'<figcaption class="pdf-page-cap"><span>{title_html}</span>'
        f'<span class="pdf-cap-actions">{zoom_btn_html}{copy_btn_html}</span></figcaption>'
        f'<div class="pdf-canvas-box" data-role="{html.escape(role_tag)}" '
        f'style="aspect-ratio:{rw:.2f}/{rh:.2f};" '
        f'data-zoom-title="{html.escape(zoom_title)}" '
        f'data-pdf-path="{html.escape(pdf_path)}" '
        f'data-pdf-page="{page_num}" '
        f'onclick="openPdfLightbox(this)" title="Click to zoom full PDF page">'
        f'<img class="pdf-page-img" data-pdf-key="{html.escape(page_key)}" alt="{html.escape(zoom_title)}" />'
        f"{svg_overlay}"
        f'<span class="pdf-zoom-badge" data-i18n="click_to_zoom">&#128269; Click to Zoom</span>'
        f"</div>"
        f"</figure>"
    )


def export_html_report(
    report: AuditReport,
    panel_map: dict[str, Panel],
    out_path: str | Path,
) -> Path:
    """Generate a single-file offline interactive HTML forensic report with Blink Comparator."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    pdf_pages_b64, pdf_page_meta = _collect_pdf_page_previews(
        report, panel_map, report_dir=p.parent
    )

    cards_html: list[str] = []
    for m in report.matches:
        pa = panel_map.get(m.panel_a_id)
        pb = panel_map.get(m.panel_b_id)
        if pa is None or pb is None:
            continue
        vis = render_match_visuals(pa, pb, m)
        b64_a = _encode_png_b64(vis["panel_a"])
        b64_wb = _encode_png_b64(vis["warped_b"])
        b64_diff = _encode_png_b64(vis["diff"])
        b64_ann_a = _encode_png_b64(vis["ann_a"], max_side=520)
        b64_ann_b = _encode_png_b64(vis["ann_b"], max_side=520)
        b64_lines = _encode_png_b64(vis["matches_canvas"], max_side=920)

        sev_cls = f"sev-{m.severity.value}"
        is_tier1 = m.alert_tier == "tier1_anomaly"
        card_tier_cls = "card-tier1" if is_tier1 else "card-tier2"
        tier_badge = (
            '<span class="pill pill-tier1 has-tip" tabindex="0" data-tip="tier1" data-i18n="badge_tier1">Tier 1 &middot; Anomaly</span>'
            if is_tier1
            else '<span class="pill pill-tier2 has-tip" tabindex="0" data-tip="tier2" data-i18n="badge_tier2">Tier 2 &middot; Same-Field Review</span>'
        )
        method_badge = (
            '<span class="pill pill-method-wb has-tip" tabindex="0" data-tip="wb_dense">WB Dense NCC</span>'
            if m.detection_method == "wb_dense_ncc"
            else '<span class="pill pill-method-sift has-tip" tabindex="0" data-tip="sift">RootSIFT Affine</span>'
        )
        hint_badge = (
            f'<span class="pill pill-hint" data-hint-key="{html.escape(m.context_hint)}">Context: {html.escape(_format_context_hint(m.context_hint))}</span>'
            if m.context_hint
            else ""
        )
        scope_tag = "cross-paper" if m.cross_paper else "within-paper"
        scope_badge = (
            '<span class="pill pill-purple" data-i18n="badge_cross_paper">Cross-Paper</span>'
            if m.cross_paper
            else '<span class="pill pill-blue" data-i18n="badge_within_paper">Within-Paper</span>'
        )
        labels_a_html = _render_panel_labels(m.labels_a)
        labels_b_html = _render_panel_labels(m.labels_b)

        fid = html.escape(m.finding_id)
        uri_a = _pdf_jump_uri(pa.source_path, m.page_a, report_dir=p.parent)
        uri_b = _pdf_jump_uri(pb.source_path, m.page_b, report_dir=p.parent)
        meta_a = pdf_page_meta.get((pa.source_path, int(pa.page_num)))
        meta_b = pdf_page_meta.get((pb.source_path, int(pb.page_num)))
        has_pdf_preview = meta_a is not None or meta_b is not None

        if meta_a is not None:
            jump_a_html = (
                f' <button type="button" class="pdf-jump" '
                f'onclick="openPdfLightboxByFinding(\'{fid}\', \'a\')" '
                f'data-i18n-page="{m.page_a}" '
                f'title="Inspect original PDF page {m.page_a} with Panel A highlighted">'
                f'&#128196; Open PDF p.{m.page_a}</button>'
            )
        elif uri_a:
            jump_a_html = (
                f' <a class="pdf-jump" href="{html.escape(uri_a)}" target="_blank" '
                f'data-i18n-page="{m.page_a}" '
                f'title="Open {html.escape(m.source_a)} at page {m.page_a}">'
                f'&#128196; Open PDF p.{m.page_a} &#8599;</a>'
            )
        else:
            jump_a_html = ""

        if meta_b is not None:
            jump_b_html = (
                f' <button type="button" class="pdf-jump" '
                f'onclick="openPdfLightboxByFinding(\'{fid}\', \'b\')" '
                f'data-i18n-page="{m.page_b}" '
                f'title="Inspect original PDF page {m.page_b} with Panel B highlighted">'
                f'&#128196; Open PDF p.{m.page_b}</button>'
            )
        elif uri_b:
            jump_b_html = (
                f' <a class="pdf-jump" href="{html.escape(uri_b)}" target="_blank" '
                f'data-i18n-page="{m.page_b}" '
                f'title="Open {html.escape(m.source_b)} at page {m.page_b}">'
                f'&#128196; Open PDF p.{m.page_b} &#8599;</a>'
            )
        else:
            jump_b_html = ""

        # Build Original PDF Page Context tab content (single page or side-by-side)
        if meta_a is not None and meta_b is not None and (
            pa.source_path == pb.source_path and int(pa.page_num) == int(pb.page_num)
        ):
            svg_both = _build_pdf_overlay_svg(
                meta_a["rect"],  # type: ignore[arg-type]
                [
                    {
                        "role": "A",
                        "panel": pa,
                        "roi_polygon": m.roi_polygon_a,
                        "label": "Panel A",
                    },
                    {
                        "role": "B",
                        "panel": pb,
                        "roi_polygon": m.roi_polygon_b,
                        "label": "Panel B",
                    },
                ],
            )
            pdf_pane_body = (
                '<p class="pdf-hint" data-i18n-html="pdf_hint_same">Both <span class="dot dot-green"></span><strong>Panel A</strong> and '
                '<span class="dot dot-red"></span><strong>Panel B</strong> are highlighted directly on '
                'the same original PDF page (dashed box = segmented panel, solid polygon = matched region). Click page to zoom.</p>'
                '<div class="pdf-single-wrap">'
                + _render_pdf_figure_box(
                    meta_a,
                    f'{html.escape(m.source_a)} &middot; p.{m.page_a} (Panel A + Panel B)',
                    svg_both,
                    f'{m.finding_id} — {m.source_a} p.{m.page_a} (Panel A & Panel B)',
                    role_tag="both",
                )
                + "</div>"
            )
        elif has_pdf_preview:
            page_cards: list[str] = []
            if meta_a is not None:
                svg_a = _build_pdf_overlay_svg(
                    meta_a["rect"],  # type: ignore[arg-type]
                    [
                        {
                            "role": "A",
                            "panel": pa,
                            "roi_polygon": m.roi_polygon_a,
                            "label": "Panel A",
                        }
                    ],
                )
                page_cards.append(
                    _render_pdf_figure_box(
                        meta_a,
                        f'<span class="dot dot-green"></span>Panel A &middot; {html.escape(m.source_a)} p.{m.page_a}',
                        svg_a,
                        f'{m.finding_id} — Panel A ({m.source_a} p.{m.page_a})',
                        role_tag="a",
                    )
                )
            if meta_b is not None:
                svg_b = _build_pdf_overlay_svg(
                    meta_b["rect"],  # type: ignore[arg-type]
                    [
                        {
                            "role": "B",
                            "panel": pb,
                            "roi_polygon": m.roi_polygon_b,
                            "label": "Panel B",
                        }
                    ],
                )
                page_cards.append(
                    _render_pdf_figure_box(
                        meta_b,
                        f'<span class="dot dot-red"></span>Panel B &middot; {html.escape(m.source_b)} p.{m.page_b}',
                        svg_b,
                        f'{m.finding_id} — Panel B ({m.source_b} p.{m.page_b})',
                        role_tag="b",
                    )
                )
            pdf_pane_body = (
                '<p class="pdf-hint" data-i18n-html="pdf_hint_dual">Exact source PDF pages with <span class="dot dot-green"></span><strong>Panel A</strong> '
                'and <span class="dot dot-red"></span><strong>Panel B</strong> highlighted (dashed box = panel, solid polygon = matched region). '
                'Click either page to zoom in and read figure captions.</p>'
                f'<div class="pdf-dual-grid">{"".join(page_cards)}</div>'
            )
        else:
            pdf_pane_body = (
                '<div class="empty-box" data-i18n="pdf_unavailable">Original PDF page preview is unavailable '
                '(input was a standalone raster image or source PDF could not be opened locally).</div>'
            )

        context_block = ""
        if m.context_note:
            context_block = (
                f'<div class="context-box"><strong data-i18n="context_label">Caption / Label Context:</strong> '
                f'{html.escape(m.context_note)}</div>'
            )

        caption_block = ""
        if m.caption_excerpt:
            caption_block = (
                f'<details class="caption-details">'
                f'<summary data-i18n="caption_excerpt">Figure Caption Excerpt</summary>'
                f'<p>{html.escape(m.caption_excerpt)}</p>'
                f'</details>'
            )

        vlm_block = ""
        if m.vlm_verdict is not None:
            vv = m.vlm_verdict
            if vv.verdict in {"likely_reuse", "likely_unexplained_reuse"}:
                v_cls = "pill-red"
            elif vv.verdict.startswith("legitimate_") or vv.verdict == "likely_false_positive":
                v_cls = "pill-green"
            else:
                v_cls = "pill-amber"
            vlm_block = (
                f'<div class="vlm-box"><span class="pill {v_cls}">VLM Critic ({html.escape(vv.model)}): '
                f'{html.escape(vv.verdict)} ({vv.confidence:.0%})</span> '
                f'<span class="vlm-expl">{html.escape(vv.explanation)}</span></div>'
            )

        locate_btn_html = (
            f'<button class="ctrl-btn locate-btn" onclick="openPdfTab(\'{fid}\')" '
            f'data-i18n="btn_locate_pdf" '
            f'title="Show exact location of Panel A and Panel B on the original PDF page(s)">'
            f'&#128205; Locate in Original PDF</button>'
            if has_pdf_preview
            else ""
        )
        pdf_tab_btn = (
            f'<button class="tab-btn" data-tab="pdf" data-i18n="tab_pdf" onclick="switchTab(\'{fid}\',\'pdf\',this)">&#128196; Original PDF Page</button>'
            if has_pdf_preview
            else ""
        )
        pdf_tab_pane = (
            f'<div class="tab-pane" id="{fid}-pdf">{pdf_pane_body}</div>'
            if has_pdf_preview
            else ""
        )

        cards_html.append(
            f"""
<article class="card finding-card {card_tier_cls}" data-tier="{html.escape(m.alert_tier)}" data-method="{html.escape(m.detection_method)}" data-severity="{m.severity.value}" data-scope="{scope_tag}">
  <header class="card-head">
    <div class="card-title-row">
      <span class="fid">{fid}</span>
      {tier_badge}
      <span class="pill {sev_cls}">{m.severity.value.upper()} &middot; {m.score:.2f}</span>
      {method_badge}
      {scope_badge}
      <span class="pill pill-cyan">{html.escape(m.transform_label)}</span>
      {hint_badge}
      {locate_btn_html}
    </div>
    <div class="pair-meta">
      <div><span class="dot dot-green"></span><strong>Panel A:</strong> {html.escape(m.source_a)} &middot; p.{m.page_a} &middot; <code>{html.escape(m.panel_a_id)}</code>{labels_a_html}{jump_a_html}</div>
      <div><span class="dot dot-red"></span><strong>Panel B:</strong> {html.escape(m.source_b)} &middot; p.{m.page_b} &middot; <code>{html.escape(m.panel_b_id)}</code>{labels_b_html}{jump_b_html}</div>
    </div>
    <div class="metrics-bar">
      <span class="metric-item has-tip" tabindex="0" data-tip="inliers"><span class="m-lbl" data-i18n="m_inliers">Inliers</span>: <b>{m.inliers}</b></span>
      <span class="metric-item has-tip" tabindex="0" data-tip="zncc"><span class="m-lbl" data-i18n="m_zncc">Warped ZNCC</span>: <b>{m.warped_zncc:.3f}</b></span>
      <span class="metric-item has-tip" tabindex="0" data-tip="grad_ncc"><span class="m-lbl" data-i18n="m_grad_ncc">Grad-NCC</span>: <b>{m.warped_grad_ncc:.3f}</b></span>
      <span class="metric-item has-tip" tabindex="0" data-tip="ssim"><span class="m-lbl" data-i18n="m_ssim">SSIM</span>: <b>{m.warped_ssim:.3f}</b></span>
      <span class="metric-item has-tip" tabindex="0" data-tip="overlap"><span class="m-lbl" data-i18n="m_overlap">Overlap</span>: <b>{m.overlap_ratio * 100:.1f}%</b></span>
      <span class="metric-item has-tip" tabindex="0" data-tip="scale"><span class="m-lbl" data-i18n="m_scale">Scale</span>: <b>{0.5 * (m.scale_x + m.scale_y):.2f}&times;</b></span>
      <span class="metric-item has-tip" tabindex="0" data-tip="rot"><span class="m-lbl" data-i18n="m_rot">Rot</span>: <b>{m.rotation_deg:+.1f}&deg;</b></span>
    </div>
    {context_block}
    {caption_block}
    {vlm_block}
  </header>

  <div class="tabs">
    <button class="tab-btn active" data-tab="blink" data-i18n="tab_blink" onclick="switchTab('{fid}','blink',this)">Blink &amp; Overlay Comparator</button>
    {pdf_tab_btn}
    <button class="tab-btn" data-tab="side" data-i18n="tab_side" onclick="switchTab('{fid}','side',this)">Side-by-Side ROIs</button>
    <button class="tab-btn" data-tab="lines" data-i18n="tab_lines" onclick="switchTab('{fid}','lines',this)">Keypoint Match Lines</button>
    <button class="tab-btn" data-tab="diff" data-i18n="tab_diff" onclick="switchTab('{fid}','diff',this)">Aligned Structural Diff</button>
  </div>

  <div class="tab-pane active" id="{fid}-blink">
    <div class="blink-controls">
      <div class="mode-group">
        <button class="ctrl-btn mode-btn active" id="{fid}-mode-fade" data-i18n="mode_fade" onclick="setCompareMode('{fid}','fade')">Opacity / Blink</button>
        <button class="ctrl-btn mode-btn" id="{fid}-mode-wipe" data-i18n="mode_wipe" onclick="setCompareMode('{fid}','wipe')">Curtain Split Wipe</button>
      </div>
      <label class="slider-wrap"><span id="{fid}-slider-left" data-i18n="slider_a">Panel A</span> &larr; <input type="range" min="0" max="100" value="50" id="{fid}-slider" oninput="handleSlider('{fid}', this.value)"> &rarr; <span id="{fid}-slider-right" data-i18n="slider_b">Warped B</span> (<span id="{fid}-pct">50%</span>)</label>
      <button class="ctrl-btn" id="{fid}-blink-btn" data-fid="{fid}" onclick="toggleBlink('{fid}')">&#9654; Auto-Blink</button>
      <select class="ctrl-select" id="{fid}-speed" onchange="updateBlinkSpeed('{fid}')" title="Blink interval">
        <option value="350" data-i18n="speed_fast">Fast (0.35s)</option>
        <option value="600" selected data-i18n="speed_med">Medium (0.6s)</option>
        <option value="1000" data-i18n="speed_slow">Slow (1.0s)</option>
      </select>
      <button class="ctrl-btn" data-i18n="btn_show_a" onclick="manualShow('{fid}', 0)">Show A</button>
      <button class="ctrl-btn" data-i18n="btn_show_b" onclick="manualShow('{fid}', 100)">Show Warped B</button>
    </div>
    <div class="blink-layout">
      <div class="blink-stage mode-fade" id="{fid}-stage" data-layer="blend" data-fid="{fid}">
        <div class="blink-hud hud-blend" id="{fid}-hud">&#9680; BLEND: 50% Panel A / 50% Warped B</div>
        <img src="{b64_a}" alt="Panel A" class="blink-base" />
        <img src="{b64_wb}" alt="Warped Panel B" class="blink-overlay" id="{fid}-overlay" style="opacity:0.50;" />
        <div class="wipe-line" id="{fid}-wipe-line" style="left:50%;"></div>
      </div>
      <aside class="orig-ref">
        <div class="orig-ref-title"><span class="dot dot-red"></span><span data-i18n="orig_b_title">Original Panel B (Before Alignment)</span></div>
        <img src="{b64_ann_b}" alt="Original unwarped Panel B" />
        <div class="orig-ref-note"><span data-i18n="orig_b_transform">Transform applied to align B &rarr; A:</span><br /><b>{html.escape(m.transform_label)}</b><br /><span data-i18n="orig_b_tip">If cells stay locked still during Auto-Blink while the frame flashes Green &harr; Red, the aligned regions match pixel-for-pixel.</span></div>
      </aside>
    </div>
  </div>

  {pdf_tab_pane}

  <div class="tab-pane" id="{fid}-side">
    <div class="side-grid">
      <figure><figcaption><span class="dot dot-green"></span><span data-i18n="side_a_cap">Panel A (Green ROI)</span></figcaption><img src="{b64_ann_a}" alt="Annotated Panel A" /></figure>
      <figure><figcaption><span class="dot dot-red"></span><span data-i18n="side_b_cap">Panel B (Red ROI)</span></figcaption><img src="{b64_ann_b}" alt="Annotated Panel B" /></figure>
    </div>
  </div>

  <div class="tab-pane" id="{fid}-lines">
    <div class="single-stage"><img src="{b64_lines}" alt="Keypoint match lines" /></div>
  </div>

  <div class="tab-pane" id="{fid}-diff">
    <p class="diff-hint" data-i18n="diff_hint">Normalized structural difference inside the geometrically aligned ROI (darker = closer pixel structure, brighter yellow = divergence).</p>
    <div class="single-stage"><img src="{b64_diff}" alt="Structural difference map" /></div>
  </div>
</article>
"""
        )

    cm_html: list[str] = []
    for cm in report.copy_moves:
        pan = panel_map.get(cm.panel_id)
        if pan is None:
            continue
        vis_cm = render_copy_move_visual(pan, cm)
        b64_cm = _encode_png_b64(vis_cm, max_side=720)
        cm_uri = _pdf_jump_uri(pan.source_path, cm.page_num, report_dir=p.parent)
        cm_jump = (
            f' <a class="pdf-jump" href="{html.escape(cm_uri)}" target="_blank" '
            f'data-i18n-page="{cm.page_num}">&#128196; Open PDF p.{cm.page_num} &#8599;</a>'
            if cm_uri
            else ""
        )
        cm_html.append(
            f"""
<article class="card">
  <header class="card-head">
    <div class="card-title-row">
      <span class="fid">{html.escape(cm.finding_id)}</span>
      <span class="pill sev-{cm.severity.value}">{cm.severity.value.upper()} · {cm.score:.2f}</span>
      <span class="pill pill-amber" data-i18n="badge_copymove">Experimental Intra-Panel Copy-Move</span>
    </div>
    <div class="pair-meta">
      <div><strong>Panel:</strong> {html.escape(cm.source_name)} · p.{cm.page_num} · <code>{html.escape(cm.panel_id)}</code>{cm_jump}</div>
    </div>
    <div class="metrics-bar">
      <span class="metric-item has-tip" tabindex="0" data-tip="inliers"><span class="m-lbl" data-i18n="m_inliers">Inliers</span>: <b>{cm.inliers}</b></span>
      <span class="metric-item has-tip" tabindex="0" data-tip="patch_zncc"><span class="m-lbl" data-i18n="m_patch_zncc">Patch ZNCC</span>: <b>{cm.patch_zncc:.3f}</b></span>
      <span class="metric-item has-tip" tabindex="0" data-tip="displacement"><span class="m-lbl" data-i18n="m_displacement">Displacement</span>: <b>{cm.displacement_px:.1f} px</b></span>
      <span class="metric-item has-tip" tabindex="0" data-tip="rot"><span class="m-lbl" data-i18n="m_rot">Rot</span>: <b>{cm.rotation_deg:+.1f}&deg;</b></span>
    </div>
  </header>
  <div class="single-stage"><img src="{b64_cm}" alt="Intra-panel copy-move" /></div>
</article>
"""
        )

    empty_notice = (
        '<div class="empty-box" data-i18n="empty_notice">No cross-panel figure overlaps exceeded the forensic verification thresholds.</div>'
        if not cards_html
        else ""
    )
    cm_section = (
        f'<section><h2><span data-i18n="cm_heading">Experimental Intra-Panel Copy-Move Findings</span> ({len(cm_html)})</h2>{"".join(cm_html)}</section>'
        if cm_html
        else ""
    )

    s = report.summary
    tier1_count = s.get(
        "tier1_anomaly_matches",
        sum(1 for m in report.matches if m.alert_tier == "tier1_anomaly"),
    )
    tier2_count = s.get(
        "tier2_same_field_matches",
        sum(1 for m in report.matches if m.alert_tier == "tier2_same_field_review"),
    )
    tier1_high_count = s.get(
        "tier1_high_matches",
        sum(
            1
            for m in report.matches
            if m.alert_tier == "tier1_anomaly" and m.severity.value == "high"
        ),
    )
    report_json_escaped = json.dumps(report.to_dict(), ensure_ascii=False).replace("</", "<\\/")
    pdf_pages_json_escaped = json.dumps(pdf_pages_b64, ensure_ascii=False).replace("</", "<\\/")

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>FigSleuth Forensic Report</title>
<style>
  :root {{
    --bg: #0b1120; --surface: #111827; --surface2: #1e293b; --border: #263248;
    --text: #e2e8f0; --muted: #94a3b8; --green: #22c55e; --red: #f43f5e;
    --amber: #f59e0b; --cyan: #38bdf8; --purple: #a855f7;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 28px 20px 64px; }}
  .hero {{ display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 16px; margin-bottom: 18px; }}
  .hero h1 {{ margin: 0; font-size: 1.65rem; letter-spacing: -0.02em; }}
  .hero .sub {{ color: var(--muted); font-size: 0.9rem; margin-top: 4px; }}
  .actions {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .btn {{ background: var(--surface2); color: var(--text); border: 1px solid var(--border); padding: 8px 13px; border-radius: 8px; cursor: pointer; font-size: 0.85rem; }}
  .btn:hover {{ border-color: var(--cyan); }}
  .btn-lang {{ border-color: rgba(56, 189, 248, 0.5); color: #bae6fd; background: rgba(56, 189, 248, 0.12); font-weight: 600; }}
  .btn-lang:hover {{ background: rgba(56, 189, 248, 0.24); color: #fff; }}
  .has-tip {{ cursor: help; }}
  .metric-item.has-tip {{ border-bottom: 1px dotted rgba(148, 163, 184, 0.55); padding-bottom: 1px; transition: color 0.12s ease, border-color 0.12s ease; }}
  .metric-item.has-tip:hover, .metric-item.has-tip:focus {{ color: #e2e8f0; border-bottom-color: var(--cyan); outline: none; }}
  .stat.has-tip {{ transition: border-color 0.12s ease; }}
  .stat.has-tip:hover {{ border-color: var(--cyan); }}
  .fs-tooltip {{ position: fixed; z-index: 1200; max-width: 320px; padding: 9px 12px; border-radius: 9px; background: rgba(15, 23, 42, 0.97); color: #e2e8f0; border: 1px solid rgba(56, 189, 248, 0.55); box-shadow: 0 10px 28px rgba(2, 6, 23, 0.65); font-size: 0.79rem; line-height: 1.48; pointer-events: none; opacity: 0; transform: translateY(4px); transition: opacity 0.12s ease, transform 0.12s ease; }}
  .fs-tooltip.show {{ opacity: 1; transform: translateY(0); }}
  .fs-tooltip .tt-title {{ font-weight: 700; color: #7dd3fc; margin-bottom: 3px; font-size: 0.81rem; }}
  .guide-tip-bar {{ margin-top: 10px; padding: 7px 11px; border-radius: 7px; background: rgba(15, 23, 42, 0.65); border: 1px dashed rgba(56, 189, 248, 0.35); color: #94a3b8; font-size: 0.79rem; }}
  .disclaimer {{ background: rgba(245, 158, 11, 0.10); border: 1px solid rgba(245, 158, 11, 0.35); color: #fde68a; border-radius: 10px; padding: 12px 16px; font-size: 0.86rem; margin-bottom: 20px; }}
  .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-bottom: 22px; }}
  .stat {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .stat .k {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .stat .v {{ font-size: 1.5rem; font-weight: 700; margin-top: 4px; }}
  .stat .sub-k {{ color: var(--muted); font-size: 0.74rem; margin-top: 2px; }}
  .stat-tier1 {{ border-color: rgba(244, 63, 94, 0.4); background: linear-gradient(180deg, rgba(244, 63, 94, 0.08), var(--surface)); }}
  .stat-tier2 {{ border-color: rgba(245, 158, 11, 0.35); background: linear-gradient(180deg, rgba(245, 158, 11, 0.06), var(--surface)); }}
  .v-red {{ color: var(--red); }} .v-amber {{ color: var(--amber); }} .v-cyan {{ color: var(--cyan); }}
  .filters {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 18px; }}
  .filter-btn {{ background: var(--surface); color: var(--muted); border: 1px solid var(--border); padding: 6px 12px; border-radius: 999px; cursor: pointer; font-size: 0.83rem; }}
  .filter-btn.active {{ background: rgba(56, 189, 248, 0.15); border-color: var(--cyan); color: #fff; }}
  .filter-btn.filter-tier1 {{ border-color: rgba(244, 63, 94, 0.4); color: #fda4af; }}
  .filter-btn.filter-tier1.active {{ background: rgba(244, 63, 94, 0.22); border-color: var(--red); color: #fff; }}
  .filter-btn.filter-tier2 {{ border-color: rgba(245, 158, 11, 0.4); color: #fcd34d; }}
  .filter-btn.filter-tier2.active {{ background: rgba(245, 158, 11, 0.22); border-color: var(--amber); color: #fff; }}
  .card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 18px; margin-bottom: 20px; }}
  .card-tier1 {{ border-left: 4px solid var(--red); }}
  .card-tier2 {{ border-left: 4px solid var(--amber); }}
  .card-title-row {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 10px; }}
  .fid {{ font-weight: 800; font-size: 1.05rem; font-family: ui-monospace, monospace; }}
  .pill {{ display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 0.75rem; font-weight: 600; }}
  .pill-tier1 {{ background: rgba(244, 63, 94, 0.22); color: #fecdd3; border: 1px solid rgba(244, 63, 94, 0.6); }}
  .pill-tier2 {{ background: rgba(245, 158, 11, 0.16); color: #fde68a; border: 1px solid rgba(245, 158, 11, 0.45); }}
  .pill-method-sift {{ background: rgba(148, 163, 184, 0.14); color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.35); }}
  .pill-method-wb {{ background: rgba(168, 85, 247, 0.22); color: #e9d5ff; border: 1px solid rgba(168, 85, 247, 0.55); }}
  .pill-hint {{ background: rgba(20, 184, 166, 0.18); color: #5eead4; border: 1px solid rgba(20, 184, 166, 0.45); }}
  .pill-green {{ background: rgba(34, 197, 94, 0.18); color: #bbf7d0; border: 1px solid rgba(34, 197, 94, 0.45); }}
  .sev-high {{ background: rgba(244, 63, 94, 0.18); color: #fda4af; border: 1px solid rgba(244, 63, 94, 0.45); }}
  .sev-medium {{ background: rgba(245, 158, 11, 0.18); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.45); }}
  .sev-low {{ background: rgba(148, 163, 184, 0.18); color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.4); }}
  .pill-cyan {{ background: rgba(56, 189, 248, 0.14); color: #7dd3fc; }}
  .pill-blue {{ background: rgba(59, 130, 246, 0.15); color: #93c5fd; }}
  .pill-purple {{ background: rgba(168, 85, 247, 0.18); color: #d8b4fe; }}
  .pill-red {{ background: rgba(244, 63, 94, 0.18); color: #fda4af; }}
  .pill-amber {{ background: rgba(245, 158, 11, 0.18); color: #fcd34d; }}
  .pair-meta {{ font-size: 0.86rem; color: var(--muted); display: grid; gap: 5px; margin-bottom: 10px; }}
  .pair-meta code {{ color: var(--text); background: var(--surface2); padding: 1px 6px; border-radius: 5px; font-size: 0.8rem; }}
  .label-group {{ display: inline-flex; flex-wrap: wrap; gap: 4px; margin-left: 6px; vertical-align: middle; }}
  .label-chip {{ display: inline-block; background: rgba(56, 189, 248, 0.12); color: #bae6fd; border: 1px solid rgba(56, 189, 248, 0.3); border-radius: 4px; padding: 0 6px; font-size: 0.74rem; font-family: ui-monospace, monospace; }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 6px; }}
  .dot-green {{ background: var(--green); }} .dot-red {{ background: var(--red); }}
  .metrics-bar {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 0.82rem; color: var(--muted); padding: 8px 12px; background: #0d1526; border-radius: 8px; margin-bottom: 10px; }}
  .metrics-bar b {{ color: var(--text); }}
  .context-box {{ background: rgba(20, 184, 166, 0.08); border: 1px solid rgba(20, 184, 166, 0.3); color: #99f6e4; padding: 7px 12px; border-radius: 8px; font-size: 0.82rem; margin-bottom: 10px; }}
  .caption-details {{ background: #0d1526; border: 1px solid var(--border); border-radius: 8px; padding: 6px 12px; margin-bottom: 10px; font-size: 0.82rem; color: var(--muted); }}
  .caption-details summary {{ cursor: pointer; font-weight: 600; color: var(--text); user-select: none; }}
  .caption-details p {{ margin: 8px 0 2px; line-height: 1.5; color: #cbd5e1; white-space: pre-wrap; }}
  .vlm-box {{ background: rgba(56, 189, 248, 0.08); border: 1px solid rgba(56, 189, 248, 0.25); padding: 8px 12px; border-radius: 8px; font-size: 0.84rem; margin-bottom: 12px; }}
  .tabs {{ display: flex; gap: 6px; border-bottom: 1px solid var(--border); padding-bottom: 8px; margin-bottom: 14px; flex-wrap: wrap; }}
  .tab-btn {{ background: transparent; color: var(--muted); border: 1px solid transparent; padding: 6px 12px; border-radius: 7px; cursor: pointer; font-size: 0.83rem; }}
  .tab-btn.active {{ background: var(--surface2); color: #fff; border-color: var(--border); }}
  .tab-pane {{ display: none; }}
  .tab-pane.active {{ display: block; }}
  .blink-controls {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 12px; font-size: 0.84rem; }}
  .mode-group {{ display: inline-flex; gap: 4px; background: #0a0f1d; padding: 3px; border-radius: 8px; border: 1px solid var(--border); }}
  .mode-btn.active {{ background: rgba(56, 189, 248, 0.2); border-color: var(--cyan); color: #fff; }}
  .slider-wrap {{ display: inline-flex; align-items: center; gap: 6px; }}
  .blink-controls input[type=range] {{ width: 185px; vertical-align: middle; accent-color: var(--cyan); }}
  .ctrl-btn, .ctrl-select {{ background: var(--surface2); color: var(--text); border: 1px solid var(--border); padding: 5px 11px; border-radius: 6px; cursor: pointer; font-size: 0.8rem; }}
  .ctrl-btn.blinking {{ border-color: var(--cyan); background: rgba(56, 189, 248, 0.22); color: #fff; }}
  .blink-layout {{ display: flex; align-items: flex-start; gap: 16px; flex-wrap: wrap; }}
  .blink-stage {{ position: relative; display: inline-block; max-width: 100%; border-radius: 10px; overflow: hidden; border: 3px solid var(--cyan); background: #000; transition: border-color 0.12s ease; }}
  .blink-stage[data-layer="a"] {{ border-color: var(--green); box-shadow: 0 0 16px rgba(34, 197, 94, 0.35); }}
  .blink-stage[data-layer="b"] {{ border-color: var(--red); box-shadow: 0 0 16px rgba(244, 63, 94, 0.35); }}
  .blink-hud {{ position: absolute; top: 10px; left: 10px; z-index: 4; padding: 4px 10px; border-radius: 999px; font-size: 0.76rem; font-weight: 700; letter-spacing: 0.02em; backdrop-filter: blur(6px); pointer-events: none; }}
  .hud-a {{ background: rgba(20, 83, 45, 0.88); color: #bbf7d0; border: 1px solid var(--green); }}
  .hud-b {{ background: rgba(136, 19, 55, 0.88); color: #fecdd3; border: 1px solid var(--red); }}
  .hud-blend {{ background: rgba(15, 23, 42, 0.86); color: #bae6fd; border: 1px solid var(--cyan); }}
  .blink-base {{ display: block; max-width: 100%; max-height: 460px; width: auto; height: auto; }}
  .blink-overlay {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: fill; pointer-events: none; }}
  .wipe-line {{ display: none; position: absolute; top: 0; bottom: 0; width: 2px; background: var(--cyan); box-shadow: 0 0 8px rgba(56, 189, 248, 0.9); z-index: 3; pointer-events: none; }}
  .blink-stage.mode-wipe .wipe-line {{ display: block; }}
  .orig-ref {{ flex: 0 1 260px; background: #0a0f1d; border: 1px solid var(--border); border-radius: 10px; padding: 10px; font-size: 0.79rem; color: var(--muted); }}
  .orig-ref-title {{ font-weight: 600; color: var(--text); margin-bottom: 8px; }}
  .orig-ref img {{ display: block; max-width: 100%; max-height: 220px; margin: 0 auto 8px; border-radius: 6px; }}
  .orig-ref-note {{ line-height: 1.45; }}
  .side-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; }}
  .side-grid figure {{ margin: 0; background: #0a0f1d; border: 1px solid var(--border); border-radius: 10px; padding: 10px; text-align: center; }}
  .side-grid figcaption {{ font-size: 0.82rem; color: var(--muted); margin-bottom: 8px; }}
  .side-grid img, .single-stage img {{ max-width: 100%; max-height: 440px; border-radius: 6px; }}
  .single-stage {{ text-align: center; background: #0a0f1d; border: 1px solid var(--border); border-radius: 10px; padding: 10px; }}
  .diff-hint, .pdf-hint {{ font-size: 0.82rem; color: var(--muted); margin: 0 0 10px; }}
  .pdf-jump {{ display: inline-flex; align-items: center; gap: 4px; margin-left: 8px; padding: 2px 9px; border-radius: 999px; font-size: 0.74rem; font-weight: 600; color: #7dd3fc; background: rgba(56, 189, 248, 0.12); border: 1px solid rgba(56, 189, 248, 0.35); text-decoration: none; vertical-align: middle; cursor: pointer; font-family: inherit; line-height: 1.35; }}
  .pdf-jump:hover {{ background: rgba(56, 189, 248, 0.25); color: #fff; border-color: var(--cyan); }}
  .pdf-overlay-svg {{ position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; transition: opacity 0.15s ease; }}
  .pdf-lb-stage.hide-overlays .pdf-overlay-svg {{ opacity: 0; }}
  .locate-btn {{ margin-left: auto; border-color: rgba(56, 189, 248, 0.45); color: #bae6fd; }}
  .locate-btn:hover {{ background: rgba(56, 189, 248, 0.2); color: #fff; border-color: var(--cyan); }}
  .guide-details {{ background: rgba(56, 189, 248, 0.06); border: 1px solid rgba(56, 189, 248, 0.28); border-radius: 10px; padding: 10px 14px; margin-bottom: 18px; font-size: 0.84rem; }}
  .guide-details summary {{ cursor: pointer; font-weight: 700; color: #bae6fd; user-select: none; }}
  .guide-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px; margin-top: 10px; }}
  .guide-item {{ background: #0d1526; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; color: #cbd5e1; font-size: 0.81rem; }}
  .guide-item strong {{ color: #fff; display: block; margin-bottom: 4px; }}
  .pdf-single-wrap {{ display: flex; justify-content: center; }}
  .pdf-single-wrap .pdf-page-card {{ max-width: 680px; width: 100%; }}
  .pdf-dual-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(310px, 1fr)); gap: 16px; align-items: start; }}
  .pdf-dual-grid .pdf-canvas-box {{ max-height: 760px; width: auto; max-width: 100%; margin: 0 auto; }}
  .pdf-page-card {{ margin: 0; background: #0a0f1d; border: 1px solid var(--border); border-radius: 10px; padding: 10px; }}
  .pdf-page-cap {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; font-size: 0.81rem; color: var(--text); margin-bottom: 8px; font-weight: 600; }}
  .pdf-cap-actions {{ display: inline-flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
  .fs-toast {{ position: fixed; left: 50%; bottom: 24px; transform: translate(-50%, 16px); z-index: 1300; background: rgba(15, 23, 42, 0.96); color: #f8fafc; border: 1px solid rgba(56, 189, 248, 0.6); box-shadow: 0 12px 32px rgba(2, 6, 23, 0.7); padding: 10px 16px; border-radius: 10px; font-size: 0.83rem; opacity: 0; pointer-events: none; transition: opacity 0.16s ease, transform 0.16s ease; max-width: 90vw; text-align: center; }}
  .fs-toast.show {{ opacity: 1; transform: translate(-50%, 0); }}
  .pdf-canvas-box {{ position: relative; width: 100%; background: #fff; border-radius: 6px; overflow: hidden; cursor: zoom-in; border: 1px solid #334155; }}
  .pdf-canvas-box:hover {{ border-color: var(--cyan); box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.25); }}
  .pdf-page-img {{ display: block; width: 100%; height: 100%; object-fit: fill; }}
  .pdf-zoom-badge {{ position: absolute; right: 8px; bottom: 8px; background: rgba(15, 23, 42, 0.82); color: #e2e8f0; border: 1px solid rgba(148, 163, 184, 0.45); border-radius: 999px; padding: 2px 9px; font-size: 0.72rem; pointer-events: none; }}
  .pdf-lightbox {{ display: none; position: fixed; inset: 0; z-index: 999; background: rgba(2, 6, 23, 0.90); backdrop-filter: blur(4px); flex-direction: column; padding: 18px 22px; }}
  .pdf-lightbox.open {{ display: flex; }}
  .pdf-lb-bar {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 12px; flex-wrap: wrap; }}
  .pdf-lb-title {{ font-weight: 700; font-size: 0.95rem; color: #f8fafc; }}
  .pdf-lb-actions {{ display: flex; gap: 8px; align-items: center; }}
  .pdf-lb-stage {{ flex: 1; overflow: auto; display: flex; justify-content: center; align-items: flex-start; padding: 6px; }}
  .pdf-lb-stage .pdf-canvas-box {{ height: 84vh; width: auto; max-width: 94vw; cursor: zoom-in; }}
  .pdf-lb-stage.zoomed .pdf-canvas-box {{ height: auto; width: min(1240px, 145vw); max-width: none; cursor: zoom-out; }}
  .pdf-lb-stage .pdf-zoom-badge {{ display: none; }}
  .empty-box {{ background: var(--surface); border: 1px dashed var(--border); border-radius: 12px; padding: 36px; text-align: center; color: var(--muted); }}
  h2 {{ font-size: 1.2rem; margin: 28px 0 14px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <div>
      <h1>&#128269; <span data-i18n="hero_title">FigSleuth Forensic Screening Report</span></h1>
      <div class="sub">v{html.escape(report.tool_version)} &middot; <span data-i18n="generated_lbl">Generated</span> {html.escape(report.created_at_utc)} &middot; <span data-i18n="offline_mode">Offline Zero-Upload Mode</span></div>
    </div>
    <div class="actions">
      <button class="btn btn-lang" id="lang-toggle-btn" onclick="toggleLanguage()" title="Switch report language (English / 中文)">&#127760; 中文 / EN</button>
      <button class="btn" data-i18n="btn_json" onclick="downloadJson()">Download JSON</button>
      <button class="btn" data-i18n="btn_csv" onclick="downloadCsv()">Download CSV</button>
    </div>
  </div>

  <div class="disclaimer" data-i18n-html="disclaimer"><strong>Research Integrity Notice:</strong> {html.escape(report.disclaimer)}</div>

  <details class="guide-details">
    <summary data-i18n="guide_summary">&#128214; How to Read This Report (30-Second Quick Guide)</summary>
    <div class="guide-grid">
      <div class="guide-item" data-i18n-html="guide_step1">
        <strong>1. Start with Tier 1 Anomalies</strong>
        Click <b>Tier 1 Anomalies</b> below first: these involve cropping, rotation, flipping, scaling, or cross-figure/cross-paper reuse. <b>Tier 2</b> cards are same-figure 1:1 overlaps (often legitimate colocalization or time-lapse) &mdash; just verify against the caption.
      </div>
      <div class="guide-item" data-i18n-html="guide_step2">
        <strong>2. Locate Directly in the Original PDF</strong>
        Click <b>&#128205; Locate in Original PDF</b> (or the <b>Original PDF Page</b> tab) to see Panel A (Green) and Panel B (Red) highlighted on the full journal page, or click <b>Open PDF p.X &#8599;</b> to jump straight to that page.
      </div>
      <div class="guide-item" data-i18n-html="guide_step3">
        <strong>3. Confirm Visually with Auto-Blink / Curtain Wipe</strong>
        Hit <b>&#9654; Auto-Blink</b>: if cells/bands stay locked still while the border flashes Green &harr; Red (and <b>Warped ZNCC &gt; 0.75</b>), the aligned regions match pixel-for-pixel. Switch to <b>Curtain Split Wipe</b> to slide across seamless boundaries.
      </div>
    </div>
    <div class="guide-tip-bar" data-i18n-html="guide_tip_bar">&#128161; <b>Tip:</b> Hover over any underlined metric (<code>Warped ZNCC</code>, <code>Grad-NCC</code>, <code>Overlap</code>, etc.) or Tier/Method badge for an instant plain-language explanation, or click <b>&#127760; 中文 / EN</b> above to switch languages anytime.</div>
  </details>

  <section class="stats-grid">
    <div class="stat"><div class="k" data-i18n="stat_files">Files Scanned</div><div class="v">{s["files_scanned"]}</div></div>
    <div class="stat"><div class="k" data-i18n="stat_segmented">Panels Segmented</div><div class="v">{s["panels_segmented"]}</div></div>
    <div class="stat has-tip" tabindex="0" data-tip="bio_screened"><div class="k" data-i18n="stat_screened">Bio Panels Screened</div><div class="v v-cyan">{s["panels_screened"]}</div></div>
    <div class="stat has-tip" tabindex="0" data-tip="charts_filtered"><div class="k" data-i18n="stat_charts">Charts Filtered</div><div class="v">{s["panels_skipped_charts"]}</div></div>
    <div class="stat stat-tier1 has-tip" tabindex="0" data-tip="tier1"><div class="k" data-i18n="stat_tier1">Tier 1 Anomalies</div><div class="v v-red">{tier1_count}</div><div class="sub-k"><span data-i18n="stat_tier1_sub">HIGH</span>: {tier1_high_count}</div></div>
    <div class="stat stat-tier2 has-tip" tabindex="0" data-tip="tier2"><div class="k" data-i18n="stat_tier2">Tier 2 Same-Field</div><div class="v v-amber">{tier2_count}</div><div class="sub-k" data-i18n="stat_tier2_sub">Verify Caption</div></div>
    <div class="stat"><div class="k" data-i18n="stat_runtime">Total Runtime</div><div class="v">{s["timing_ms"]["total"]:.0f} ms</div></div>
  </section>

  <div class="filters">
    <button class="filter-btn active" onclick="filterCards('all', this)"><span data-i18n="flt_all">All</span> ({len(report.matches)})</button>
    <button class="filter-btn filter-tier1" onclick="filterCards('tier1_anomaly', this)"><span data-i18n="flt_tier1">Tier 1 Anomalies</span> ({tier1_count})</button>
    <button class="filter-btn filter-tier2" onclick="filterCards('tier2_same_field_review', this)"><span data-i18n="flt_tier2">Tier 2 Same-Field Review</span> ({tier2_count})</button>
    <button class="filter-btn" onclick="filterCards('high', this)"><span data-i18n="flt_high">High</span> ({s["high_severity_matches"]})</button>
    <button class="filter-btn" onclick="filterCards('medium', this)"><span data-i18n="flt_medium">Medium</span> ({s["medium_severity_matches"]})</button>
    <button class="filter-btn" onclick="filterCards('cross-paper', this)"><span data-i18n="flt_cross">Cross-Paper</span> ({s["cross_paper_matches"]})</button>
  </div>

  <main id="findings-list">
    {"".join(cards_html)}
    {empty_notice}
  </main>

  {cm_section}
</div>

<div class="fs-tooltip" id="fs-tooltip" role="tooltip" aria-hidden="true"></div>
<div class="fs-toast" id="fs-toast" role="status" aria-live="polite"></div>

<div class="pdf-lightbox" id="pdf-lightbox" onclick="if (event.target === this) closePdfLightbox()">
  <div class="pdf-lb-bar">
    <div class="pdf-lb-title" id="pdf-lb-title">Original PDF Page</div>
    <div class="pdf-lb-actions">
      <button class="btn" id="pdf-lb-zoom-btn" data-i18n="lb_zoom" onclick="toggleLightboxZoom()">&#128269; Toggle Zoom</button>
      <button class="btn" id="pdf-lb-overlay-btn" data-i18n="lb_toggle_overlays" onclick="toggleLightboxOverlays()">&#128065; Hide/Show Boxes</button>
      <button class="btn" id="pdf-lb-export-btn" data-i18n="lb_export_png" onclick="exportLightboxPng()">&#128190; Save Annotated PNG</button>
      <button class="btn" id="pdf-lb-copy-btn" data-i18n="lb_copy_path" onclick="copyLightboxPdfPath()" style="display:none;">&#128203; Copy PDF Path</button>
      <button class="btn" data-i18n="lb_close" onclick="closePdfLightbox()">&#10005; Close (Esc)</button>
    </div>
  </div>
  <div class="pdf-lb-stage" id="pdf-lb-stage"></div>
</div>

<script>
const REPORT_DATA = {report_json_escaped};
const PDF_PAGES = {pdf_pages_json_escaped};
const BLINK_TIMERS = {{}};
const COMPARE_MODES = {{}};
let CURRENT_LANG = 'en';

const I18N = {{
  en: {{
    hero_title: 'FigSleuth Forensic Screening Report',
    generated_lbl: 'Generated',
    offline_mode: 'Offline Zero-Upload Mode',
    btn_json: 'Download JSON',
    btn_csv: 'Download CSV',
    lang_btn: '🌐 切换中文',
    disclaimer: '<strong>Research Integrity Notice:</strong> ' + {json.dumps(html.escape(report.disclaimer), ensure_ascii=False)},
    guide_summary: '📖 How to Read This Report (30-Second Quick Guide)',
    guide_step1: '<strong>1. Start with Tier 1 Anomalies</strong>Click <b>Tier 1 Anomalies</b> below first: these involve cropping, rotation, flipping, scaling, or cross-figure/cross-paper reuse. <b>Tier 2</b> cards are same-figure 1:1 overlaps (often legitimate colocalization or time-lapse) — just verify against the caption.',
    guide_step2: '<strong>2. Locate Directly in the Original PDF</strong>Click <b>📍 Locate in Original PDF</b> (or the <b>Original PDF Page</b> tab) to see Panel A (Green) and Panel B (Red) highlighted on the full journal page, or click <b>Open PDF p.X ↗</b> to jump straight to that page.',
    guide_step3: '<strong>3. Confirm Visually with Auto-Blink / Curtain Wipe</strong>Hit <b>▶ Auto-Blink</b>: if cells/bands stay locked still while the border flashes Green ↔ Red (and <b>Warped ZNCC &gt; 0.75</b>), the aligned regions match pixel-for-pixel. Switch to <b>Curtain Split Wipe</b> to slide across seamless boundaries.',
    guide_tip_bar: '💡 <b>Tip:</b> Hover over any underlined metric (<code>Warped ZNCC</code>, <code>Grad-NCC</code>, <code>Overlap</code>, etc.) or Tier/Method badge for an instant plain-language explanation, or click <b>🌐 切换中文</b> above to switch languages anytime.',
    stat_files: 'Files Scanned',
    stat_segmented: 'Panels Segmented',
    stat_screened: 'Bio Panels Screened',
    stat_charts: 'Charts Filtered',
    stat_tier1: 'Tier 1 Anomalies',
    stat_tier1_sub: 'HIGH',
    stat_tier2: 'Tier 2 Same-Field',
    stat_tier2_sub: 'Verify Caption',
    stat_runtime: 'Total Runtime',
    flt_all: 'All',
    flt_tier1: 'Tier 1 Anomalies',
    flt_tier2: 'Tier 2 Same-Field Review',
    flt_high: 'High',
    flt_medium: 'Medium',
    flt_cross: 'Cross-Paper',
    badge_tier1: 'Tier 1 · Anomaly',
    badge_tier2: 'Tier 2 · Same-Field Review',
    badge_cross_paper: 'Cross-Paper',
    badge_within_paper: 'Within-Paper',
    badge_copymove: 'Experimental Intra-Panel Copy-Move',
    btn_locate_pdf: '📍 Locate in Original PDF',
    btn_fullscreen_pdf: '🔍 Full-Screen',
    btn_copy_pdf_path: '📋 Copy PDF Path',
    click_to_zoom: '🔍 Click to Zoom',
    context_label: 'Caption / Label Context:',
    caption_excerpt: 'Figure Caption Excerpt',
    m_inliers: 'Inliers',
    m_zncc: 'Warped ZNCC',
    m_grad_ncc: 'Grad-NCC',
    m_ssim: 'SSIM',
    m_overlap: 'Overlap',
    m_scale: 'Scale',
    m_rot: 'Rot',
    m_patch_zncc: 'Patch ZNCC',
    m_displacement: 'Displacement',
    tab_blink: 'Blink & Overlay Comparator',
    tab_pdf: '📄 Original PDF Page',
    tab_side: 'Side-by-Side ROIs',
    tab_lines: 'Keypoint Match Lines',
    tab_diff: 'Aligned Structural Diff',
    mode_fade: 'Opacity / Blink',
    mode_wipe: 'Curtain Split Wipe',
    slider_a: 'Panel A',
    slider_b: 'Warped B',
    btn_blink_start: '▶ Auto-Blink',
    btn_blink_stop: '◼ Stop Blink',
    speed_fast: 'Fast (0.35s)',
    speed_med: 'Medium (0.6s)',
    speed_slow: 'Slow (1.0s)',
    btn_show_a: 'Show A',
    btn_show_b: 'Show Warped B',
    orig_b_title: 'Original Panel B (Before Alignment)',
    orig_b_transform: 'Transform applied to align B → A:',
    orig_b_tip: 'If cells stay locked still during Auto-Blink while the frame flashes Green ↔ Red, the aligned regions match pixel-for-pixel.',
    side_a_cap: 'Panel A (Green ROI)',
    side_b_cap: 'Panel B (Red ROI)',
    diff_hint: 'Normalized structural difference inside the geometrically aligned ROI (darker = closer pixel structure, brighter yellow = divergence).',
    pdf_hint_same: 'Both <span class="dot dot-green"></span><strong>Panel A</strong> and <span class="dot dot-red"></span><strong>Panel B</strong> are highlighted directly on the same original PDF page (dashed box = segmented panel, solid polygon = matched region). Click page to zoom.',
    pdf_hint_dual: 'Exact source PDF pages with <span class="dot dot-green"></span><strong>Panel A</strong> and <span class="dot dot-red"></span><strong>Panel B</strong> highlighted (dashed box = panel, solid polygon = matched region). Click either page to zoom in and read figure captions.',
    pdf_unavailable: 'Original PDF page preview is unavailable (input was a standalone raster image or source PDF could not be opened locally).',
    empty_notice: 'No cross-panel figure overlaps exceeded the forensic verification thresholds.',
    cm_heading: 'Experimental Intra-Panel Copy-Move Findings',
    lb_zoom: '🔍 Toggle Zoom',
    lb_toggle_overlays: '👁️ Hide/Show Boxes',
    lb_export_png: '💾 Save Annotated PNG',
    lb_copy_path: '📋 Copy PDF Path',
    lb_copied: '✅ Path Copied!',
    toast_copied: '✅ Copied local PDF path (p.{{p}}) — paste into File Explorer, browser address bar, or Zotero/Acrobat to open.',
    lb_close: '✕ Close (Esc)',
    hud_a: '● PANEL A (Original)',
    hud_b: '● WARPED PANEL B (Aligned)',
    hud_blend: '◐ BLEND: {{a}}% Panel A / {{b}}% Warped B',
    hud_wipe: 'CURTAIN WIPE: Left = Panel A | Right = Warped B ({{v}}%)',
    open_pdf_page: '📄 Open PDF p.{{p}}',
    hint_prefix: 'Context: ',
  }},
  zh: {{
    hero_title: 'FigSleuth 生物医学图像取证初筛报告',
    generated_lbl: '生成时间',
    offline_mode: '100% 本地离线零上传模式',
    btn_json: '下载 JSON',
    btn_csv: '下载 CSV',
    lang_btn: '🌐 Switch to EN',
    disclaimer: '<strong>科研诚信声明：</strong>FigSleuth 仅用于自动化图像异常初筛与人工复核辅助。检出的视觉重叠可能源于合法实验对照、排版失误或软件渲染伪影，<b>绝不构成</b>自动化的学术不端判定。',
    guide_summary: '📖 30 秒看懂本报告（新手速览指南）',
    guide_step1: '<strong>1. 优先点红色「一级高危异常」</strong>先点下方红色筛选钮：这类结果涉及局部裁剪、旋转、镜像、缩放或跨图/跨论文撞图。<b>黄色二级卡片</b>是同图 1:1 原位重叠（常见于合法共定位或延时拍摄），核对图注即可放过。',
    guide_step2: '<strong>2. 一键定位回原文 PDF 页面</strong>点击卡片右上角 <b>📍 定位原文 PDF</b>（或切到 <b>原文 PDF 定位</b> 标签页），即可直接在完整论文页上看清绿框 A、红框 B 与整段图注；也可点 <b>打开原 PDF 第 X 页 ↗</b> 直达本地原文。',
    guide_step3: '<strong>3. 用自动闪视 / 卷帘对比肉眼实锤</strong>点击 <b>▶ 自动闪视</b>：如果外框绿↔红狂闪，但画面里的细胞/条带纹丝不动像焊死了一样（且 <b>对齐相关性 &gt; 0.75</b>），即为像素级重合！切到 <b>卷帘左右对比</b> 可拖蓝线核对无缝边界。',
    guide_tip_bar: '💡 <b>小贴士：</b>把鼠标停在任意带虚线下划线的指标（如 <code>对齐相关性</code>、<code>边缘梯度相关性</code>、<code>重叠比例</code>）或分级徽章上，即可弹出大白话解释；随时可点右上角 <b>🌐 Switch to EN</b> 切回英文版。',
    stat_files: '扫描文件数',
    stat_segmented: '拆分总子图',
    stat_screened: '生物图筛查',
    stat_charts: '已过滤图表',
    stat_tier1: '一级高危异常',
    stat_tier1_sub: '高危',
    stat_tier2: '二级同图复核',
    stat_tier2_sub: '请核对图注',
    stat_runtime: '总耗时',
    flt_all: '全部结果',
    flt_tier1: '一级高危异常',
    flt_tier2: '二级同图原位复核',
    flt_high: '高危',
    flt_medium: '中危',
    flt_cross: '跨论文复用',
    badge_tier1: '一级 · 高危异常',
    badge_tier2: '二级 · 同图原位复核',
    badge_cross_paper: '跨论文复用',
    badge_within_paper: '同篇论文',
    badge_copymove: '实验性 · 单图内部复制粘贴',
    btn_locate_pdf: '📍 定位原文 PDF',
    btn_fullscreen_pdf: '🔍 全屏放大',
    btn_copy_pdf_path: '📋 复制原 PDF 路径',
    click_to_zoom: '🔍 点击全屏放大',
    context_label: '图注与标签上下文：',
    caption_excerpt: '展开原文图注摘录',
    m_inliers: '几何锚点数',
    m_zncc: '对齐相关性',
    m_grad_ncc: '边缘梯度相关性',
    m_ssim: '结构相似度',
    m_overlap: '重叠比例',
    m_scale: '缩放倍率',
    m_rot: '旋转角度',
    m_patch_zncc: '局部相关性',
    m_displacement: '位移距离',
    tab_blink: '闪视与叠加对比',
    tab_pdf: '📄 原文 PDF 定位',
    tab_side: '原图并排对比',
    tab_lines: '特征点连线',
    tab_diff: '对齐结构差异图',
    mode_fade: '透明度 / 闪视',
    mode_wipe: '卷帘左右对比',
    slider_a: 'Panel A',
    slider_b: '对齐后 B',
    btn_blink_start: '▶ 自动闪视',
    btn_blink_stop: '◼ 停止闪视',
    speed_fast: '快速 (0.35秒)',
    speed_med: '适中 (0.6秒)',
    speed_slow: '慢速 (1.0秒)',
    btn_show_a: '仅看 A',
    btn_show_b: '仅看对齐 B',
    orig_b_title: 'Panel B 原图（未掰正对齐前）',
    orig_b_transform: '算法将 B 对齐到 A 所用的几何变换：',
    orig_b_tip: '点击「自动闪视」时，若外框在绿↔红之间切换而细胞/条带位置纹丝不动，则说明重合区达到像素级一致。',
    side_a_cap: 'Panel A（绿框为重合区域）',
    side_b_cap: 'Panel B（红框为重合区域）',
    diff_hint: '几何对齐重合区的归一化结构差异图（颜色越黑越一致，亮黄色代表后期改动、不同染色通道或文字覆盖差异）。',
    pdf_hint_same: '<span class="dot dot-green"></span><strong>Panel A</strong> 与 <span class="dot dot-red"></span><strong>Panel B</strong> 位于同一 PDF 页面（虚线框 = 拆分出的子图，实线多边形 = 精确重合区）。点击整页可全屏放大查看小字图注。',
    pdf_hint_dual: '以下为两张子图对应的原文 PDF 页面：<span class="dot dot-green"></span><strong>Panel A</strong> 与 <span class="dot dot-red"></span><strong>Panel B</strong>（虚线框 = 子图，实线多边形 = 精确重合区）。点击任意一页可全屏放大核对图注。',
    pdf_unavailable: '无法生成原文 PDF 页面预览（输入为独立图片文件，或本地原始 PDF 文件不可访问）。',
    empty_notice: '未检出超过取证验证阈值的跨子图重叠异常。',
    cm_heading: '实验性 · 单图内部复制粘贴检出',
    lb_zoom: '🔍 切换放大',
    lb_toggle_overlays: '👁️ 隐藏/显示红绿框',
    lb_export_png: '💾 导出原页取证图',
    lb_copy_path: '📋 复制 PDF 路径',
    lb_copied: '✅ 已复制路径！',
    toast_copied: '✅ 已复制原 PDF 本地路径（第 {{p}} 页），直接粘贴到文件管理器或浏览器地址栏即可打开！',
    lb_close: '✕ 关闭 (Esc)',
    hud_a: '● PANEL A（原图）',
    hud_b: '● 对齐后的 PANEL B',
    hud_blend: '◐ 叠加混合：{{a}}% Panel A / {{b}}% 对齐 B',
    hud_wipe: '卷帘对比：左侧 = Panel A | 右侧 = 对齐 B ({{v}}%)',
    open_pdf_page: '📄 查看原 PDF 第 {{p}} 页',
    hint_prefix: '上下文线索：',
  }}
}};

const HINT_LABELS = {{
  en: {{
    colocalization: 'Colocalization',
    timelapse: 'Time-Lapse',
    spatial_multigene: 'Spatial Multi-Gene',
    multichannel: 'Multichannel',
    zoom_inset: 'Zoom Inset',
  }},
  zh: {{
    colocalization: '荧光共定位',
    timelapse: '延时拍摄',
    spatial_multigene: '空间多基因映射',
    multichannel: '多通道分图',
    zoom_inset: '局部放大插图',
  }}
}};

const TIPS = {{
  en: {{
    inliers: ['Inliers (Geometric Anchors)', 'Number of RANSAC-verified matching visual landmarks between Panel A and Panel B. More anchors (e.g., >30) = stronger geometric proof.'],
    zncc: ['Warped ZNCC (Aligned Pixel Correlation)', 'Pixel correlation (-1 to 1) after warping Panel B onto Panel A. >0.75 is strongly suspicious; >0.90 is near pixel-identical.'],
    grad_ncc: ['Grad-NCC (Edge & Texture Correlation)', 'Compares cell/band boundaries rather than raw brightness — stays high even after contrast stretching, gamma, or exposure edits.'],
    ssim: ['SSIM (Structural Similarity)', 'Structural Similarity Index (0 to 1) combining luminance, contrast, and local texture inside the aligned overlap region.'],
    overlap: ['Overlap Ratio', 'Share of panel area overlapping after alignment. Partial overlaps (20%–75%) are a classic sign of cropping one photo into multiple panels.'],
    scale: ['Relative Scale Factor', 'Zoom ratio needed to map Panel B onto Panel A (1.00× = unscaled; >1.15× or <0.85× indicates resizing/magnification).'],
    rot: ['Rotation Angle', 'Degrees Panel B was rotated to match Panel A (±90° / ±180° rotations are frequent disguised reuse transforms).'],
    patch_zncc: ['Patch ZNCC', 'Normalized pixel correlation between the two duplicated patches inside the same image (>0.80 strongly suspicious).'],
    displacement: ['Displacement Distance', 'Pixel distance separating the duplicated source and target regions within the same panel.'],
    tier1: ['Tier 1 · High-Suspicion Anomaly', 'Involves cropping, rotation, flipping, scaling, cross-figure/cross-paper reuse, or dense Western blot overlap. Prioritize reviewing these first!'],
    tier2: ['Tier 2 · Same-Figure Identical Field', 'Same-figure unrotated near-1:1 overlap (often legitimate colocalization, time-lapse, or spatial multi-gene maps). Verify against the caption.'],
    sift: ['RootSIFT Affine Engine', 'Local keypoint + RANSAC similarity/affine matcher covering rotation, flipping, scaling, and partial crops on microscopy & histology.'],
    wb_dense: ['WB Dense NCC Engine', 'Keypoint-free multi-scale 4-orientation template + gradient + membrane-grain matcher built for smooth low-texture Western blot strips.'],
    bio_screened: ['Bio Panels Screened', 'Microscopy, histology, pathology, and Western blot panels retained after automatically filtering out bar charts and vector schematics.'],
    charts_filtered: ['Charts Filtered', 'Statistical plots, axes, diagrams, and rotated text boxes automatically skipped to suppress false alarms.'],
  }},
  zh: {{
    inliers: ['几何锚点数 (Inliers)', '两张子图间通过 RANSAC 几何一致性验证的特征点对数。锚点越多（如 >30），说明底图同源证据越扎实。'],
    zncc: ['对齐后像素相关性 (Warped ZNCC)', '把 Panel B 按几何变换“掰正”叠到 Panel A 后的像素相关性（-1 到 1）。>0.75 高度可疑，>0.90 几乎像素级一致！'],
    grad_ncc: ['边缘梯度相关性 (Grad-NCC)', '只比对细胞轮廓与条带边缘纹理，不受调亮、调暗或拉对比度影响，专防“调色洗图”。'],
    ssim: ['结构相似度 (SSIM)', '综合评估对齐重叠区内的亮度、对比度与局部结构一致性（0 到 1，越接近 1 越像）。'],
    overlap: ['重叠面积占比 (Overlap)', '两图对齐后重合区占子图面积的比例。20%–75% 的局部重叠往往比 100% 更反常（典型“一图切两半冒充不同组”）。'],
    scale: ['相对缩放倍率 (Scale)', '把 B 图对齐到 A 图所需的放大/缩小倍数（1.00× 表示原比例，偏离较大说明经过缩放）。'],
    rot: ['旋转角度 (Rotation)', '把 B 图对齐到 A 图所需旋转的角度（±90° 或 ±180° 旋转是常见隐蔽套图手法）。'],
    patch_zncc: ['局部区域相关性 (Patch ZNCC)', '同一张子图内部两块疑似复制粘贴区域的像素相关性（>0.80 需重点人工核查）。'],
    displacement: ['复制位移距离', '单图内部源区域与目标复制区域之间的像素距离。'],
    tier1: ['一级 · 高危异常（优先复核）', '涉及局部裁剪、旋转、镜像翻转、缩放、跨图/跨论文撞图或 Western Blot 条带复用，正常实验极少如此巧合。'],
    tier2: ['二级 · 同图原位复核', '同一张大图内未旋转、未镜像的 1:1 全框重合（常为合法的荧光共定位、延时摄影或空间多基因染色），对照图注确认即可。'],
    sift: ['RootSIFT 几何匹配引擎', '基于局部关键点与 RANSAC 仿射验证，专抓显微镜、免疫组化、病理切片的裁剪、旋转、镜像与缩放复用。'],
    wb_dense: ['WB 密集条带专用引擎', '无需特征点，采用多尺度 4 方向密集模板 + 梯度 + 膜底纹联合比对，专克低纹理平滑 Western Blot 条带复用。'],
    bio_screened: ['参与筛查的生物图像', '自动剔除柱状图、折线图与纯矢量示意图后，进入图像取证比对的显微镜、病理与条带子图数。'],
    charts_filtered: ['已自动过滤的统计图表', '自动跳过的统计图、坐标轴与纯文字标签块，用于大幅压低误报噪音。'],
  }}
}};

function t(key) {{
  return (I18N[CURRENT_LANG] && I18N[CURRENT_LANG][key]) || I18N.en[key] || key;
}}

function applyLanguage(lang) {{
  CURRENT_LANG = (lang === 'zh') ? 'zh' : 'en';
  document.documentElement.lang = (CURRENT_LANG === 'zh') ? 'zh-CN' : 'en';
  try {{ localStorage.setItem('figsleuth_lang', CURRENT_LANG); }} catch (_) {{}}

  const langBtn = document.getElementById('lang-toggle-btn');
  if (langBtn) langBtn.textContent = t('lang_btn');

  document.querySelectorAll('[data-i18n]').forEach(el => {{
    const k = el.dataset.i18n;
    if (k && I18N[CURRENT_LANG][k] !== undefined) el.textContent = I18N[CURRENT_LANG][k];
  }});
  document.querySelectorAll('[data-i18n-html]').forEach(el => {{
    const k = el.dataset.i18nHtml;
    if (k && I18N[CURRENT_LANG][k] !== undefined) el.innerHTML = I18N[CURRENT_LANG][k];
  }});
  document.querySelectorAll('[data-i18n-page]').forEach(el => {{
    const pg = el.dataset.i18nPage;
    el.textContent = t('open_pdf_page').replace('{{p}}', pg);
  }});
  document.querySelectorAll('[data-hint-key]').forEach(el => {{
    const hk = el.dataset.hintKey;
    const lbl = (HINT_LABELS[CURRENT_LANG] && HINT_LABELS[CURRENT_LANG][hk]) || hk;
    el.textContent = t('hint_prefix') + lbl;
  }});
  document.querySelectorAll('[data-fid]').forEach(el => {{
    const fid = el.dataset.fid;
    if (el.id === fid + '-blink-btn') {{
      el.textContent = BLINK_TIMERS[fid] ? t('btn_blink_stop') : t('btn_blink_start');
    }} else if (el.id === fid + '-stage') {{
      const slider = document.getElementById(fid + '-slider');
      if (slider) applySliderVisual(fid, slider.value);
    }}
  }});
}}

function toggleLanguage() {{
  applyLanguage(CURRENT_LANG === 'en' ? 'zh' : 'en');
}}

let ACTIVE_TIP_TARGET = null;
function showTooltipFor(target) {{
  const tipEl = document.getElementById('fs-tooltip');
  const tipKey = target && target.dataset ? target.dataset.tip : null;
  if (!tipEl || !tipKey) return;
  const entry = (TIPS[CURRENT_LANG] && TIPS[CURRENT_LANG][tipKey]) || TIPS.en[tipKey];
  if (!entry) return;
  ACTIVE_TIP_TARGET = target;
  tipEl.innerHTML = '<div class="tt-title">' + entry[0] + '</div><div>' + entry[1] + '</div>';
  tipEl.classList.add('show');
  tipEl.setAttribute('aria-hidden', 'false');
  const rect = target.getBoundingClientRect();
  const tw = tipEl.offsetWidth;
  const th = tipEl.offsetHeight;
  let left = rect.left + rect.width / 2 - tw / 2;
  left = Math.max(10, Math.min(window.innerWidth - tw - 10, left));
  let top = rect.top - th - 10;
  if (top < 10) top = rect.bottom + 10;
  tipEl.style.left = Math.round(left) + 'px';
  tipEl.style.top = Math.round(top) + 'px';
}}

function hideTooltip() {{
  ACTIVE_TIP_TARGET = null;
  const tipEl = document.getElementById('fs-tooltip');
  if (tipEl) {{
    tipEl.classList.remove('show');
    tipEl.setAttribute('aria-hidden', 'true');
  }}
}}

document.addEventListener('DOMContentLoaded', () => {{
  document.querySelectorAll('img.pdf-page-img[data-pdf-key]').forEach(img => {{
    const src = PDF_PAGES[img.dataset.pdfKey];
    if (src) img.src = src;
  }});

  document.addEventListener('mouseover', (e) => {{
    const target = e.target.closest('.has-tip[data-tip]');
    if (target) showTooltipFor(target);
  }});
  document.addEventListener('mouseout', (e) => {{
    if (!ACTIVE_TIP_TARGET) return;
    const target = e.target.closest('.has-tip[data-tip]');
    if (target && (!e.relatedTarget || !target.contains(e.relatedTarget))) hideTooltip();
  }});
  document.addEventListener('focusin', (e) => {{
    const target = e.target.closest('.has-tip[data-tip]');
    if (target) showTooltipFor(target);
  }});
  document.addEventListener('focusout', (e) => {{
    const target = e.target.closest('.has-tip[data-tip]');
    if (target) hideTooltip();
  }});
  window.addEventListener('scroll', hideTooltip, true);

  let savedLang = null;
  try {{ savedLang = localStorage.getItem('figsleuth_lang'); }} catch (_) {{}}
  if (savedLang === 'zh' || savedLang === 'en') {{
    applyLanguage(savedLang);
  }}
}});

function openPdfTab(fid) {{
  const pane = document.getElementById(fid + '-pdf');
  if (!pane) return;
  const card = pane.closest('.card');
  const btn = card ? card.querySelector('.tab-btn[data-tab="pdf"]') : null;
  if (btn) {{
    switchTab(fid, 'pdf', btn);
    pane.scrollIntoView({{behavior: 'smooth', block: 'nearest'}});
  }}
}}

let ACTIVE_LB_PDF_PATH = '';
let ACTIVE_LB_PDF_PAGE = '1';
let ACTIVE_LB_TITLE = 'figsleuth_pdf_page';
let TOAST_TIMER = null;

function showToast(msg) {{
  const el = document.getElementById('fs-toast');
  if (!el) return;
  el.textContent = msg;
  el.classList.add('show');
  if (TOAST_TIMER) clearTimeout(TOAST_TIMER);
  TOAST_TIMER = setTimeout(() => el.classList.remove('show'), 3200);
}}

function copyPdfPath(pdfPath, pageNum, btnEl) {{
  if (!pdfPath) return;
  const done = () => {{
    showToast(t('toast_copied').replace('{{p}}', pageNum || '1'));
    if (btnEl) {{
      const origKey = btnEl.dataset.i18n;
      btnEl.textContent = t('lb_copied');
      setTimeout(() => {{
        if (origKey) btnEl.textContent = t(origKey);
      }}, 1800);
    }}
  }};
  const fallbackCopy = () => {{
    const ta = document.createElement('textarea');
    ta.value = pdfPath;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    try {{ document.execCommand('copy'); }} catch (_) {{}}
    document.body.removeChild(ta);
    done();
  }};
  if (navigator.clipboard && navigator.clipboard.writeText) {{
    navigator.clipboard.writeText(pdfPath).then(done).catch(fallbackCopy);
  }} else {{
    fallbackCopy();
  }}
}}

function openPdfLightboxByFinding(fid, side) {{
  const pane = document.getElementById(fid + '-pdf');
  if (!pane) return;
  const box = pane.querySelector('.pdf-canvas-box[data-role="' + side + '"]')
           || pane.querySelector('.pdf-canvas-box');
  if (box) openPdfLightbox(box);
}}

function openPdfLightbox(boxEl) {{
  const lb = document.getElementById('pdf-lightbox');
  const stage = document.getElementById('pdf-lb-stage');
  const titleEl = document.getElementById('pdf-lb-title');
  const copyBtn = document.getElementById('pdf-lb-copy-btn');
  if (!lb || !stage) return;
  ACTIVE_LB_TITLE = boxEl.dataset.zoomTitle || 'Original PDF Page';
  titleEl.textContent = ACTIVE_LB_TITLE;
  ACTIVE_LB_PDF_PATH = boxEl.dataset.pdfPath || '';
  ACTIVE_LB_PDF_PAGE = boxEl.dataset.pdfPage || '1';
  if (copyBtn) {{
    copyBtn.style.display = ACTIVE_LB_PDF_PATH ? 'inline-block' : 'none';
    copyBtn.textContent = t('lb_copy_path');
  }}
  stage.classList.remove('zoomed', 'hide-overlays');
  stage.innerHTML = '';
  const clone = boxEl.cloneNode(true);
  clone.querySelectorAll('img.pdf-page-img[data-pdf-key]').forEach(img => {{
    if (!img.getAttribute('src') && PDF_PAGES[img.dataset.pdfKey]) {{
      img.src = PDF_PAGES[img.dataset.pdfKey];
    }}
  }});
  clone.removeAttribute('onclick');
  clone.onclick = () => toggleLightboxZoom();
  stage.appendChild(clone);
  lb.classList.add('open');
}}

function toggleLightboxOverlays() {{
  const stage = document.getElementById('pdf-lb-stage');
  if (stage) stage.classList.toggle('hide-overlays');
}}

function copyLightboxPdfPath() {{
  copyPdfPath(ACTIVE_LB_PDF_PATH, ACTIVE_LB_PDF_PAGE, document.getElementById('pdf-lb-copy-btn'));
}}

function exportLightboxPng() {{
  const stage = document.getElementById('pdf-lb-stage');
  if (!stage) return;
  const img = stage.querySelector('img.pdf-page-img');
  const svg = stage.querySelector('svg.pdf-overlay-svg');
  if (!img || !img.naturalWidth) return;
  const w = img.naturalWidth;
  const h = img.naturalHeight;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(img, 0, 0, w, h);
  const finishDownload = () => {{
    const safeName = (ACTIVE_LB_TITLE || 'figsleuth_pdf_page').replace(/[^a-zA-Z0-9._-]+/g, '_').slice(0, 72);
    const a = document.createElement('a');
    a.href = canvas.toDataURL('image/png');
    a.download = safeName + '.png';
    a.click();
  }};
  if (svg && !stage.classList.contains('hide-overlays')) {{
    const svgClone = svg.cloneNode(true);
    svgClone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
    svgClone.setAttribute('width', String(w));
    svgClone.setAttribute('height', String(h));
    const xml = new XMLSerializer().serializeToString(svgClone);
    const svgImg = new Image();
    svgImg.onload = () => {{
      ctx.drawImage(svgImg, 0, 0, w, h);
      finishDownload();
    }};
    svgImg.onerror = finishDownload;
    svgImg.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(xml);
  }} else {{
    finishDownload();
  }}
}}

function toggleLightboxZoom() {{
  const stage = document.getElementById('pdf-lb-stage');
  if (stage) stage.classList.toggle('zoomed');
}}

function closePdfLightbox() {{
  const lb = document.getElementById('pdf-lightbox');
  if (lb) lb.classList.remove('open');
}}

document.addEventListener('keydown', (e) => {{
  if (e.key === 'Escape') closePdfLightbox();
}});

function stopBlink(fid) {{
  if (BLINK_TIMERS[fid]) {{
    clearInterval(BLINK_TIMERS[fid]);
    delete BLINK_TIMERS[fid];
  }}
  const btn = document.getElementById(fid + '-blink-btn');
  if (btn) {{
    btn.classList.remove('blinking');
    btn.textContent = t('btn_blink_start');
  }}
}}

function switchTab(fid, tab, btn) {{
  if (tab !== 'blink') stopBlink(fid);
  const card = btn.closest('.card');
  card.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  card.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById(fid + '-' + tab).classList.add('active');
}}

function setCompareMode(fid, mode) {{
  stopBlink(fid);
  COMPARE_MODES[fid] = mode;
  const stage = document.getElementById(fid + '-stage');
  const ov = document.getElementById(fid + '-overlay');
  document.getElementById(fid + '-mode-fade').classList.toggle('active', mode === 'fade');
  document.getElementById(fid + '-mode-wipe').classList.toggle('active', mode === 'wipe');
  stage.classList.toggle('mode-fade', mode === 'fade');
  stage.classList.toggle('mode-wipe', mode === 'wipe');
  if (mode === 'wipe') {{
    ov.style.opacity = '1';
    applySliderVisual(fid, 50);
  }} else {{
    ov.style.clipPath = 'none';
    applySliderVisual(fid, 50);
  }}
}}

function applySliderVisual(fid, val) {{
  const v = Math.max(0, Math.min(100, Number(val)));
  const mode = COMPARE_MODES[fid] || 'fade';
  const ov = document.getElementById(fid + '-overlay');
  const stage = document.getElementById(fid + '-stage');
  const hud = document.getElementById(fid + '-hud');
  const wipe = document.getElementById(fid + '-wipe-line');
  document.getElementById(fid + '-slider').value = v;
  document.getElementById(fid + '-pct').textContent = v + '%';

  if (mode === 'wipe') {{
    ov.style.opacity = '1';
    ov.style.clipPath = 'inset(0 0 0 ' + v + '%)';
    wipe.style.left = v + '%';
    stage.dataset.layer = 'blend';
    hud.className = 'blink-hud hud-blend';
    hud.textContent = t('hud_wipe').replace('{{v}}', v);
  }} else {{
    ov.style.clipPath = 'none';
    ov.style.opacity = (v / 100).toFixed(2);
    if (v <= 2) {{
      stage.dataset.layer = 'a';
      hud.className = 'blink-hud hud-a';
      hud.textContent = t('hud_a');
    }} else if (v >= 98) {{
      stage.dataset.layer = 'b';
      hud.className = 'blink-hud hud-b';
      hud.textContent = t('hud_b');
    }} else {{
      stage.dataset.layer = 'blend';
      hud.className = 'blink-hud hud-blend';
      hud.textContent = t('hud_blend').replace('{{a}}', 100 - v).replace('{{b}}', v);
    }}
  }}
}}

function handleSlider(fid, val) {{
  stopBlink(fid);
  applySliderVisual(fid, val);
}}

function manualShow(fid, val) {{
  if ((COMPARE_MODES[fid] || 'fade') !== 'fade') {{
    setCompareMode(fid, 'fade');
  }}
  stopBlink(fid);
  applySliderVisual(fid, val);
}}

function _startBlinkInterval(fid) {{
  const ms = Number(document.getElementById(fid + '-speed')?.value || 600);
  let showB = true;
  applySliderVisual(fid, 100);
  BLINK_TIMERS[fid] = setInterval(() => {{
    showB = !showB;
    applySliderVisual(fid, showB ? 100 : 0);
  }}, ms);
}}

function updateBlinkSpeed(fid) {{
  if (!BLINK_TIMERS[fid]) return;
  clearInterval(BLINK_TIMERS[fid]);
  _startBlinkInterval(fid);
}}

function toggleBlink(fid) {{
  if (BLINK_TIMERS[fid]) {{
    stopBlink(fid);
    return;
  }}
  if ((COMPARE_MODES[fid] || 'fade') !== 'fade') {{
    setCompareMode(fid, 'fade');
  }}
  const btn = document.getElementById(fid + '-blink-btn');
  btn.classList.add('blinking');
  btn.textContent = t('btn_blink_stop');
  _startBlinkInterval(fid);
}}

function filterCards(mode, btn) {{
  document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.finding-card').forEach(card => {{
    const tier = card.dataset.tier;
    const sev = card.dataset.severity;
    const scope = card.dataset.scope;
    const show = (mode === 'all') || (mode === tier) || (mode === sev) || (mode === scope);
    card.style.display = show ? 'block' : 'none';
  }});
}}

function downloadJson() {{
  const blob = new Blob([JSON.stringify(REPORT_DATA, null, 2)], {{type: 'application/json'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'figsleuth_report.json';
  a.click();
}}

function downloadCsv() {{
  const cols = ['finding_id','alert_tier','severity','score','detection_method','context_hint','cross_paper','source_a','page_a','panel_a_id','source_b','page_b','panel_b_id','transform_label','inliers','warped_zncc','warped_grad_ncc','warped_ssim','overlap_ratio'];
  const rows = [cols.join(',')];
  for (const m of REPORT_DATA.matches) {{
    rows.push(cols.map(c => JSON.stringify(m[c] ?? '')).join(','));
  }}
  const blob = new Blob([rows.join('\\n')], {{type: 'text/csv'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'figsleuth_report.csv';
  a.click();
}}
</script>
</body>
</html>
"""
    p.write_text(html_doc, encoding="utf-8")
    return p
