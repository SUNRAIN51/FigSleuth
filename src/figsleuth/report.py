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
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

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


def export_html_report(
    report: AuditReport,
    panel_map: dict[str, Panel],
    out_path: str | Path,
) -> Path:
    """Generate a single-file offline interactive HTML forensic report with Blink Comparator."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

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
            '<span class="pill pill-tier1">Tier 1 &middot; Anomaly</span>'
            if is_tier1
            else '<span class="pill pill-tier2">Tier 2 &middot; Same-Field Review</span>'
        )
        method_badge = (
            '<span class="pill pill-method-wb">WB Dense NCC</span>'
            if m.detection_method == "wb_dense_ncc"
            else '<span class="pill pill-method-sift">RootSIFT Affine</span>'
        )
        hint_badge = (
            f'<span class="pill pill-hint">Context: {html.escape(_format_context_hint(m.context_hint))}</span>'
            if m.context_hint
            else ""
        )
        scope_tag = "cross-paper" if m.cross_paper else "within-paper"
        scope_badge = (
            '<span class="pill pill-purple">Cross-Paper</span>'
            if m.cross_paper
            else '<span class="pill pill-blue">Within-Paper</span>'
        )
        labels_a_html = _render_panel_labels(m.labels_a)
        labels_b_html = _render_panel_labels(m.labels_b)

        context_block = ""
        if m.context_note:
            context_block = (
                f'<div class="context-box"><strong>Caption / Label Context:</strong> '
                f'{html.escape(m.context_note)}</div>'
            )

        caption_block = ""
        if m.caption_excerpt:
            caption_block = (
                f'<details class="caption-details">'
                f'<summary>Figure Caption Excerpt</summary>'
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

        fid = html.escape(m.finding_id)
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
    </div>
    <div class="pair-meta">
      <div><span class="dot dot-green"></span><strong>Panel A:</strong> {html.escape(m.source_a)} &middot; p.{m.page_a} &middot; <code>{html.escape(m.panel_a_id)}</code>{labels_a_html}</div>
      <div><span class="dot dot-red"></span><strong>Panel B:</strong> {html.escape(m.source_b)} &middot; p.{m.page_b} &middot; <code>{html.escape(m.panel_b_id)}</code>{labels_b_html}</div>
    </div>
    <div class="metrics-bar">
      <span>Inliers: <b>{m.inliers}</b></span>
      <span>Warped ZNCC: <b>{m.warped_zncc:.3f}</b></span>
      <span>Grad-NCC: <b>{m.warped_grad_ncc:.3f}</b></span>
      <span>SSIM: <b>{m.warped_ssim:.3f}</b></span>
      <span>Overlap: <b>{m.overlap_ratio * 100:.1f}%</b></span>
      <span>Scale: <b>{0.5 * (m.scale_x + m.scale_y):.2f}&times;</b></span>
      <span>Rot: <b>{m.rotation_deg:+.1f}&deg;</b></span>
    </div>
    {context_block}
    {caption_block}
    {vlm_block}
  </header>

  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('{fid}','blink',this)">Blink &amp; Overlay Comparator</button>
    <button class="tab-btn" onclick="switchTab('{fid}','side',this)">Side-by-Side ROIs</button>
    <button class="tab-btn" onclick="switchTab('{fid}','lines',this)">Keypoint Match Lines</button>
    <button class="tab-btn" onclick="switchTab('{fid}','diff',this)">Aligned Structural Diff</button>
  </div>

  <div class="tab-pane active" id="{fid}-blink">
    <div class="blink-controls">
      <div class="mode-group">
        <button class="ctrl-btn mode-btn active" id="{fid}-mode-fade" onclick="setCompareMode('{fid}','fade')">Opacity / Blink</button>
        <button class="ctrl-btn mode-btn" id="{fid}-mode-wipe" onclick="setCompareMode('{fid}','wipe')">Curtain Split Wipe</button>
      </div>
      <label class="slider-wrap"><span id="{fid}-slider-left">Panel A</span> &larr; <input type="range" min="0" max="100" value="50" id="{fid}-slider" oninput="handleSlider('{fid}', this.value)"> &rarr; <span id="{fid}-slider-right">Warped B</span> (<span id="{fid}-pct">50%</span>)</label>
      <button class="ctrl-btn" id="{fid}-blink-btn" onclick="toggleBlink('{fid}')">&#9654; Auto-Blink</button>
      <select class="ctrl-select" id="{fid}-speed" onchange="updateBlinkSpeed('{fid}')" title="Blink interval">
        <option value="350">Fast (0.35s)</option>
        <option value="600" selected>Medium (0.6s)</option>
        <option value="1000">Slow (1.0s)</option>
      </select>
      <button class="ctrl-btn" onclick="manualShow('{fid}', 0)">Show A</button>
      <button class="ctrl-btn" onclick="manualShow('{fid}', 100)">Show Warped B</button>
    </div>
    <div class="blink-layout">
      <div class="blink-stage mode-fade" id="{fid}-stage" data-layer="blend">
        <div class="blink-hud hud-blend" id="{fid}-hud">&#9680; BLEND: 50% Panel A / 50% Warped B</div>
        <img src="{b64_a}" alt="Panel A" class="blink-base" />
        <img src="{b64_wb}" alt="Warped Panel B" class="blink-overlay" id="{fid}-overlay" style="opacity:0.50;" />
        <div class="wipe-line" id="{fid}-wipe-line" style="left:50%;"></div>
      </div>
      <aside class="orig-ref">
        <div class="orig-ref-title"><span class="dot dot-red"></span>Original Panel B (Before Alignment)</div>
        <img src="{b64_ann_b}" alt="Original unwarped Panel B" />
        <div class="orig-ref-note">Transform applied to align B &rarr; A:<br /><b>{html.escape(m.transform_label)}</b><br />If cells stay locked still during Auto-Blink while the frame flashes Green &harr; Red, the aligned regions match pixel-for-pixel.</div>
      </aside>
    </div>
  </div>

  <div class="tab-pane" id="{fid}-side">
    <div class="side-grid">
      <figure><figcaption><span class="dot dot-green"></span>Panel A (Green ROI)</figcaption><img src="{b64_ann_a}" alt="Annotated Panel A" /></figure>
      <figure><figcaption><span class="dot dot-red"></span>Panel B (Red ROI)</figcaption><img src="{b64_ann_b}" alt="Annotated Panel B" /></figure>
    </div>
  </div>

  <div class="tab-pane" id="{fid}-lines">
    <div class="single-stage"><img src="{b64_lines}" alt="Keypoint match lines" /></div>
  </div>

  <div class="tab-pane" id="{fid}-diff">
    <p class="diff-hint">Normalized structural difference inside the geometrically aligned ROI (darker = closer pixel structure, brighter yellow = divergence).</p>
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
        cm_html.append(
            f"""
<article class="card">
  <header class="card-head">
    <div class="card-title-row">
      <span class="fid">{html.escape(cm.finding_id)}</span>
      <span class="pill sev-{cm.severity.value}">{cm.severity.value.upper()} · {cm.score:.2f}</span>
      <span class="pill pill-amber">Experimental Intra-Panel Copy-Move</span>
    </div>
    <div class="pair-meta">
      <div><strong>Panel:</strong> {html.escape(cm.source_name)} · p.{cm.page_num} · <code>{html.escape(cm.panel_id)}</code></div>
    </div>
    <div class="metrics-bar">
      <span>Inliers: <b>{cm.inliers}</b></span>
      <span>Patch ZNCC: <b>{cm.patch_zncc:.3f}</b></span>
      <span>Displacement: <b>{cm.displacement_px:.1f} px</b></span>
      <span>Rot: <b>{cm.rotation_deg:+.1f}&deg;</b></span>
    </div>
  </header>
  <div class="single-stage"><img src="{b64_cm}" alt="Intra-panel copy-move" /></div>
</article>
"""
        )

    empty_notice = (
        '<div class="empty-box">No cross-panel figure overlaps exceeded the forensic verification thresholds.</div>'
        if not cards_html
        else ""
    )
    cm_section = (
        f'<section><h2>Experimental Intra-Panel Copy-Move Findings ({len(cm_html)})</h2>{"".join(cm_html)}</section>'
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
  .diff-hint {{ font-size: 0.82rem; color: var(--muted); margin: 0 0 8px; }}
  .empty-box {{ background: var(--surface); border: 1px dashed var(--border); border-radius: 12px; padding: 36px; text-align: center; color: var(--muted); }}
  h2 {{ font-size: 1.2rem; margin: 28px 0 14px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <div>
      <h1>&#128269; FigSleuth Forensic Screening Report</h1>
      <div class="sub">v{html.escape(report.tool_version)} &middot; Generated {html.escape(report.created_at_utc)} &middot; Offline Zero-Upload Mode</div>
    </div>
    <div class="actions">
      <button class="btn" onclick="downloadJson()">Download JSON</button>
      <button class="btn" onclick="downloadCsv()">Download CSV</button>
    </div>
  </div>

  <div class="disclaimer"><strong>Research Integrity Notice:</strong> {html.escape(report.disclaimer)}</div>

  <section class="stats-grid">
    <div class="stat"><div class="k">Files Scanned</div><div class="v">{s["files_scanned"]}</div></div>
    <div class="stat"><div class="k">Panels Segmented</div><div class="v">{s["panels_segmented"]}</div></div>
    <div class="stat"><div class="k">Bio Panels Screened</div><div class="v v-cyan">{s["panels_screened"]}</div></div>
    <div class="stat"><div class="k">Charts Filtered</div><div class="v">{s["panels_skipped_charts"]}</div></div>
    <div class="stat stat-tier1"><div class="k">Tier 1 Anomalies</div><div class="v v-red">{tier1_count}</div><div class="sub-k">HIGH: {tier1_high_count}</div></div>
    <div class="stat stat-tier2"><div class="k">Tier 2 Same-Field</div><div class="v v-amber">{tier2_count}</div><div class="sub-k">Verify Caption</div></div>
    <div class="stat"><div class="k">Total Runtime</div><div class="v">{s["timing_ms"]["total"]:.0f} ms</div></div>
  </section>

  <div class="filters">
    <button class="filter-btn active" onclick="filterCards('all', this)">All ({len(report.matches)})</button>
    <button class="filter-btn filter-tier1" onclick="filterCards('tier1_anomaly', this)">Tier 1 Anomalies ({tier1_count})</button>
    <button class="filter-btn filter-tier2" onclick="filterCards('tier2_same_field_review', this)">Tier 2 Same-Field Review ({tier2_count})</button>
    <button class="filter-btn" onclick="filterCards('high', this)">High ({s["high_severity_matches"]})</button>
    <button class="filter-btn" onclick="filterCards('medium', this)">Medium ({s["medium_severity_matches"]})</button>
    <button class="filter-btn" onclick="filterCards('cross-paper', this)">Cross-Paper ({s["cross_paper_matches"]})</button>
  </div>

  <main id="findings-list">
    {"".join(cards_html)}
    {empty_notice}
  </main>

  {cm_section}
</div>

<script>
const REPORT_DATA = {report_json_escaped};
const BLINK_TIMERS = {{}};
const COMPARE_MODES = {{}};

function stopBlink(fid) {{
  if (BLINK_TIMERS[fid]) {{
    clearInterval(BLINK_TIMERS[fid]);
    delete BLINK_TIMERS[fid];
  }}
  const btn = document.getElementById(fid + '-blink-btn');
  if (btn) {{
    btn.classList.remove('blinking');
    btn.innerHTML = '&#9654; Auto-Blink';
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
    hud.textContent = 'CURTAIN WIPE: Left = Panel A | Right = Warped B (' + v + '%)';
  }} else {{
    ov.style.clipPath = 'none';
    ov.style.opacity = (v / 100).toFixed(2);
    if (v <= 2) {{
      stage.dataset.layer = 'a';
      hud.className = 'blink-hud hud-a';
      hud.innerHTML = '&#9679; PANEL A (Original)';
    }} else if (v >= 98) {{
      stage.dataset.layer = 'b';
      hud.className = 'blink-hud hud-b';
      hud.innerHTML = '&#9679; WARPED PANEL B (Aligned)';
    }} else {{
      stage.dataset.layer = 'blend';
      hud.className = 'blink-hud hud-blend';
      hud.innerHTML = '&#9680; BLEND: ' + (100 - v) + '% Panel A / ' + v + '% Warped B';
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
  btn.innerHTML = '&#9724; Stop Blink';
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
