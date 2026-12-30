"""End-to-end PDF pipeline, HTML Blink Comparator report, CSV export, and CLI tests."""

from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from synthetic_suite import (  # noqa: E402
    apply_attack,
    build_synthetic_pdf,
    compose_figure_grid,
    generate_bar_chart_panel,
    generate_microscopy_panel,
    generate_western_blot_panel,
)

from figsleuth.cli import main as cli_main  # noqa: E402
from figsleuth.models import AuditConfig, Severity  # noqa: E402
from figsleuth.pipeline import audit_paths  # noqa: E402
from figsleuth.report import export_csv_report, export_html_report  # noqa: E402


def test_end_to_end_pdf_scan_and_reports(tmp_path: Path):
    base = generate_microscopy_panel(901, style="fluorescence")
    flipped = apply_attack(base, "flip_horizontal")

    fig1 = compose_figure_grid([base, generate_bar_chart_panel(902)], cols=2)
    fig2 = compose_figure_grid([generate_microscopy_panel(903, style="fluorescence"), flipped], cols=2)
    fig3 = compose_figure_grid([generate_microscopy_panel(904, style="histology"), generate_bar_chart_panel(905)], cols=2)

    pdf = build_synthetic_pdf(tmp_path / "sample_paper.pdf", [[fig1], [fig2], [fig3]], add_repeated_logo=True)

    report, panel_map = audit_paths([pdf], AuditConfig())
    assert report.summary["files_scanned"] == 1
    assert report.summary["panels_skipped_charts"] >= 2
    assert len(report.matches) == 1
    assert report.matches[0].flipped_horizontal is True

    html_file = export_html_report(report, panel_map, tmp_path / "out.html")
    csv_file = export_csv_report(report, tmp_path / "out.csv")
    html_text = html_file.read_text(encoding="utf-8")
    assert "Auto-Blink" in html_text
    assert "Horizontally Flipped" in html_text
    assert csv_file.exists() and "M-001" in csv_file.read_text(encoding="utf-8-sig")


def test_cli_scan_and_fail_on_high_exit_code(tmp_path: Path):
    base = generate_microscopy_panel(950, style="histology")
    rot = apply_attack(base, "rot_90")
    pdf = build_synthetic_pdf(
        tmp_path / "cli_paper.pdf",
        [[compose_figure_grid([base, rot], cols=2)]],
        add_repeated_logo=False,
    )
    json_out = tmp_path / "report.json"
    html_out = tmp_path / "report.html"

    rc = cli_main(["scan", str(pdf), "-o", str(html_out), "--json", str(json_out), "--fail-on-high"])
    assert rc == 2
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["summary"]["high_severity_matches"] == 1
    assert data["summary"]["tier1_high_matches"] == 1
    assert data["summary"]["tier1_anomaly_matches"] == 1
    assert data["summary"]["tier2_same_field_matches"] == 0
    assert html_out.exists()


def test_cli_fail_on_high_skips_tier2_and_tier1_only_filters(tmp_path: Path):
    """Same-figure unrotated 1:1 overlap is Tier 2 and must not break --fail-on-high CI."""
    base = generate_microscopy_panel(960, style="histology")
    pdf = build_synthetic_pdf(
        tmp_path / "same_field_tier2.pdf",
        [[compose_figure_grid([base, base.copy()], cols=2)]],
        add_repeated_logo=False,
    )
    json_all = tmp_path / "all.json"
    json_t1 = tmp_path / "t1.json"

    rc = cli_main(
        ["scan", str(pdf), "-o", "none", "--json", str(json_all), "--fail-on-high", "--no-wb-dense"]
    )
    assert rc == 0
    data_all = json.loads(json_all.read_text(encoding="utf-8"))
    assert data_all["summary"]["total_matches"] == 1
    assert data_all["summary"]["tier1_anomaly_matches"] == 0
    assert data_all["summary"]["tier1_high_matches"] == 0
    assert data_all["summary"]["tier2_same_field_matches"] == 1

    rc_t1 = cli_main(["scan", str(pdf), "-o", "none", "--json", str(json_t1), "--tier1-only"])
    assert rc_t1 == 0
    data_t1 = json.loads(json_t1.read_text(encoding="utf-8"))
    assert data_t1["summary"]["total_matches"] == 0
    assert data_t1["summary"]["tier2_same_field_matches"] == 0


def test_html_report_v03_triage_cards_csv_and_js_syntax(tmp_path: Path):
    """Verify v0.3 Tier-1/Tier-2 cards, labels, caption excerpt, CSV columns, and valid JS."""
    base = generate_microscopy_panel(970, style="histology")
    rot = apply_attack(base, "rot_90")
    fig1 = compose_figure_grid([base, rot], cols=2)
    fig2 = compose_figure_grid([base.copy(), base.copy()], cols=2)
    pdf = build_synthetic_pdf(tmp_path / "v03_report_test.pdf", [[fig1], [fig2]], add_repeated_logo=False)

    report, panel_map = audit_paths([pdf], AuditConfig(min_severity=Severity.MEDIUM))
    assert len(report.matches) >= 2

    # Populate v0.3 metadata fields to verify rendering of both tiers, WB Dense pill, labels & caption
    m_t1 = report.matches[0]
    m_t1.alert_tier = "tier1_anomaly"
    m_t1.detection_method = "wb_dense_ncc"
    m_t1.labels_a = ["H1", "Lane 1-4"]
    m_t1.labels_b = ["Tubulin", "Loading"]
    m_t1.caption_excerpt = "Fig. 9A. Western blot analysis of H1 and Tubulin expression."

    m_t2 = report.matches[1]
    m_t2.alert_tier = "tier2_same_field_review"
    m_t2.detection_method = "rootsift_affine"
    m_t2.context_hint = "colocalization"
    m_t2.context_note = "Caption mentions colocalization of Phalloidin and IntAct-Actin."
    m_t2.labels_a = ["Phalloidin"]
    m_t2.labels_b = ["IntAct-Actin"]
    m_t2.caption_excerpt = "Fig. 2. Colocalization of Phalloidin and IntAct-Actin in fixed cells."

    report.summary["tier1_anomaly_matches"] = sum(
        1 for m in report.matches if m.alert_tier == "tier1_anomaly"
    )
    report.summary["tier2_same_field_matches"] = sum(
        1 for m in report.matches if m.alert_tier == "tier2_same_field_review"
    )

    html_file = export_html_report(report, panel_map, tmp_path / "v03.html")
    csv_file = export_csv_report(report, tmp_path / "v03.csv")

    html_text = html_file.read_text(encoding="utf-8")
    assert "Tier 1 Anomalies" in html_text
    assert "Tier 2 Same-Field Review" in html_text
    assert "WB Dense NCC" in html_text
    assert "RootSIFT Affine" in html_text
    assert "Context: Colocalization" in html_text
    assert "Phalloidin" in html_text and "IntAct-Actin" in html_text
    assert "Figure Caption Excerpt" in html_text
    assert "Western blot analysis of H1 and Tubulin" in html_text

    # Verify CSV columns include alert_tier, detection_method, context_hint
    with csv_file.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(report.matches)
    assert {"alert_tier", "detection_method", "context_hint"}.issubset(rows[0].keys())
    assert rows[0]["alert_tier"] == "tier1_anomaly"
    assert rows[0]["detection_method"] == "wb_dense_ncc"
    assert rows[1]["alert_tier"] == "tier2_same_field_review"
    assert rows[1]["context_hint"] == "colocalization"

    # Verify embedded inline JavaScript parses cleanly via node --check
    script_match = re.search(r"<script>(.*)</script>", html_text, flags=re.DOTALL)
    assert script_match is not None
    node_bin = shutil.which("node")
    if node_bin:
        js_file = tmp_path / "check_report.js"
        js_file.write_text(script_match.group(1), encoding="utf-8")
        proc = subprocess.run([node_bin, "--check", str(js_file)], capture_output=True, text=True)
        assert proc.returncode == 0, f"Invalid report JS: {proc.stderr}"


def test_pipeline_attaches_pdf_caption_and_panel_labels(tmp_path: Path):
    """End-to-end PDF scan attaches caption excerpt, panel labels, and deterministic context hint."""
    import io

    import pymupdf
    from PIL import Image

    def _build_captioned_pdf(out_pdf: Path, panel_a, panel_b, caption: str) -> Path:
        fig = compose_figure_grid([panel_a, panel_b], cols=2, gutter=24)
        buf = io.BytesIO()
        Image.fromarray(fig).save(buf, format="PNG")
        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)
        fh, fw = fig.shape[:2]
        draw_w = 450.0
        draw_h = draw_w * (fh / float(fw))
        # Place panel header labels directly above the left and right panels
        page.insert_text((140, 122), "Phalloidin", fontsize=11)
        page.insert_text((365, 122), "IntAct-Actin", fontsize=11)
        page.insert_image(
            pymupdf.Rect(70.0, 130.0, 70.0 + draw_w, 130.0 + draw_h), stream=buf.getvalue()
        )
        cap_y0 = 130.0 + draw_h + 12.0
        page.insert_textbox(pymupdf.Rect(70.0, cap_y0, 520.0, cap_y0 + 90.0), caption, fontsize=10)
        doc.save(str(out_pdf))
        doc.close()
        return out_pdf

    base = generate_microscopy_panel(980, style="histology")
    caption = "Fig. 1. Colocalization of Phalloidin and IntAct-Actin in fixed cells."

    # 1) Unrotated same-figure identical field -> Tier 2 + colocalization hint
    coloc_pdf = _build_captioned_pdf(tmp_path / "coloc.pdf", base, base.copy(), caption)
    rep_coloc, _ = audit_paths([coloc_pdf], AuditConfig())
    assert len(rep_coloc.matches) == 1
    m_coloc = rep_coloc.matches[0]
    assert m_coloc.alert_tier == "tier2_same_field_review"
    assert m_coloc.context_hint == "colocalization"
    assert m_coloc.caption_excerpt and "Colocalization" in m_coloc.caption_excerpt
    all_labels = set(m_coloc.labels_a + m_coloc.labels_b)
    assert "Phalloidin" in all_labels and "IntAct-Actin" in all_labels

    # 2) Rotated 90 deg same figure -> Tier 1, NO benign context_hint, caption/labels still attached
    rot_pdf = _build_captioned_pdf(
        tmp_path / "rot_same_fig.pdf", base, apply_attack(base, "rot_90"), caption
    )
    rep_rot, _ = audit_paths([rot_pdf], AuditConfig())
    assert len(rep_rot.matches) == 1
    m_rot = rep_rot.matches[0]
    assert m_rot.alert_tier == "tier1_anomaly"
    assert m_rot.context_hint is None
    assert m_rot.caption_excerpt and "Colocalization" in m_rot.caption_excerpt

    # 3) Partial crop (unrotated, same figure) under timelapse/colocalization caption ->
    #    Tier 1 anomaly must NEVER receive benign timelapse/colocalization context_hint
    tl_caption = "Fig. 2. Wound-healing assay time-lapse migration of SALL4A and SALL4B cells."
    crop_pdf = _build_captioned_pdf(
        tmp_path / "crop_same_fig.pdf", base, apply_attack(base, "crop_55pct"), tl_caption
    )
    rep_crop, _ = audit_paths([crop_pdf], AuditConfig())
    assert len(rep_crop.matches) == 1
    m_crop = rep_crop.matches[0]
    assert m_crop.alert_tier == "tier1_anomaly"
    assert m_crop.context_hint is None
    assert m_crop.context_note is None
    assert m_crop.caption_excerpt and "Wound-healing" in m_crop.caption_excerpt


def test_pipeline_wb_dense_integration_and_disable_flag(tmp_path: Path):
    """End-to-end pipeline catches WB duplication via WB Dense NCC as Tier 1 when RootSIFT misses."""
    from unittest.mock import patch

    wb = generate_western_blot_panel(701, h=110, w=480)
    wb_flip = apply_attack(wb, "flip_horizontal")
    fig = compose_figure_grid([wb, wb_flip], cols=1, gutter=26)
    pdf = build_synthetic_pdf(tmp_path / "wb_dense_e2e.pdf", [[fig]], add_repeated_logo=False)

    # Simulate a smooth low-texture blot missed by RootSIFT so pipeline falls through to real WB Dense NCC
    with patch("figsleuth.pipeline.find_cross_panel_matches", side_effect=lambda *a, **k: []):
        rep_on, panel_map = audit_paths([pdf], AuditConfig(enable_wb_dense=True))
        rep_off, _ = audit_paths([pdf], AuditConfig(enable_wb_dense=False))

    assert len(rep_on.matches) >= 1
    assert rep_on.summary["tier1_anomaly_matches"] >= 1
    assert rep_on.summary["wb_dense_matches"] >= 1
    wb_hit = next(m for m in rep_on.matches if m.detection_method == "wb_dense_ncc")
    assert wb_hit.alert_tier == "tier1_anomaly"
    assert wb_hit.warped_zncc >= 0.85

    # HTML report renders WB Dense NCC finding cleanly with valid JS
    html_file = export_html_report(rep_on, panel_map, tmp_path / "wb_report.html")
    html_text = html_file.read_text(encoding="utf-8")
    assert "WB Dense NCC" in html_text
    assert "Tier 1 &middot; Anomaly" in html_text
    script_match = re.search(r"<script>(.*)</script>", html_text, flags=re.DOTALL)
    assert script_match is not None
    node_bin = shutil.which("node")
    if node_bin:
        js_file = tmp_path / "check_wb_report.js"
        js_file.write_text(script_match.group(1), encoding="utf-8")
        proc = subprocess.run([node_bin, "--check", str(js_file)], capture_output=True, text=True)
        assert proc.returncode == 0, f"Invalid WB report JS: {proc.stderr}"

    # Disabling WB dense skips WB dense matching cleanly
    assert rep_off.summary["wb_dense_matches"] == 0
    assert rep_off.summary["total_matches"] == 0


def test_html_report_original_pdf_location_and_standalone_fallback(tmp_path: Path):
    """Verify PDF page coordinates, SVG page highlights (same-page & cross-page), and PNG fallback."""
    from PIL import Image

    base = generate_microscopy_panel(991, style="fluorescence")
    rot = apply_attack(base, "rot_90")
    flip = apply_attack(base, "flip_horizontal")
    fig_p1 = compose_figure_grid([base, rot], cols=2)
    fig_p2 = compose_figure_grid([generate_microscopy_panel(992, style="histology"), flip], cols=2)
    pdf = build_synthetic_pdf(
        tmp_path / "locate_test.pdf",
        [[fig_p1], [fig_p2]],
        add_repeated_logo=False,
    )

    rep, panel_map = audit_paths([pdf], AuditConfig())
    assert len(rep.matches) >= 2
    assert all(p.bbox_on_page is not None for p in panel_map.values())
    assert all(p["bbox_on_page"] is not None for p in rep.panels)

    html_file = export_html_report(rep, panel_map, tmp_path / "locate_report.html")
    html_text = html_file.read_text(encoding="utf-8")
    assert "Original PDF Page" in html_text
    assert "Locate in Original PDF" in html_text
    assert "Open PDF p.1" in html_text
    assert "Open PDF p.2" in html_text
    assert "openPdfLightboxByFinding" in html_text
    assert "toggleLightboxOverlays()" in html_text
    assert "copyLightboxPdfPath()" in html_text
    assert "exportLightboxPng()" in html_text
    assert "locate_test.pdf" in html_text
    assert "pdf-overlay-svg" in html_text
    assert "pdf-lightbox" in html_text
    assert "pdf-single-wrap" in html_text  # same-page match (p.1 <-> p.1)
    assert "pdf-dual-grid" in html_text    # cross-page match (p.1 <-> p.2)
    assert "How to Read This Report" in html_text
    assert 'const PDF_PAGES = {"pdf_1":' in html_text

    # Standalone raster images must gracefully omit PDF page preview without error
    img_a = tmp_path / "standalone_a.png"
    img_b = tmp_path / "standalone_b.png"
    Image.fromarray(base).save(img_a)
    Image.fromarray(rot).save(img_b)
    rep_img, map_img = audit_paths([img_a, img_b], AuditConfig())
    assert len(rep_img.matches) == 1
    assert all(p.bbox_on_page is None for p in map_img.values())
    html_img = export_html_report(rep_img, map_img, tmp_path / "standalone_report.html").read_text(
        encoding="utf-8"
    )
    assert "const PDF_PAGES = {};" in html_img
    assert 'class="ctrl-btn locate-btn"' not in html_img
    assert '<button class="tab-btn" data-tab="pdf"' not in html_img
    assert '<svg class="pdf-overlay-svg"' not in html_img


def test_html_report_bilingual_i18n_and_rich_tooltips(tmp_path: Path):
    """Verify EN/ZH bilingual toggle, complete I18N/TIPS parity, and rich metric tooltips."""
    base = generate_microscopy_panel(995, style="histology")
    rot = apply_attack(base, "rot_90")
    pdf = build_synthetic_pdf(
        tmp_path / "ux_bilingual.pdf",
        [[compose_figure_grid([base, rot], cols=2)]],
        add_repeated_logo=False,
    )
    rep, panel_map = audit_paths([pdf], AuditConfig())
    html_file = export_html_report(rep, panel_map, tmp_path / "ux_report.html")
    html_text = html_file.read_text(encoding="utf-8")

    # Verify UI elements for bilingual toggle, 30s guide, and floating tooltip
    assert 'id="lang-toggle-btn"' in html_text
    assert 'id="fs-tooltip"' in html_text
    assert "toggleLanguage()" in html_text
    assert "30 秒看懂本报告" in html_text
    assert "How to Read This Report" in html_text

    # Every data-i18n / data-i18n-html / data-tip referenced in HTML must exist in both EN and ZH
    i18n_keys = set(re.findall(r'data-i18n(?:-html)?="([^"]+)"', html_text))
    tip_keys = set(re.findall(r'data-tip="([^"]+)"', html_text))
    assert len(i18n_keys) >= 25
    assert {"inliers", "zncc", "grad_ncc", "ssim", "overlap", "scale", "rot", "tier1", "tier2"}.issubset(
        tip_keys
    )

    script_match = re.search(r"<script>(.*)</script>", html_text, flags=re.DOTALL)
    assert script_match is not None
    node_bin = shutil.which("node")
    if node_bin:
        check_js = tmp_path / "check_i18n.js"
        verify_snippet = (
            script_match.group(1)
            + "\n"
            + f"""
const usedI18n = {json.dumps(sorted(i18n_keys))};
const usedTips = {json.dumps(sorted(tip_keys))};
const enKeys = new Set(Object.keys(I18N.en));
const zhKeys = new Set(Object.keys(I18N.zh));
for (const k of enKeys) {{ if (!zhKeys.has(k)) throw new Error('Missing zh I18N key: ' + k); }}
for (const k of zhKeys) {{ if (!enKeys.has(k)) throw new Error('Missing en I18N key: ' + k); }}
for (const k of usedI18n) {{
  if (!enKeys.has(k) || !zhKeys.has(k)) throw new Error('Unused/missing DOM i18n key: ' + k);
}}
const enTips = new Set(Object.keys(TIPS.en));
const zhTips = new Set(Object.keys(TIPS.zh));
for (const k of enTips) {{ if (!zhTips.has(k)) throw new Error('Missing zh TIPS key: ' + k); }}
for (const k of zhTips) {{ if (!enTips.has(k)) throw new Error('Missing en TIPS key: ' + k); }}
for (const k of usedTips) {{
  if (!enTips.has(k) || !zhTips.has(k)) throw new Error('Missing DOM tip key: ' + k);
}}
console.log('I18N_AND_TIPS_OK', enKeys.size, enTips.size);
"""
        )
        # Stub minimal document global so DOMContentLoaded listener registration succeeds in Node
        stub = (
            "const document = { addEventListener() {}, documentElement: { lang: 'en' } };\n"
            "const window = { addEventListener() {}, innerWidth: 1280 };\n"
        )
        check_js.write_text(stub + verify_snippet, encoding="utf-8")
        proc = subprocess.run([node_bin, str(check_js)], capture_output=True, text=True)
        assert proc.returncode == 0, f"I18N/TIPS verification failed: {proc.stderr}\n{proc.stdout}"
        assert "I18N_AND_TIPS_OK" in proc.stdout
