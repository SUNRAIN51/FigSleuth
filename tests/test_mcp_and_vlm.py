"""Tests for zero-dependency MCP JSON-RPC protocol, PDF context extraction, and VLM critic."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pymupdf
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from synthetic_suite import (  # noqa: E402
    apply_attack,
    build_synthetic_pdf,
    compose_figure_grid,
    generate_microscopy_panel,
)

from figsleuth.context import (  # noqa: E402
    attach_panel_context,
    extract_pdf_page_contexts,
    infer_pair_context_hint,
)
from figsleuth.ingest import ingest_paths  # noqa: E402
from figsleuth.mcp_server import handle_jsonrpc_message  # noqa: E402
from figsleuth.models import AuditConfig, MatchFinding, Panel, Severity  # noqa: E402
from figsleuth.pipeline import audit_paths  # noqa: E402
from figsleuth.segment import segment_image_into_panels  # noqa: E402
from figsleuth.vlm_critic import _parse_verdict_json, critique_matches_with_vlm  # noqa: E402


def _make_dummy_match(
    panel_a: Panel,
    panel_b: Panel,
    *,
    severity: Severity = Severity.HIGH,
    rotation_deg: float = 0.0,
    flipped_horizontal: bool = False,
    cross_paper: bool = False,
) -> MatchFinding:
    return MatchFinding(
        finding_id="F001",
        panel_a_id=panel_a.panel_id,
        panel_b_id=panel_b.panel_id,
        source_a=panel_a.source_name,
        source_b=panel_b.source_name,
        page_a=panel_a.page_num,
        page_b=panel_b.page_num,
        cross_paper=cross_paper,
        severity=severity,
        score=0.92,
        transform_label="exact / translation" if rotation_deg == 0.0 and not flipped_horizontal else "rot/flip",
        flipped_horizontal=flipped_horizontal,
        rotation_deg=rotation_deg,
        scale_x=1.0,
        scale_y=1.0,
        inliers=85,
        total_matches=120,
        inlier_ratio=0.71,
        spatial_spread_a=0.45,
        spatial_spread_b=0.44,
        overlap_ratio=0.96,
        warped_zncc=0.91,
        warped_grad_ncc=0.84,
        warped_ssim=0.89,
        affine_matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        roi_polygon_a=[[10.0, 10.0], [180.0, 10.0], [180.0, 180.0], [10.0, 180.0]],
        roi_polygon_b=[[10.0, 10.0], [180.0, 10.0], [180.0, 180.0], [10.0, 180.0]],
    )


def test_mcp_initialize_list_and_scan_paper(tmp_path: Path):
    init_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "figsleuth"

    list_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    tool_names = [t["name"] for t in list_resp["result"]["tools"]]
    assert "scan_paper" in tool_names
    assert "scan_folder" in tool_names

    base = generate_microscopy_panel(777, style="fluorescence")
    pdf = build_synthetic_pdf(
        tmp_path / "mcp_test.pdf",
        [[compose_figure_grid([base, apply_attack(base, "rot_180")], cols=2)]],
        add_repeated_logo=False,
    )
    call_resp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "scan_paper",
                "arguments": {
                    "path": str(pdf),
                    "html_report_path": str(tmp_path / "mcp_report.html"),
                },
            },
        }
    )
    payload = json.loads(call_resp["result"]["content"][0]["text"])
    assert payload["summary"]["total_matches"] == 1
    assert (tmp_path / "mcp_report.html").exists()


def test_extract_and_attach_context_on_synthetic_pdf_and_standalone_image(tmp_path: Path):
    p1 = generate_microscopy_panel(101, h=260, w=280, style="fluorescence")
    p2 = generate_microscopy_panel(102, h=260, w=280, style="fluorescence")
    fig = compose_figure_grid([p1, p2], cols=2, gutter=24)

    buf = io.BytesIO()
    Image.fromarray(fig).save(buf, format="PNG")
    fig_bytes = buf.getvalue()

    pdf_path = tmp_path / "synthetic_context.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    # Place 2-panel composite figure at exact aspect ratio starting at (70, 130)
    fh, fw = fig.shape[:2]
    draw_w = 450.0
    draw_h = draw_w * (fh / float(fw))
    page.insert_image(pymupdf.Rect(70.0, 130.0, 70.0 + draw_w, 130.0 + draw_h), stream=fig_bytes)
    # Distinct panel headers right above Panel 1 (left half) and Panel 2 (right half)
    page.insert_text((140, 122), "Phalloidin", fontsize=10)
    page.insert_text((365, 122), "IntAct-Actin", fontsize=10)
    # Left-side row label directly beside Panel 1
    page.insert_text((36, 130.0 + draw_h * 0.5), "Control", fontsize=10)
    # Figure caption directly below the image (within 28pt vertically -> must NOT leak into nearby_labels)
    cap_y0 = 130.0 + draw_h + 10.0
    page.insert_textbox(
        pymupdf.Rect(70.0, cap_y0, 520.0, cap_y0 + 90.0),
        "Fig. 1. Colocalization of F-actin (magenta) and IntAct-Actin (green) in HT1080 cells. "
        "Representative widefield immunofluorescence images stained with Phalloidin and anti-ALFA nanobody.",
        fontsize=9,
    )
    doc.save(str(pdf_path))
    doc.close()

    # Also test a standalone PNG image input (should safely produce empty caption & nearby_labels)
    png_path = tmp_path / "standalone.png"
    Image.fromarray(p1).save(png_path)

    cfg = AuditConfig()
    files, extracted_images = ingest_paths([pdf_path, png_path], cfg)
    panels: list[Panel] = []
    for img in extracted_images:
        panels.extend(segment_image_into_panels(img, cfg))

    page_contexts = extract_pdf_page_contexts(files)
    key = (str(pdf_path.resolve()), 1)
    assert key in page_contexts
    assert len(page_contexts[key]["captions"]) == 1
    assert "Colocalization of F-actin" in page_contexts[key]["captions"][0]
    assert len(page_contexts[key]["blocks"]) >= 2

    panel_contexts = attach_panel_context(panels, extracted_images, page_contexts)
    pdf_panels = sorted(
        [p for p in panels if p.source_name == pdf_path.name],
        key=lambda p: p.bbox_in_image[0],
    )
    png_panels = [p for p in panels if p.source_name == png_path.name]
    assert len(pdf_panels) == 2
    assert len(png_panels) == 1

    ctx_left = panel_contexts[pdf_panels[0].panel_id]
    ctx_right = panel_contexts[pdf_panels[1].panel_id]
    ctx_png = panel_contexts[png_panels[0].panel_id]

    assert "Colocalization of F-actin" in ctx_left["caption"]
    assert ctx_left["caption"] == ctx_right["caption"]
    assert "Phalloidin" in ctx_left["nearby_labels"]
    assert "Control" in ctx_left["nearby_labels"]
    assert "IntAct-Actin" not in ctx_left["nearby_labels"]
    assert "IntAct-Actin" in ctx_right["nearby_labels"]
    assert "Phalloidin" not in ctx_right["nearby_labels"]
    # Caption paragraph must never pollute nearby_labels
    assert all("Fig. 1" not in lbl for lbl in ctx_left["nearby_labels"] + ctx_right["nearby_labels"])

    # Standalone image safely yields empty context
    assert ctx_png == {"caption": "", "nearby_labels": []}

    # Pair hint catches colocalization cleanly on same-figure unrotated pair
    hint = infer_pair_context_hint(ctx_left, ctx_right, same_figure=True, is_rotated_or_flipped=False)
    assert hint["hint_type"] == "colocalization"
    assert "Phalloidin" in hint["reason"] or "colocalization" in hint["reason"].lower()
    assert "Colocalization of F-actin" in hint["caption_excerpt"]


def test_real_pmc_pdf_caption_extraction_and_hints():
    pmc_coloc = ROOT / "benchmarks" / "pmc_downloads" / "clean_control_PMC10957077.pdf"
    if not pmc_coloc.exists():
        pytest.skip("Real PMC benchmark PDFs not downloaded in this environment.")

    cfg = AuditConfig()
    files, imgs = ingest_paths([pmc_coloc], cfg)
    panels: list[Panel] = []
    for img in imgs:
        panels.extend(segment_image_into_panels(img, cfg))

    page_contexts = extract_pdf_page_contexts(files)
    panel_contexts = attach_panel_context(panels, imgs, page_contexts)

    # Check page-level caption extraction on PMC10957077 (Fig 1 p3, Fig 2 p6, Fig 4 p9, Fig 5 p11)
    by_page: dict[int, list[Panel]] = {}
    for p in panels:
        by_page.setdefault(p.page_num, []).append(p)

    assert 3 in by_page and 6 in by_page and 9 in by_page and 11 in by_page
    ctx_p3 = panel_contexts[by_page[3][0].panel_id]
    ctx_p7 = panel_contexts[by_page[7][0].panel_id]
    ctx_p9 = panel_contexts[by_page[9][0].panel_id]
    ctx_p11 = panel_contexts[by_page[11][0].panel_id]

    assert ctx_p3["caption"].startswith("Fig 1.")
    assert "Colocalization" in ctx_p3["caption"]
    assert ctx_p9["caption"].startswith("Fig 4.")
    assert "time point 0, 25, and 50 s" in ctx_p9["caption"]
    assert ctx_p11["caption"].startswith("Fig 5.")

    hint_p3 = infer_pair_context_hint(ctx_p3, ctx_p3, same_figure=True, is_rotated_or_flipped=False)
    hint_p7 = infer_pair_context_hint(ctx_p7, ctx_p7, same_figure=True, is_rotated_or_flipped=False)
    hint_p9 = infer_pair_context_hint(ctx_p9, ctx_p9, same_figure=True, is_rotated_or_flipped=False)
    hint_p11 = infer_pair_context_hint(ctx_p11, ctx_p11, same_figure=True, is_rotated_or_flipped=False)

    assert hint_p3["hint_type"] == "colocalization"
    assert hint_p7["hint_type"] is None  # Fig 3 is co-IP Western blots
    assert hint_p9["hint_type"] == "timelapse"
    assert hint_p11["hint_type"] == "colocalization"

    # Also validate spatial transcriptomics paper PMC12539703 if present
    pmc_spatial = ROOT / "benchmarks" / "pmc_downloads" / "clean_control_PMC12539703.pdf"
    if pmc_spatial.exists():
        s_files, s_imgs = ingest_paths([pmc_spatial], cfg)
        s_panels: list[Panel] = []
        for img in s_imgs:
            s_panels.extend(segment_image_into_panels(img, cfg))
        s_page_ctx = extract_pdf_page_contexts(s_files)
        s_panel_ctx = attach_panel_context(s_panels, s_imgs, s_page_ctx)
        p11_panels = [p for p in s_panels if p.page_num == 11]
        assert p11_panels
        ctx_sp = s_panel_ctx[p11_panels[0].panel_id]
        assert ctx_sp["caption"].startswith("Fig 3.")
        assert "Visium" in ctx_sp["caption"]
        hint_sp = infer_pair_context_hint(ctx_sp, ctx_sp, same_figure=True, is_rotated_or_flipped=False)
        assert hint_sp["hint_type"] == "spatial_multigene"


def test_infer_pair_context_hint_cues_and_guardrails():
    # 1) Colocalization via labels
    coloc = infer_pair_context_hint(
        {"caption": "Fig 1. Actin cytoskeleton imaging.", "nearby_labels": ["Phalloidin"]},
        {"caption": "Fig 1. Actin cytoskeleton imaging.", "nearby_labels": ["IntAct"]},
        same_figure=True,
        is_rotated_or_flipped=False,
    )
    assert coloc["hint_type"] == "colocalization"

    # 2) Timelapse via distinct timepoint labels
    tl_lbl = infer_pair_context_hint(
        {"caption": "Fig 2. Live cell imaging.", "nearby_labels": ["0 min"]},
        {"caption": "Fig 2. Live cell imaging.", "nearby_labels": ["15 min"]},
        same_figure=True,
        is_rotated_or_flipped=False,
    )
    assert tl_lbl["hint_type"] == "timelapse"

    # 3) Timelapse via caption alone
    tl_cap = infer_pair_context_hint(
        {"caption": "Fig 4. Representative Airyscan stills at time point 0, 25, and 50 s.", "nearby_labels": []},
        {"caption": "Fig 4. Representative Airyscan stills at time point 0, 25, and 50 s.", "nearby_labels": []},
        same_figure=True,
        is_rotated_or_flipped=False,
    )
    assert tl_cap["hint_type"] == "timelapse"

    # 4) Spatial transcriptomics via Visium/UMAP caption + distinct gene labels
    spatial = infer_pair_context_hint(
        {"caption": "Fig 3. Spatial mapping of marker genes on Visium 10x Genomics brain section.", "nearby_labels": ["GFAP"]},
        {"caption": "Fig 3. Spatial mapping of marker genes on Visium 10x Genomics brain section.", "nearby_labels": ["SALL4A"]},
        same_figure=True,
        is_rotated_or_flipped=False,
    )
    assert spatial["hint_type"] == "spatial_multigene"

    # 5) Multichannel split via channel labels
    mc = infer_pair_context_hint(
        {"caption": "Fig 5. Immunofluorescence microscopy.", "nearby_labels": ["DAPI"]},
        {"caption": "Fig 5. Immunofluorescence microscopy.", "nearby_labels": ["Merge"]},
        same_figure=True,
        is_rotated_or_flipped=False,
    )
    assert mc["hint_type"] == "multichannel"

    # 6) Zoom inset via caption
    zoom = infer_pair_context_hint(
        {"caption": "Fig 1. Left panel: whole cell. Right panel: Zoomed view of apical complex.", "nearby_labels": []},
        {"caption": "Fig 1. Left panel: whole cell. Right panel: Zoomed view of apical complex.", "nearby_labels": []},
        same_figure=True,
        is_rotated_or_flipped=False,
    )
    assert zoom["hint_type"] == "zoom_inset"

    # 7) SAFETY GUARDRAIL: NEVER fire on rotated/flipped matches!
    for ctx_a, ctx_b in [
        ({"caption": "Fig 1. Colocalization analysis of F-actin (magenta) and FLAG (green).", "nearby_labels": ["Phalloidin"]},
         {"caption": "Fig 1. Colocalization analysis of F-actin (magenta) and FLAG (green).", "nearby_labels": ["IntAct"]}),
        ({"caption": "Fig 2. Time-lapse imaging.", "nearby_labels": ["0 min"]},
         {"caption": "Fig 2. Time-lapse imaging.", "nearby_labels": ["5 min"]}),
        ({"caption": "Fig 3. Visium spatial transcriptomics map.", "nearby_labels": ["GFAP"]},
         {"caption": "Fig 3. Visium spatial transcriptomics map.", "nearby_labels": ["SALL4A"]}),
    ]:
        rot_hint = infer_pair_context_hint(ctx_a, ctx_b, same_figure=True, is_rotated_or_flipped=True)
        assert rot_hint["hint_type"] is None
        assert rot_hint["reason"] == ""

        cross_hint = infer_pair_context_hint(ctx_a, ctx_b, same_figure=False, is_rotated_or_flipped=False)
        assert cross_hint["hint_type"] is None
        assert cross_hint["reason"] == ""

    # 8) SAFETY GUARDRAIL: Distinct experimental conditions (Control vs Treated) & plain Western blot must NOT fire!
    ctrl_vs_treated = infer_pair_context_hint(
        {"caption": "Fig 2. Transwell migration assay of HepG2 cells.", "nearby_labels": ["Control"]},
        {"caption": "Fig 2. Transwell migration assay of HepG2 cells.", "nearby_labels": ["Treated"]},
        same_figure=True,
        is_rotated_or_flipped=False,
    )
    assert ctrl_vs_treated["hint_type"] is None

    wb_time = infer_pair_context_hint(
        {"caption": "Fig 3. Western blots of lysates extracted after 0, 24, or 48 h treatment.", "nearby_labels": []},
        {"caption": "Fig 3. Western blots of lysates extracted after 0, 24, or 48 h treatment.", "nearby_labels": []},
        same_figure=True,
        is_rotated_or_flipped=False,
    )
    assert wb_time["hint_type"] is None


def test_vlm_critic_injects_context_and_downgrades_legitimate_colocalization():
    rgb = generate_microscopy_panel(303, h=200, w=200, style="fluorescence")
    pa = Panel("doc::p3_img1#P1", "doc::p3_img1", "doc.pdf", "doc.pdf", 3, 1, (0, 0, 200, 200), 200, 200, "a", rgb=rgb)
    pb = Panel("doc::p3_img1#P2", "doc::p3_img1", "doc.pdf", "doc.pdf", 3, 2, (220, 0, 420, 200), 200, 200, "b", rgb=rgb)
    pc = Panel("doc::p6_img2#P1", "doc::p6_img2", "doc.pdf", "doc.pdf", 6, 1, (0, 0, 200, 200), 200, 200, "c", rgb=rgb)
    panel_map = {pa.panel_id: pa, pb.panel_id: pb, pc.panel_id: pc}
    panel_contexts = {
        pa.panel_id: {
            "caption": "Fig 1. Colocalization analysis of Phalloidin and IntAct-Actin in HT1080 cells.",
            "nearby_labels": ["Phalloidin"],
        },
        pb.panel_id: {
            "caption": "Fig 1. Colocalization analysis of Phalloidin and IntAct-Actin in HT1080 cells.",
            "nearby_labels": ["IntAct-Actin"],
        },
        pc.panel_id: {
            "caption": "Fig 2. Independent experiment on treated cells.",
            "nearby_labels": ["Treated"],
        },
    }
    cfg = AuditConfig(vlm_provider="gemini", vlm_api_key="test-key", min_severity=Severity.MEDIUM)

    # 1) Same-figure unrotated HIGH match -> legitimate_colocalization (0.93) downgrades HIGH -> LOW
    captured_prompts: list[str] = []

    def _fake_coloc(**kwargs) -> str:
        captured_prompts.append(kwargs["user_prompt"])
        return json.dumps(
            {
                "verdict": "legitimate_colocalization",
                "confidence": 0.93,
                "explanation": "Caption and labels confirm Phalloidin vs IntAct-Actin colocalization.",
            }
        )

    m_same = _make_dummy_match(pa, pb, severity=Severity.HIGH, rotation_deg=0.0, flipped_horizontal=False)
    with patch("figsleuth.vlm_critic._call_provider", side_effect=_fake_coloc):
        critique_matches_with_vlm([m_same], panel_map, cfg, panel_contexts=panel_contexts)

    assert len(captured_prompts) == 1
    assert "Colocalization analysis of Phalloidin and IntAct-Actin" in captured_prompts[0]
    assert "Phalloidin" in captured_prompts[0]
    assert "IntAct-Actin" in captured_prompts[0]
    assert m_same.vlm_verdict is not None
    assert m_same.vlm_verdict.verdict == "legitimate_colocalization"
    assert m_same.severity == Severity.LOW

    # 2) Same-figure ROTATED HIGH match -> NEVER downgraded even if VLM claims legitimate_colocalization!
    m_rot = _make_dummy_match(pa, pb, severity=Severity.HIGH, rotation_deg=90.0, flipped_horizontal=False)
    with patch("figsleuth.vlm_critic._call_provider", side_effect=_fake_coloc):
        critique_matches_with_vlm([m_rot], panel_map, cfg, panel_contexts=panel_contexts)
    assert m_rot.severity == Severity.HIGH

    # 3) Cross-figure HIGH match -> NEVER downgraded even if VLM claims legitimate_timelapse_or_spatial!
    m_cross = _make_dummy_match(pa, pc, severity=Severity.HIGH, rotation_deg=0.0, flipped_horizontal=False)
    fake_spatial = json.dumps(
        {
            "verdict": "legitimate_timelapse_or_spatial",
            "confidence": 0.95,
            "explanation": "Claimed spatial map across figures.",
        }
    )
    with patch("figsleuth.vlm_critic._call_provider", return_value=fake_spatial):
        critique_matches_with_vlm([m_cross], panel_map, cfg, panel_contexts=panel_contexts)
    assert m_cross.severity == Severity.HIGH

    # 4) Low-confidence (< 0.75) legitimate verdict retains severity
    m_lowconf = _make_dummy_match(pa, pb, severity=Severity.HIGH, rotation_deg=0.0, flipped_horizontal=False)
    fake_lowconf = json.dumps(
        {
            "verdict": "legitimate_colocalization",
            "confidence": 0.62,
            "explanation": "Uncertain colocalization.",
        }
    )
    with patch("figsleuth.vlm_critic._call_provider", return_value=fake_lowconf):
        critique_matches_with_vlm([m_lowconf], panel_map, cfg, panel_contexts=panel_contexts)
    assert m_lowconf.severity == Severity.HIGH

    # 5) MEDIUM borderline false positive with confidence >= 0.75 downgrades to LOW (also tests panel_contexts=None compat)
    m_med = _make_dummy_match(pa, pc, severity=Severity.MEDIUM, rotation_deg=0.0, flipped_horizontal=False)
    fake_fp = json.dumps(
        {
            "verdict": "likely_false_positive",
            "confidence": 0.78,
            "explanation": "Coincidental background alignment.",
        }
    )
    with patch("figsleuth.vlm_critic._call_provider", return_value=fake_fp):
        critique_matches_with_vlm([m_med], panel_map, cfg)
    assert m_med.severity == Severity.LOW

    # 6) Legacy "likely_reuse" normalizes cleanly to "likely_unexplained_reuse"
    parsed_legacy = _parse_verdict_json(
        json.dumps({"verdict": "likely_reuse", "confidence": 0.88, "explanation": "Reused field."}),
        provider="gemini",
        model="gemini-2.5-flash",
    )
    assert parsed_legacy.verdict == "likely_unexplained_reuse"


def test_mocked_vlm_critic_attaches_verdict_in_pipeline(tmp_path: Path):
    base = generate_microscopy_panel(888, style="fluorescence")
    pdf = build_synthetic_pdf(
        tmp_path / "vlm_test.pdf",
        [[compose_figure_grid([base, apply_attack(base, "flip_vertical")], cols=2)]],
        add_repeated_logo=False,
    )
    fake_json = json.dumps(
        {
            "verdict": "likely_unexplained_reuse",
            "confidence": 0.96,
            "explanation": "Identical cellular constellation vertically mirrored.",
        }
    )
    cfg = AuditConfig(vlm_provider="gemini", vlm_api_key="test-key", min_severity=Severity.MEDIUM)
    with patch("figsleuth.vlm_critic._call_provider", return_value=fake_json):
        report, _ = audit_paths([pdf], cfg)

    assert len(report.matches) == 1
    assert report.matches[0].severity == Severity.HIGH
    assert report.matches[0].vlm_verdict is not None
    assert report.matches[0].vlm_verdict.verdict == "likely_unexplained_reuse"
    assert report.matches[0].vlm_verdict.confidence == 0.96


def test_cross_figure_spatial_multigene_helper_and_zhipu_vlm_tokens():
    from figsleuth.context import is_cross_figure_spatial_multigene_pair

    ok, reason = is_cross_figure_spatial_multigene_pair(
        {"caption": "Fig 3. Spatial mapping of neuronal markers from Visium data."},
        {"caption": "Fig 6. Spatial transcriptomics mapping of ECM remodeling."},
    )
    assert ok is True and "Spatial" in reason

    no_ok, _ = is_cross_figure_spatial_multigene_pair(
        {"caption": "Fig 3. Spatial mapping of neuronal markers from Visium data."},
        {"caption": "Fig 5. Western blot analysis of actin and tubulin."},
    )
    assert no_ok is False

    # Verify token usage propagation from _call_provider tuple return and zhipu default model
    base = generate_microscopy_panel(899, style="histology")
    h, w = base.shape[:2]
    pa = Panel(
        panel_id="p.pdf::p3_img1#P1",
        image_id="p.pdf::p3_img1",
        source_path="p.pdf",
        source_name="p.pdf",
        page_num=3,
        panel_index=1,
        bbox_in_image=(0, 0, w, h),
        width=w,
        height=h,
        sha256="a",
        rgb=base,
    )
    pb = Panel(
        panel_id="p.pdf::p6_img2#P1",
        image_id="p.pdf::p6_img2",
        source_path="p.pdf",
        source_name="p.pdf",
        page_num=6,
        panel_index=1,
        bbox_in_image=(0, 0, w, h),
        width=w,
        height=h,
        sha256="b",
        rgb=base.copy(),
    )
    m = _make_dummy_match(pa, pb, severity=Severity.HIGH, rotation_deg=0.0, flipped_horizontal=False)
    m.overlap_ratio = 0.95
    fake_spatial = json.dumps(
        {
            "verdict": "legitimate_timelapse_or_spatial",
            "confidence": 0.92,
            "explanation": "Same Visium biopsy colored by different genes across figures.",
        }
    )
    cfg = AuditConfig(vlm_provider="zhipu", vlm_api_key="test-key", min_severity=Severity.MEDIUM)
    sp_contexts = {
        pa.panel_id: {"caption": "Fig 3. Spatial mapping of neuronal markers from Visium data.", "nearby_labels": []},
        pb.panel_id: {"caption": "Fig 6. Spatial transcriptomics mapping of ECM remodeling.", "nearby_labels": []},
    }
    with patch("figsleuth.vlm_critic._call_provider", return_value=(fake_spatial, 1120, 48)):
        critique_matches_with_vlm([m], {pa.panel_id: pa, pb.panel_id: pb}, cfg, panel_contexts=sp_contexts)
    assert m.vlm_verdict is not None
    assert m.vlm_verdict.model == "glm-4v-flash"
    assert m.vlm_verdict.prompt_tokens == 1120
    assert m.vlm_verdict.completion_tokens == 48
    assert m.severity == Severity.LOW
