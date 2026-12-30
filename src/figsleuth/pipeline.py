"""End-to-end FigSleuth orchestration pipeline."""

from __future__ import annotations

import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from figsleuth.context import (
    attach_panel_context,
    extract_pdf_page_contexts,
    infer_pair_context_hint,
    is_cross_figure_spatial_multigene_pair,
)
from figsleuth.features import PanelFeatures, extract_panel_features
from figsleuth.ingest import ingest_paths
from figsleuth.matcher import (
    classify_alert_tier,
    detect_intra_panel_copy_move,
    find_cross_panel_matches,
)
from figsleuth.modality import classify_panel_modality
from figsleuth.models import (
    AuditConfig,
    AuditReport,
    CopyMoveFinding,
    ModalityClass,
    Panel,
    Severity,
)
from figsleuth.segment import segment_image_into_panels
from figsleuth.vlm_critic import critique_matches_with_vlm
from figsleuth.wb_matcher import find_wb_dense_matches


def audit_paths(
    paths: list[str | Path],
    config: AuditConfig | None = None,
) -> tuple[AuditReport, dict[str, Panel]]:
    """Run the complete FigSleuth forensic screening pipeline on PDFs, images, or folders.

    Returns both the serializable `AuditReport` and the in-memory `panel_map`
    (needed to render visual overlays and interactive HTML reports without re-decoding).
    """
    from figsleuth import __version__

    cfg = config or AuditConfig()
    t0 = time.perf_counter()
    warnings: list[str] = []

    files, extracted_images = ingest_paths(paths, cfg, warnings=warnings)
    t_ingest = time.perf_counter()

    workers = cfg.max_workers if cfg.max_workers > 0 else min(8, os.cpu_count() or 1)

    def _seg_and_classify(img):
        sub = segment_image_into_panels(img, cfg)
        for panel in sub:
            classify_panel_modality(panel)
        return sub

    panels: list[Panel] = []
    if workers <= 1 or len(extracted_images) < 3:
        for img in extracted_images:
            panels.extend(_seg_and_classify(img))
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for sub_panels in ex.map(_seg_and_classify, extracted_images):
                panels.extend(sub_panels)
    t_segment = time.perf_counter()

    modality_counts = Counter(p.modality.value for p in panels)
    eligible_modalities = (
        {ModalityClass.BIO_PHOTO, ModalityClass.WESTERN_BLOT, ModalityClass.CHART_OR_DIAGRAM}
        if cfg.include_charts
        else {ModalityClass.BIO_PHOTO, ModalityClass.WESTERN_BLOT}
    )

    eligible_panels = [p for p in panels if p.modality in eligible_modalities]
    features: dict[str, PanelFeatures] = {}
    if workers <= 1 or len(eligible_panels) < 4:
        for p in eligible_panels:
            features[p.panel_id] = extract_panel_features(p, cfg)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for p, feat in zip(
                eligible_panels,
                ex.map(lambda pan: extract_panel_features(pan, cfg), eligible_panels),
                strict=True,
            ):
                features[p.panel_id] = feat
    t_features = time.perf_counter()

    matches = list(find_cross_panel_matches(panels, features, cfg))

    if cfg.enable_wb_dense:
        existing_pairs = {(m.panel_a_id, m.panel_b_id) for m in matches}
        wb_matches = find_wb_dense_matches(panels, existing_pairs, cfg)
        for wm in wb_matches:
            wm.detection_method = "wb_dense_ncc"
            wm.alert_tier = "tier1_anomaly"
        matches.extend(wb_matches)

    copy_moves: list[CopyMoveFinding] = []
    if cfg.enable_copy_move:
        for p in panels:
            feat = features.get(p.panel_id)
            if feat is None:
                continue
            cm = detect_intra_panel_copy_move(p, feat, cfg, finding_idx=len(copy_moves) + 1)
            if cm is not None:
                copy_moves.append(cm)
    t_match = time.perf_counter()

    panel_map = {p.panel_id: p for p in panels}

    for m in matches:
        m.alert_tier = classify_alert_tier(
            m,
            panel_map.get(m.panel_a_id),
            panel_map.get(m.panel_b_id),
        )

    # Sort deterministically: Tier 1 first, then severity, score, inliers, panel IDs
    tier_order = {"tier1_anomaly": 1, "tier2_same_field_review": 0}
    sev_order = {Severity.HIGH: 2, Severity.MEDIUM: 1, Severity.LOW: 0}

    def _sort_and_number(items: list) -> None:
        items.sort(
            key=lambda f: (
                tier_order.get(f.alert_tier, 0),
                sev_order[f.severity],
                f.score,
                f.inliers,
                f.panel_a_id,
                f.panel_b_id,
            ),
            reverse=True,
        )
        for idx, item in enumerate(items, start=1):
            item.finding_id = f"M-{idx:03d}"

    _sort_and_number(matches)

    panel_contexts: dict[str, dict] = {}
    if cfg.extract_context and matches:
        pdf_files = [f for f in files if f.suffix.lower() == ".pdf"]
        if pdf_files:
            page_contexts = extract_pdf_page_contexts(pdf_files)
            panel_contexts = attach_panel_context(panels, extracted_images, page_contexts)
            tier_updated = False
            for m in matches:
                pa = panel_map.get(m.panel_a_id)
                pb = panel_map.get(m.panel_b_id)
                ctx_a = panel_contexts.get(m.panel_a_id) or {}
                ctx_b = panel_contexts.get(m.panel_b_id) or {}
                m.labels_a = list(ctx_a.get("nearby_labels") or [])
                m.labels_b = list(ctx_b.get("nearby_labels") or [])
                same_figure = (
                    (not m.cross_paper)
                    and pa is not None
                    and pb is not None
                    and pa.image_id == pb.image_id
                )
                norm_rot = abs(((m.rotation_deg + 180.0) % 360.0) - 180.0)
                is_rot_or_flip = bool(m.flipped_horizontal or norm_rot > 5.0)
                aniso = max(m.scale_x, m.scale_y) / max(min(m.scale_x, m.scale_y), 1e-6)
                hint = infer_pair_context_hint(
                    ctx_a,
                    ctx_b,
                    same_figure=same_figure,
                    is_rotated_or_flipped=is_rot_or_flip,
                )
                m.caption_excerpt = hint.get("caption_excerpt") or None
                hint_type = hint.get("hint_type")
                avg_scale = 0.5 * (m.scale_x + m.scale_y)

                # Same-paper cross-figure full-frame unrotated spatial transcriptomics / UMAP multi-gene maps
                # legitimately display the same tissue section colored by different genes across figures.
                if (
                    m.alert_tier == "tier1_anomaly"
                    and not m.cross_paper
                    and not same_figure
                    and not is_rot_or_flip
                    and m.detection_method != "wb_dense_ncc"
                    and m.overlap_ratio >= 0.82
                    and aniso < 1.18
                ):
                    is_spatial_cf, sp_reason = is_cross_figure_spatial_multigene_pair(ctx_a, ctx_b)
                    if is_spatial_cf:
                        m.alert_tier = "tier2_same_field_review"
                        m.context_hint = "spatial_multigene"
                        m.context_note = sp_reason
                        tier_updated = True
                        continue

                is_magnified_zoom = (
                    hint_type == "zoom_inset"
                    and same_figure
                    and not is_rot_or_flip
                    and (avg_scale <= 0.70 or avg_scale >= 1.45)
                )
                allow_hint = (
                    m.detection_method != "wb_dense_ncc"
                    and bool(hint_type)
                    and (
                        (m.alert_tier == "tier2_same_field_review" and hint_type != "zoom_inset")
                        or is_magnified_zoom
                    )
                )
                if allow_hint:
                    m.context_hint = hint_type
                    m.context_note = hint.get("reason") or None
            if tier_updated:
                _sort_and_number(matches)

    if cfg.tier1_only:
        matches = [m for m in matches if m.alert_tier == "tier1_anomaly"]
        _sort_and_number(matches)
    t_context = time.perf_counter()

    if cfg.vlm_provider and matches:
        matches = critique_matches_with_vlm(
            matches,
            panel_map,
            cfg,
            warnings=warnings,
            panel_contexts=panel_contexts or None,
        )
        # Re-filter if VLM downgraded a match below min_severity (keep record if min_severity==LOW)
        sev_rank = {Severity.LOW: 0, Severity.MEDIUM: 1, Severity.HIGH: 2}
        matches = [m for m in matches if sev_rank[m.severity] >= sev_rank[cfg.min_severity]]
        _sort_and_number(matches)
    t_end = time.perf_counter()

    sev_counts = Counter(m.severity.value for m in matches)
    tier1_matches = [m for m in matches if m.alert_tier == "tier1_anomaly"]
    tier2_matches = [m for m in matches if m.alert_tier == "tier2_same_field_review"]
    tier1_high = sum(1 for m in tier1_matches if m.severity == Severity.HIGH)
    wb_dense_count = sum(1 for m in matches if m.detection_method == "wb_dense_ncc")

    summary = {
        "files_scanned": len(files),
        "raw_images_extracted": len(extracted_images),
        "panels_segmented": len(panels),
        "panels_screened": len(features),
        "panels_skipped_charts": modality_counts.get(ModalityClass.CHART_OR_DIAGRAM.value, 0)
        if not cfg.include_charts
        else 0,
        "modality_breakdown": dict(modality_counts),
        "total_matches": len(matches),
        "tier1_anomaly_matches": len(tier1_matches),
        "tier2_same_field_matches": len(tier2_matches),
        "tier1_high_matches": tier1_high,
        "wb_dense_matches": wb_dense_count,
        "high_severity_matches": sev_counts.get(Severity.HIGH.value, 0),
        "medium_severity_matches": sev_counts.get(Severity.MEDIUM.value, 0),
        "cross_paper_matches": sum(1 for m in matches if m.cross_paper),
        "copy_move_findings": len(copy_moves),
        "timing_ms": {
            "ingest": round((t_ingest - t0) * 1000.0, 1),
            "segment_and_modality": round((t_segment - t_ingest) * 1000.0, 1),
            "features": round((t_features - t_segment) * 1000.0, 1),
            "matching": round((t_match - t_features) * 1000.0, 1),
            "context": round((t_context - t_match) * 1000.0, 1),
            "vlm_critic": round((t_end - t_context) * 1000.0, 1),
            "total": round((t_end - t0) * 1000.0, 1),
        },
    }

    report = AuditReport(
        tool_version=__version__,
        created_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        inputs=[str(f) for f in files],
        config=cfg.to_dict(),
        summary=summary,
        panels=[p.to_metadata() for p in panels],
        matches=matches,
        copy_moves=copy_moves,
        warnings=warnings,
    )
    return report, panel_map
