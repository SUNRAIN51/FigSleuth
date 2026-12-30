"""End-to-end FigSleuth orchestration pipeline."""

from __future__ import annotations

import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from figsleuth.features import PanelFeatures, extract_panel_features
from figsleuth.ingest import ingest_paths
from figsleuth.matcher import detect_intra_panel_copy_move, find_cross_panel_matches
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

    matches = find_cross_panel_matches(panels, features, cfg)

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

    if cfg.vlm_provider and matches:
        matches = critique_matches_with_vlm(matches, panel_map, cfg, warnings=warnings)
        # Re-filter if VLM downgraded a match below min_severity (keep record if min_severity==LOW)
        sev_rank = {Severity.LOW: 0, Severity.MEDIUM: 1, Severity.HIGH: 2}
        matches = [m for m in matches if sev_rank[m.severity] >= sev_rank[cfg.min_severity]]
    t_end = time.perf_counter()

    sev_counts = Counter(m.severity.value for m in matches)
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
        "high_severity_matches": sev_counts.get(Severity.HIGH.value, 0),
        "medium_severity_matches": sev_counts.get(Severity.MEDIUM.value, 0),
        "cross_paper_matches": sum(1 for m in matches if m.cross_paper),
        "copy_move_findings": len(copy_moves),
        "timing_ms": {
            "ingest": round((t_ingest - t0) * 1000.0, 1),
            "segment_and_modality": round((t_segment - t_ingest) * 1000.0, 1),
            "features": round((t_features - t_segment) * 1000.0, 1),
            "matching": round((t_match - t_features) * 1000.0, 1),
            "vlm_critic": round((t_end - t_match) * 1000.0, 1),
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
