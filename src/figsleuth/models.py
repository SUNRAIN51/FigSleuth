"""Typed domain models for FigSleuth forensic screening pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class ModalityClass(str, Enum):
    """Coarse visual modality of an extracted figure panel."""

    BIO_PHOTO = "bio_photo"
    WESTERN_BLOT = "western_blot"
    CHART_OR_DIAGRAM = "chart_or_diagram"
    LOW_INFO = "low_info"


class Severity(str, Enum):
    """Forensic triage severity for human review (never an automated misconduct verdict)."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass
class ExtractedImage:
    """Raw raster image extracted from a PDF page or standalone image file."""

    image_id: str
    source_path: str
    source_name: str
    page_num: int  # 1-indexed for PDFs, 1 for standalone images
    xref: int
    width: int
    height: int
    sha256: str
    bbox_on_page: tuple[float, float, float, float] | None = None
    rgb: np.ndarray | None = field(default=None, repr=False)


@dataclass
class Panel:
    """Individual sub-figure panel segmented from a raw figure image."""

    panel_id: str
    image_id: str
    source_path: str
    source_name: str
    page_num: int
    panel_index: int
    bbox_in_image: tuple[int, int, int, int]  # (x0, y0, x1, y1)
    width: int
    height: int
    sha256: str
    bbox_on_page: tuple[float, float, float, float] | None = None
    modality: ModalityClass = ModalityClass.BIO_PHOTO
    modality_confidence: float = 1.0
    modality_metrics: dict[str, float] = field(default_factory=dict)
    rgb: np.ndarray | None = field(default=None, repr=False)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "panel_id": self.panel_id,
            "image_id": self.image_id,
            "source_path": self.source_path,
            "source_name": self.source_name,
            "page_num": self.page_num,
            "panel_index": self.panel_index,
            "bbox_in_image": list(self.bbox_in_image),
            "bbox_on_page": list(self.bbox_on_page) if self.bbox_on_page is not None else None,
            "width": self.width,
            "height": self.height,
            "sha256": self.sha256,
            "modality": self.modality.value,
            "modality_confidence": round(self.modality_confidence, 4),
            "modality_metrics": {k: round(v, 4) for k, v in self.modality_metrics.items()},
        }


@dataclass
class VlmVerdict:
    """Optional VLM surgical critic review on a candidate pair."""

    provider: str
    model: str
    verdict: str  # "likely_unexplained_reuse" | "legitimate_*" | "likely_false_positive" | "uncertain"
    confidence: float
    explanation: str
    raw_response: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MatchFinding:
    """Verified cross-panel image reuse candidate (within-paper or cross-paper)."""

    finding_id: str
    panel_a_id: str
    panel_b_id: str
    source_a: str
    source_b: str
    page_a: int
    page_b: int
    cross_paper: bool
    severity: Severity
    score: float  # 0.0 - 1.0 composite forensic confidence
    transform_label: str
    flipped_horizontal: bool
    rotation_deg: float
    scale_x: float
    scale_y: float
    inliers: int
    total_matches: int
    inlier_ratio: float
    spatial_spread_a: float
    spatial_spread_b: float
    overlap_ratio: float
    warped_zncc: float
    warped_grad_ncc: float
    warped_ssim: float
    affine_matrix: list[list[float]]  # 2x3 matrix mapping B (possibly h-flipped) -> A
    roi_polygon_a: list[list[float]] = field(default_factory=list)
    roi_polygon_b: list[list[float]] = field(default_factory=list)
    inlier_points_a: list[list[float]] = field(default_factory=list)
    inlier_points_b: list[list[float]] = field(default_factory=list)
    vlm_verdict: VlmVerdict | None = None
    alert_tier: str = "tier1_anomaly"  # "tier1_anomaly" | "tier2_same_field_review"
    detection_method: str = "rootsift_affine"  # "rootsift_affine" | "wb_dense_ncc"
    context_hint: str | None = None
    context_note: str | None = None
    caption_excerpt: str | None = None
    labels_a: list[str] = field(default_factory=list)
    labels_b: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["severity"] = self.severity.value
        return data


@dataclass
class CopyMoveFinding:
    """Experimental intra-panel copy-move duplication candidate (high-texture bio_photo only)."""

    finding_id: str
    panel_id: str
    source_name: str
    page_num: int
    severity: Severity
    score: float
    inliers: int
    displacement_px: float
    rotation_deg: float
    flipped_horizontal: bool
    patch_zncc: float
    region_a_bbox: list[int]  # [x0, y0, x1, y1]
    region_b_bbox: list[int]  # [x0, y0, x1, y1]
    affine_matrix: list[list[float]]
    points_a: list[list[float]] = field(default_factory=list)
    points_b: list[list[float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["severity"] = self.severity.value
        return data


@dataclass
class AuditConfig:
    """Configuration options controlling extraction, segmentation, matching, and VLM review."""

    min_image_dim: int = 96
    min_panel_dim: int = 80
    max_aspect_ratio: float = 8.0
    max_panel_side: int = 1024
    include_charts: bool = False
    include_multichannel_splits: bool = False
    include_zoom_insets: bool = False
    suppress_text_keypoints: bool = True
    enable_wb_dense: bool = True
    extract_context: bool = True
    tier1_only: bool = False
    enable_copy_move: bool = False
    max_workers: int = 0  # 0 = auto (min(8, os.cpu_count()))
    min_severity: Severity = Severity.MEDIUM
    # Geometric thresholds
    min_inliers_medium: int = 12
    min_inliers_high: int = 20
    min_zncc_medium: float = 0.45
    min_zncc_high: float = 0.62
    min_grad_ncc_medium: float = 0.25
    min_spread: float = 0.02
    max_scale_anisotropy: float = 1.65
    # Coarse prefilter
    max_pairs_exact: int = 2500  # Below this, check all eligible pairs directly; above, use coarse shortlist
    coarse_top_k: int = 25
    # Optional VLM critic
    vlm_provider: str | None = None  # "gemini" | "openai" | "anthropic" | "ollama"
    vlm_model: str | None = None
    vlm_base_url: str | None = None
    vlm_api_key: str | None = None
    vlm_max_pairs: int = 15

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["min_severity"] = self.min_severity.value
        d["vlm_api_key"] = "***" if self.vlm_api_key else None
        return d


@dataclass
class AuditReport:
    """Complete serializable output of a FigSleuth scan."""

    tool_version: str
    created_at_utc: str
    inputs: list[str]
    config: dict[str, Any]
    summary: dict[str, Any]
    panels: list[dict[str, Any]]
    matches: list[MatchFinding] = field(default_factory=list)
    copy_moves: list[CopyMoveFinding] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    disclaimer: str = (
        "FigSleuth performs automated forensic anomaly screening for human verification. "
        "Flagged visual overlaps may result from legitimate experimental controls, figure layout errors, "
        "or software artifacts, and do NOT constitute an automated finding of scientific misconduct."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_version": self.tool_version,
            "created_at_utc": self.created_at_utc,
            "inputs": self.inputs,
            "config": self.config,
            "summary": self.summary,
            "panels": self.panels,
            "matches": [m.to_dict() for m in self.matches],
            "copy_moves": [c.to_dict() for c in self.copy_moves],
            "warnings": self.warnings,
            "disclaimer": self.disclaimer,
        }
