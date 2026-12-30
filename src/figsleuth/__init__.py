"""FigSleuth: Local-first open-source biomedical PDF figure duplication screener."""

from figsleuth.models import (
    AuditConfig,
    AuditReport,
    CopyMoveFinding,
    MatchFinding,
    ModalityClass,
    Panel,
    Severity,
    VlmVerdict,
)
from figsleuth.pipeline import audit_paths

__version__ = "0.3.1"

__all__ = [
    "__version__",
    "AuditConfig",
    "AuditReport",
    "CopyMoveFinding",
    "MatchFinding",
    "ModalityClass",
    "Panel",
    "Severity",
    "VlmVerdict",
    "audit_paths",
]
