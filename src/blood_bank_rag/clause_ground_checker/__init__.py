"""Public facade for sentence-by-sentence grounding, calibration, and OOD rejection."""

from .contracts import (
    CalibrationSummary,
    ComplianceVerificationReport,
    GroundedEvidence,
    SentenceVerdict,
)
from .service import ClauseGroundCheckerService

__all__ = [
    "CalibrationSummary",
    "ClauseGroundCheckerService",
    "ComplianceVerificationReport",
    "GroundedEvidence",
    "SentenceVerdict",
]
