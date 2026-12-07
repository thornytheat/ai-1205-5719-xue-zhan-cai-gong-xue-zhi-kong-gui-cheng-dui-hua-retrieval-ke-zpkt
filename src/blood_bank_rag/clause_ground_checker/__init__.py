"""Public facade for sentence-by-sentence grounding, calibration, and OOD rejection."""

from .contracts import (
    CalibrationChoice,
    CalibrationSummary,
    ComplianceVerificationReport,
    GroundedEvidence,
    SentenceVerdict,
)
from .service import ClauseGroundCheckerService

__all__ = [
    "CalibrationChoice",
    "CalibrationSummary",
    "ClauseGroundCheckerService",
    "ComplianceVerificationReport",
    "GroundedEvidence",
    "SentenceVerdict",
]
