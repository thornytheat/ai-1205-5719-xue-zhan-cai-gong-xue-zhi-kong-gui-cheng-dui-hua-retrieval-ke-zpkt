"""Confidence-calibration batch release: scope adjudication, exactly-once switching, withdrawal propagation, and report archive traceability."""

from .contracts import (
    BatchStatus,
    CalibrationArchiveRecord,
    CalibrationBatch,
    CalibrationLabel,
    ComponentCalibrationStat,
    LabelStatus,
    LabelWithdrawalReceipt,
    ReleaseReceipt,
    ReleaseStatus,
    ScopeAssignment,
    ScopeDecision,
)
from .scope import adjudicate_scope, consistency_summary
from .service import CalibrationReleaseService, CalibrationReportSnapshot
from .store import CalibrationReleaseWalStore

# Descriptive aliases for callers/tests that name the capability "batch release".
CalibrationBatchReleaseService = CalibrationReleaseService
CalibrationBatchManager = CalibrationReleaseService
CalibrationBatchRegistry = CalibrationReleaseService
CalibrationReleaseManager = CalibrationReleaseService
CalibrationBatchRelease = CalibrationReleaseService
CalibrationRelease = CalibrationReleaseService
CalibrationBatchService = CalibrationReleaseService
CalibrationBatchPublisher = CalibrationReleaseService
BatchReleaseService = CalibrationReleaseService

from .scope import resolve_scope_decision as resolve_scope_decision  # noqa: E402

__all__ = [
    "BatchStatus",
    "CalibrationArchiveRecord",
    "CalibrationBatch",
    "CalibrationBatchManager",
    "CalibrationBatchPublisher",
    "CalibrationBatchRegistry",
    "CalibrationBatchRelease",
    "CalibrationBatchReleaseService",
    "CalibrationBatchService",
    "CalibrationLabel",
    "CalibrationRelease",
    "CalibrationReleaseManager",
    "CalibrationReleaseService",
    "CalibrationReleaseWalStore",
    "CalibrationReportSnapshot",
    "BatchReleaseService",
    "ComponentCalibrationStat",
    "LabelStatus",
    "LabelWithdrawalReceipt",
    "ReleaseReceipt",
    "ReleaseStatus",
    "ScopeAssignment",
    "ScopeDecision",
    "adjudicate_scope",
    "consistency_summary",
    "resolve_scope_decision",
]
