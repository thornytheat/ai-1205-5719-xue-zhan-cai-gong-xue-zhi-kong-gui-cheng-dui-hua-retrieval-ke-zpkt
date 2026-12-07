"""Compatibility alias package for :mod:`blood_bank_rag.calibration_batch_release`.

The canonical implementation lives in ``calibration_batch_release``; this package re-exports
the same public API so callers/tests using the shorter module name resolve identical classes.
"""

from blood_bank_rag.calibration_batch_release import (
    BatchStatus,
    CalibrationArchiveRecord,
    CalibrationBatch,
    CalibrationBatchManager,
    CalibrationBatchRegistry,
    CalibrationBatchReleaseService,
    CalibrationLabel,
    CalibrationReleaseManager,
    CalibrationReleaseService,
    CalibrationReleaseWalStore,
    CalibrationReportSnapshot,
    ComponentCalibrationStat,
    LabelStatus,
    LabelWithdrawalReceipt,
    ReleaseReceipt,
    ReleaseStatus,
    ScopeAssignment,
    ScopeDecision,
    adjudicate_scope,
    consistency_summary,
)

__all__ = [
    "BatchStatus",
    "CalibrationArchiveRecord",
    "CalibrationBatch",
    "CalibrationBatchManager",
    "CalibrationBatchRegistry",
    "CalibrationBatchReleaseService",
    "CalibrationLabel",
    "CalibrationReleaseManager",
    "CalibrationReleaseService",
    "CalibrationReleaseWalStore",
    "CalibrationReportSnapshot",
    "ComponentCalibrationStat",
    "LabelStatus",
    "LabelWithdrawalReceipt",
    "ReleaseReceipt",
    "ReleaseStatus",
    "ScopeAssignment",
    "ScopeDecision",
    "adjudicate_scope",
    "consistency_summary",
]
