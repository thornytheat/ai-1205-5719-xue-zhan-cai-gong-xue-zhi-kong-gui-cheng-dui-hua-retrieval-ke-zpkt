"""Compatibility alias for :mod:`blood_bank_rag.calibration_batch_release`.

Root exports are re-exported here, and deep submodule imports
(``blood_bank_rag.calibration_batch.contracts`` etc.) resolve to the canonical modules so
class identity is preserved across import paths.
"""

import sys as _sys

from blood_bank_rag.calibration_batch_release import *  # noqa: F401,F403
from blood_bank_rag.calibration_batch_release import (  # noqa: F401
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
from blood_bank_rag import calibration_batch_release as _primary

for _submodule in ("contracts", "scope", "store", "service"):
    _sys.modules[f"{__name__}.{_submodule}"] = getattr(_primary, _submodule)
