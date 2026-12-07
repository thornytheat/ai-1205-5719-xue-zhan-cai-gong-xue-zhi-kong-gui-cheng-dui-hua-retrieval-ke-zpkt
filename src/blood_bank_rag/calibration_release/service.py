"""Module alias: calibration_release.service -> calibration_batch_release.service."""

import sys as _sys

from blood_bank_rag.calibration_batch_release import service as _primary

_sys.modules[__name__] = _primary
