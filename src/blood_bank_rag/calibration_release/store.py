"""Module alias: calibration_release.store -> calibration_batch_release.store."""

import sys as _sys

from blood_bank_rag.calibration_batch_release import store as _primary

_sys.modules[__name__] = _primary
