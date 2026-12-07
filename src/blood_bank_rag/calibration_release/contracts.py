"""Module alias: calibration_release.contracts -> calibration_batch_release.contracts."""

import sys as _sys

from blood_bank_rag.calibration_batch_release import contracts as _primary

_sys.modules[__name__] = _primary
