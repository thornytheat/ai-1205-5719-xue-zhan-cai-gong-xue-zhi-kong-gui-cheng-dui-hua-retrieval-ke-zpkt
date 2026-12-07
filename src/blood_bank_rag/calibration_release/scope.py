"""Module alias: calibration_release.scope -> calibration_batch_release.scope."""

import sys as _sys

from blood_bank_rag.calibration_batch_release import scope as _primary

_sys.modules[__name__] = _primary
