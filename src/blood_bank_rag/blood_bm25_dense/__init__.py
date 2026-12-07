"""Public facade for dual BM25 + dense semantic retrieval and calibrated fusion."""

from .contracts import (
    ClauseCandidate,
    RetrievalBatch,
    RetrievalResultItem,
)
from .service import BloodDualRetrieverService

__all__ = [
    "BloodDualRetrieverService",
    "ClauseCandidate",
    "RetrievalBatch",
    "RetrievalResultItem",
]
