"""Explicit data contracts for blood_bm25_dense."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ClauseCandidate:
    """Authorized, active SOP clause eligible for dual retrieval scoring."""

    clause_id: str
    doc_id: str
    family_id: str
    component: str
    department: str
    section: str
    text: str
    tokens: tuple[str, ...] = ()
    exposure_position: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "clause_id": self.clause_id,
            "doc_id": self.doc_id,
            "family_id": self.family_id,
            "component": self.component,
            "department": self.department,
            "section": self.section,
            "text": self.text,
            "tokens": list(self.tokens),
            "exposure_position": self.exposure_position,
        }


@dataclass(frozen=True)
class RetrievalResultItem:
    """Single scored clause with dual-branch scores, calibrated probability, and ranks."""

    clause_id: str
    doc_id: str
    component: str
    section: str
    text: str
    bm25_raw: float
    dense_cosine: float
    bm25_z: float
    dense_z: float
    rrf_score: float
    ips_weight: float
    fused_score: float
    calibrated_prob: float
    bm25_rank: int
    dense_rank: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetrievalBatch:
    """Dual retrieval output batch with fusion diagnostics and LogSumExp stability."""

    index_epoch_hash: str
    candidate_count: int
    log_sum_exp: float
    top_k: int
    results: tuple[RetrievalResultItem, ...]
    cache_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "index_epoch_hash": self.index_epoch_hash,
            "candidate_count": self.candidate_count,
            "log_sum_exp": self.log_sum_exp,
            "top_k": self.top_k,
            "results": [r.to_dict() for r in self.results],
            "cache_hit": self.cache_hit,
        }
