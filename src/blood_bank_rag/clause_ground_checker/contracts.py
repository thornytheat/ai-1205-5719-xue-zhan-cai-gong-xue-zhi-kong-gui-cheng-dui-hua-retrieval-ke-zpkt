"""Explicit data contracts for clause_ground_checker."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class GroundedEvidence:
    """Retrieved, active, and ACL-authorized clause available for grounding."""

    clause_id: str
    doc_id: str
    component: str
    section: str
    text: str
    bm25_raw: float
    dense_cosine: float
    fused_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SentenceVerdict:
    """Verification verdict for a single output sentence against SOP evidence."""

    sentence_index: int
    sentence_text: str
    cited_clause_id: str | None
    cited_doc_id: str | None
    grounded: bool
    calibrated_confidence: float
    overlap_score: float
    numeric_consistent: bool
    status_code: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationSummary:
    """Temperature scaling calibration diagnostics against validation logits."""

    temperature: float
    ece_before: float
    ece_after: float
    nll_before: float
    nll_after: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ComplianceVerificationReport:
    """Sentence-by-sentence compliance report with OOD and grounding status."""

    overall_status: str
    ood_rejected: bool
    ood_reason: str
    free_energy_score: float
    max_evidence_similarity: float
    calibrated_confidence: float
    grounded_ratio: float
    sentence_verdicts: tuple[SentenceVerdict, ...]
    blocked_or_ungrounded_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_status": self.overall_status,
            "ood_rejected": self.ood_rejected,
            "ood_reason": self.ood_reason,
            "free_energy_score": self.free_energy_score,
            "max_evidence_similarity": self.max_evidence_similarity,
            "calibrated_confidence": self.calibrated_confidence,
            "grounded_ratio": self.grounded_ratio,
            "sentence_verdicts": [v.to_dict() for v in self.sentence_verdicts],
            "blocked_or_ungrounded_count": self.blocked_or_ungrounded_count,
        }
