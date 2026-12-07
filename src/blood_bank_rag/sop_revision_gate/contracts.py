"""Explicit data contracts for sop_revision_gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class SopRevisionMeta:
    """Revision lifecycle metadata for one blood-station SOP version."""

    doc_id: str
    family_id: str
    version: int
    effective_from: str
    effective_to: str | None
    status: str  # ACTIVE, SUPERSEDED, REVOKED
    superseded_by: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RevisionOverlapConflict:
    """Recorded interval overlap between two SOP revisions in the same family."""

    family_id: str
    earlier_doc_id: str
    later_doc_id: str
    overlap_start: str
    overlap_end: str | None
    resolution: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RevisionGateDecision:
    """TTL and revocation gate outcome for one SOP document at query time."""

    doc_id: str
    family_id: str
    version: int
    eligible: bool
    reason_code: str
    interval_repr: str
    superseded_by: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RevisionGateBatch:
    """Batch SOP gate result with active doc IDs and detected overlap conflicts."""

    query_timestamp_utc: str
    revision_hash: str
    eligible_doc_ids: tuple[str, ...]
    blocked_doc_ids: tuple[str, ...]
    decisions: tuple[RevisionGateDecision, ...]
    overlaps: tuple[RevisionOverlapConflict, ...]
    cache_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_timestamp_utc": self.query_timestamp_utc,
            "revision_hash": self.revision_hash,
            "eligible_doc_ids": list(self.eligible_doc_ids),
            "blocked_doc_ids": list(self.blocked_doc_ids),
            "decisions": [d.to_dict() for d in self.decisions],
            "overlaps": [o.to_dict() for o in self.overlaps],
            "cache_hit": self.cache_hit,
        }
