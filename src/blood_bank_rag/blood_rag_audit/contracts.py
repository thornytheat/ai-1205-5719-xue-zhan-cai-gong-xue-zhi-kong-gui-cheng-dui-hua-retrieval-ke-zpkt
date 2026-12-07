"""Explicit data contracts for blood_rag_audit."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class AuditTrailEntry:
    """Immutable compliance or policy-invalidation audit log entry."""

    event_id: str
    event_type: str
    actor_role: str
    policy_epoch_hash: str
    decision_status: str
    cited_doc_ids: tuple[str, ...]
    blocked_doc_ids: tuple[str, ...]
    invalidated_modules: tuple[str, ...]
    detail: str
    created_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "actor_role": self.actor_role,
            "policy_epoch_hash": self.policy_epoch_hash,
            "decision_status": self.decision_status,
            "cited_doc_ids": list(self.cited_doc_ids),
            "blocked_doc_ids": list(self.blocked_doc_ids),
            "invalidated_modules": list(self.invalidated_modules),
            "detail": self.detail,
            "created_at_utc": self.created_at_utc,
        }


@dataclass(frozen=True)
class CacheLineageEdge:
    """Directed cache dependency edge from upstream policy producer to downstream cache."""

    upstream: str
    downstream: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AuditSummaryReport:
    """Aggregated audit report across compliance queries and policy invalidations."""

    total_events: int
    query_events: int
    revocation_events: int
    acl_blocked_events: int
    ood_rejected_events: int
    latest_epoch_hash: str
    dag_valid: bool
    topo_order: tuple[str, ...]
    entries: tuple[AuditTrailEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_events": self.total_events,
            "query_events": self.query_events,
            "revocation_events": self.revocation_events,
            "acl_blocked_events": self.acl_blocked_events,
            "ood_rejected_events": self.ood_rejected_events,
            "latest_epoch_hash": self.latest_epoch_hash,
            "dag_valid": self.dag_valid,
            "topo_order": list(self.topo_order),
            "entries": [e.to_dict() for e in self.entries],
        }
