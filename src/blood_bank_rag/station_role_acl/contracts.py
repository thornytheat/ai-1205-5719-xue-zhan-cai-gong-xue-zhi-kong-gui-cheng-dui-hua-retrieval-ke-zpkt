"""Explicit data contracts for station_role_acl."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class AclRule:
    """Single role-department-sensitivity access control policy rule."""

    rule_id: str
    role: str
    department: str
    sensitivity: str
    effect: str  # "ALLOW" or "DENY"
    priority: int = 10

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DocumentAclTarget:
    """Minimal document ACL metadata evaluated before retrieval."""

    doc_id: str
    department: str
    sensitivity: str
    allowed_roles: tuple[str, ...]
    clause_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "department": self.department,
            "sensitivity": self.sensitivity,
            "allowed_roles": list(self.allowed_roles),
            "clause_ids": list(self.clause_ids),
        }


@dataclass(frozen=True)
class AclDecision:
    """Deterministic access decision for one role against one document."""

    doc_id: str
    role: str
    allowed: bool
    reason_code: str
    winning_rule_id: str
    matched_rules: tuple[str, ...]
    conflict_detected: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "role": self.role,
            "allowed": self.allowed,
            "reason_code": self.reason_code,
            "winning_rule_id": self.winning_rule_id,
            "matched_rules": list(self.matched_rules),
            "conflict_detected": self.conflict_detected,
        }


@dataclass(frozen=True)
class AclScopeBatch:
    """Pre-retrieval pruned document and clause IDs for a role under a policy epoch."""

    role: str
    policy_hash: str
    allowed_doc_ids: tuple[str, ...]
    denied_doc_ids: tuple[str, ...]
    allowed_clause_ids: tuple[str, ...]
    decisions: tuple[AclDecision, ...]
    cache_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "policy_hash": self.policy_hash,
            "allowed_doc_ids": list(self.allowed_doc_ids),
            "denied_doc_ids": list(self.denied_doc_ids),
            "allowed_clause_ids": list(self.allowed_clause_ids),
            "decisions": [d.to_dict() for d in self.decisions],
            "cache_hit": self.cache_hit,
        }
