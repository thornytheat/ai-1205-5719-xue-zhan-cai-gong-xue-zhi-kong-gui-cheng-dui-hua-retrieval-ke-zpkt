"""Explicit data contracts for plasma_doc_registry."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class StoredSopDocument:
    """Versioned SOP document stored in SQLite WAL registry."""

    doc_id: str
    family_id: str
    sop_version: int
    row_version: int
    title: str
    department: str
    component: str
    effective_from: str
    effective_to: str | None
    status: str
    superseded_by: str | None
    sensitivity: str
    allowed_roles: tuple[str, ...]
    clauses: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "family_id": self.family_id,
            "sop_version": self.sop_version,
            "row_version": self.row_version,
            "title": self.title,
            "department": self.department,
            "component": self.component,
            "effective_from": self.effective_from,
            "effective_to": self.effective_to,
            "status": self.status,
            "superseded_by": self.superseded_by,
            "sensitivity": self.sensitivity,
            "allowed_roles": list(self.allowed_roles),
            "clauses": list(self.clauses),
        }


@dataclass(frozen=True)
class StoredAclRule:
    """Versioned ACL rule stored in SQLite WAL registry."""

    rule_id: str
    row_version: int
    role: str
    department: str
    sensitivity: str
    effect: str
    priority: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RegistryMutationReceipt:
    """Receipt returned after an optimistic-locked SOP revocation or ACL mutation."""

    mutation_type: str
    target_id: str
    previous_row_version: int
    new_row_version: int
    previous_epoch_hash: str
    new_epoch_hash: str
    acl_hash: str
    revision_hash: str
    invalidated_modules: tuple[str, ...]
    cleared_cache_entries: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "mutation_type": self.mutation_type,
            "target_id": self.target_id,
            "previous_row_version": self.previous_row_version,
            "new_row_version": self.new_row_version,
            "previous_epoch_hash": self.previous_epoch_hash,
            "new_epoch_hash": self.new_epoch_hash,
            "acl_hash": self.acl_hash,
            "revision_hash": self.revision_hash,
            "invalidated_modules": list(self.invalidated_modules),
            "cleared_cache_entries": self.cleared_cache_entries,
        }


@dataclass(frozen=True)
class RegistryEpochSnapshot:
    """Current SOP/ACL state hashes and row versions."""

    epoch_hash: str
    acl_hash: str
    revision_hash: str
    doc_count: int
    rule_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
