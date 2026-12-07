"""Service facade propagating SOP revocations and ACL changes to downstream caches."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from blood_bank_rag.blood_bm25_dense.service import BloodDualRetrieverService
from blood_bank_rag.blood_rag_audit.service import BloodRagAuditService
from blood_bank_rag.sop_revision_gate.service import SopRevisionGateService
from blood_bank_rag.station_role_acl.service import StationRoleAclService

from .contracts import (
    RegistryEpochSnapshot,
    RegistryMutationReceipt,
    StoredAclRule,
    StoredSopDocument,
)
from .doc_wal import PlasmaDocWalStore


class PlasmaDocRegistryService:
    """Authoritative SQLite WAL registry that invalidates downstream caches on mutation."""

    def __init__(
        self,
        db_path: str | Path,
        code_version: str = "blood_bank_rag-0.1.0",
        acl_service: StationRoleAclService | None = None,
        revision_service: SopRevisionGateService | None = None,
        retriever_service: BloodDualRetrieverService | None = None,
        audit_service: BloodRagAuditService | None = None,
    ) -> None:
        self._store = PlasmaDocWalStore(db_path, code_version=code_version)
        self._acl_service = acl_service
        self._revision_service = revision_service
        self._retriever_service = retriever_service
        self._audit_service = audit_service

    @property
    def db_path(self) -> Path:
        return self._store.resolved_db_path

    def close(self) -> None:
        self._store.close()

    def attach_subscribers(
        self,
        acl_service: StationRoleAclService | None = None,
        revision_service: SopRevisionGateService | None = None,
        retriever_service: BloodDualRetrieverService | None = None,
        audit_service: BloodRagAuditService | None = None,
    ) -> None:
        if acl_service is not None:
            self._acl_service = acl_service
        if revision_service is not None:
            self._revision_service = revision_service
        if retriever_service is not None:
            self._retriever_service = retriever_service
        if audit_service is not None:
            self._audit_service = audit_service

    def seed_from_dicts(
        self,
        documents: list[dict[str, Any]],
        acl_rules: list[dict[str, Any]],
    ) -> RegistryEpochSnapshot:
        snap = self._store.seed_corpus_and_acl(documents, acl_rules)
        self._sync_subscriber_epochs(snap)
        return snap

    def _sync_subscriber_epochs(self, snap: RegistryEpochSnapshot) -> tuple[list[str], int]:
        invalidated: list[str] = []
        cleared = 0
        if self._acl_service is not None:
            cleared += self._acl_service.invalidate_policy_cache(snap.acl_hash)
            invalidated.append("station_role_acl")
        if self._revision_service is not None:
            cleared += self._revision_service.invalidate_revision_cache(snap.revision_hash)
            invalidated.append("sop_revision_gate")
        if self._retriever_service is not None:
            cleared += self._retriever_service.invalidate_index_cache(snap.epoch_hash)
            invalidated.append("blood_bm25_dense")
        return invalidated, cleared

    def current_epoch(self) -> RegistryEpochSnapshot:
        return self._store.current_epoch()

    def list_documents(self) -> list[StoredSopDocument]:
        return self._store.list_documents()

    def list_acl_rules(self) -> list[StoredAclRule]:
        return self._store.list_acl_rules()

    def revoke_sop(
        self,
        doc_id: str,
        expected_row_version: int,
        superseded_by: str | None = None,
        new_status: str = "REVOKED",
        actor_role: str = "TransfusionDirector",
    ) -> RegistryMutationReceipt:
        new_rv, prev_snap, new_snap = self._store.optimistic_revoke_sop(
            doc_id=doc_id,
            expected_row_version=expected_row_version,
            superseded_by=superseded_by,
            new_status=new_status,
        )
        invalidated, cleared = self._sync_subscriber_epochs(new_snap)
        if self._audit_service is not None:
            self._audit_service.record_event(
                event_type="SOP_REVOCATION",
                actor_role=actor_role,
                policy_epoch_hash=new_snap.epoch_hash,
                decision_status=f"SOP_{new_status.upper()}",
                blocked_doc_ids=(doc_id,),
                invalidated_modules=tuple(invalidated),
                detail=f"{doc_id} -> {new_status.upper()} (superseded_by={superseded_by}, v{expected_row_version}->v{new_rv})",
            )
        return RegistryMutationReceipt(
            mutation_type="SOP_REVOCATION",
            target_id=doc_id,
            previous_row_version=expected_row_version,
            new_row_version=new_rv,
            previous_epoch_hash=prev_snap.epoch_hash,
            new_epoch_hash=new_snap.epoch_hash,
            acl_hash=new_snap.acl_hash,
            revision_hash=new_snap.revision_hash,
            invalidated_modules=tuple(invalidated),
            cleared_cache_entries=cleared,
        )

    def mutate_acl_rule(
        self,
        rule_id: str,
        expected_row_version: int,
        effect: str,
        priority: int | None = None,
        actor_role: str = "TransfusionDirector",
    ) -> RegistryMutationReceipt:
        new_rv, prev_snap, new_snap = self._store.optimistic_update_acl_rule(
            rule_id=rule_id,
            expected_row_version=expected_row_version,
            effect=effect,
            priority=priority,
        )
        invalidated, cleared = self._sync_subscriber_epochs(new_snap)
        if self._audit_service is not None:
            self._audit_service.record_event(
                event_type="ACL_MUTATION",
                actor_role=actor_role,
                policy_epoch_hash=new_snap.epoch_hash,
                decision_status=f"ACL_{effect.upper()}",
                invalidated_modules=tuple(invalidated),
                detail=f"Rule {rule_id} -> {effect.upper()} (v{expected_row_version}->v{new_rv})",
            )
        return RegistryMutationReceipt(
            mutation_type="ACL_MUTATION",
            target_id=rule_id,
            previous_row_version=expected_row_version,
            new_row_version=new_rv,
            previous_epoch_hash=prev_snap.epoch_hash,
            new_epoch_hash=new_snap.epoch_hash,
            acl_hash=new_snap.acl_hash,
            revision_hash=new_snap.revision_hash,
            invalidated_modules=tuple(invalidated),
            cleared_cache_entries=cleared,
        )
