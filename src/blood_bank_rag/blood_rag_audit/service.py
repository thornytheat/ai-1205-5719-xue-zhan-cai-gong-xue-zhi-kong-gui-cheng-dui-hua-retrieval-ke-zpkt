"""Service facade for blood_rag_audit."""

from __future__ import annotations

from pathlib import Path

from blood_bank_rag.core import BloodBankError, ReasonCode

from .contracts import AuditSummaryReport, AuditTrailEntry, CacheLineageEdge
from .rag_audit import DEFAULT_CACHE_DAG, AuditWalLedger, verify_cache_dag


class BloodRagAuditService:
    """Records compliance reports, policy invalidations, and verifies cache DAG lineage."""

    def __init__(self, db_path: str | Path) -> None:
        self._ledger = AuditWalLedger(db_path)

    @property
    def db_path(self) -> Path:
        return self._ledger.resolved_db_path

    def close(self) -> None:
        self._ledger.close()

    def check_lineage_dag(
        self,
        edges: list[CacheLineageEdge] | tuple[CacheLineageEdge, ...] = DEFAULT_CACHE_DAG,
    ) -> tuple[bool, list[str]]:
        dag_ok, order = verify_cache_dag(edges)
        if not dag_ok:
            raise BloodBankError(
                ReasonCode.INVALID_ARGUMENT,
                "Cache invalidation lineage contains a dependency cycle.",
                {"edges": [e.to_dict() for e in edges]},
            )
        return dag_ok, order

    def record_event(
        self,
        event_type: str,
        actor_role: str,
        policy_epoch_hash: str,
        decision_status: str,
        cited_doc_ids: tuple[str, ...] | list[str] = (),
        blocked_doc_ids: tuple[str, ...] | list[str] = (),
        invalidated_modules: tuple[str, ...] | list[str] = (),
        detail: str = "",
        created_at_utc: str | None = None,
    ) -> AuditTrailEntry:
        return self._ledger.append_event(
            event_type=event_type,
            actor_role=actor_role,
            policy_epoch_hash=policy_epoch_hash,
            decision_status=decision_status,
            cited_doc_ids=cited_doc_ids,
            blocked_doc_ids=blocked_doc_ids,
            invalidated_modules=invalidated_modules,
            detail=detail,
            created_at_utc=created_at_utc,
        )

    def summarize(
        self,
        limit: int = 100,
        export_path: str | Path | None = None,
    ) -> AuditSummaryReport:
        dag_ok, order = verify_cache_dag(DEFAULT_CACHE_DAG)
        entries = self._ledger.fetch_entries(limit=limit)
        latest_hash = entries[-1].policy_epoch_hash if entries else "init"
        report = AuditSummaryReport(
            total_events=len(entries),
            query_events=sum(1 for e in entries if e.event_type == "COMPLIANCE_QUERY"),
            revocation_events=sum(1 for e in entries if e.event_type in {"SOP_REVOCATION", "ACL_MUTATION"}),
            acl_blocked_events=sum(1 for e in entries if "ACL" in e.decision_status),
            ood_rejected_events=sum(1 for e in entries if e.decision_status == "OOD_OUT_OF_SCOPE"),
            latest_epoch_hash=latest_hash,
            dag_valid=dag_ok,
            topo_order=tuple(order),
            entries=tuple(entries),
        )
        if export_path is not None:
            self._ledger.export_manifest(export_path, report)
        return report
