"""SQLite WAL audit ledger, atomic JSON manifest export, and DAG cache-lineage check."""

from __future__ import annotations

import json
import sqlite3
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from blood_bank_rag.core import (
    BloodBankError,
    ReasonCode,
    atomic_write_json,
    canonical_sha256,
    open_wal_connection,
)

from .contracts import AuditSummaryReport, AuditTrailEntry, CacheLineageEdge

DEFAULT_CACHE_DAG: tuple[CacheLineageEdge, ...] = (
    CacheLineageEdge("plasma_doc_registry", "station_role_acl"),
    CacheLineageEdge("plasma_doc_registry", "sop_revision_gate"),
    CacheLineageEdge("plasma_doc_registry", "blood_bm25_dense"),
    CacheLineageEdge("station_role_acl", "blood_bm25_dense"),
    CacheLineageEdge("sop_revision_gate", "blood_bm25_dense"),
    CacheLineageEdge("blood_bm25_dense", "clause_ground_checker"),
)


def verify_cache_dag(edges: list[CacheLineageEdge] | tuple[CacheLineageEdge, ...]) -> tuple[bool, list[str]]:
    """Verify cache invalidation lineage graph is acyclic via Kahn's topological sort."""
    nodes: set[str] = set()
    adj: dict[str, set[str]] = {}
    indegree: dict[str, int] = {}

    for edge in edges:
        nodes.add(edge.upstream)
        nodes.add(edge.downstream)
        adj.setdefault(edge.upstream, set())
        indegree.setdefault(edge.upstream, 0)
        indegree.setdefault(edge.downstream, 0)
        if edge.downstream not in adj[edge.upstream]:
            adj[edge.upstream].add(edge.downstream)
            indegree[edge.downstream] += 1

    queue = deque(sorted(n for n in nodes if indegree[n] == 0))
    order: list[str] = []
    while queue:
        cur = queue.popleft()
        order.append(cur)
        for nxt in sorted(adj.get(cur, ())):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)

    return len(order) == len(nodes), order


class AuditWalLedger:
    """SQLite WAL append-only audit store for blood-bank RAG decisions and invalidations."""

    def __init__(self, db_path: str | Path) -> None:
        self.conn, self.resolved_db_path = open_wal_connection(db_path)
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS rag_audit_trail (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT NOT NULL UNIQUE,
                event_type TEXT NOT NULL,
                actor_role TEXT NOT NULL,
                policy_epoch_hash TEXT NOT NULL,
                decision_status TEXT NOT NULL,
                cited_doc_ids TEXT NOT NULL,
                blocked_doc_ids TEXT NOT NULL,
                invalidated_modules TEXT NOT NULL,
                detail TEXT NOT NULL,
                created_at_utc TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def append_event(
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
        ts = created_at_utc or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        seq_row = self.conn.execute("SELECT COALESCE(MAX(seq), 0) AS m FROM rag_audit_trail").fetchone()
        next_seq = int(seq_row["m"]) + 1
        event_id = f"AUD-{next_seq:05d}-{canonical_sha256([event_type, actor_role, policy_epoch_hash, next_seq])[:8]}"

        self.conn.execute(
            """
            INSERT INTO rag_audit_trail (
                event_id, event_type, actor_role, policy_epoch_hash, decision_status,
                cited_doc_ids, blocked_doc_ids, invalidated_modules, detail, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                event_type,
                actor_role,
                policy_epoch_hash,
                decision_status,
                json.dumps(list(cited_doc_ids), ensure_ascii=False),
                json.dumps(list(blocked_doc_ids), ensure_ascii=False),
                json.dumps(list(invalidated_modules), ensure_ascii=False),
                detail,
                ts,
            ),
        )
        self.conn.commit()
        return AuditTrailEntry(
            event_id=event_id,
            event_type=event_type,
            actor_role=actor_role,
            policy_epoch_hash=policy_epoch_hash,
            decision_status=decision_status,
            cited_doc_ids=tuple(cited_doc_ids),
            blocked_doc_ids=tuple(blocked_doc_ids),
            invalidated_modules=tuple(invalidated_modules),
            detail=detail,
            created_at_utc=ts,
        )

    def fetch_entries(self, limit: int = 100) -> list[AuditTrailEntry]:
        rows = self.conn.execute(
            """
            SELECT event_id, event_type, actor_role, policy_epoch_hash, decision_status,
                   cited_doc_ids, blocked_doc_ids, invalidated_modules, detail, created_at_utc
            FROM rag_audit_trail
            ORDER BY seq ASC
            LIMIT ?
            """,
            (max(1, limit),),
        ).fetchall()
        return [
            AuditTrailEntry(
                event_id=row["event_id"],
                event_type=row["event_type"],
                actor_role=row["actor_role"],
                policy_epoch_hash=row["policy_epoch_hash"],
                decision_status=row["decision_status"],
                cited_doc_ids=tuple(json.loads(row["cited_doc_ids"])),
                blocked_doc_ids=tuple(json.loads(row["blocked_doc_ids"])),
                invalidated_modules=tuple(json.loads(row["invalidated_modules"])),
                detail=row["detail"],
                created_at_utc=row["created_at_utc"],
            )
            for row in rows
        ]

    def export_manifest(self, target_path: str | Path, report: AuditSummaryReport) -> Path:
        return atomic_write_json(target_path, report.to_dict())
