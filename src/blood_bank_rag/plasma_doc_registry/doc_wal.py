"""SQLite WAL storage with optimistic row-version concurrency control for SOPs and ACLs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from blood_bank_rag.core import (
    BloodBankError,
    ReasonCode,
    canonical_sha256,
    open_wal_connection,
)

from .contracts import RegistryEpochSnapshot, StoredAclRule, StoredSopDocument


class PlasmaDocWalStore:
    """SQLite WAL persistence for SOP revision chains and role ACL policies."""

    def __init__(self, db_path: str | Path, code_version: str = "blood_bank_rag-0.1.0") -> None:
        self.conn, self.resolved_db_path = open_wal_connection(db_path)
        self.code_version = code_version
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sop_documents (
                doc_id TEXT PRIMARY KEY,
                family_id TEXT NOT NULL,
                sop_version INTEGER NOT NULL,
                row_version INTEGER NOT NULL DEFAULT 1,
                title TEXT NOT NULL,
                department TEXT NOT NULL,
                component TEXT NOT NULL,
                effective_from TEXT NOT NULL,
                effective_to TEXT,
                status TEXT NOT NULL,
                superseded_by TEXT,
                sensitivity TEXT NOT NULL,
                allowed_roles_json TEXT NOT NULL,
                clauses_json TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS acl_policies (
                rule_id TEXT PRIMARY KEY,
                row_version INTEGER NOT NULL DEFAULT 1,
                role TEXT NOT NULL,
                department TEXT NOT NULL,
                sensitivity TEXT NOT NULL,
                effect TEXT NOT NULL,
                priority INTEGER NOT NULL,
                updated_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS registry_epoch (
                singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                epoch_hash TEXT NOT NULL,
                acl_hash TEXT NOT NULL,
                revision_hash TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def _now_utc(self) -> str:
        return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    def seed_corpus_and_acl(
        self,
        documents: list[dict[str, Any]],
        acl_rules: list[dict[str, Any]],
    ) -> RegistryEpochSnapshot:
        """Seed initial SOP documents and ACL rules idempotently if tables are empty."""
        now = self._now_utc()
        doc_count = int(self.conn.execute("SELECT COUNT(*) AS c FROM sop_documents").fetchone()["c"])
        rule_count = int(self.conn.execute("SELECT COUNT(*) AS c FROM acl_policies").fetchone()["c"])

        if doc_count == 0:
            for doc in documents:
                self.conn.execute(
                    """
                    INSERT INTO sop_documents (
                        doc_id, family_id, sop_version, row_version, title, department,
                        component, effective_from, effective_to, status, superseded_by,
                        sensitivity, allowed_roles_json, clauses_json, updated_at_utc
                    ) VALUES (?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(doc["doc_id"]),
                        str(doc["family_id"]),
                        int(doc["version"]),
                        str(doc["title"]),
                        str(doc["department"]),
                        str(doc["component"]),
                        str(doc["effective_from"]),
                        doc.get("effective_to"),
                        str(doc["status"]).upper(),
                        doc.get("superseded_by"),
                        str(doc["sensitivity"]),
                        json.dumps(list(doc.get("allowed_roles", [])), ensure_ascii=False),
                        json.dumps(list(doc.get("clauses", [])), ensure_ascii=False),
                        now,
                    ),
                )

        if rule_count == 0:
            for rule in acl_rules:
                self.conn.execute(
                    """
                    INSERT INTO acl_policies (
                        rule_id, row_version, role, department, sensitivity, effect, priority, updated_at_utc
                    ) VALUES (?, 1, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(rule["rule_id"]),
                        str(rule["role"]),
                        str(rule["department"]),
                        str(rule["sensitivity"]),
                        str(rule["effect"]).upper(),
                        int(rule.get("priority", 10)),
                        now,
                    ),
                )

        self.conn.commit()
        return self._recompute_and_store_epoch()

    def list_documents(self) -> list[StoredSopDocument]:
        rows = self.conn.execute(
            "SELECT * FROM sop_documents ORDER BY family_id ASC, sop_version ASC, doc_id ASC"
        ).fetchall()
        return [
            StoredSopDocument(
                doc_id=row["doc_id"],
                family_id=row["family_id"],
                sop_version=int(row["sop_version"]),
                row_version=int(row["row_version"]),
                title=row["title"],
                department=row["department"],
                component=row["component"],
                effective_from=row["effective_from"],
                effective_to=row["effective_to"],
                status=row["status"],
                superseded_by=row["superseded_by"],
                sensitivity=row["sensitivity"],
                allowed_roles=tuple(json.loads(row["allowed_roles_json"])),
                clauses=tuple(json.loads(row["clauses_json"])),
            )
            for row in rows
        ]

    def list_acl_rules(self) -> list[StoredAclRule]:
        rows = self.conn.execute("SELECT * FROM acl_policies ORDER BY rule_id ASC").fetchall()
        return [
            StoredAclRule(
                rule_id=row["rule_id"],
                row_version=int(row["row_version"]),
                role=row["role"],
                department=row["department"],
                sensitivity=row["sensitivity"],
                effect=row["effect"],
                priority=int(row["priority"]),
            )
            for row in rows
        ]

    def _recompute_and_store_epoch(self) -> RegistryEpochSnapshot:
        docs = self.list_documents()
        rules = self.list_acl_rules()
        acl_hash = canonical_sha256([r.to_dict() for r in rules])
        revision_hash = canonical_sha256([
            {
                "doc_id": d.doc_id,
                "row_version": d.row_version,
                "status": d.status,
                "superseded_by": d.superseded_by,
                "effective_from": d.effective_from,
                "effective_to": d.effective_to,
            }
            for d in docs
        ])
        epoch_hash = canonical_sha256({
            "code_version": self.code_version,
            "acl_hash": acl_hash,
            "revision_hash": revision_hash,
        })
        now = self._now_utc()
        self.conn.execute(
            """
            INSERT INTO registry_epoch (singleton_id, epoch_hash, acl_hash, revision_hash, updated_at_utc)
            VALUES (1, ?, ?, ?, ?)
            ON CONFLICT(singleton_id) DO UPDATE SET
                epoch_hash = excluded.epoch_hash,
                acl_hash = excluded.acl_hash,
                revision_hash = excluded.revision_hash,
                updated_at_utc = excluded.updated_at_utc
            """,
            (epoch_hash, acl_hash, revision_hash, now),
        )
        self.conn.commit()
        return RegistryEpochSnapshot(
            epoch_hash=epoch_hash,
            acl_hash=acl_hash,
            revision_hash=revision_hash,
            doc_count=len(docs),
            rule_count=len(rules),
        )

    def current_epoch(self) -> RegistryEpochSnapshot:
        row = self.conn.execute("SELECT * FROM registry_epoch WHERE singleton_id = 1").fetchone()
        if row is None:
            return self._recompute_and_store_epoch()
        doc_count = int(self.conn.execute("SELECT COUNT(*) AS c FROM sop_documents").fetchone()["c"])
        rule_count = int(self.conn.execute("SELECT COUNT(*) AS c FROM acl_policies").fetchone()["c"])
        return RegistryEpochSnapshot(
            epoch_hash=row["epoch_hash"],
            acl_hash=row["acl_hash"],
            revision_hash=row["revision_hash"],
            doc_count=doc_count,
            rule_count=rule_count,
        )

    def optimistic_revoke_sop(
        self,
        doc_id: str,
        expected_row_version: int,
        superseded_by: str | None = None,
        new_status: str = "REVOKED",
    ) -> tuple[int, RegistryEpochSnapshot, RegistryEpochSnapshot]:
        """Revoke or supersede a SOP document using optimistic row_version locking."""
        status_upper = new_status.upper()
        if status_upper not in {"REVOKED", "SUPERSEDED", "ACTIVE"}:
            raise BloodBankError(ReasonCode.INVALID_ARGUMENT, f"Invalid SOP status: {new_status!r}")

        prev_epoch = self.current_epoch()
        now = self._now_utc()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            cur = self.conn.execute(
                """
                UPDATE sop_documents
                SET status = ?, superseded_by = ?, row_version = row_version + 1, updated_at_utc = ?
                WHERE doc_id = ? AND row_version = ?
                """,
                (status_upper, superseded_by, now, doc_id, expected_row_version),
            )
            if cur.rowcount != 1:
                existing = self.conn.execute(
                    "SELECT row_version, status FROM sop_documents WHERE doc_id = ?",
                    (doc_id,),
                ).fetchone()
                self.conn.rollback()
                if existing is None:
                    raise BloodBankError(
                        ReasonCode.INVALID_ARGUMENT,
                        f"SOP document {doc_id!r} not found in WAL registry.",
                    )
                raise BloodBankError(
                    ReasonCode.STALE_VERSION_CONFLICT,
                    f"Optimistic version mismatch on {doc_id}: expected v{expected_row_version}, actual v{existing['row_version']}.",
                    {
                        "doc_id": doc_id,
                        "expected_row_version": expected_row_version,
                        "actual_row_version": int(existing["row_version"]),
                        "current_status": existing["status"],
                    },
                )
            self.conn.commit()
        except Exception:
            if self.conn.in_transaction:
                self.conn.rollback()
            raise

        new_epoch = self._recompute_and_store_epoch()
        return expected_row_version + 1, prev_epoch, new_epoch

    def optimistic_update_acl_rule(
        self,
        rule_id: str,
        expected_row_version: int,
        effect: str,
        priority: int | None = None,
    ) -> tuple[int, RegistryEpochSnapshot, RegistryEpochSnapshot]:
        """Mutate an ACL rule using optimistic row_version locking."""
        eff_upper = effect.upper()
        if eff_upper not in {"ALLOW", "DENY"}:
            raise BloodBankError(ReasonCode.INVALID_ARGUMENT, f"Invalid ACL effect: {effect!r}")

        prev_epoch = self.current_epoch()
        now = self._now_utc()
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            if priority is None:
                cur = self.conn.execute(
                    """
                    UPDATE acl_policies
                    SET effect = ?, row_version = row_version + 1, updated_at_utc = ?
                    WHERE rule_id = ? AND row_version = ?
                    """,
                    (eff_upper, now, rule_id, expected_row_version),
                )
            else:
                cur = self.conn.execute(
                    """
                    UPDATE acl_policies
                    SET effect = ?, priority = ?, row_version = row_version + 1, updated_at_utc = ?
                    WHERE rule_id = ? AND row_version = ?
                    """,
                    (eff_upper, int(priority), now, rule_id, expected_row_version),
                )
            if cur.rowcount != 1:
                existing = self.conn.execute(
                    "SELECT row_version, effect FROM acl_policies WHERE rule_id = ?",
                    (rule_id,),
                ).fetchone()
                self.conn.rollback()
                if existing is None:
                    raise BloodBankError(
                        ReasonCode.INVALID_ARGUMENT,
                        f"ACL rule {rule_id!r} not found in WAL registry.",
                    )
                raise BloodBankError(
                    ReasonCode.STALE_VERSION_CONFLICT,
                    f"Optimistic version mismatch on ACL {rule_id}: expected v{expected_row_version}, actual v{existing['row_version']}.",
                    {
                        "rule_id": rule_id,
                        "expected_row_version": expected_row_version,
                        "actual_row_version": int(existing["row_version"]),
                        "current_effect": existing["effect"],
                    },
                )
            self.conn.commit()
        except Exception:
            if self.conn.in_transaction:
                self.conn.rollback()
            raise

        new_epoch = self._recompute_and_store_epoch()
        return expected_row_version + 1, prev_epoch, new_epoch
