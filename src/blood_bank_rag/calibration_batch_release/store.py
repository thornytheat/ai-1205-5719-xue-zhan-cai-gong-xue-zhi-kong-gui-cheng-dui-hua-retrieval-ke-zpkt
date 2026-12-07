"""SQLite WAL store for calibration batches, governed labels, release attempts, and archives.

The store mirrors ``plasma_doc_registry`` conventions: one WAL connection per service,
``CREATE TABLE IF NOT EXISTS`` schemas, JSON payload columns for frozen contracts, and
short ``BEGIN IMMEDIATE`` transactions for the release pointer switch so an interrupted
process can never leave two effective batches.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from blood_bank_rag.core import open_wal_connection

from .contracts import (
    CalibrationArchiveRecord,
    CalibrationBatch,
    CalibrationLabel,
    ReleaseReceipt,
    ScopeDecision,
)


class CalibrationReleaseWalStore:
    """Persistence for the calibration batch release lifecycle."""

    def __init__(self, db_path: str | Path) -> None:
        self.conn, self.resolved_db_path = open_wal_connection(db_path)
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS calibration_batches (
                batch_id TEXT PRIMARY KEY,
                sequence INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                temperature REAL NOT NULL DEFAULT 1.35,
                parent_batch_id TEXT,
                digest TEXT NOT NULL DEFAULT '',
                payload_json TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL,
                released_at_utc TEXT
            );

            CREATE TABLE IF NOT EXISTS calibration_labels (
                label_id TEXT PRIMARY KEY,
                component TEXT NOT NULL DEFAULT 'UNKNOWN',
                dataset_id TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'ACTIVE',
                content_hash TEXT NOT NULL DEFAULT '',
                payload_json TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL,
                withdrawn_at_utc TEXT,
                withdraw_reason TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS calibration_batch_labels (
                batch_id TEXT NOT NULL,
                label_id TEXT NOT NULL,
                PRIMARY KEY (batch_id, label_id)
            );

            CREATE TABLE IF NOT EXISTS calibration_release_attempts (
                release_id TEXT PRIMARY KEY,
                batch_id TEXT NOT NULL,
                idempotency_key TEXT,
                attempt_seq INTEGER NOT NULL DEFAULT 1,
                status TEXT NOT NULL,
                committed INTEGER NOT NULL DEFAULT 0,
                previous_batch_id TEXT,
                current_batch_id TEXT,
                interruption_stage TEXT NOT NULL DEFAULT '',
                error_code TEXT NOT NULL DEFAULT '',
                error_message TEXT NOT NULL DEFAULT '',
                retry_count INTEGER NOT NULL DEFAULT 0,
                receipt_json TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL,
                completed_at_utc TEXT
            );

            CREATE UNIQUE INDEX IF NOT EXISTS ux_calibration_release_idem
                ON calibration_release_attempts(idempotency_key)
                WHERE idempotency_key IS NOT NULL;

            CREATE TABLE IF NOT EXISTS calibration_scope_plans (
                plan_id TEXT PRIMARY KEY,
                release_id TEXT NOT NULL DEFAULT '',
                new_batch_id TEXT NOT NULL,
                old_batch_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS calibration_state (
                singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                current_batch_id TEXT,
                current_release_id TEXT,
                active_plan_id TEXT,
                updated_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS calibration_report_archive (
                archive_id TEXT PRIMARY KEY,
                report_id TEXT NOT NULL UNIQUE,
                created_at_utc TEXT NOT NULL,
                actor_role TEXT NOT NULL,
                query_timestamp_utc TEXT NOT NULL,
                epoch_hash TEXT NOT NULL DEFAULT '',
                effective_batch_id TEXT NOT NULL,
                plan_id TEXT NOT NULL DEFAULT '',
                plan_hash TEXT NOT NULL DEFAULT '',
                payload_json TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # ------------------------------------------------------------------ batches
    def upsert_batch(self, batch: CalibrationBatch) -> None:
        self.conn.execute(
            """
            INSERT INTO calibration_batches (
                batch_id, sequence, status, temperature, parent_batch_id, digest,
                payload_json, created_at_utc, updated_at_utc, released_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(batch_id) DO UPDATE SET
                sequence=excluded.sequence,
                status=excluded.status,
                temperature=excluded.temperature,
                parent_batch_id=excluded.parent_batch_id,
                digest=excluded.digest,
                payload_json=excluded.payload_json,
                updated_at_utc=excluded.updated_at_utc,
                released_at_utc=excluded.released_at_utc
            """,
            (
                batch.batch_id,
                int(batch.sequence),
                batch.status,
                float(batch.temperature),
                batch.parent_batch_id,
                batch.digest,
                json.dumps(batch.to_dict(), ensure_ascii=False),
                batch.created_at_utc,
                batch.updated_at_utc,
                batch.released_at_utc,
            ),
        )
        self.conn.commit()

    def get_batch(self, batch_id: str) -> CalibrationBatch | None:
        row = self.conn.execute(
            "SELECT payload_json FROM calibration_batches WHERE batch_id = ?",
            (batch_id,),
        ).fetchone()
        return CalibrationBatch.from_dict(json.loads(row["payload_json"])) if row else None

    def list_batches(self) -> list[CalibrationBatch]:
        rows = self.conn.execute(
            "SELECT payload_json FROM calibration_batches ORDER BY sequence ASC, created_at_utc ASC, batch_id ASC"
        ).fetchall()
        return [CalibrationBatch.from_dict(json.loads(row["payload_json"])) for row in rows]

    def set_batch_status(
        self,
        batch_id: str,
        status: str,
        *,
        updated_at_utc: str,
        released_at_utc: str | None = None,
    ) -> CalibrationBatch:
        batch = self.get_batch(batch_id)
        if batch is None:
            raise KeyError(batch_id)
        updated = CalibrationBatch(
            batch_id=batch.batch_id,
            temperature=batch.temperature,
            status=status,
            sequence=batch.sequence,
            version=batch.version,
            overall_error_rate=batch.overall_error_rate,
            overall_ece=batch.overall_ece,
            overall_nll=batch.overall_nll,
            component_stats=batch.component_stats,
            label_dependencies=batch.label_dependencies,
            label_dataset_id=batch.label_dataset_id,
            label_set_digest=batch.label_set_digest,
            parent_batch_id=batch.parent_batch_id,
            scope_policy=batch.scope_policy,
            digest=batch.digest,
            created_at_utc=batch.created_at_utc,
            updated_at_utc=updated_at_utc,
            released_at_utc=released_at_utc if released_at_utc is not None else batch.released_at_utc,
            metadata=batch.metadata,
        )
        self.upsert_batch(updated)
        return updated

    def replace_batch_label_links(self, batch_id: str, label_ids: list[str] | tuple[str, ...]) -> None:
        self.conn.execute("DELETE FROM calibration_batch_labels WHERE batch_id = ?", (batch_id,))
        self.conn.executemany(
            "INSERT OR IGNORE INTO calibration_batch_labels (batch_id, label_id) VALUES (?, ?)",
            [(batch_id, label_id) for label_id in dict.fromkeys(label_ids)],
        )
        self.conn.commit()

    def batches_depending_on_label(self, label_id: str) -> list[str]:
        rows = self.conn.execute(
            "SELECT batch_id FROM calibration_batch_labels WHERE label_id = ? ORDER BY batch_id ASC",
            (label_id,),
        ).fetchall()
        return [row["batch_id"] for row in rows]

    # ------------------------------------------------------------------- labels
    def upsert_label(self, label: CalibrationLabel) -> None:
        self.conn.execute(
            """
            INSERT INTO calibration_labels (
                label_id, component, dataset_id, status, content_hash, payload_json,
                created_at_utc, updated_at_utc, withdrawn_at_utc, withdraw_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(label_id) DO UPDATE SET
                component=excluded.component,
                dataset_id=excluded.dataset_id,
                status=excluded.status,
                content_hash=excluded.content_hash,
                payload_json=excluded.payload_json,
                updated_at_utc=excluded.updated_at_utc,
                withdrawn_at_utc=excluded.withdrawn_at_utc,
                withdraw_reason=excluded.withdraw_reason
            """,
            (
                label.label_id,
                label.component,
                label.dataset_id,
                label.status,
                label.content_hash,
                json.dumps(label.to_dict(), ensure_ascii=False),
                label.created_at_utc,
                label.updated_at_utc,
                label.withdrawn_at_utc,
                label.withdraw_reason,
            ),
        )
        self.conn.commit()

    def get_label(self, label_id: str) -> CalibrationLabel | None:
        row = self.conn.execute(
            "SELECT payload_json FROM calibration_labels WHERE label_id = ?",
            (label_id,),
        ).fetchone()
        return CalibrationLabel.from_dict(json.loads(row["payload_json"])) if row else None

    def list_labels(self) -> list[CalibrationLabel]:
        rows = self.conn.execute(
            "SELECT payload_json FROM calibration_labels ORDER BY label_id ASC"
        ).fetchall()
        return [CalibrationLabel.from_dict(json.loads(row["payload_json"])) for row in rows]

    def mark_label_withdrawn(
        self,
        label_id: str,
        *,
        withdrawn_at_utc: str,
        reason: str,
    ) -> CalibrationLabel:
        label = self.get_label(label_id)
        if label is None:
            raise KeyError(label_id)
        updated = CalibrationLabel(
            label_id=label.label_id,
            component=label.component,
            dataset_id=label.dataset_id,
            status="WITHDRAWN",
            content_hash=label.content_hash,
            payload=label.payload,
            created_at_utc=label.created_at_utc,
            updated_at_utc=withdrawn_at_utc,
            withdrawn_at_utc=withdrawn_at_utc,
            withdraw_reason=reason,
        )
        self.upsert_label(updated)
        return updated

    # ----------------------------------------------------------------- attempts
    def insert_attempt(self, receipt: ReleaseReceipt) -> None:
        self.conn.execute(
            """
            INSERT INTO calibration_release_attempts (
                release_id, batch_id, idempotency_key, attempt_seq, status, committed,
                previous_batch_id, current_batch_id, interruption_stage, error_code,
                error_message, retry_count, receipt_json, created_at_utc, updated_at_utc,
                completed_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                receipt.release_id,
                receipt.batch_id,
                receipt.idempotency_key,
                receipt.attempt_seq,
                receipt.status,
                1 if receipt.committed else 0,
                receipt.previous_batch_id,
                receipt.current_batch_id,
                receipt.interruption_stage,
                receipt.error_code,
                receipt.error_message,
                receipt.retry_count,
                json.dumps(receipt.to_dict(), ensure_ascii=False),
                receipt.created_at_utc,
                receipt.updated_at_utc,
                receipt.completed_at_utc,
            ),
        )
        self.conn.commit()

    def update_attempt(self, receipt: ReleaseReceipt) -> None:
        self.conn.execute(
            """
            UPDATE calibration_release_attempts SET
                status=?, committed=?, current_batch_id=?, interruption_stage=?,
                error_code=?, error_message=?, retry_count=?, receipt_json=?,
                updated_at_utc=?, completed_at_utc=?
            WHERE release_id=?
            """,
            (
                receipt.status,
                1 if receipt.committed else 0,
                receipt.current_batch_id,
                receipt.interruption_stage,
                receipt.error_code,
                receipt.error_message,
                receipt.retry_count,
                json.dumps(receipt.to_dict(), ensure_ascii=False),
                receipt.updated_at_utc,
                receipt.completed_at_utc,
                receipt.release_id,
            ),
        )
        self.conn.commit()

    def get_attempt(self, release_id: str) -> ReleaseReceipt | None:
        row = self.conn.execute(
            "SELECT receipt_json FROM calibration_release_attempts WHERE release_id = ?",
            (release_id,),
        ).fetchone()
        return ReleaseReceipt(**json.loads(row["receipt_json"])) if row else None

    def get_attempt_by_idempotency_key(self, key: str) -> ReleaseReceipt | None:
        row = self.conn.execute(
            "SELECT receipt_json FROM calibration_release_attempts WHERE idempotency_key = ? "
            "ORDER BY rowid DESC LIMIT 1",
            (key,),
        ).fetchone()
        return ReleaseReceipt(**json.loads(row["receipt_json"])) if row else None

    def latest_unfinished_attempt(self, batch_id: str) -> ReleaseReceipt | None:
        row = self.conn.execute(
            """
            SELECT receipt_json FROM calibration_release_attempts
            WHERE batch_id = ? AND status IN ('RELEASING', 'INTERRUPTED', 'FAILED')
            ORDER BY rowid DESC LIMIT 1
            """,
            (batch_id,),
        ).fetchone()
        return ReleaseReceipt(**json.loads(row["receipt_json"])) if row else None

    def list_attempts(self, limit: int = 100) -> list[ReleaseReceipt]:
        rows = self.conn.execute(
            "SELECT receipt_json FROM calibration_release_attempts ORDER BY rowid ASC LIMIT ?",
            (max(1, limit),),
        ).fetchall()
        return [ReleaseReceipt(**json.loads(row["receipt_json"])) for row in rows]

    # ------------------------------------------------------------- scope plans
    def insert_plan(self, decision: ScopeDecision, release_id: str) -> None:
        self.conn.execute(
            """
            INSERT INTO calibration_scope_plans (plan_id, release_id, new_batch_id, old_batch_id, payload_json, created_at_utc)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(plan_id) DO UPDATE SET
                release_id=excluded.release_id,
                payload_json=excluded.payload_json,
                created_at_utc=excluded.created_at_utc
            """,
            (
                decision.decision_id,
                release_id,
                decision.new_batch_id,
                decision.old_batch_id,
                json.dumps(decision.to_dict(), ensure_ascii=False),
                decision.generated_at_utc,
            ),
        )
        self.conn.commit()

    def get_plan(self, plan_id: str) -> ScopeDecision | None:
        row = self.conn.execute(
            "SELECT payload_json FROM calibration_scope_plans WHERE plan_id = ?",
            (plan_id,),
        ).fetchone()
        if not row:
            return None
        data = json.loads(row["payload_json"])
        from .contracts import ScopeAssignment

        return ScopeDecision(
            decision_id=data["decision_id"],
            plan_hash=data["plan_hash"],
            generated_at_utc=data["generated_at_utc"],
            new_batch_id=data["new_batch_id"],
            old_batch_id=data["old_batch_id"],
            default_batch_id=data["default_batch_id"],
            policy=data.get("policy", {}),
            assignments=tuple(ScopeAssignment(**a) for a in data["assignments"]),
        )

    def latest_plan(self) -> ScopeDecision | None:
        row = self.conn.execute(
            "SELECT payload_json FROM calibration_scope_plans ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        return self.get_plan(json.loads(row["payload_json"])["decision_id"]) if row else None

    # ------------------------------------------------------------------- state
    def get_state(self) -> dict[str, Any]:
        row = self.conn.execute("SELECT * FROM calibration_state WHERE singleton_id = 1").fetchone()
        if row is None:
            return {"current_batch_id": None, "current_release_id": None, "active_plan_id": None, "updated_at_utc": None}
        return {
            "current_batch_id": row["current_batch_id"],
            "current_release_id": row["current_release_id"],
            "active_plan_id": row["active_plan_id"],
            "updated_at_utc": row["updated_at_utc"],
        }

    def initialize_state(self, current_batch_id: str, plan_id: str, now: str) -> None:
        self.conn.execute(
            """
            INSERT INTO calibration_state (singleton_id, current_batch_id, current_release_id, active_plan_id, updated_at_utc)
            VALUES (1, ?, NULL, ?, ?)
            ON CONFLICT(singleton_id) DO NOTHING
            """,
            (current_batch_id, plan_id, now),
        )
        self.conn.commit()

    def commit_switch(
        self,
        *,
        new_batch_id: str,
        release_id: str,
        plan_id: str,
        expected_previous_batch_id: str | None,
        now: str,
    ) -> bool:
        """Atomically move the effective pointer.

        Returns True when the pointer moved; False when another committer already moved it
        (the caller treats that as an already-applied retry and must not re-apply effects).
        """
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            row = self.conn.execute(
                "SELECT current_batch_id FROM calibration_state WHERE singleton_id = 1"
            ).fetchone()
            actual_previous = row["current_batch_id"] if row else None
            if expected_previous_batch_id is not None and actual_previous != expected_previous_batch_id:
                self.conn.rollback()
                return False
            if actual_previous == new_batch_id:
                # Already switched (e.g. a prior retry committed): idempotent no-op.
                self.conn.rollback()
                return False
            self.conn.execute(
                """
                INSERT INTO calibration_state (singleton_id, current_batch_id, current_release_id, active_plan_id, updated_at_utc)
                VALUES (1, ?, ?, ?, ?)
                ON CONFLICT(singleton_id) DO UPDATE SET
                    current_batch_id=excluded.current_batch_id,
                    current_release_id=excluded.current_release_id,
                    active_plan_id=excluded.active_plan_id,
                    updated_at_utc=excluded.updated_at_utc
                """,
                (new_batch_id, release_id, plan_id, now),
            )
            self.conn.commit()
            return True
        except Exception:
            if self.conn.in_transaction:
                self.conn.rollback()
            raise

    # ----------------------------------------------------------------- archive
    def insert_archive(self, record: CalibrationArchiveRecord) -> None:
        self.conn.execute(
            """
            INSERT INTO calibration_report_archive (
                archive_id, report_id, created_at_utc, actor_role, query_timestamp_utc,
                epoch_hash, effective_batch_id, plan_id, plan_hash, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.archive_id,
                record.report_id,
                record.created_at_utc,
                record.actor_role,
                record.query_timestamp_utc,
                record.epoch_hash,
                record.effective_batch_id,
                record.plan_id,
                record.plan_hash,
                json.dumps(record.to_dict(), ensure_ascii=False),
            ),
        )
        self.conn.commit()

    def archive_count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) AS c FROM calibration_report_archive").fetchone()["c"])

    def list_archives(self, limit: int = 100) -> list[CalibrationArchiveRecord]:
        rows = self.conn.execute(
            "SELECT payload_json FROM calibration_report_archive ORDER BY rowid ASC LIMIT ?",
            (max(1, limit),),
        ).fetchall()
        return [
            CalibrationArchiveRecord(
                archive_id=json.loads(row["payload_json"])["archive_id"],
                report_id=json.loads(row["payload_json"])["report_id"],
                created_at_utc=json.loads(row["payload_json"])["created_at_utc"],
                actor_role=json.loads(row["payload_json"])["actor_role"],
                query_timestamp_utc=json.loads(row["payload_json"])["query_timestamp_utc"],
                epoch_hash=json.loads(row["payload_json"]).get("epoch_hash", ""),
                effective_batch_id=json.loads(row["payload_json"])["effective_batch_id"],
                plan_id=json.loads(row["payload_json"]).get("plan_id", ""),
                plan_hash=json.loads(row["payload_json"]).get("plan_hash", ""),
                trace=json.loads(row["payload_json"])["calibration_trace"],
            )
            for row in rows
        ]

    def get_archive_by_report(self, report_id: str) -> CalibrationArchiveRecord | None:
        row = self.conn.execute(
            "SELECT payload_json FROM calibration_report_archive WHERE report_id = ?",
            (report_id,),
        ).fetchone()
        if not row:
            return None
        data = json.loads(row["payload_json"])
        return CalibrationArchiveRecord(
            archive_id=data["archive_id"],
            report_id=data["report_id"],
            created_at_utc=data["created_at_utc"],
            actor_role=data["actor_role"],
            query_timestamp_utc=data["query_timestamp_utc"],
            epoch_hash=data.get("epoch_hash", ""),
            effective_batch_id=data["effective_batch_id"],
            plan_id=data.get("plan_id", ""),
            plan_hash=data.get("plan_hash", ""),
            trace=data["calibration_trace"],
        )

    def next_sequence(self, table: str) -> int:
        allowed = {"calibration_release_attempts", "calibration_report_archive"}
        if table not in allowed:
            raise ValueError(f"Unsupported sequence table: {table}")
        row = self.conn.execute(f"SELECT COALESCE(MAX(rowid), 0) AS m FROM {table}").fetchone()
        return int(row["m"]) + 1
