"""Service facade for confidence-calibration batch registration, release, scope routing, and archive.

Lifecycle overview
------------------
* Batches are registered with per-component validation evidence and governed-label dependencies.
* ``release_batch`` persists a ``RELEASING`` attempt and flips the single effective pointer in one
  atomic transaction.  ``interrupt=True`` (or a ``fault`` hook / ``simulate_failure``) leaves a
  recoverable ``INTERRUPTED``/``FAILED`` attempt while the effective pointer keeps pointing at the
  previous valid batch.
* ``retry_release`` resumes an unfinished attempt; the switch is guarded by a compare-and-set
  pointer update and a committed flag, so repeating the retry (or replaying the idempotency key)
  applies the switch at most once and returns the completed receipt without side effects.
* ``withdraw_label`` marks dependent batches ``BLOCKED`` and repairs the effective pointer / active
  scope plan so no new report can use a batch built on a withdrawn annotation.
* ``begin_report_snapshot`` captures one immutable effective-batch/scope view per report; the same
  view drives every sentence confidence and the archive record, guaranteeing they name one valid
  batch set.
"""

from __future__ import annotations

import threading
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from blood_bank_rag.clause_ground_checker.contracts import CalibrationChoice
from blood_bank_rag.core import (
    BloodBankError,
    ReasonCode,
    atomic_write_json,
    canonical_sha256,
    load_json_file,
)

from .contracts import (
    BatchStatus,
    CalibrationArchiveRecord,
    CalibrationBatch,
    CalibrationLabel,
    LabelStatus,
    LabelWithdrawalReceipt,
    ReleaseReceipt,
    ReleaseStatus,
    ScopeAssignment,
    ScopeDecision,
)
from .scope import (
    DEFAULT_MIN_COMPONENT_LABELS,
    adjudicate_scope,
    utc_now_iso,
)
from .store import CalibrationReleaseWalStore

_FALLBACK_REASON_WITHDRAWN = "FALLBACK_AFTER_DEPENDENCY_LABEL_WITHDRAWN"
_TRACE_VERSION = "calibration-trace/v1"


class CalibrationReportSnapshot:
    """Immutable per-report routing view shared by sentence verification and the archive."""

    def __init__(
        self,
        *,
        snapshot_id: str,
        created_at_utc: str,
        effective_batch_id: str,
        effective_temperature: float,
        effective_digest: str,
        plan: ScopeDecision | None,
        assignments: dict[str, ScopeAssignment],
        choices: dict[str, CalibrationChoice],
        overlays: list[dict[str, Any]],
        used_components: set[str],
        batch_lookup: Callable[[str], CalibrationBatch | None],
    ) -> None:
        self.snapshot_id = snapshot_id
        self.created_at_utc = created_at_utc
        self.effective_batch_id = effective_batch_id
        self.effective_temperature = effective_temperature
        self.effective_digest = effective_digest
        self.plan = plan
        self._assignments = assignments
        self._choices = choices
        self.overlays = overlays
        self._used_components = used_components
        self._batch_lookup = batch_lookup

    def choice_for(self, component: str) -> CalibrationChoice:
        """Return the calibration choice for a cited evidence component (router callback)."""
        component = str(component or "UNKNOWN")
        self._used_components.add(component)
        choice = self._choices.get(component)
        if choice is None and self.plan is not None:
            assignment = self.plan.assignment_for(component)
            choice = assignment.to_choice()
            self._choices[component] = choice
            self._assignments[component] = assignment
        if choice is None:
            choice = CalibrationChoice(
                batch_id=self.effective_batch_id,
                temperature=self.effective_temperature,
                digest=self.effective_digest,
                reason="DEFAULT_EFFECTIVE_BATCH",
                component=component,
            )
        return choice

    def applied_assignments(self) -> list[ScopeAssignment]:
        return [self._assignments[c] for c in sorted(self._used_components) if c in self._assignments]

    def build_trace(
        self,
        *,
        role: str,
        query_timestamp: str,
        query_text: str,
        report: Any,
        epoch_hash: str,
    ) -> dict[str, Any]:
        """Assemble the exact trace dict embedded in the report and stored in the archive."""
        verdicts = list(getattr(report, "sentence_verdicts", ()) or ())
        sentence_calibrations = [
            {
                "sentence_index": v.sentence_index,
                "calibration_batch_id": v.calibration_batch_id,
                "calibration_temperature": v.calibration_temperature,
                "calibration_batch_digest": v.calibration_batch_digest,
                "calibrated_confidence": v.calibrated_confidence,
                "grounded": v.grounded,
                "status_code": v.status_code,
            }
            for v in verdicts
        ]
        sentence_batch_ids = [v.calibration_batch_id for v in verdicts]
        used_batch_ids = sorted({bid for bid in sentence_batch_ids if bid})

        authorized = {self.effective_batch_id}
        for assignment in self.applied_assignments():
            authorized.add(assignment.batch_id)
        mismatched = sorted(bid for bid in used_batch_ids if bid not in authorized)

        referenced = set(used_batch_ids) | {self.effective_batch_id}
        for assignment in self._assignments.values():
            referenced.add(assignment.batch_id)
        manifests: dict[str, Any] = {}
        for bid in sorted(referenced):
            if not bid:
                continue
            batch = self._batch_lookup(bid)
            if batch is None:
                manifests[bid] = {"batch_id": bid, "available": False}
                continue
            manifests[bid] = {
                "batch_id": batch.batch_id,
                "status": batch.status,
                "temperature": batch.temperature,
                "digest": batch.digest,
                "sequence": batch.sequence,
                "version": batch.version,
                "overall_error_rate": batch.overall_error_rate,
                "overall_ece": batch.overall_ece,
                "label_dataset_id": batch.label_dataset_id,
                "label_dependencies": list(batch.label_dependencies),
                "component_stats": [s.to_dict() for s in batch.component_stats],
                "available_for_new_reports": batch.status in BatchStatus.USABLE,
            }

        trace: dict[str, Any] = {
            "trace_version": _TRACE_VERSION,
            "snapshot_id": self.snapshot_id,
            "generated_at_utc": self.created_at_utc,
            "actor_role": role,
            "query_timestamp_utc": query_timestamp,
            "epoch_hash": epoch_hash,
            "effective_batch_id": self.effective_batch_id,
            "effective_temperature": self.effective_temperature,
            "effective_batch_digest": self.effective_digest,
            "scope_plan": self.plan.to_dict() if self.plan is not None else None,
            "applied_scope": [a.to_dict() for a in self.applied_assignments()],
            "withdrawal_overlays": list(self.overlays),
            "sentence_calibrations": sentence_calibrations,
            "sentence_batch_ids": sentence_batch_ids,
            "unique_sentence_batch_ids": used_batch_ids,
            "batch_manifests": manifests,
            "consistency": {
                "effective_batch_id": self.effective_batch_id,
                "plan_id": self.plan.decision_id if self.plan is not None else "",
                "plan_hash": self.plan.plan_hash if self.plan is not None else "",
                "authorized_batch_ids": sorted(authorized),
                "mismatched_batch_ids": mismatched,
                "all_sentence_batches_authorized": not mismatched,
                "report_archive_batch_consistent": not mismatched,
            },
            "query_fingerprint": canonical_sha256([role, query_timestamp, query_text]),
        }
        return trace


class CalibrationReleaseService:
    """Manages calibration batch releases, scope routing, label withdrawal, and report archives."""

    def __init__(
        self,
        db_path: str | Path,
        config: dict[str, Any] | None = None,
        audit_service: Any | None = None,
        sample_dir: str | Path | None = None,
    ) -> None:
        self._config = config or {}
        self._audit = audit_service
        self._sample_dir = Path(sample_dir) if sample_dir else None
        self._store = CalibrationReleaseWalStore(db_path)
        self._lock = threading.RLock()

    # ------------------------------------------------------------- properties
    @property
    def db_path(self) -> Path:
        return self._store.resolved_db_path

    def close(self) -> None:
        self._store.close()

    def _now(self) -> str:
        return utc_now_iso()

    def _audit_event(
        self,
        event_type: str,
        decision_status: str,
        detail: str,
        *,
        blocked_batch_ids: tuple[str, ...] | list[str] = (),
        invalidated_modules: tuple[str, ...] | list[str] = (),
    ) -> None:
        if self._audit is None:
            return
        state = self._store.get_state()
        marker = f"calibration:{state.get('current_batch_id') or 'none'}"
        try:
            self._audit.record_event(
                event_type=event_type,
                actor_role="TransfusionDirector",
                policy_epoch_hash=marker,
                decision_status=decision_status,
                blocked_doc_ids=tuple(blocked_batch_ids),
                invalidated_modules=tuple(invalidated_modules),
                detail=detail,
            )
        except Exception:
            # Audit ledger failures must not corrupt the release state machine.
            pass

    # ------------------------------------------------------------- registration
    def register_batch(self, batch: CalibrationBatch | dict[str, Any]) -> CalibrationBatch:
        """Register (or idempotently re-register) a calibration batch definition."""
        with self._lock:
            existing_id = batch.batch_id if isinstance(batch, CalibrationBatch) else str(
                batch.get("batch_id") or batch.get("id") or ""
            )
            existing = self._store.get_batch(existing_id) if existing_id else None
            now = self._now()
            if isinstance(batch, CalibrationBatch):
                candidate = batch
            else:
                candidate = CalibrationBatch.from_dict(batch, now=now)
            if not candidate.batch_id:
                raise BloodBankError(ReasonCode.INVALID_ARGUMENT, "Calibration batch requires batch_id.")
            if candidate.temperature <= 0 or candidate.temperature > 10:
                raise BloodBankError(
                    ReasonCode.INVALID_ARGUMENT,
                    f"Calibration temperature must be in (0, 10], got {candidate.temperature}.",
                    {"batch_id": candidate.batch_id},
                )
            digest = candidate.digest or canonical_sha256(candidate.content_payload())
            if existing is not None:
                # Never overwrite a batch that has already entered the release lifecycle.
                if existing.status in {BatchStatus.ACTIVE, BatchStatus.SUPERSEDED, BatchStatus.RELEASING}:
                    return existing
                candidate = replace(
                    candidate,
                    digest=digest,
                    created_at_utc=existing.created_at_utc or candidate.created_at_utc or now,
                    updated_at_utc=now,
                )
            else:
                candidate = replace(
                    candidate,
                    digest=digest,
                    created_at_utc=candidate.created_at_utc or now,
                    updated_at_utc=now,
                )
            self._store.upsert_batch(candidate)
            if candidate.label_dependencies:
                self._store.replace_batch_label_links(candidate.batch_id, candidate.label_dependencies)
            return self._store.get_batch(candidate.batch_id)  # type: ignore[return-value]

    # Backward/alias naming for callers that prefer "calibration batch" vocabulary.
    register_calibration_batch = register_batch

    def register_label(self, label: CalibrationLabel | dict[str, Any]) -> CalibrationLabel:
        with self._lock:
            now = self._now()
            candidate = label if isinstance(label, CalibrationLabel) else CalibrationLabel.from_dict(label, now=now)
            existing = self._store.get_label(candidate.label_id)
            if existing is not None and existing.status == LabelStatus.WITHDRAWN:
                # A withdrawn annotation can never be silently re-registered as active.
                return existing
            candidate = replace(
                candidate,
                created_at_utc=candidate.created_at_utc or (existing.created_at_utc if existing else now),
                updated_at_utc=now,
            )
            self._store.upsert_label(candidate)
            return candidate

    def register_labels(self, labels: list[CalibrationLabel | dict[str, Any]]) -> tuple[CalibrationLabel, ...]:
        return tuple(self.register_label(item) for item in labels)

    def seed_default_catalog(self, catalog_path: str | Path | None = None) -> dict[str, Any]:
        """Seed the bundled calibration catalog (baseline + rare-component-challenged new batch)."""
        path = Path(catalog_path) if catalog_path else None
        if path is None:
            configured = self._config.get("seed_file")
            if configured:
                candidate = Path(str(configured))
                path = candidate if candidate.is_absolute() else (self._sample_dir / candidate if self._sample_dir else candidate)
            else:
                path = (self._sample_dir or Path(__file__).resolve().parents[3] / "sample_data") / "calibration_batches.json"
        if not path.is_file():
            return {"seeded": False, "reason": "catalog_not_found", "path": str(path)}
        catalog = load_json_file(path)
        with self._lock:
            existing_batches = self._store.list_batches()
            if not existing_batches:
                for raw_label in catalog.get("labels", []):
                    self.register_label(raw_label)
                for raw_batch in catalog.get("batches", []):
                    self.register_batch(raw_batch)
            active_id = str(catalog.get("seed_active_batch_id") or "")
            state = self._store.get_state()
            if not state["current_batch_id"]:
                if not active_id:
                    active_batch = next((b for b in self._store.list_batches() if b.status == BatchStatus.ACTIVE), None)
                    active_id = active_batch.batch_id if active_batch else ""
                if active_id:
                    active_batch = self._store.get_batch(active_id)
                    if active_batch is not None:
                        decision = adjudicate_scope(replace(active_batch, status=BatchStatus.ACTIVE), None)
                        self._store.insert_plan(decision, release_id="SEED-CATALOG")
                        self._store.initialize_state(active_id, decision.decision_id, self._now())
            return {
                "seeded": True,
                "path": str(path),
                "batch_count": len(self._store.list_batches()),
                "label_count": len(self._store.list_labels()),
                "active_batch_id": self._store.get_state()["current_batch_id"],
            }

    # ------------------------------------------------------------------ queries
    def get_batch(self, batch_id: str) -> CalibrationBatch:
        batch = self._store.get_batch(str(batch_id))
        if batch is None:
            raise BloodBankError(
                ReasonCode.CALIBRATION_BATCH_NOT_FOUND,
                f"Calibration batch {batch_id!r} is not registered.",
                {"batch_id": str(batch_id)},
            )
        return batch

    def find_batch(self, batch_id: str) -> CalibrationBatch | None:
        return self._store.get_batch(str(batch_id))

    def list_batches(self) -> list[CalibrationBatch]:
        return self._store.list_batches()

    def list_labels(self) -> list[CalibrationLabel]:
        return self._store.list_labels()

    def get_label(self, label_id: str) -> CalibrationLabel | None:
        return self._store.get_label(str(label_id))

    def list_releases(self, limit: int = 100) -> list[ReleaseReceipt]:
        return self._store.list_attempts(limit=limit)

    def get_release(self, release_id: str) -> ReleaseReceipt:
        receipt = self._store.get_attempt(str(release_id))
        if receipt is None:
            raise BloodBankError(
                ReasonCode.CALIBRATION_BATCH_NOT_FOUND,
                f"Release attempt {release_id!r} not found.",
                {"release_id": str(release_id)},
            )
        return receipt

    def current_batch(self) -> CalibrationBatch:
        state = self._store.get_state()
        current_id = state["current_batch_id"]
        if not current_id:
            batches = self._store.list_batches()
            if batches:
                return batches[0]
            raise BloodBankError(
                ReasonCode.INVALID_ARGUMENT,
                "No calibration batch has been released or seeded.",
            )
        return self.get_batch(current_id)

    # Alias used by pipeline/HTTP for readability.
    current_effective_batch = current_batch

    def active_scope_decision(self) -> ScopeDecision | None:
        state = self._store.get_state()
        if state["active_plan_id"]:
            plan = self._store.get_plan(state["active_plan_id"])
            if plan is not None:
                return plan
        return self._store.latest_plan()

    def adjudicate_scope(
        self,
        new_batch_id: str | CalibrationBatch | dict[str, Any],
        old_batch_id: str | CalibrationBatch | dict[str, Any] | None = None,
        *,
        min_component_labels: int | None = None,
        improvement_tolerance: float = 0.0,
    ) -> ScopeDecision:
        """Run the system scope adjudication between two batches without releasing."""
        new_batch = self._resolve_batch_ref(new_batch_id)
        old_batch: CalibrationBatch | None = None
        if old_batch_id is not None:
            old_batch = self._resolve_batch_ref(old_batch_id)
        else:
            state = self._store.get_state()
            if state["current_batch_id"] and state["current_batch_id"] != new_batch.batch_id:
                old_batch = self._store.get_batch(state["current_batch_id"])
        config_min = self._config.get("min_component_labels")
        if min_component_labels is None and config_min is not None:
            min_component_labels = int(config_min)
        return adjudicate_scope(
            new_batch,
            old_batch,
            min_component_labels=min_component_labels if min_component_labels is not None else DEFAULT_MIN_COMPONENT_LABELS,
            improvement_tolerance=float(improvement_tolerance),
        )

    def _resolve_batch_ref(self, ref: str | CalibrationBatch | dict[str, Any]) -> CalibrationBatch:
        if isinstance(ref, CalibrationBatch):
            return ref
        if isinstance(ref, dict):
            return CalibrationBatch.from_dict(ref)
        return self.get_batch(str(ref))

    # ------------------------------------------------------- label withdrawal
    def withdraw_label(
        self,
        label_ref: str | CalibrationLabel | dict[str, Any],
        *,
        reason: str = "Label annotation withdrawn by governance.",
        actor_role: str = "TransfusionDirector",
        withdrawn_at_utc: str | None = None,
    ) -> LabelWithdrawalReceipt:
        """Withdraw a governed label and block every batch that depends on it."""
        with self._lock:
            now = withdrawn_at_utc or self._now()
            if isinstance(label_ref, CalibrationLabel):
                label_id = label_ref.label_id
            elif isinstance(label_ref, dict):
                label_id = str(label_ref.get("label_id") or label_ref.get("annotation_id") or "")
                if label_id and self._store.get_label(label_id) is None:
                    self.register_label(label_ref)
            else:
                label_id = str(label_ref)
            label = self._store.get_label(label_id)
            if label is None:
                raise BloodBankError(
                    ReasonCode.CALIBRATION_BATCH_NOT_FOUND,
                    f"Calibration label {label_id!r} is not registered.",
                    {"label_id": label_id},
                )
            if label.status != LabelStatus.WITHDRAWN:
                self._store.mark_label_withdrawn(label_id, withdrawn_at_utc=now, reason=reason)

            affected_ids = list(self._store.batches_depending_on_label(label_id))
            for batch in self._store.list_batches():
                if label_id in batch.label_dependencies and batch.batch_id not in affected_ids:
                    affected_ids.append(batch.batch_id)
                    self._store.replace_batch_label_links(batch.batch_id, batch.label_dependencies)

            blocked_ids: list[str] = []
            for bid in dict.fromkeys(affected_ids):
                batch = self._store.get_batch(bid)
                if batch is None:
                    continue
                if batch.status != BatchStatus.BLOCKED:
                    self._store.set_batch_status(bid, BatchStatus.BLOCKED, updated_at_utc=now)
                blocked_ids.append(bid)

            state = self._store.get_state()
            previous_effective = state["current_batch_id"]
            new_effective = previous_effective
            new_plan_id = state["active_plan_id"]

            if previous_effective in set(blocked_ids):
                replacement = self._choose_usable_replacement(previous_effective, blocked_ids)
                if replacement is not None:
                    replacement_batch = self._store.get_batch(replacement)
                    decision = adjudicate_scope(
                        replace(replacement_batch, status=BatchStatus.ACTIVE),  # type: ignore[arg-type]
                        None,
                        min_component_labels=int(self._config.get("min_component_labels", DEFAULT_MIN_COMPONENT_LABELS)),
                    )
                    self._store.insert_plan(decision, release_id=f"WITHDRAW-{label_id}")
                    self._store.commit_switch(
                        new_batch_id=replacement,
                        release_id=f"WITHDRAW-{label_id}",
                        plan_id=decision.decision_id,
                        expected_previous_batch_id=previous_effective,
                        now=now,
                    )
                    # The replacement is the restored effective baseline.
                    self._store.set_batch_status(
                        replacement, BatchStatus.ACTIVE, updated_at_utc=now, released_at_utc=now
                    )
                    new_effective = replacement
                    new_plan_id = decision.decision_id
                else:
                    # No usable batch remains: clear the pointer so callers fail loudly rather
                    # than silently serving a withdrawn-dependent batch.
                    self._store.commit_switch(
                        new_batch_id="",
                        release_id=f"WITHDRAW-{label_id}",
                        plan_id="",
                        expected_previous_batch_id=previous_effective,
                        now=now,
                    )
                    new_effective = ""
                    new_plan_id = ""

            receipt = LabelWithdrawalReceipt(
                label_id=label_id,
                status=LabelStatus.WITHDRAWN,
                withdrawn_at_utc=now,
                reason=reason,
                affected_batch_ids=tuple(sorted(set(affected_ids))),
                blocked_batch_ids=tuple(sorted(set(blocked_ids))),
                previous_effective_batch_id=previous_effective,
                new_effective_batch_id=new_effective or None,
            )
            self._audit_event(
                "CALIBRATION_LABEL_WITHDRAWN",
                "LABEL_WITHDRAWN",
                f"Label {label_id} withdrawn: blocked batches={list(receipt.blocked_batch_ids)}; "
                f"effective {previous_effective} -> {new_effective or '<none>'}; reason={reason}",
                blocked_batch_ids=tuple(blocked_ids),
                invalidated_modules=("clause_ground_checker",),
            )
            return receipt

    def _choose_usable_replacement(self, current_id: str, blocked_ids: list[str]) -> str | None:
        current = self._store.get_batch(current_id)
        candidates: list[CalibrationBatch] = []
        if current is not None and current.parent_batch_id:
            parent = self._store.get_batch(current.parent_batch_id)
            if parent is not None and parent.batch_id not in blocked_ids and parent.status in BatchStatus.USABLE:
                candidates.append(parent)
        for batch in reversed(self._store.list_batches()):
            if batch.batch_id in blocked_ids or batch.batch_id == current_id:
                continue
            if batch.status in BatchStatus.USABLE:
                candidates.append(batch)
        for candidate in candidates:
            if candidate.batch_id not in blocked_ids:
                return candidate.batch_id
        return None

    # ------------------------------------------------------------- release FSM
    def release_batch(
        self,
        batch_ref: str | CalibrationBatch | dict[str, Any],
        *,
        idempotency_key: str | None = None,
        actor_role: str = "TransfusionDirector",
        interrupt: bool = False,
        simulate_failure: bool = False,
        fault: Callable[[dict[str, Any]], None] | None = None,
        now: str | None = None,
    ) -> ReleaseReceipt:
        """Start (or idempotently replay) a batch release.

        ``interrupt=True`` persists a recoverable ``INTERRUPTED`` attempt without moving the
        effective pointer; ``simulate_failure=True`` / ``fault`` persist ``FAILED`` and raise a
        :class:`BloodBankError` carrying the ``release_id`` for :meth:`retry_release`.
        """
        with self._lock:
            if isinstance(batch_ref, (CalibrationBatch, dict)):
                batch = self.register_batch(batch_ref)
                batch_id = batch.batch_id
            else:
                batch_id = str(batch_ref)
                batch = self.get_batch(batch_id)

            if idempotency_key:
                existing_keyed = self._store.get_attempt_by_idempotency_key(idempotency_key)
                if existing_keyed is not None:
                    if existing_keyed.status == ReleaseStatus.COMPLETED and existing_keyed.committed:
                        return replace(existing_keyed, applied=False, already_completed=True)
                    return self._resume(existing_keyed, now=now)

            state = self._store.get_state()
            if batch.status == BatchStatus.ACTIVE and state.get("current_batch_id") == batch_id:
                for attempt in reversed(self._store.list_attempts(limit=500)):
                    if attempt.batch_id == batch_id and attempt.status == ReleaseStatus.COMPLETED:
                        return replace(attempt, applied=False, already_completed=True)
                return self._synthesize_completed(batch, now or self._now())

            unfinished = self._store.latest_unfinished_attempt(batch_id)
            if unfinished is not None:
                if idempotency_key and unfinished.idempotency_key == idempotency_key:
                    return self._resume(unfinished, now=now)
                raise BloodBankError(
                    ReasonCode.CALIBRATION_RELEASE_CONFLICT,
                    f"Batch {batch_id!r} already has an unfinished release {unfinished.release_id} "
                    f"(status={unfinished.status}); call retry_release to resume it.",
                    {"batch_id": batch_id, "release_id": unfinished.release_id, "status": unfinished.status},
                )

            timestamp = now or self._now()
            seq = self._store.next_sequence("calibration_release_attempts")
            release_id = f"REL-{seq:05d}-{canonical_sha256([batch_id, idempotency_key or '', str(seq)])[:8]}"
            receipt = ReleaseReceipt(
                release_id=release_id,
                batch_id=batch_id,
                status=ReleaseStatus.RELEASING,
                idempotency_key=idempotency_key,
                attempt_seq=1,
                committed=False,
                previous_batch_id=state.get("current_batch_id"),
                current_batch_id=state.get("current_batch_id"),
                interruption_stage="",
                error_code="",
                error_message="",
                retry_count=0,
                created_at_utc=timestamp,
                updated_at_utc=timestamp,
            )
            self._store.insert_attempt(receipt)
            self._store.set_batch_status(batch_id, BatchStatus.RELEASING, updated_at_utc=timestamp)

            fault_ctx = {"stage": "switch", "release_id": release_id, "batch_id": batch_id}
            if fault is not None:
                try:
                    fault(fault_ctx)
                except Exception as exc:  # injected switch failure
                    return self._fail_attempt(receipt, batch, "SWITCH_FAULT", str(exc), timestamp)
            if simulate_failure:
                return self._fail_attempt(
                    receipt,
                    batch,
                    ReasonCode.CALIBRATION_SWITCH_FAILED.value,
                    "Simulated calibration switch failure before effective pointer commit.",
                    timestamp,
                )
            if interrupt:
                return self._interrupt_attempt(receipt, timestamp)
            return self._commit(receipt, batch, timestamp)

    def retry_release(
        self,
        release_ref: str | ReleaseReceipt | None = None,
        *,
        batch_id: str | None = None,
        idempotency_key: str | None = None,
        now: str | None = None,
    ) -> ReleaseReceipt:
        """Resume an interrupted/failed release.  The switch takes effect at most once."""
        with self._lock:
            receipt: ReleaseReceipt | None = None
            if isinstance(release_ref, ReleaseReceipt):
                receipt = self._store.get_attempt(release_ref.release_id)
            elif isinstance(release_ref, str) and release_ref:
                receipt = self._store.get_attempt(release_ref)
            elif idempotency_key:
                receipt = self._store.get_attempt_by_idempotency_key(idempotency_key)
            elif batch_id:
                receipt = self._store.latest_unfinished_attempt(str(batch_id))
                if receipt is None:
                    for attempt in reversed(self._store.list_attempts(limit=500)):
                        if attempt.batch_id == str(batch_id):
                            receipt = attempt
                            break
            if receipt is None:
                raise BloodBankError(
                    ReasonCode.CALIBRATION_RETRY_NOT_RECOVERABLE,
                    "No recoverable release attempt found for retry.",
                    {"release_ref": str(release_ref), "batch_id": batch_id, "idempotency_key": idempotency_key},
                )
            return self._resume(receipt, now=now)

    # Alias for the operational vocabulary in the requirement.
    retry_interrupted_release = retry_release

    def _resume(self, receipt: ReleaseReceipt, *, now: str | None = None) -> ReleaseReceipt:
        if receipt.status == ReleaseStatus.COMPLETED and receipt.committed:
            # The retry already took effect once; repeating it is a pure no-op replay.
            return replace(receipt, applied=False, already_completed=True)
        timestamp = now or self._now()
        batch = self.get_batch(receipt.batch_id)
        resumed = replace(
            receipt,
            status=ReleaseStatus.RELEASING,
            interruption_stage="switch",
            error_code="",
            error_message="",
            retry_count=int(receipt.retry_count) + (1 if receipt.status in {ReleaseStatus.INTERRUPTED, ReleaseStatus.FAILED} else 0),
            updated_at_utc=timestamp,
        )
        self._store.update_attempt(resumed)
        if batch.status not in {BatchStatus.RELEASING}:
            self._store.set_batch_status(batch.batch_id, BatchStatus.RELEASING, updated_at_utc=timestamp)
        return self._commit(resumed, batch, timestamp)

    def _interrupt_attempt(self, receipt: ReleaseReceipt, now: str) -> ReleaseReceipt:
        updated = replace(
            receipt,
            status=ReleaseStatus.INTERRUPTED,
            interruption_stage="switch",
            updated_at_utc=now,
        )
        self._store.update_attempt(updated)
        self._audit_event(
            "CALIBRATION_RELEASE_INTERRUPTED",
            "RELEASE_INTERRUPTED",
            f"Release {receipt.release_id} for batch {receipt.batch_id} interrupted at switch; "
            f"effective batch remains {receipt.previous_batch_id}. Retry is idempotent.",
            blocked_batch_ids=(receipt.batch_id,),
        )
        return updated

    def _fail_attempt(
        self,
        receipt: ReleaseReceipt,
        batch: CalibrationBatch,
        error_code: str,
        message: str,
        now: str,
    ) -> ReleaseReceipt:
        updated = replace(
            receipt,
            status=ReleaseStatus.FAILED,
            interruption_stage="switch",
            error_code=error_code,
            error_message=message,
            updated_at_utc=now,
            completed_at_utc=now,
        )
        self._store.update_attempt(updated)
        # Roll the target batch back to its pre-release state; the effective pointer never moved.
        prior_status = BatchStatus.READY if batch.status in {BatchStatus.RELEASING, BatchStatus.DRAFT} else batch.status
        if prior_status not in {BatchStatus.ACTIVE, BatchStatus.BLOCKED}:
            self._store.set_batch_status(batch.batch_id, prior_status, updated_at_utc=now)
        self._audit_event(
            "CALIBRATION_RELEASE_FAILED",
            "RELEASE_FAILED",
            f"Release {receipt.release_id} for batch {batch.batch_id} failed: [{error_code}] {message}; "
            f"effective batch remains {receipt.previous_batch_id}.",
            blocked_batch_ids=(batch.batch_id,),
        )
        raise BloodBankError(
            ReasonCode.CALIBRATION_SWITCH_FAILED,
            f"Calibration switch for {batch.batch_id} failed: {message}",
            {"release_id": receipt.release_id, "batch_id": batch.batch_id, "error_code": error_code},
        )

    def _commit(self, receipt: ReleaseReceipt, batch: CalibrationBatch, now: str) -> ReleaseReceipt:
        previous_id = receipt.previous_batch_id
        old_batch = self._store.get_batch(previous_id) if previous_id else None
        min_support = int(self._config.get("min_component_labels", DEFAULT_MIN_COMPONENT_LABELS))
        # Adjudicate against the candidate's content as if it were the incoming effective batch.
        decision = adjudicate_scope(
            replace(batch, status=BatchStatus.ACTIVE),
            old_batch,
            min_component_labels=min_support,
        )
        self._store.insert_plan(decision, release_id=receipt.release_id)

        moved = self._store.commit_switch(
            new_batch_id=batch.batch_id,
            release_id=receipt.release_id,
            plan_id=decision.decision_id,
            expected_previous_batch_id=previous_id,
            now=now,
        )
        if not moved:
            # Another retry/committer already flipped the pointer: exactly-once semantics.
            completed = replace(
                receipt,
                status=ReleaseStatus.COMPLETED,
                committed=True,
                current_batch_id=batch.batch_id,
                interruption_stage="",
                scope_plan_id=decision.decision_id,
                scope_plan_hash=decision.plan_hash,
                updated_at_utc=now,
                completed_at_utc=now,
                applied=False,
                already_completed=True,
            )
            self._store.update_attempt(completed)
            return completed

        self._store.set_batch_status(batch.batch_id, BatchStatus.ACTIVE, updated_at_utc=now, released_at_utc=now)
        if old_batch is not None and old_batch.batch_id != batch.batch_id:
            self._store.set_batch_status(old_batch.batch_id, BatchStatus.SUPERSEDED, updated_at_utc=now)

        completed = replace(
            receipt,
            status=ReleaseStatus.COMPLETED,
            committed=True,
            current_batch_id=batch.batch_id,
            interruption_stage="",
            error_code="",
            error_message="",
            scope_plan_id=decision.decision_id,
            scope_plan_hash=decision.plan_hash,
            updated_at_utc=now,
            completed_at_utc=now,
            applied=True,
            already_completed=False,
        )
        self._store.update_attempt(completed)
        scope_map = decision.component_map()
        self._audit_event(
            "CALIBRATION_BATCH_RELEASED",
            "ACTIVE",
            f"Released {batch.batch_id} (release={receipt.release_id}, plan={decision.decision_id}, "
            f"retry_count={completed.retry_count}); scope={scope_map}.",
            invalidated_modules=("clause_ground_checker",),
        )
        return completed

    def _synthesize_completed(self, batch: CalibrationBatch, now: str) -> ReleaseReceipt:
        state = self._store.get_state()
        return ReleaseReceipt(
            release_id=f"REL-SYNTH-{batch.batch_id}",
            batch_id=batch.batch_id,
            status=ReleaseStatus.COMPLETED,
            idempotency_key=None,
            attempt_seq=1,
            committed=True,
            previous_batch_id=batch.parent_batch_id,
            current_batch_id=state.get("current_batch_id") or batch.batch_id,
            scope_plan_id=state.get("active_plan_id") or "",
            created_at_utc=now,
            updated_at_utc=now,
            completed_at_utc=now,
            applied=False,
            already_completed=True,
        )

    # ------------------------------------------------------------- report view
    def begin_report_snapshot(
        self,
        components: str | list[str] | tuple[str, ...] | None = None,
        query_component: str | None = None,
    ) -> CalibrationReportSnapshot:
        """Capture one immutable effective-batch/scope snapshot for an upcoming report."""
        with self._lock:
            now = self._now()
            requested: list[str] = []
            if isinstance(components, str):
                requested.append(components)
            elif components:
                requested.extend(str(c) for c in components)
            if query_component and query_component != "UNKNOWN":
                requested.append(str(query_component))
            requested = list(dict.fromkeys(c for c in requested if c))

            state = self._store.get_state()
            effective_id = state.get("current_batch_id") or ""
            effective_batch = self._store.get_batch(effective_id) if effective_id else None
            if effective_batch is None:
                effective_id = effective_id or "CAL-DEFAULT"
                effective_temp = float(self._config.get("calibration_temperature", 1.35))
                effective_digest = ""
            else:
                effective_temp = float(effective_batch.temperature)
                effective_digest = effective_batch.digest

            plan = None
            if state.get("active_plan_id"):
                plan = self._store.get_plan(state["active_plan_id"])
            if plan is None:
                plan = self._store.latest_plan()

            assignments: dict[str, ScopeAssignment] = {}
            choices: dict[str, CalibrationChoice] = {}
            overlays: list[dict[str, Any]] = []

            for component in requested:
                if plan is not None:
                    assignment = plan.assignment_for(component)
                else:
                    assignment = ScopeAssignment(
                        component=component,
                        batch_id=effective_id,
                        temperature=effective_temp,
                        reason_code="DEFAULT_EFFECTIVE_BATCH",
                        reason="No scope plan registered; routing component to effective batch.",
                        digest=effective_digest,
                    )
                routed_batch = self._store.get_batch(assignment.batch_id)
                if (
                    routed_batch is None
                    or routed_batch.status in BatchStatus.UNUSABLE
                ) and assignment.batch_id != effective_id:
                    overlays.append({
                        "component": component,
                        "original_batch_id": assignment.batch_id,
                        "original_reason_code": assignment.reason_code,
                        "fallback_batch_id": effective_id,
                        "reason_code": _FALLBACK_REASON_WITHDRAWN,
                        "detail": (
                            f"Assigned batch {assignment.batch_id} is unavailable "
                            f"(status={routed_batch.status if routed_batch else 'missing'}); "
                            f"falling back to effective batch {effective_id}."
                        ),
                    })
                    assignment = ScopeAssignment(
                        component=component,
                        batch_id=effective_id,
                        temperature=effective_temp,
                        reason_code=_FALLBACK_REASON_WITHDRAWN,
                        reason=overlays[-1]["detail"],
                        new_label_count=assignment.new_label_count,
                        old_label_count=assignment.old_label_count,
                        new_error_rate=assignment.new_error_rate,
                        old_error_rate=assignment.old_error_rate,
                        digest=effective_digest,
                    )
                assignments[component] = assignment
                choices[component] = assignment.to_choice()

            snapshot_id = f"SNAP-{canonical_sha256([now, effective_id, (plan.plan_hash if plan else ''), requested])[:12]}"
            return CalibrationReportSnapshot(
                snapshot_id=snapshot_id,
                created_at_utc=now,
                effective_batch_id=effective_id,
                effective_temperature=effective_temp,
                effective_digest=effective_digest,
                plan=plan,
                assignments=assignments,
                choices=choices,
                overlays=overlays,
                used_components=set(),
                batch_lookup=self._store.get_batch,
            )

    def default_router(self) -> Callable[[str], CalibrationChoice]:
        """Router bound to a fresh snapshot with no pre-requested components (for stateless endpoints)."""
        snapshot = self.begin_report_snapshot(components=[])
        return snapshot.choice_for

    # --------------------------------------------------------------- archive
    def archive_report(
        self,
        trace: dict[str, Any],
        *,
        actor_role: str = "LabQC",
        query_timestamp_utc: str = "",
        epoch_hash: str = "",
    ) -> CalibrationArchiveRecord:
        """Persist the report calibration trace as an immutable archive record."""
        with self._lock:
            now = self._now()
            seq = self._store.next_sequence("calibration_report_archive")
            archive_id = f"ARC-{seq:05d}-{canonical_sha256([str(seq), trace.get('query_fingerprint', ''), now])[:8]}"
            report_id = str(trace.get("report_id") or f"RPT-{seq:06d}-{canonical_sha256(trace)[:10]}")
            trace["report_id"] = report_id
            trace["archive_id"] = archive_id
            trace["archived_at_utc"] = now
            consistency = trace.get("consistency", {}) or {}
            record = CalibrationArchiveRecord(
                archive_id=archive_id,
                report_id=report_id,
                created_at_utc=now,
                actor_role=actor_role,
                query_timestamp_utc=query_timestamp_utc or str(trace.get("query_timestamp_utc", "")),
                epoch_hash=epoch_hash or str(trace.get("epoch_hash", "")),
                effective_batch_id=str(trace.get("effective_batch_id", "")),
                plan_id=str(consistency.get("plan_id") or (trace.get("scope_plan") or {}).get("decision_id", "")),
                plan_hash=str(consistency.get("plan_hash") or (trace.get("scope_plan") or {}).get("plan_hash", "")),
                trace=trace,
            )
            self._store.insert_archive(record)
            return record

    def list_archives(self, limit: int = 100) -> list[CalibrationArchiveRecord]:
        return self._store.list_archives(limit=limit)

    def get_archive_by_report(self, report_id: str) -> CalibrationArchiveRecord | None:
        return self._store.get_archive_by_report(str(report_id))

    def export_archive_manifest(self, export_path: str | Path, limit: int = 1000) -> Path:
        """Atomically export the calibration report archive as a JSON manifest."""
        records = self._store.list_archives(limit=limit)
        manifest = {
            "manifest_type": "calibration_report_archive/v1",
            "exported_at_utc": self._now(),
            "archive_count": len(records),
            "effective_batch_id": self.active_batch_id,
            "archives": [record.to_dict() for record in records],
        }
        return atomic_write_json(export_path, manifest)

    # ----------------------------------------------------------------- summary
    def summary(self) -> dict[str, Any]:
        state = self._store.get_state()
        current = None
        if state.get("current_batch_id"):
            current_batch = self._store.get_batch(state["current_batch_id"])
            if current_batch is not None:
                current = {
                    "batch_id": current_batch.batch_id,
                    "status": current_batch.status,
                    "temperature": current_batch.temperature,
                    "digest": current_batch.digest,
                    "sequence": current_batch.sequence,
                }
        plan = self.active_scope_decision()
        return {
            "current_effective_batch": current,
            "active_plan": plan.to_dict() if plan is not None else None,
            "batch_count": len(self._store.list_batches()),
            "label_count": len(self._store.list_labels()),
            "release_attempt_count": len(self._store.list_attempts(limit=10000)),
            "archive_count": self._store.archive_count(),
            "config": {
                "min_component_labels": int(self._config.get("min_component_labels", DEFAULT_MIN_COMPONENT_LABELS)),
                "calibration_temperature": float(self._config.get("calibration_temperature", 1.35)),
            },
            "db_path": str(self.db_path),
        }

    @property
    def active_batch_id(self) -> str | None:
        return self._store.get_state().get("current_batch_id")

    # ------------------------------------------- naming-compatibility aliases
    create_batch = register_batch
    add_batch = register_batch
    save_batch = register_batch
    publish_batch = release_batch
    publish_calibration_batch = release_batch
    release_calibration = release_batch
    retry = retry_release
    retry_interrupted = retry_release
    withdraw_annotation = withdraw_label
    retract_label = withdraw_label
    revoke_label = withdraw_label
    adjudicate = adjudicate_scope
    resolve_scope = adjudicate_scope
    route_scope = adjudicate_scope
    get_active_batch = current_batch
    active_effective_batch = current_batch


__all__ = ["CalibrationReleaseService", "CalibrationReportSnapshot"]
