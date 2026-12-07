"""Tests for the confidence-calibration batch release subsystem.

Covers the product invariants from the task brief:
* per-component old/new scope adjudication (overall improvement vs. rare-component support);
* label withdrawal propagation so dependent batches never serve new reports;
* crash-interrupted release with exactly-once idempotent retry;
* failed/in-progress switch keeps reports and archives on the same valid batch;
* end-to-end pipeline traceability between per-sentence confidence and the archive.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from blood_bank_rag.blood_rag_audit import BloodRagAuditService
from blood_bank_rag.calibration_batch_release import (
    BatchStatus,
    CalibrationBatch,
    CalibrationLabel,
    CalibrationReleaseService,
    ComponentCalibrationStat,
    LabelStatus,
    ReleaseStatus,
    ScopeDecision,
    adjudicate_scope,
)
from blood_bank_rag.calibration_release import (
    CalibrationReleaseService as AliasCalibrationReleaseService,
)
from blood_bank_rag.core import BloodBankError, ReasonCode, load_json_file
from blood_bank_rag.pipeline import BloodBankRAGPipeline
from blood_bank_rag.server import BloodBankHTTPApp

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"


def _batch(
    batch_id: str,
    *,
    temperature: float = 1.35,
    status: str = BatchStatus.READY,
    overall_error: float = 0.1,
    stats: dict[str, tuple[int, float]] | None = None,
    deps: tuple[str, ...] = (),
    parent: str | None = None,
    min_labels: int | None = None,
) -> CalibrationBatch:
    stats = stats or {
        "RBC": (200, 0.08),
        "FFP": (150, 0.09),
        "Cryo": (80, 0.10),
    }
    policy = {"min_component_labels": min_labels} if min_labels is not None else {}
    return CalibrationBatch(
        batch_id=batch_id,
        temperature=temperature,
        status=status,
        sequence=1 if batch_id.endswith("V1") else 2,
        overall_error_rate=overall_error,
        component_stats=tuple(
            ComponentCalibrationStat(component=c, label_count=n, error_rate=e)
            for c, (n, e) in stats.items()
        ),
        label_dependencies=deps,
        parent_batch_id=parent,
        scope_policy=policy,
    )


class TestScopeAdjudication(unittest.TestCase):
    def test_new_overall_better_but_rare_component_under_support_keeps_old(self) -> None:
        old = _batch(
            "CAL-OLD-V1",
            temperature=1.35,
            status=BatchStatus.ACTIVE,
            overall_error=0.09,
            stats={"RBC": (400, 0.08), "FFP": (300, 0.09), "Cryo": (120, 0.09)},
        )
        new = _batch(
            "CAL-NEW-V2",
            temperature=1.12,
            status=BatchStatus.READY,
            overall_error=0.05,
            stats={"RBC": (520, 0.04), "FFP": (410, 0.05), "Cryo": (6, 0.02)},
            parent="CAL-OLD-V1",
        )
        decision = adjudicate_scope(new, old, min_component_labels=20)
        self.assertIsInstance(decision, ScopeDecision)
        mapping = decision.component_map()
        self.assertEqual(mapping["RBC"], "CAL-NEW-V2")
        self.assertEqual(mapping["FFP"], "CAL-NEW-V2")
        # Rare component with 6 labels below the floor stays on the proven baseline.
        self.assertEqual(mapping["Cryo"], "CAL-OLD-V1")
        cryo = next(a for a in decision.assignments if a.component == "Cryo")
        self.assertEqual(cryo.reason_code, "OLD_RARE_COMPONENT_INSUFFICIENT_LABELS")
        self.assertEqual(cryo.new_label_count, 6)
        rbc = next(a for a in decision.assignments if a.component == "RBC")
        self.assertEqual(rbc.reason_code, "NEW_VERIFIED_IMPROVEMENT")
        self.assertAlmostEqual(rbc.temperature, 1.12)
        # Unknown components conservatively default to the incumbent.
        self.assertEqual(decision.assignment_for("MysteryComponent").batch_id, "CAL-OLD-V1")

    def test_support_floor_is_configurable_and_flips_rare_component(self) -> None:
        old = _batch("OLD", status=BatchStatus.ACTIVE, stats={"Cryo": (120, 0.09)})
        new = _batch("NEW", temperature=1.0, stats={"Cryo": (6, 0.02)})
        strict = adjudicate_scope(new, old, min_component_labels=20)
        self.assertEqual(strict.batch_for("Cryo"), "OLD")
        loose = adjudicate_scope(new, old, min_component_labels=5)
        self.assertEqual(loose.batch_for("Cryo"), "NEW")

    def test_supported_but_worse_new_batch_keeps_old(self) -> None:
        old = _batch("OLD", status=BatchStatus.ACTIVE, stats={"RBC": (300, 0.05)})
        new = _batch("NEW", stats={"RBC": (300, 0.09)})
        decision = adjudicate_scope(new, old, min_component_labels=20)
        assignment = decision.assignment_for("RBC")
        self.assertEqual(assignment.batch_id, "OLD")
        self.assertEqual(assignment.reason_code, "OLD_NEW_BATCH_NOT_BETTER")

    def test_dict_payloads_and_blocked_new_batch(self) -> None:
        old_dict = {
            "batch_id": "OLD-D", "temperature": 1.35, "status": "ACTIVE",
            "component_stats": [{"component": "RBC", "label_count": 100, "error_rate": 0.08}],
        }
        new_dict = {
            "batch_id": "NEW-D", "temperature": 1.1, "status": "BLOCKED",
            "component_stats": [{"component": "RBC", "label_count": 200, "error_rate": 0.03}],
        }
        decision = adjudicate_scope(new_dict, old_dict, min_component_labels=20)
        self.assertEqual(decision.batch_for("RBC"), "OLD-D")
        self.assertEqual(decision.assignment_for("RBC").reason_code, "OLD_NEW_BATCH_UNUSABLE")

    def test_catalog_seed_adjudicates_expected_split(self) -> None:
        catalog = load_json_file(SAMPLE_DIR / "calibration_batches.json")
        batches = {b["batch_id"]: CalibrationBatch.from_dict(b) for b in catalog["batches"]}
        decision = adjudicate_scope(
            batches["CAL-NEW-2026Q4"], batches["CAL-BASELINE-2026Q3"], min_component_labels=20
        )
        mapping = decision.component_map()
        for component in ("RBC", "FFP", "Platelets", "NAT_ELISA", "WholeBlood"):
            self.assertEqual(mapping[component], "CAL-NEW-2026Q4", component)
        self.assertEqual(mapping["Cryo"], "CAL-BASELINE-2026Q3")
        self.assertTrue(decision.plan_hash.startswith(("0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "a", "b", "c", "d", "e", "f")))
        self.assertEqual(len(decision.plan_hash), 64)


class TestCalibrationReleaseLifecycle(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="calib_test_")
        self.db_path = Path(self._tmp.name) / "calibration.sqlite3"
        self.audit = BloodRagAuditService(self.db_path)
        self.svc = CalibrationReleaseService(
            self.db_path,
            config={"min_component_labels": 20},
            audit_service=self.audit,
            sample_dir=SAMPLE_DIR,
        )

    def tearDown(self) -> None:
        self.svc.close()
        self.audit.close()
        self._tmp.cleanup()

    def test_alias_package_resolves_same_service_class(self) -> None:
        self.assertIs(AliasCalibrationReleaseService, CalibrationReleaseService)

    def test_seed_catalog_and_baseline_effective(self) -> None:
        seed = self.svc.seed_default_catalog()
        self.assertTrue(seed["seeded"])
        self.assertEqual(seed["batch_count"], 2)
        self.assertEqual(seed["label_count"], 31)
        current = self.svc.current_batch()
        self.assertEqual(current.batch_id, "CAL-BASELINE-2026Q3")
        self.assertAlmostEqual(current.temperature, 1.35)
        plan = self.svc.active_scope_decision()
        self.assertIsNotNone(plan)
        self.assertEqual(plan.default_batch_id, "CAL-BASELINE-2026Q3")
        # Seeding again is idempotent and keeps the same pointer.
        again = self.svc.seed_default_catalog()
        self.assertEqual(again["batch_count"], 2)
        self.assertEqual(self.svc.current_batch().batch_id, "CAL-BASELINE-2026Q3")

    def test_register_validates_temperature_and_unknown_batch(self) -> None:
        with self.assertRaises(BloodBankError) as ctx:
            self.svc.register_batch(_batch("BAD-T", temperature=0.0))
        self.assertEqual(ctx.exception.code, ReasonCode.INVALID_ARGUMENT)
        with self.assertRaises(BloodBankError) as ctx2:
            self.svc.get_batch("MISSING")
        self.assertEqual(ctx2.exception.code, ReasonCode.CALIBRATION_BATCH_NOT_FOUND)

    def test_normal_release_commits_scope_and_supersedes_previous(self) -> None:
        self.svc.seed_default_catalog()
        receipt = self.svc.release_batch("CAL-NEW-2026Q4", idempotency_key="release-normal")
        self.assertEqual(receipt.status, ReleaseStatus.COMPLETED)
        self.assertTrue(receipt.committed)
        self.assertTrue(receipt.applied)
        self.assertEqual(self.svc.current_batch().batch_id, "CAL-NEW-2026Q4")
        old = self.svc.get_batch("CAL-BASELINE-2026Q3")
        self.assertEqual(old.status, BatchStatus.SUPERSEDED)
        new = self.svc.get_batch("CAL-NEW-2026Q4")
        self.assertEqual(new.status, BatchStatus.ACTIVE)
        plan = self.svc.active_scope_decision()
        self.assertEqual(plan.component_map()["Cryo"], "CAL-BASELINE-2026Q3")
        self.assertEqual(plan.component_map()["RBC"], "CAL-NEW-2026Q4")
        # Releasing the already-active batch is an idempotent no-op replay.
        replay = self.svc.release_batch("CAL-NEW-2026Q4")
        self.assertTrue(replay.already_completed)
        self.assertFalse(replay.applied)

    def test_interrupted_release_retry_takes_effect_exactly_once(self) -> None:
        self.svc.seed_default_catalog()
        interrupted = self.svc.release_batch(
            "CAL-NEW-2026Q4", interrupt=True, idempotency_key="once-key"
        )
        self.assertEqual(interrupted.status, ReleaseStatus.INTERRUPTED)
        self.assertFalse(interrupted.committed)
        # Effective pointer and active plan stay on the baseline while switch is unfinished.
        self.assertEqual(self.svc.current_batch().batch_id, "CAL-BASELINE-2026Q3")
        snapshot = self.svc.begin_report_snapshot(components=["RBC", "Cryo"])
        self.assertEqual(snapshot.effective_batch_id, "CAL-BASELINE-2026Q3")
        self.assertEqual(snapshot.choice_for("RBC").batch_id, "CAL-BASELINE-2026Q3")
        self.assertEqual(snapshot.choice_for("Cryo").batch_id, "CAL-BASELINE-2026Q3")
        self.assertEqual(self.svc.get_batch("CAL-NEW-2026Q4").status, BatchStatus.RELEASING)

        # First retry performs the single switch.
        first_retry = self.svc.retry_release(interrupted.release_id)
        self.assertEqual(first_retry.status, ReleaseStatus.COMPLETED)
        self.assertTrue(first_retry.applied)
        self.assertEqual(self.svc.current_batch().batch_id, "CAL-NEW-2026Q4")

        # Second retry is a pure replay: no second effect.
        second_retry = self.svc.retry_release(interrupted.release_id)
        self.assertEqual(second_retry.status, ReleaseStatus.COMPLETED)
        self.assertFalse(second_retry.applied)
        self.assertTrue(second_retry.already_completed)
        self.assertEqual(self.svc.current_batch().batch_id, "CAL-NEW-2026Q4")

        # Replaying the original idempotent release key likewise applies nothing new.
        key_replay = self.svc.release_batch("CAL-NEW-2026Q4", idempotency_key="once-key")
        self.assertTrue(key_replay.already_completed)
        self.assertFalse(key_replay.applied)

        # Exactly one RELEASED audit event for the logical release (interrupt/fail are separate).
        trail = self.audit.summarize(limit=500).entries
        released = [e for e in trail if e.event_type == "CALIBRATION_BATCH_RELEASED"]
        interrupted_events = [e for e in trail if e.event_type == "CALIBRATION_RELEASE_INTERRUPTED"]
        self.assertEqual(len(released), 1)
        self.assertEqual(len(interrupted_events), 1)

    def test_retry_survives_reopen_like_a_crash_recovery(self) -> None:
        self.svc.seed_default_catalog()
        interrupted = self.svc.release_batch("CAL-NEW-2026Q4", interrupt=True)
        release_id = interrupted.release_id
        self.svc.close()
        self.audit.close()

        audit2 = BloodRagAuditService(self.db_path)
        svc2 = CalibrationReleaseService(self.db_path, config={"min_component_labels": 20}, audit_service=audit2)
        try:
            self.assertEqual(svc2.current_batch().batch_id, "CAL-BASELINE-2026Q3")
            recovered = svc2.retry_release(release_id)
            self.assertTrue(recovered.applied)
            self.assertEqual(svc2.current_batch().batch_id, "CAL-NEW-2026Q4")
            # Another retry after reopen is still a no-op.
            again = svc2.retry_release(release_id)
            self.assertFalse(again.applied)
        finally:
            svc2.close()
            audit2.close()
            # Recreate handles for tearDown.
            self.audit = BloodRagAuditService(self.db_path)
            self.svc = CalibrationReleaseService(self.db_path, config={"min_component_labels": 20}, audit_service=self.audit)

    def test_failed_switch_keeps_previous_batch_and_retry_recovers(self) -> None:
        self.svc.seed_default_catalog()
        with self.assertRaises(BloodBankError) as ctx:
            self.svc.release_batch("CAL-NEW-2026Q4", simulate_failure=True, idempotency_key="fail-key")
        self.assertEqual(ctx.exception.code, ReasonCode.CALIBRATION_SWITCH_FAILED)
        release_id = ctx.exception.details["release_id"]
        self.assertEqual(self.svc.current_batch().batch_id, "CAL-BASELINE-2026Q3")
        self.assertEqual(self.svc.get_batch("CAL-NEW-2026Q4").status, BatchStatus.READY)
        attempt = self.svc.get_release(release_id)
        self.assertEqual(attempt.status, ReleaseStatus.FAILED)
        snapshot = self.svc.begin_report_snapshot(components=["RBC"])
        self.assertEqual(snapshot.choice_for("RBC").batch_id, "CAL-BASELINE-2026Q3")

        recovered = self.svc.retry_release(release_id)
        self.assertTrue(recovered.applied)
        self.assertEqual(self.svc.current_batch().batch_id, "CAL-NEW-2026Q4")

    def test_unfinished_release_blocks_second_distinct_release(self) -> None:
        self.svc.seed_default_catalog()
        interrupted = self.svc.release_batch("CAL-NEW-2026Q4", interrupt=True)
        with self.assertRaises(BloodBankError) as ctx:
            self.svc.release_batch("CAL-NEW-2026Q4")
        self.assertEqual(ctx.exception.code, ReasonCode.CALIBRATION_RELEASE_CONFLICT)
        self.assertEqual(ctx.exception.details["release_id"], interrupted.release_id)
        # Recovery goes through the explicit retry path.
        recovered = self.svc.retry_release(batch_id="CAL-NEW-2026Q4")
        self.assertTrue(recovered.applied)
        self.assertEqual(self.svc.current_batch().batch_id, "CAL-NEW-2026Q4")

    def test_same_idempotency_key_resumes_interrupted_release(self) -> None:
        self.svc.seed_default_catalog()
        interrupted = self.svc.release_batch(
            "CAL-NEW-2026Q4", interrupt=True, idempotency_key="resume-key-1"
        )
        self.assertEqual(interrupted.status, ReleaseStatus.INTERRUPTED)
        resumed = self.svc.release_batch("CAL-NEW-2026Q4", idempotency_key="resume-key-1")
        self.assertEqual(resumed.status, ReleaseStatus.COMPLETED)
        self.assertTrue(resumed.applied)
        # A later replay with the same key is a no-op.
        replay = self.svc.release_batch("CAL-NEW-2026Q4", idempotency_key="resume-key-1")
        self.assertTrue(replay.already_completed)
        self.assertFalse(replay.applied)

    def test_custom_batches_governed_by_explicit_fixture(self) -> None:
        old = _batch("B-OLD", status=BatchStatus.ACTIVE, stats={"RBC": (100, 0.10)}, deps=("LBL-O-1",))
        new = _batch(
            "B-NEW", temperature=1.05, status=BatchStatus.READY, stats={"RBC": (120, 0.05)},
            deps=("LBL-N-1",), parent="B-OLD",
        )
        self.svc.register_batch(old)
        self.svc.register_batch(new)
        self.svc.register_label(CalibrationLabel(label_id="LBL-O-1", component="RBC"))
        self.svc.register_label(CalibrationLabel(label_id="LBL-N-1", component="RBC"))
        receipt = self.svc.release_batch("B-NEW")
        self.assertEqual(receipt.current_batch_id, "B-NEW")
        self.assertEqual(self.svc.current_batch().batch_id, "B-NEW")
        self.assertEqual(self.svc.active_scope_decision().assignment_for("RBC").batch_id, "B-NEW")


class TestLabelWithdrawalPropagation(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="calib_wd_")
        self.db_path = Path(self._tmp.name) / "wd.sqlite3"
        self.audit = BloodRagAuditService(self.db_path)
        self.svc = CalibrationReleaseService(
            self.db_path, config={"min_component_labels": 20}, audit_service=self.audit, sample_dir=SAMPLE_DIR
        )
        self.svc.seed_default_catalog()
        self.svc.release_batch("CAL-NEW-2026Q4")

    def tearDown(self) -> None:
        self.svc.close()
        self.audit.close()
        self._tmp.cleanup()

    def test_withdrawing_new_batch_label_blocks_new_batch_and_repairs_pointer(self) -> None:
        self.assertEqual(self.svc.current_batch().batch_id, "CAL-NEW-2026Q4")
        receipt = self.svc.withdraw_label("CAL-LBL-Q4-RBC-01", reason="mislabeled annotation")
        self.assertEqual(receipt.status, LabelStatus.WITHDRAWN)
        self.assertIn("CAL-NEW-2026Q4", receipt.blocked_batch_ids)
        self.assertEqual(receipt.previous_effective_batch_id, "CAL-NEW-2026Q4")
        self.assertEqual(receipt.new_effective_batch_id, "CAL-BASELINE-2026Q3")
        self.assertEqual(self.svc.get_batch("CAL-NEW-2026Q4").status, BatchStatus.BLOCKED)
        self.assertEqual(self.svc.current_batch().batch_id, "CAL-BASELINE-2026Q3")
        # Every routing choice after withdrawal names only usable batches.
        snapshot = self.svc.begin_report_snapshot(components=["RBC", "FFP", "Cryo"])
        for component in ("RBC", "FFP", "Cryo"):
            choice = snapshot.choice_for(component)
            batch = self.svc.get_batch(choice.batch_id)
            self.assertNotEqual(batch.status, BatchStatus.BLOCKED)
            self.assertEqual(choice.batch_id, "CAL-BASELINE-2026Q3")
        # Withdrawal is recorded in the audit ledger.
        events = [
            e for e in self.audit.summarize(limit=500).entries
            if e.event_type == "CALIBRATION_LABEL_WITHDRAWN"
        ]
        self.assertEqual(len(events), 1)
        self.assertIn("CAL-NEW-2026Q4", events[0].blocked_doc_ids)

    def test_withdrawing_incumbent_rare_label_falls_back_to_active_new_batch(self) -> None:
        # Baseline V1 still serves Cryo under the split plan after V2 release.
        plan = self.svc.active_scope_decision()
        self.assertEqual(plan.assignment_for("Cryo").batch_id, "CAL-BASELINE-2026Q3")
        receipt = self.svc.withdraw_label("CAL-LBL-Q3-CRYO-01", reason="rare Cryo label retracted")
        self.assertIn("CAL-BASELINE-2026Q3", receipt.blocked_batch_ids)
        # V2 (current effective) does not depend on the withdrawn Q3 label, so pointer stays V2.
        self.assertEqual(self.svc.current_batch().batch_id, "CAL-NEW-2026Q4")
        snapshot = self.svc.begin_report_snapshot(components=["Cryo", "RBC"])
        cryo_choice = snapshot.choice_for("Cryo")
        rbc_choice = snapshot.choice_for("RBC")
        self.assertEqual(cryo_choice.batch_id, "CAL-NEW-2026Q4")
        self.assertEqual(rbc_choice.batch_id, "CAL-NEW-2026Q4")
        cryo_batch = self.svc.get_batch("CAL-BASELINE-2026Q3")
        self.assertEqual(cryo_batch.status, BatchStatus.BLOCKED)
        # The snapshot overlay records the forced fallback and never returns the blocked batch.
        self.assertTrue(any(o["component"] == "Cryo" for o in snapshot.overlays))
        trace = snapshot.build_trace(
            role="LabQC",
            query_timestamp="2026-10-12T10:00:00Z",
            query_text="Cryo rare component check",
            report=_FakeReport([cryo_choice.batch_id, rbc_choice.batch_id]),
            epoch_hash="ep",
        )
        self.assertTrue(trace["consistency"]["all_sentence_batches_authorized"])
        self.assertEqual(trace["consistency"]["mismatched_batch_ids"], [])

    def test_withdrawal_propagation_persists_across_reopen(self) -> None:
        self.svc.withdraw_label("CAL-LBL-Q4-FFP-01")
        self.svc.close()
        self.audit.close()
        svc2 = CalibrationReleaseService(self.db_path, config={"min_component_labels": 20}, sample_dir=SAMPLE_DIR)
        try:
            self.assertEqual(svc2.get_batch("CAL-NEW-2026Q4").status, BatchStatus.BLOCKED)
            self.assertEqual(svc2.current_batch().batch_id, "CAL-BASELINE-2026Q3")
            label = svc2.get_label("CAL-LBL-Q4-FFP-01")
            self.assertEqual(label.status, "WITHDRAWN")
        finally:
            svc2.close()
            self.audit = BloodRagAuditService(self.db_path)
            self.svc = CalibrationReleaseService(self.db_path, config={"min_component_labels": 20}, audit_service=self.audit, sample_dir=SAMPLE_DIR)


class _FakeVerdict:
    def __init__(self, batch_id: str | None) -> None:
        self.sentence_index = 1
        self.calibration_batch_id = batch_id
        self.calibration_temperature = 1.35
        self.calibration_batch_digest = "d"
        self.calibrated_confidence = 0.9
        self.grounded = True
        self.status_code = "GROUNDED_OK"


class _FakeReport:
    def __init__(self, batch_ids: list[str | None]) -> None:
        self.sentence_verdicts = [_FakeVerdict(b) for b in batch_ids]


class TestPipelineReportTraceability(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="calib_pipe_")
        self.db_path = Path(self._tmp.name) / "pipe.sqlite3"
        self.pipe = BloodBankRAGPipeline(db_path=self.db_path)

    def tearDown(self) -> None:
        self.pipe.close()
        self._tmp.cleanup()

    def _ask_rbc(self, ts: str = "2026-10-12T09:30:00Z") -> dict:
        return self.pipe.ask(
            role="LabQC",
            turns=[{"turn_id": 1, "text": "第3袋悬浮红细胞（RBC）升温至＋８．５℃持续40分钟能否放行？"}],
            query_timestamp=ts,
        )

    def test_default_report_sentences_and_archive_share_baseline_batch(self) -> None:
        res = self._ask_rbc()
        report = res["compliance_report"]
        self.assertEqual(report["overall_status"], "COMPLIANT_GROUNDED")
        for verdict in report["sentence_verdicts"]:
            self.assertEqual(verdict["calibration_batch_id"], "CAL-BASELINE-2026Q3")
            self.assertAlmostEqual(verdict["calibration_temperature"], 1.35)
        trace = res["calibration_trace"]
        self.assertEqual(trace["effective_batch_id"], "CAL-BASELINE-2026Q3")
        self.assertTrue(trace["consistency"]["report_archive_batch_consistent"])
        self.assertEqual(trace["report_id"], res["calibration_archive"]["report_id"])
        archives = self.pipe.calibration_service.list_archives()
        self.assertGreaterEqual(len(archives), 1)
        archived = archives[-1]
        self.assertEqual(archived.effective_batch_id, trace["effective_batch_id"])
        self.assertEqual(
            archived.trace["sentence_batch_ids"],
            [v["calibration_batch_id"] for v in report["sentence_verdicts"]],
        )
        # The audit trail detail carries the batch id for operational traceability.
        trail = self.pipe.audit_service.summarize(limit=50).entries
        query_events = [e for e in trail if e.event_type == "COMPLIANCE_QUERY"]
        self.assertTrue(any("CAL-BASELINE-2026Q3" in e.detail for e in query_events))

    def test_interrupted_switch_report_and_archive_stay_on_old_batch(self) -> None:
        interrupted = self.pipe.calibration_service.release_batch(
            "CAL-NEW-2026Q4", interrupt=True, idempotency_key="pipe-interrupt"
        )
        res = self._ask_rbc(ts="2026-10-12T09:40:00Z")
        trace = res["calibration_trace"]
        self.assertEqual(trace["effective_batch_id"], "CAL-BASELINE-2026Q3")
        self.assertTrue(all(b == "CAL-BASELINE-2026Q3" for b in trace["sentence_batch_ids"] if b))
        self.assertNotIn("CAL-NEW-2026Q4", trace["sentence_batch_ids"])
        archive = self.pipe.calibration_service.list_archives()[-1]
        self.assertEqual(archive.effective_batch_id, "CAL-BASELINE-2026Q3")
        self.assertEqual(archive.trace["snapshot_id"], trace["snapshot_id"])

        # Retry completes exactly once; subsequent reports use the adjudicated split scope.
        retry = self.pipe.calibration_service.retry_release(interrupted.release_id)
        self.assertTrue(retry.applied)
        res_after = self._ask_rbc(ts="2026-10-12T09:41:00Z")
        trace_after = res_after["calibration_trace"]
        self.assertEqual(trace_after["effective_batch_id"], "CAL-NEW-2026Q4")
        self.assertTrue(all(b == "CAL-NEW-2026Q4" for b in trace_after["sentence_batch_ids"] if b))
        self.assertEqual(trace_after["scope_plan"]["component_batch_map"]["RBC"], "CAL-NEW-2026Q4")
        self.assertEqual(trace_after["scope_plan"]["component_batch_map"]["Cryo"], "CAL-BASELINE-2026Q3")
        # A second retry changes nothing.
        again = self.pipe.calibration_service.retry_release(interrupted.release_id)
        self.assertFalse(again.applied)

    def test_failed_switch_report_still_uses_valid_previous_batch(self) -> None:
        with self.assertRaises(BloodBankError):
            self.pipe.calibration_service.release_batch("CAL-NEW-2026Q4", simulate_failure=True)
        res = self._ask_rbc(ts="2026-10-12T09:50:00Z")
        trace = res["calibration_trace"]
        self.assertEqual(trace["effective_batch_id"], "CAL-BASELINE-2026Q3")
        self.assertTrue(trace["consistency"]["report_archive_batch_consistent"])
        self.assertEqual(
            self.pipe.calibration_service.list_archives()[-1].effective_batch_id,
            "CAL-BASELINE-2026Q3",
        )

    def test_withdrawn_dependent_batch_never_used_in_new_report_or_archive(self) -> None:
        self.pipe.calibration_service.release_batch("CAL-NEW-2026Q4")
        self.pipe.calibration_service.withdraw_label("CAL-LBL-Q4-RBC-03", reason="retracted")
        res = self._ask_rbc(ts="2026-10-12T10:00:00Z")
        trace = res["calibration_trace"]
        self.assertEqual(trace["effective_batch_id"], "CAL-BASELINE-2026Q3")
        self.assertTrue(all(b != "CAL-NEW-2026Q4" for b in trace["sentence_batch_ids"] if b))
        archive = self.pipe.calibration_service.list_archives()[-1]
        self.assertEqual(archive.effective_batch_id, "CAL-BASELINE-2026Q3")
        self.assertTrue(archive.trace["consistency"]["report_archive_batch_consistent"])

    def test_archive_manifest_export_and_report_lookup(self) -> None:
        res = self._ask_rbc()
        report_id = res["calibration_trace"]["report_id"]
        export_path = Path(self._tmp.name) / "nested" / "calibration_archive_manifest.json"
        exported = self.pipe.calibration_service.export_archive_manifest(export_path)
        self.assertTrue(exported.is_file())
        manifest = json.loads(exported.read_text(encoding="utf-8"))
        self.assertEqual(manifest["manifest_type"], "calibration_report_archive/v1")
        self.assertGreaterEqual(manifest["archive_count"], 1)
        self.assertEqual(manifest["archives"][-1]["report_id"], report_id)
        fetched = self.pipe.calibration_service.get_archive_by_report(report_id)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.effective_batch_id, "CAL-BASELINE-2026Q3")

    def test_http_calibration_routes_and_ground_trace(self) -> None:
        app = BloodBankHTTPApp(db_path=Path(self._tmp.name) / "http_calib.sqlite3")
        try:
            code, health = app.dispatch("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["calibration_batch_id"], "CAL-BASELINE-2026Q3")

            code, routes = app.dispatch("GET", "/routes")
            self.assertEqual(code, 200)
            self.assertGreaterEqual(len(routes["routes"]), 15)
            self.assertTrue(any(r["path"] == "/api/v1/blood/calibration/release" for r in routes["routes"]))

            code, decision = app.dispatch(
                "POST", "/api/v1/blood/calibration/scope", {"new_batch_id": "CAL-NEW-2026Q4"}
            )
            self.assertEqual(code, 200)
            self.assertEqual(decision["component_batch_map"]["Cryo"], "CAL-BASELINE-2026Q3")

            code, receipt = app.dispatch(
                "POST", "/api/v1/blood/calibration/release",
                {"batch_id": "CAL-NEW-2026Q4", "interrupt": True, "idempotency_key": "http-once"},
            )
            self.assertEqual(code, 200)
            self.assertEqual(receipt["status"], ReleaseStatus.INTERRUPTED)

            code, ask = app.dispatch(
                "POST", "/api/v1/blood/pipeline/ask",
                {"role": "LabQC", "turns": [{"turn_id": 1, "text": "RBC 超温 40 分钟能否放行？"}]},
            )
            self.assertEqual(code, 200)
            self.assertEqual(ask["calibration_trace"]["effective_batch_id"], "CAL-BASELINE-2026Q3")
            report_id = ask["calibration_trace"]["report_id"]
            code, single_archive = app.dispatch(
                "GET", f"/api/v1/blood/calibration/archive?report_id={report_id}"
            )
            self.assertEqual(code, 200)
            self.assertEqual(single_archive["report_id"], report_id)
            self.assertTrue(
                single_archive["calibration_trace"]["consistency"]["report_archive_batch_consistent"]
            )

            code, retry = app.dispatch(
                "POST", "/api/v1/blood/calibration/retry", {"release_id": receipt["release_id"]}
            )
            self.assertEqual(code, 200)
            self.assertTrue(retry["applied"])
            code, retry_again = app.dispatch(
                "POST", "/api/v1/blood/calibration/retry", {"release_id": receipt["release_id"]}
            )
            self.assertEqual(code, 200)
            self.assertFalse(retry_again["applied"])

            code, withdrawal = app.dispatch(
                "POST", "/api/v1/blood/calibration/labels/withdraw",
                {"label_id": "CAL-LBL-Q4-FFP-01", "reason": "http withdraw"},
            )
            self.assertEqual(code, 200)
            self.assertIn("CAL-NEW-2026Q4", withdrawal["blocked_batch_ids"])

            code, archives = app.dispatch("GET", "/api/v1/blood/calibration/archive?limit=10")
            self.assertEqual(code, 200)
            self.assertTrue(archives["archives"])

            code, ground = app.dispatch(
                "POST", "/api/v1/blood/ground/verify",
                {
                    "query_text": "RBC 2-6℃ 储存是否合规？",
                    "evidences": [
                        {
                            "clause_id": "SOP-RBC-CC-01-V2#C1",
                            "doc_id": "SOP-RBC-CC-01-V2",
                            "component": "RBC",
                            "text": "悬浮红细胞（RBC）储存温度必须控制在 2-6℃。",
                            "bm25_raw": 5.0,
                            "dense_cosine": 0.7,
                            "fused_score": 1.0,
                        }
                    ],
                    "draft_sentences": ["悬浮红细胞（RBC）储存温度必须控制在 2-6℃。"],
                },
            )
            self.assertEqual(code, 200)
            self.assertEqual(ground["overall_status"], "COMPLIANT_GROUNDED")
            self.assertIsNotNone(ground["sentence_verdicts"][0]["calibration_batch_id"])
            self.assertTrue(ground["calibration_trace"]["consistency"]["report_archive_batch_consistent"])

            # Unknown batch maps to 404 with the structured reason code.
            code, body = app.dispatch(
                "POST", "/api/v1/blood/calibration/release", {"batch_id": "GHOST-BATCH"}
            )
            self.assertEqual(code, 404)
            self.assertEqual(body["error_code"], ReasonCode.CALIBRATION_BATCH_NOT_FOUND.value)
        finally:
            app.close()


if __name__ == "__main__":
    unittest.main()
