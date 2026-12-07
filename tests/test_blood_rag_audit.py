"""Unit tests for blood_rag_audit ( DAG cache lineage & WAL audit manifest)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from blood_bank_rag.blood_rag_audit import BloodRagAuditService, CacheLineageEdge
from blood_bank_rag.core import BloodBankError, ReasonCode


class TestBloodRagAudit(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="blood_audit_test_")
        self.db_path = Path(self._tmp.name) / "audit.sqlite3"
        self.svc = BloodRagAuditService(self.db_path)

    def tearDown(self) -> None:
        self.svc.close()
        self._tmp.cleanup()

    def test_cache_lineage_dag_valid_and_topologically_ordered(self) -> None:
        # Upstream policy producer must strictly precede downstream caches in DAG order.
        ok, order = self.svc.check_lineage_dag()
        self.assertTrue(ok)
        self.assertLess(order.index("plasma_doc_registry"), order.index("station_role_acl"))
        self.assertLess(order.index("plasma_doc_registry"), order.index("sop_revision_gate"))
        self.assertLess(order.index("station_role_acl"), order.index("blood_bm25_dense"))
        self.assertLess(order.index("blood_bm25_dense"), order.index("clause_ground_checker"))

    def test_cyclic_cache_dependency_rejected(self) -> None:
        cyclic = [
            CacheLineageEdge("plasma_doc_registry", "station_role_acl"),
            CacheLineageEdge("station_role_acl", "blood_bm25_dense"),
            CacheLineageEdge("blood_bm25_dense", "plasma_doc_registry"),
        ]
        with self.assertRaises(BloodBankError) as ctx:
            self.svc.check_lineage_dag(cyclic)
        self.assertEqual(ctx.exception.code, ReasonCode.INVALID_ARGUMENT)

    def test_append_query_and_revocation_events_and_summarize(self) -> None:
        e1 = self.svc.record_event(
            event_type="COMPLIANCE_QUERY",
            actor_role="LabQC",
            policy_epoch_hash="ep-a",
            decision_status="COMPLIANT_GROUNDED",
            cited_doc_ids=("SOP-RBC-CC-01-V2",),
            blocked_doc_ids=("SOP-RBC-CC-01-V1",),
            detail="rbc check",
        )
        e2 = self.svc.record_event(
            event_type="COMPLIANCE_QUERY",
            actor_role="CollectionNurse",
            policy_epoch_hash="ep-a",
            decision_status="ACL_OR_TTL_BLOCKED",
            blocked_doc_ids=("SOP-NAT-QUAR-01-V3",),
        )
        e3 = self.svc.record_event(
            event_type="SOP_REVOCATION",
            actor_role="TransfusionDirector",
            policy_epoch_hash="ep-b",
            decision_status="SOP_REVOKED",
            invalidated_modules=("station_role_acl", "sop_revision_gate", "blood_bm25_dense"),
        )
        self.assertTrue(e1.event_id.startswith("AUD-00001-"))
        self.assertTrue(e3.event_id.startswith("AUD-00003-"))

        rep = self.svc.summarize()
        self.assertEqual(rep.total_events, 3)
        self.assertEqual(rep.query_events, 2)
        self.assertEqual(rep.revocation_events, 1)
        self.assertEqual(rep.acl_blocked_events, 1)
        self.assertEqual(rep.latest_epoch_hash, "ep-b")

    def test_atomic_manifest_export_writes_valid_json(self) -> None:
        self.svc.record_event(
            event_type="COMPLIANCE_QUERY",
            actor_role="LabQC",
            policy_epoch_hash="ep-z",
            decision_status="OOD_OUT_OF_SCOPE",
        )
        export_file = Path(self._tmp.name) / "nested" / "audit_manifest.json"
        rep = self.svc.summarize(export_path=export_file)
        self.assertEqual(rep.ood_rejected_events, 1)
        self.assertTrue(export_file.is_file())
        loaded = json.loads(export_file.read_text(encoding="utf-8"))
        self.assertEqual(loaded["ood_rejected_events"], 1)
        self.assertTrue(loaded["dag_valid"])

    def test_audit_persistence_survives_reopen(self) -> None:
        self.svc.record_event(
            event_type="ACL_MUTATION",
            actor_role="TransfusionDirector",
            policy_epoch_hash="ep-reopen",
            decision_status="ACL_DENY",
        )
        self.svc.close()
        reopened = BloodRagAuditService(self.db_path)
        try:
            rep = reopened.summarize()
            self.assertEqual(rep.total_events, 1)
            self.assertEqual(rep.entries[0].policy_epoch_hash, "ep-reopen")
        finally:
            reopened.close()
            # Recreate for tearDown
            self.svc = BloodRagAuditService(self.db_path)

    def test_empty_audit_summary_defaults(self) -> None:
        rep = self.svc.summarize()
        self.assertEqual(rep.total_events, 0)
        self.assertEqual(rep.latest_epoch_hash, "init")
        self.assertTrue(rep.dag_valid)


if __name__ == "__main__":
    unittest.main()
