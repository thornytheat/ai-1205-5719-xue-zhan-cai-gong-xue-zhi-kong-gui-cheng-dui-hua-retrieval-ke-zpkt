"""Unit tests for plasma_doc_registry ( optimistic locking &  cache propagation)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from blood_bank_rag.blood_bm25_dense import BloodDualRetrieverService
from blood_bank_rag.blood_rag_audit import BloodRagAuditService
from blood_bank_rag.core import BloodBankError, ReasonCode
from blood_bank_rag.plasma_doc_registry import PlasmaDocRegistryService
from blood_bank_rag.sop_revision_gate import SopRevisionGateService
from blood_bank_rag.station_role_acl import StationRoleAclService


SAMPLE_DOCS = [
    {
        "doc_id": "SOP-RBC-CC-01-V2",
        "family_id": "SOP-RBC-CC-01",
        "version": 2,
        "title": "RBC Cold Chain V2",
        "department": "ColdChain",
        "component": "RBC",
        "effective_from": "2026-06-01T00:00:00Z",
        "effective_to": None,
        "status": "ACTIVE",
        "superseded_by": None,
        "sensitivity": "STANDARD",
        "allowed_roles": ["LabQC", "ColdChainOps", "TransfusionDirector"],
        "clauses": [{"clause_id": "SOP-RBC-CC-01-V2#C1", "section": "4.1", "text": "RBC 2-6℃"}],
    }
]

SAMPLE_RULES = [
    {
        "rule_id": "ACL-01",
        "role": "ColdChainOps",
        "department": "ColdChain",
        "sensitivity": "STANDARD",
        "effect": "ALLOW",
        "priority": 20,
    }
]


class TestPlasmaDocRegistry(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="blood_reg_test_")
        self.db_path = Path(self._tmp.name) / "registry.sqlite3"
        self.acl = StationRoleAclService()
        self.rev = SopRevisionGateService()
        self.ret = BloodDualRetrieverService()
        self.audit = BloodRagAuditService(self.db_path)
        self.reg = PlasmaDocRegistryService(
            db_path=self.db_path,
            acl_service=self.acl,
            revision_service=self.rev,
            retriever_service=self.ret,
            audit_service=self.audit,
        )
        self.reg.seed_from_dicts(SAMPLE_DOCS, SAMPLE_RULES)

    def tearDown(self) -> None:
        self.reg.close()
        self.audit.close()
        self._tmp.cleanup()

    def test_optimistic_version_lock_blocks_stale_revocation(self) -> None:
        # Concurrent stale submitter with expected_row_version=1 must fail after v1->v2 commit.
        receipt = self.reg.revoke_sop(
            doc_id="SOP-RBC-CC-01-V2",
            expected_row_version=1,
            superseded_by="SOP-RBC-CC-01-V3",
            new_status="SUPERSEDED",
        )
        self.assertEqual(receipt.new_row_version, 2)

        with self.assertRaises(BloodBankError) as ctx:
            self.reg.revoke_sop(
                doc_id="SOP-RBC-CC-01-V2",
                expected_row_version=1,
                superseded_by="SOP-RBC-CC-01-OLD",
                new_status="ACTIVE",
            )
        self.assertEqual(ctx.exception.code, ReasonCode.STALE_VERSION_CONFLICT)
        docs = self.reg.list_documents()
        self.assertEqual(docs[0].status, "SUPERSEDED")
        self.assertEqual(docs[0].row_version, 2)

    def test_sop_revocation_propagates_cache_invalidation_and_audit(self) -> None:
        # Revoking SOP must bump epoch hash and invalidate ACL, SOP gate, and retriever caches.
        prev_epoch = self.reg.current_epoch().epoch_hash
        prev_acl_inv = self.acl.invalidation_count
        prev_rev_inv = self.rev.invalidation_count
        prev_ret_inv = self.ret.invalidation_count

        receipt = self.reg.revoke_sop("SOP-RBC-CC-01-V2", expected_row_version=1, new_status="REVOKED")
        self.assertNotEqual(receipt.new_epoch_hash, prev_epoch)
        self.assertEqual(set(receipt.invalidated_modules), {"station_role_acl", "sop_revision_gate", "blood_bm25_dense"})
        self.assertEqual(self.acl.invalidation_count, prev_acl_inv + 1)
        self.assertEqual(self.rev.invalidation_count, prev_rev_inv + 1)
        self.assertEqual(self.ret.invalidation_count, prev_ret_inv + 1)

        audit_rep = self.audit.summarize()
        self.assertEqual(audit_rep.revocation_events, 1)
        self.assertEqual(audit_rep.latest_epoch_hash, receipt.new_epoch_hash)

    def test_acl_mutation_optimistic_lock_and_epoch_bump(self) -> None:
        receipt = self.reg.mutate_acl_rule("ACL-01", expected_row_version=1, effect="DENY", priority=99)
        self.assertEqual(receipt.new_row_version, 2)
        rules = self.reg.list_acl_rules()
        self.assertEqual(rules[0].effect, "DENY")
        self.assertEqual(rules[0].priority, 99)

        with self.assertRaises(BloodBankError) as ctx:
            self.reg.mutate_acl_rule("ACL-01", expected_row_version=1, effect="ALLOW")
        self.assertEqual(ctx.exception.code, ReasonCode.STALE_VERSION_CONFLICT)

    def test_seed_is_idempotent_on_non_empty_registry(self) -> None:
        snap1 = self.reg.current_epoch()
        snap2 = self.reg.seed_from_dicts(SAMPLE_DOCS, SAMPLE_RULES)
        self.assertEqual(snap1.epoch_hash, snap2.epoch_hash)
        self.assertEqual(snap2.doc_count, 1)

    def test_missing_doc_or_acl_raises_invalid_argument(self) -> None:
        with self.assertRaises(BloodBankError) as ctx:
            self.reg.revoke_sop("SOP-NONEXISTENT", expected_row_version=1)
        self.assertEqual(ctx.exception.code, ReasonCode.INVALID_ARGUMENT)

        with self.assertRaises(BloodBankError) as ctx2:
            self.reg.mutate_acl_rule("ACL-MISSING", expected_row_version=1, effect="DENY")
        self.assertEqual(ctx2.exception.code, ReasonCode.INVALID_ARGUMENT)

    def test_wal_journal_mode_enabled_on_sqlite_store(self) -> None:
        mode = self.reg._store.conn.execute("PRAGMA journal_mode;").fetchone()[0]
        self.assertEqual(mode.lower(), "wal")


if __name__ == "__main__":
    unittest.main()
