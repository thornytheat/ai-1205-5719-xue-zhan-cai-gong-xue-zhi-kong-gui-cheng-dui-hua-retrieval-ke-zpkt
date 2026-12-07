"""Unit tests for station_role_acl ( deny-overrides-allow &  cache invalidation)."""

from __future__ import annotations

import unittest

from blood_bank_rag.core import BloodBankError, ReasonCode
from blood_bank_rag.station_role_acl import (
    AclRule,
    DocumentAclTarget,
    StationRoleAclService,
)


class TestStationRoleAcl(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = StationRoleAclService(initial_policy_hash="epoch-1")
        self.targets = [
            DocumentAclTarget(
                doc_id="SOP-RBC-CC-01-V2",
                department="ColdChain",
                sensitivity="STANDARD",
                allowed_roles=("CollectionNurse", "LabQC", "ColdChainOps", "TransfusionDirector"),
                clause_ids=("SOP-RBC-CC-01-V2#C1",),
            ),
            DocumentAclTarget(
                doc_id="SOP-NAT-QUAR-01-V3",
                department="QualityAssurance",
                sensitivity="DIRECTOR_RESTRICTED",
                allowed_roles=("LabQC", "TransfusionDirector"),
                clause_ids=("SOP-NAT-QUAR-01-V3#C1", "SOP-NAT-QUAR-01-V3#C2"),
            ),
        ]

    def test_deny_overrides_allow_invariant_to_rule_order(self) -> None:
        # Naive last-match-wins flips when ALLOW follows DENY; deterministic arbitration must DENY.
        allow_wildcard = AclRule("R-ALLOW", "CollectionNurse", "*", "*", "ALLOW", priority=500)
        deny_qa = AclRule("R-DENY", "CollectionNurse", "QualityAssurance", "DIRECTOR_RESTRICTED", "DENY", priority=10)

        batch_forward = self.svc.prune_for_role(
            "CollectionNurse",
            self.targets,
            [allow_wildcard, deny_qa],
            policy_hash="p-fwd",
        )
        batch_reversed = self.svc.prune_for_role(
            "CollectionNurse",
            self.targets,
            [deny_qa, allow_wildcard],
            policy_hash="p-rev",
        )

        self.assertEqual(batch_forward.allowed_doc_ids, batch_reversed.allowed_doc_ids)
        self.assertEqual(batch_forward.denied_doc_ids, batch_reversed.denied_doc_ids)
        self.assertNotIn("SOP-NAT-QUAR-01-V3", batch_forward.allowed_doc_ids)
        qa_dec = next(d for d in batch_forward.decisions if d.doc_id == "SOP-NAT-QUAR-01-V3")
        self.assertFalse(qa_dec.allowed)
        self.assertTrue(qa_dec.conflict_detected)
        self.assertEqual(qa_dec.reason_code, "ACL_DENY_OVERRIDES_ALLOW")
        self.assertEqual(qa_dec.winning_rule_id, "R-DENY")

    def test_default_deny_when_no_rule_matches(self) -> None:
        batch = self.svc.prune_for_role("ColdChainOps", self.targets, [])
        self.assertEqual(batch.allowed_doc_ids, ())
        self.assertEqual(len(batch.denied_doc_ids), 2)
        rbc_dec = next(d for d in batch.decisions if d.doc_id == "SOP-RBC-CC-01-V2")
        self.assertEqual(rbc_dec.reason_code, "ACL_DEFAULT_DENY")

    def test_doc_allowed_roles_blocks_unlisted_role(self) -> None:
        rules = [AclRule("R-ALL", "ColdChainOps", "*", "*", "ALLOW", priority=100)]
        batch = self.svc.prune_for_role("ColdChainOps", self.targets, rules)
        self.assertIn("SOP-RBC-CC-01-V2", batch.allowed_doc_ids)
        self.assertIn("SOP-NAT-QUAR-01-V3", batch.denied_doc_ids)

    def test_pre_retrieval_pruning_grants_transfusion_director_full_scope(self) -> None:
        rules = [AclRule("R-DIR", "TransfusionDirector", "*", "*", "ALLOW", priority=50)]
        batch = self.svc.prune_for_role("TransfusionDirector", self.targets, rules)
        self.assertEqual(
            batch.allowed_doc_ids,
            ("SOP-NAT-QUAR-01-V3", "SOP-RBC-CC-01-V2"),
        )
        self.assertEqual(len(batch.allowed_clause_ids), 3)

    def test_policy_hash_cache_hit_and_invalidation(self) -> None:
        # Changing ACL policy invalidates cached scope batches and rejects stale caller hash.
        rules = [AclRule("R-LAB", "LabQC", "*", "*", "ALLOW", priority=20)]
        first = self.svc.prune_for_role("LabQC", self.targets, rules, require_active_hash="epoch-1")
        second = self.svc.prune_for_role("LabQC", self.targets, rules, require_active_hash="epoch-1")
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)

        cleared = self.svc.invalidate_policy_cache("epoch-2")
        self.assertEqual(cleared, 1)
        self.assertEqual(self.svc.invalidation_count, 1)

        with self.assertRaises(BloodBankError) as ctx:
            self.svc.prune_for_role("LabQC", self.targets, rules, require_active_hash="epoch-1")
        self.assertEqual(ctx.exception.code, ReasonCode.STALE_POLICY_CACHE)

    def test_unknown_role_rejected(self) -> None:
        with self.assertRaises(BloodBankError) as ctx:
            self.svc.prune_for_role("ExternalVisitor", self.targets, [])
        self.assertEqual(ctx.exception.code, ReasonCode.ACL_DENIED)


if __name__ == "__main__":
    unittest.main()
