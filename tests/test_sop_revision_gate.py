"""Unit tests for sop_revision_gate ( half-open TTL & overlap blocking)."""

from __future__ import annotations

import unittest

from blood_bank_rag.core import BloodBankError, ReasonCode
from blood_bank_rag.sop_revision_gate import SopRevisionGateService, SopRevisionMeta


class TestSopRevisionGate(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SopRevisionGateService(initial_revision_hash="rev-1")

    def test_half_open_boundary_blocks_old_at_effective_to(self) -> None:
        # Naive closed interval [start, end] matches both V1 and V2 at exact boundary 2026-06-01T00:00:00Z.
        records = [
            SopRevisionMeta(
                doc_id="SOP-RBC-CC-01-V1",
                family_id="SOP-RBC-CC-01",
                version=1,
                effective_from="2025-01-01T00:00:00Z",
                effective_to="2026-06-01T00:00:00Z",
                status="ACTIVE",
                superseded_by=None,
            ),
            SopRevisionMeta(
                doc_id="SOP-RBC-CC-01-V2",
                family_id="SOP-RBC-CC-01",
                version=2,
                effective_from="2026-06-01T00:00:00Z",
                effective_to=None,
                status="ACTIVE",
                superseded_by=None,
            ),
        ]
        batch = self.svc.filter_active_sops(records, "2026-06-01T00:00:00Z")
        self.assertEqual(batch.eligible_doc_ids, ("SOP-RBC-CC-01-V2",))
        self.assertEqual(batch.blocked_doc_ids, ("SOP-RBC-CC-01-V1",))
        self.assertEqual(batch.overlaps, ())
        v1_dec = next(d for d in batch.decisions if d.doc_id == "SOP-RBC-CC-01-V1")
        self.assertEqual(v1_dec.reason_code, ReasonCode.SOP_NOT_EFFECTIVE.value)

    def test_overlapping_revisions_detected_and_higher_version_wins(self) -> None:
        # Overlapping active windows must report conflict and shadow older version.
        records = [
            SopRevisionMeta(
                doc_id="SOP-FFP-THAW-01-V1",
                family_id="SOP-FFP-THAW-01",
                version=1,
                effective_from="2025-03-01T00:00:00Z",
                effective_to="2026-08-15T00:00:00Z",
                status="ACTIVE",
                superseded_by=None,
            ),
            SopRevisionMeta(
                doc_id="SOP-FFP-THAW-01-V2",
                family_id="SOP-FFP-THAW-01",
                version=2,
                effective_from="2026-07-01T00:00:00Z",
                effective_to=None,
                status="ACTIVE",
                superseded_by=None,
            ),
        ]
        batch = self.svc.filter_active_sops(records, "2026-07-15T12:00:00Z")
        self.assertEqual(len(batch.overlaps), 1)
        self.assertEqual(batch.eligible_doc_ids, ("SOP-FFP-THAW-01-V2",))
        self.assertEqual(batch.blocked_doc_ids, ("SOP-FFP-THAW-01-V1",))
        v1_dec = next(d for d in batch.decisions if d.doc_id == "SOP-FFP-THAW-01-V1")
        self.assertEqual(v1_dec.reason_code, ReasonCode.SOP_OVERLAP_CONFLICT.value)

    def test_superseded_and_revoked_sops_blocked_even_inside_window(self) -> None:
        records = [
            SopRevisionMeta(
                doc_id="SOP-NAT-QUAR-01-V2",
                family_id="SOP-NAT-QUAR-01",
                version=2,
                effective_from="2025-05-01T00:00:00Z",
                effective_to="2027-05-01T00:00:00Z",
                status="REVOKED",
                superseded_by="SOP-NAT-QUAR-01-V3",
            ),
            SopRevisionMeta(
                doc_id="SOP-RBC-CC-01-V1",
                family_id="SOP-RBC-CC-01",
                version=1,
                effective_from="2025-01-01T00:00:00Z",
                effective_to="2027-01-01T00:00:00Z",
                status="SUPERSEDED",
                superseded_by="SOP-RBC-CC-01-V2",
            ),
        ]
        batch = self.svc.filter_active_sops(records, "2026-02-01T00:00:00Z")
        self.assertEqual(batch.eligible_doc_ids, ())
        reasons = {d.doc_id: d.reason_code for d in batch.decisions}
        self.assertEqual(reasons["SOP-NAT-QUAR-01-V2"], ReasonCode.SOP_REVOKED.value)
        self.assertEqual(reasons["SOP-RBC-CC-01-V1"], ReasonCode.SOP_SUPERSEDED.value)

    def test_timezone_offset_equivalence_utc_normalization(self) -> None:
        records = [
            SopRevisionMeta(
                doc_id="SOP-RBC-CC-01-V2",
                family_id="SOP-RBC-CC-01",
                version=2,
                effective_from="2026-06-01T00:00:00Z",
                effective_to=None,
                status="ACTIVE",
                superseded_by=None,
            )
        ]
        # 2026-06-01T07:59:59+08:00 == 2026-05-31T23:59:59Z -> not effective yet
        before_batch = self.svc.filter_active_sops(records, "2026-06-01T07:59:59+08:00")
        self.assertEqual(before_batch.eligible_doc_ids, ())
        # 2026-06-01T08:00:00+08:00 == 2026-06-01T00:00:00Z -> effective!
        at_batch = self.svc.filter_active_sops(records, "2026-06-01T08:00:00+08:00")
        self.assertEqual(at_batch.eligible_doc_ids, ("SOP-RBC-CC-01-V2",))

    def test_revision_cache_invalidation_rejects_stale_hash(self) -> None:
        records = [
            SopRevisionMeta(
                doc_id="SOP-PLT-AGIT-01-V2",
                family_id="SOP-PLT-AGIT-01",
                version=2,
                effective_from="2026-01-01T00:00:00Z",
                effective_to=None,
                status="ACTIVE",
            )
        ]
        b1 = self.svc.filter_active_sops(records, "2026-08-01T00:00:00Z", require_active_hash="rev-1")
        b2 = self.svc.filter_active_sops(records, "2026-08-01T00:00:00Z", require_active_hash="rev-1")
        self.assertFalse(b1.cache_hit)
        self.assertTrue(b2.cache_hit)

        self.svc.invalidate_revision_cache("rev-2")
        with self.assertRaises(BloodBankError) as ctx:
            self.svc.filter_active_sops(records, "2026-08-01T00:00:00Z", require_active_hash="rev-1")
        self.assertEqual(ctx.exception.code, ReasonCode.STALE_POLICY_CACHE)

    def test_invalid_interval_rejected(self) -> None:
        records = [
            SopRevisionMeta(
                doc_id="SOP-BAD",
                family_id="FAM-BAD",
                version=1,
                effective_from="2026-06-01T00:00:00Z",
                effective_to="2026-05-01T00:00:00Z",
                status="ACTIVE",
            )
        ]
        with self.assertRaises(BloodBankError) as ctx:
            self.svc.filter_active_sops(records, "2026-05-15T00:00:00Z")
        self.assertEqual(ctx.exception.code, ReasonCode.INVALID_ARGUMENT)


if __name__ == "__main__":
    unittest.main()
