"""Unit tests for clause_ground_checker ( temperature calibration & OOD rejection)."""

from __future__ import annotations

import unittest

from blood_bank_rag.clause_ground_checker import ClauseGroundCheckerService, GroundedEvidence
from blood_bank_rag.core import BloodBankError, ReasonCode


class TestClauseGroundChecker(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = ClauseGroundCheckerService()
        self.evidences = [
            GroundedEvidence(
                clause_id="SOP-RBC-CC-01-V2#C2",
                doc_id="SOP-RBC-CC-01-V2",
                component="RBC",
                section="4.2",
                text="悬浮红细胞（RBC）温度超出 2-6℃ 大于 30 分钟时必须移入待检隔离区，禁止冷链员单方面放行。",
                bm25_raw=6.5,
                dense_cosine=0.78,
                fused_score=1.45,
            )
        ]

    def test_temperature_scaling_reduces_ece_on_overconfident_logits(self) -> None:
        # Overconfident uncalibrated logits yield high ECE; temperature scaling reduces ECE & NLL.
        logits = [3.5, 3.2, -3.4, 2.8, -2.9, 2.4, -2.1, 1.9, -1.8, 3.1, -3.1, 2.2]
        labels = [1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1]
        summary = self.svc.calibrate_temperature(logits, labels)
        self.assertGreater(summary.temperature, 1.0)
        self.assertLess(summary.ece_after, summary.ece_before)
        self.assertLess(summary.nll_after, summary.nll_before)

    def test_ood_out_of_scope_query_triggers_explicit_rejection(self) -> None:
        # Unrelated Kubernetes / invoice query must be rejected as OOD rather than returning high confidence.
        ood_evidences = [
            GroundedEvidence(
                clause_id="SOP-RBC-CC-01-V2#C1",
                doc_id="SOP-RBC-CC-01-V2",
                component="RBC",
                section="4.1",
                text="悬浮红细胞（RBC）储存温度必须控制在 2-6℃。",
                bm25_raw=0.0,
                dense_cosine=0.04,
                fused_score=0.05,
            )
        ]
        report = self.svc.verify_response(
            query_text="Kubernetes Pod OOMKilled 如何修改差旅报销发票？",
            evidences=ood_evidences,
        )
        self.assertTrue(report.ood_rejected)
        self.assertEqual(report.overall_status, "OOD_OUT_OF_SCOPE")
        self.assertLess(report.calibrated_confidence, 0.36)

    def test_grounded_draft_sentences_pass_sentence_by_sentence(self) -> None:
        draft = [
            "依据 SOP-RBC-CC-01-V2#C2：悬浮红细胞（RBC）温度超出 2-6℃ 大于 30 分钟时必须移入待检隔离区。",
            "禁止冷链员单方面放行超温红细胞。",
        ]
        report = self.svc.verify_response(
            query_text="RBC 超温大于30分钟能否直接放行？",
            evidences=self.evidences,
            draft_sentences=draft,
        )
        self.assertFalse(report.ood_rejected)
        self.assertEqual(report.overall_status, "COMPLIANT_GROUNDED")
        self.assertEqual(report.grounded_ratio, 1.0)
        self.assertEqual(report.blocked_or_ungrounded_count, 0)

    def test_hallucinated_numeric_threshold_flagged_as_ungrounded(self) -> None:
        draft = [
            "悬浮红细胞（RBC）超温至 15℃ 持续 90 分钟仍可直接放行无需隔离。",
        ]
        report = self.svc.verify_response(
            query_text="RBC 超温 90 分钟能否放行？",
            evidences=self.evidences,
            draft_sentences=draft,
        )
        self.assertEqual(report.overall_status, "UNGROUNDED_REJECTED")
        self.assertEqual(report.blocked_or_ungrounded_count, 1)
        self.assertFalse(report.sentence_verdicts[0].numeric_consistent)
        self.assertEqual(report.sentence_verdicts[0].status_code, "NUMERIC_MISMATCH")

    def test_acl_or_ttl_blocked_empty_evidence_returns_policy_block(self) -> None:
        report = self.svc.verify_response(
            query_text="NAT 隔离库如何解锁？",
            evidences=[],
            blocked_by_policy=True,
        )
        self.assertEqual(report.overall_status, "ACL_OR_TTL_BLOCKED")
        self.assertEqual(report.calibrated_confidence, 0.0)

    def test_invalid_calibration_or_empty_query_raises_error(self) -> None:
        with self.assertRaises(BloodBankError) as ctx:
            self.svc.calibrate_temperature([1.0, 2.0], [1])
        self.assertEqual(ctx.exception.code, ReasonCode.INVALID_ARGUMENT)

        with self.assertRaises(BloodBankError) as ctx2:
            self.svc.verify_response("   ", self.evidences)
        self.assertEqual(ctx2.exception.code, ReasonCode.EMPTY_QUERY)


if __name__ == "__main__":
    unittest.main()
