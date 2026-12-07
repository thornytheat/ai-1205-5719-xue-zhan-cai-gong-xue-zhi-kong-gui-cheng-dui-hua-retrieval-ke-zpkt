"""Unit tests for blood_bm25_dense ( LogSumExp &  RRF/Z-score fusion)."""

from __future__ import annotations

import decimal
import math
import unittest

from blood_bank_rag.blood_bm25_dense import BloodDualRetrieverService, ClauseCandidate
from blood_bank_rag.core import BloodBankError, ReasonCode


class TestBloodBm25Dense(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = BloodDualRetrieverService(initial_epoch_hash="ep-1")
        self.candidates = [
            ClauseCandidate(
                clause_id="SOP-RBC-CC-01-V2#C2",
                doc_id="SOP-RBC-CC-01-V2",
                family_id="SOP-RBC-CC-01",
                component="RBC",
                department="ColdChain",
                section="4.2",
                text="悬浮红细胞 RBC 温度超出 2-6°C 大于 30 分钟必须移入待检隔离区，禁止冷链员直接放行。",
                exposure_position=1,
            ),
            ClauseCandidate(
                clause_id="SOP-FFP-THAW-01-V2#C2",
                doc_id="SOP-FFP-THAW-01-V2",
                family_id="SOP-FFP-THAW-01",
                component="FFP",
                department="ComponentLab",
                section="5.2",
                text="新鲜冰冻血浆 FFP 在 37°C 水浴箱融化后仅可在 2-6°C 保存不超过 24 小时。",
                exposure_position=2,
            ),
            ClauseCandidate(
                clause_id="SOP-PLT-AGIT-01-V2#C2",
                doc_id="SOP-PLT-AGIT-01-V2",
                family_id="SOP-PLT-AGIT-01",
                component="Platelets",
                department="ComponentLab",
                section="6.2",
                text="单采血小板振荡停摆超过 2 小时须检查涡旋效应及 μL 血小板计数。",
                exposure_position=5,
            ),
        ]

    def test_stabilized_logsumexp_and_softmax_match_decimal_oracle(self) -> None:
        # Naive math.exp(800) raises OverflowError; stabilized version matches high-precision Decimal.
        extreme_logits = [800.0, 799.2, -800.0]
        with self.assertRaises(OverflowError):
            _ = [math.exp(x) for x in extreme_logits]

        lse, probs = self.svc.compute_logsumexp_and_probs(extreme_logits, temperature=1.0)
        self.assertTrue(math.isfinite(lse))
        self.assertAlmostEqual(sum(probs), 1.0, places=9)

        # High-precision Decimal reference oracle (shifted by 800 for exactness)
        ctx = decimal.Context(prec=50)
        exps = [ctx.exp(decimal.Decimal(str(x - 800.0))) for x in extreme_logits]
        ref_sum = sum(exps)
        ref_lse = 800.0 + float(ctx.ln(ref_sum))
        ref_probs = [float(e / ref_sum) for e in exps]

        self.assertLess(abs(lse - ref_lse), 1e-6)
        for p, rp in zip(probs, ref_probs):
            self.assertLess(abs(p - rp), 1e-6)

        # All-negative extreme logits must not yield 0/0 NaN
        neg_lse, neg_probs = self.svc.compute_logsumexp_and_probs([-800.0, -801.5, -803.0], temperature=1.0)
        self.assertTrue(math.isfinite(neg_lse))
        self.assertAlmostEqual(sum(neg_probs), 1.0, places=9)

    def test_fusion_rank_invariant_to_bm25_scale_multiplier(self) -> None:
        # Scaling raw BM25 scores by 100x must not alter Z-score + RRF fused ranking.
        q = "红细胞 RBC 超温 2-6°C 30分钟 隔离放行"
        b1 = self.svc.retrieve(q, (), self.candidates, top_k=3, bm25_scale_multiplier=1.0)
        b_scaled = self.svc.retrieve(q, (), self.candidates, top_k=3, bm25_scale_multiplier=100.0)

        order_1 = [r.clause_id for r in b1.results]
        order_scaled = [r.clause_id for r in b_scaled.results]
        self.assertEqual(order_1, order_scaled)
        self.assertEqual(order_1[0], "SOP-RBC-CC-01-V2#C2")
        for r1, rs in zip(b1.results, b_scaled.results):
            self.assertAlmostEqual(r1.fused_score, rs.fused_score, places=5)
            self.assertAlmostEqual(r1.calibrated_prob, rs.calibrated_prob, places=5)

    def test_dense_branch_retrieves_chinese_synonym_without_exact_acronym(self) -> None:
        q = "血小板摇床停止摇晃微升计数核查"
        batch = self.svc.retrieve(q, (), self.candidates, top_k=3)
        self.assertEqual(batch.results[0].clause_id, "SOP-PLT-AGIT-01-V2#C2")

    def test_constant_zero_bm25_scores_do_not_divide_by_zero(self) -> None:
        q = "unrelated_token_xyz"
        batch = self.svc.retrieve(q, ("unrelated_token_xyz",), self.candidates, top_k=3)
        for item in batch.results:
            self.assertEqual(item.bm25_z, 0.0)
            self.assertTrue(math.isfinite(item.fused_score))

    def test_empty_candidates_handled_gracefully(self) -> None:
        batch = self.svc.retrieve("RBC 2-6°C", ("rbc",), [], top_k=3)
        self.assertEqual(batch.candidate_count, 0)
        self.assertEqual(batch.results, ())

    def test_epoch_cache_invalidation_rejects_stale_epoch(self) -> None:
        b1 = self.svc.retrieve("RBC 超温", (), self.candidates, require_active_epoch="ep-1")
        b2 = self.svc.retrieve("RBC 超温", (), self.candidates, require_active_epoch="ep-1")
        self.assertFalse(b1.cache_hit)
        self.assertTrue(b2.cache_hit)

        self.svc.invalidate_index_cache("ep-2")
        with self.assertRaises(BloodBankError) as ctx:
            self.svc.retrieve("RBC 超温", (), self.candidates, require_active_epoch="ep-1")
        self.assertEqual(ctx.exception.code, ReasonCode.STALE_POLICY_CACHE)


if __name__ == "__main__":
    unittest.main()
