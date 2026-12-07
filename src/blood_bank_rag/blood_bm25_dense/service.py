"""Service facade and index-epoch cache invalidation for blood_bm25_dense."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from blood_bank_rag.core import BloodBankError, ReasonCode, canonical_sha256

from .contracts import ClauseCandidate, RetrievalBatch
from .dual_retriever import (
    calibrated_softmax,
    extract_retrieval_tokens,
    fuse_dual_scores,
    stabilized_logsumexp,
)


class BloodDualRetrieverService:
    """Dual BM25 + dense retriever with policy-epoch cache invalidation."""

    def __init__(
        self,
        initial_epoch_hash: str = "init",
        retrieval_config: dict[str, Any] | None = None,
    ) -> None:
        self._active_epoch_hash = initial_epoch_hash
        self._config = retrieval_config or {}
        self._cache: dict[tuple[str, str, str, int], RetrievalBatch] = {}
        self._invalidation_count = 0

    @property
    def active_epoch_hash(self) -> str:
        return self._active_epoch_hash

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    def invalidate_index_cache(self, new_epoch_hash: str) -> int:
        """Clear cached retrieval batches when ACLs or SOP versions change."""
        cleared = len(self._cache)
        self._cache.clear()
        self._active_epoch_hash = new_epoch_hash
        self._invalidation_count += 1
        return cleared

    def compute_logsumexp_and_probs(
        self,
        logits: list[float],
        temperature: float = 1.0,
    ) -> tuple[float, list[float]]:
        return stabilized_logsumexp(logits), calibrated_softmax(logits, temperature=temperature)

    def retrieve(
        self,
        query_text: str,
        query_tokens: tuple[str, ...] | list[str],
        candidates: list[ClauseCandidate] | list[dict[str, Any]],
        top_k: int | None = None,
        epoch_hash: str | None = None,
        require_active_epoch: str | None = None,
        bm25_scale_multiplier: float = 1.0,
    ) -> RetrievalBatch:
        if not query_text.strip():
            raise BloodBankError(ReasonCode.EMPTY_QUERY, "Retrieval query_text must not be empty.")

        if require_active_epoch is not None and require_active_epoch != self._active_epoch_hash:
            raise BloodBankError(
                ReasonCode.STALE_POLICY_CACHE,
                "Caller index epoch does not match active SOP/ACL registry epoch.",
                {
                    "caller_epoch": require_active_epoch,
                    "active_epoch": self._active_epoch_hash,
                },
            )

        norm_candidates = [
            c if isinstance(c, ClauseCandidate) else ClauseCandidate(
                clause_id=str(c["clause_id"]),
                doc_id=str(c["doc_id"]),
                family_id=str(c.get("family_id", "")),
                component=str(c.get("component", "UNKNOWN")),
                department=str(c.get("department", "")),
                section=str(c.get("section", "")),
                text=str(c["text"]),
                tokens=tuple(c.get("tokens", ())),
                exposure_position=int(c.get("exposure_position", 1)),
            )
            for c in candidates
        ]
        q_toks = tuple(query_tokens) if query_tokens else extract_retrieval_tokens(query_text)
        eff_k = int(top_k if top_k is not None else self._config.get("top_k", 6))
        eff_epoch = epoch_hash or self._active_epoch_hash

        cand_sig = canonical_sha256([c.clause_id for c in sorted(norm_candidates, key=lambda x: x.clause_id)])
        cache_key = (eff_epoch, query_text, cand_sig, eff_k)
        if bm25_scale_multiplier == 1.0 and cache_key in self._cache:
            return replace(self._cache[cache_key], cache_hit=True)

        batch = fuse_dual_scores(
            query_text=query_text,
            query_tokens=q_toks,
            candidates=norm_candidates,
            index_epoch_hash=eff_epoch,
            top_k=eff_k,
            bm25_k1=float(self._config.get("bm25_k1", 1.5)),
            bm25_b=float(self._config.get("bm25_b", 0.75)),
            rrf_k=int(self._config.get("rrf_k", 60)),
            ips_alpha=float(self._config.get("ips_decay_alpha", 0.35)),
            w_bm25=float(self._config.get("zscore_weight_bm25", 0.55)),
            w_dense=float(self._config.get("zscore_weight_dense", 0.45)),
            softmax_temp=float(self._config.get("softmax_temperature", 0.65)),
            bm25_scale_multiplier=bm25_scale_multiplier,
        )
        if bm25_scale_multiplier == 1.0:
            self._cache[cache_key] = batch
        return batch
