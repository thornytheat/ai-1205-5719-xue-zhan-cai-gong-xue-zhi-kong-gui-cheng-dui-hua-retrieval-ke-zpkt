"""Service facade and revision-epoch cache invalidation for sop_revision_gate."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from blood_bank_rag.core import BloodBankError, ReasonCode, canonical_sha256

from .contracts import RevisionGateBatch, SopRevisionMeta
from .sop_ttl_gate import evaluate_revision_gate


class SopRevisionGateService:
    """Enforces half-open SOP TTL windows and blocks superseded/revoked versions."""

    def __init__(self, initial_revision_hash: str = "init") -> None:
        self._active_revision_hash = initial_revision_hash
        self._cache: dict[tuple[str, str, str], RevisionGateBatch] = {}
        self._invalidation_count = 0

    @property
    def active_revision_hash(self) -> str:
        return self._active_revision_hash

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    def invalidate_revision_cache(self, new_revision_hash: str) -> int:
        """Invalidate cached SOP TTL evaluations upon upstream revision mutation."""
        cleared = len(self._cache)
        self._cache.clear()
        self._active_revision_hash = new_revision_hash
        self._invalidation_count += 1
        return cleared

    def compute_revision_hash(self, records: list[SopRevisionMeta]) -> str:
        canonical = [r.to_dict() for r in sorted(records, key=lambda x: x.doc_id)]
        return canonical_sha256({"revisions": canonical})

    def filter_active_sops(
        self,
        records: list[SopRevisionMeta] | list[dict[str, Any]],
        query_timestamp: str,
        revision_hash: str | None = None,
        require_active_hash: str | None = None,
    ) -> RevisionGateBatch:
        if require_active_hash is not None and require_active_hash != self._active_revision_hash:
            raise BloodBankError(
                ReasonCode.STALE_POLICY_CACHE,
                "Caller SOP revision hash does not match active registry epoch.",
                {
                    "caller_hash": require_active_hash,
                    "active_hash": self._active_revision_hash,
                },
            )

        norm_records = [
            r if isinstance(r, SopRevisionMeta) else SopRevisionMeta(
                doc_id=str(r["doc_id"]),
                family_id=str(r["family_id"]),
                version=int(r["version"]),
                effective_from=str(r["effective_from"]),
                effective_to=r.get("effective_to"),
                status=str(r.get("status", "ACTIVE")),
                superseded_by=r.get("superseded_by"),
            )
            for r in records
        ]
        eff_hash = revision_hash or self._active_revision_hash
        records_sig = canonical_sha256([r.to_dict() for r in sorted(norm_records, key=lambda x: x.doc_id)])
        cache_key = (eff_hash, query_timestamp, records_sig)
        if cache_key in self._cache:
            return replace(self._cache[cache_key], cache_hit=True)

        batch = evaluate_revision_gate(norm_records, query_timestamp, eff_hash)
        self._cache[cache_key] = batch
        return batch
