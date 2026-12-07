"""Service facade and policy-hash keyed cache for station_role_acl."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from blood_bank_rag.core import BloodBankError, ReasonCode, canonical_sha256

from .contracts import AclRule, AclScopeBatch, DocumentAclTarget
from .role_acl_gate import VALID_STATION_ROLES, prune_corpus_by_acl


class StationRoleAclService:
    """Pre-retrieval department/role ACL pruning service with policy-epoch cache invalidation."""

    def __init__(self, initial_policy_hash: str = "init") -> None:
        self._active_policy_hash = initial_policy_hash
        self._cache: dict[tuple[str, str, str], AclScopeBatch] = {}
        self._invalidation_count = 0

    @property
    def active_policy_hash(self) -> str:
        return self._active_policy_hash

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    def invalidate_policy_cache(self, new_policy_hash: str) -> int:
        """Purge cached ACL scopes whenever upstream registry mutates ACLs or SOPs."""
        cleared = len(self._cache)
        self._cache.clear()
        self._active_policy_hash = new_policy_hash
        self._invalidation_count += 1
        return cleared

    def compute_policy_hash(self, rules: list[AclRule]) -> str:
        canonical = [r.to_dict() for r in sorted(rules, key=lambda item: item.rule_id)]
        return canonical_sha256({"rules": canonical})

    def prune_for_role(
        self,
        role: str,
        targets: list[DocumentAclTarget] | list[dict[str, Any]],
        rules: list[AclRule] | list[dict[str, Any]],
        policy_hash: str | None = None,
        require_active_hash: str | None = None,
    ) -> AclScopeBatch:
        if role not in VALID_STATION_ROLES:
            raise BloodBankError(
                ReasonCode.ACL_DENIED,
                f"Unsupported blood-station role: {role!r}",
                {"valid_roles": sorted(VALID_STATION_ROLES)},
            )

        if require_active_hash is not None and require_active_hash != self._active_policy_hash:
            raise BloodBankError(
                ReasonCode.STALE_POLICY_CACHE,
                "Caller policy hash does not match active ACL epoch.",
                {
                    "caller_hash": require_active_hash,
                    "active_hash": self._active_policy_hash,
                },
            )

        norm_targets = [
            t if isinstance(t, DocumentAclTarget) else DocumentAclTarget(
                doc_id=str(t["doc_id"]),
                department=str(t.get("department", "")),
                sensitivity=str(t.get("sensitivity", "STANDARD")),
                allowed_roles=tuple(t.get("allowed_roles", ())),
                clause_ids=tuple(c["clause_id"] if isinstance(c, dict) else str(c) for c in t.get("clauses", t.get("clause_ids", ()))),
            )
            for t in targets
        ]
        norm_rules = [
            r if isinstance(r, AclRule) else AclRule(
                rule_id=str(r["rule_id"]),
                role=str(r["role"]),
                department=str(r.get("department", "*")),
                sensitivity=str(r.get("sensitivity", "*")),
                effect=str(r["effect"]).upper(),
                priority=int(r.get("priority", 10)),
            )
            for r in rules
        ]

        effective_hash = policy_hash or self._active_policy_hash
        corpus_sig = canonical_sha256([t.to_dict() for t in sorted(norm_targets, key=lambda x: x.doc_id)])
        cache_key = (effective_hash, role, corpus_sig)
        if cache_key in self._cache:
            return replace(self._cache[cache_key], cache_hit=True)

        batch = prune_corpus_by_acl(role, norm_targets, norm_rules, effective_hash)
        self._cache[cache_key] = batch
        return batch
