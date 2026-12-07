"""Deterministic deny-overrides-allow ACL arbitration and pre-retrieval pruning."""

from __future__ import annotations

from .contracts import AclDecision, AclRule, AclScopeBatch, DocumentAclTarget

VALID_STATION_ROLES = frozenset({
    "CollectionNurse",
    "LabQC",
    "ColdChainOps",
    "TransfusionDirector",
})


def _rule_matches(rule: AclRule, role: str, department: str, sensitivity: str) -> bool:
    role_ok = rule.role == "*" or rule.role == role
    dept_ok = rule.department == "*" or rule.department == department
    sens_ok = rule.sensitivity == "*" or rule.sensitivity == sensitivity
    return role_ok and dept_ok and sens_ok


def _rule_specificity(rule: AclRule) -> int:
    return (
        (4 if rule.role != "*" else 0)
        + (2 if rule.department != "*" else 0)
        + (1 if rule.sensitivity != "*" else 0)
    )


def evaluate_document_acl(
    role: str,
    target: DocumentAclTarget,
    rules: list[AclRule] | tuple[AclRule, ...],
) -> AclDecision:
    """Evaluate role access deterministically: DENY overrides ALLOW independent of rule order."""
    if role not in VALID_STATION_ROLES:
        return AclDecision(
            doc_id=target.doc_id,
            role=role,
            allowed=False,
            reason_code="ACL_UNKNOWN_ROLE",
            winning_rule_id="BUILTIN_ROLE_CHECK",
            matched_rules=(),
            conflict_detected=False,
        )

    matched = [
        rule for rule in rules
        if _rule_matches(rule, role, target.department, target.sensitivity)
    ]

    # Sort deterministically so rule ordering in input never changes arbitration outcome.
    # Effect rank: DENY (0) always precedes ALLOW (1).
    ordered = sorted(
        matched,
        key=lambda r: (
            0 if r.effect.upper() == "DENY" else 1,
            -_rule_specificity(r),
            -r.priority,
            r.rule_id,
        ),
    )
    matched_ids = tuple(r.rule_id for r in sorted(matched, key=lambda r: r.rule_id))
    has_deny = any(r.effect.upper() == "DENY" for r in ordered)
    has_allow = any(r.effect.upper() == "ALLOW" for r in ordered)
    conflict = has_deny and has_allow

    # Explicit document-level role whitelist also enforces DENY if role is absent.
    doc_role_blocked = bool(target.allowed_roles) and role not in target.allowed_roles

    if has_deny:
        winner = ordered[0]
        return AclDecision(
            doc_id=target.doc_id,
            role=role,
            allowed=False,
            reason_code="ACL_DENY_OVERRIDES_ALLOW" if conflict else "ACL_EXPLICIT_DENY",
            winning_rule_id=winner.rule_id,
            matched_rules=matched_ids,
            conflict_detected=conflict,
        )

    if doc_role_blocked:
        return AclDecision(
            doc_id=target.doc_id,
            role=role,
            allowed=False,
            reason_code="ACL_DOC_ROLE_RESTRICTED",
            winning_rule_id="DOC_ALLOWED_ROLES",
            matched_rules=matched_ids,
            conflict_detected=has_allow,
        )

    if has_allow:
        winner = ordered[0]
        return AclDecision(
            doc_id=target.doc_id,
            role=role,
            allowed=True,
            reason_code="ACL_ALLOW",
            winning_rule_id=winner.rule_id,
            matched_rules=matched_ids,
            conflict_detected=False,
        )

    return AclDecision(
        doc_id=target.doc_id,
        role=role,
        allowed=False,
        reason_code="ACL_DEFAULT_DENY",
        winning_rule_id="DEFAULT_DENY",
        matched_rules=matched_ids,
        conflict_detected=False,
    )


def prune_corpus_by_acl(
    role: str,
    targets: list[DocumentAclTarget] | tuple[DocumentAclTarget, ...],
    rules: list[AclRule] | tuple[AclRule, ...],
    policy_hash: str,
) -> AclScopeBatch:
    """Filter candidate documents and clauses before any retrieval scoring occurs."""
    decisions: list[AclDecision] = []
    allowed_docs: list[str] = []
    denied_docs: list[str] = []
    allowed_clauses: list[str] = []

    for target in sorted(targets, key=lambda t: t.doc_id):
        decision = evaluate_document_acl(role, target, rules)
        decisions.append(decision)
        if decision.allowed:
            allowed_docs.append(target.doc_id)
            allowed_clauses.extend(target.clause_ids)
        else:
            denied_docs.append(target.doc_id)

    return AclScopeBatch(
        role=role,
        policy_hash=policy_hash,
        allowed_doc_ids=tuple(allowed_docs),
        denied_doc_ids=tuple(denied_docs),
        allowed_clause_ids=tuple(allowed_clauses),
        decisions=tuple(decisions),
        cache_hit=False,
    )
