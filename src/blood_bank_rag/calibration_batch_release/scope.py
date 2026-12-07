"""Deterministic old/new calibration scope adjudication per blood component.

The product rule encoded here is deliberately conservative about rare components:

* A new batch with a lower **overall** error is not adopted wholesale.
* For each component the new batch may claim the component only when its validation label
  support meets ``min_component_labels`` and its component error is not worse than the
  incumbent's (within ``improvement_tolerance``).
* Rare components below the support floor keep the proven old batch
  (``OLD_RARE_COMPONENT_INSUFFICIENT_LABELS``), so an unproven improvement is never treated
  as fact; mainstream components with verified gains move to the new batch, so verified
  progress is not shelved.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from blood_bank_rag.core import canonical_sha256

from .contracts import (
    BatchStatus,
    CalibrationBatch,
    ComponentCalibrationStat,
    REASON_DEFAULT_EFFECTIVE,
    REASON_NEW_FIRST_COMPONENT,
    REASON_NEW_SUPPORTED,
    REASON_NEW_VERIFIED_IMPROVEMENT,
    REASON_NEW_VERIFIED_MATCHED,
    REASON_OLD_NEW_NOT_BETTER,
    REASON_OLD_NEW_UNUSABLE,
    REASON_OLD_RARE_LOW_SUPPORT,
    ScopeAssignment,
    ScopeDecision,
)

DEFAULT_MIN_COMPONENT_LABELS = 20
DEFAULT_IMPROVEMENT_TOLERANCE = 0.0


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _stat_map(batch: CalibrationBatch) -> dict[str, ComponentCalibrationStat]:
    return {stat.component: stat for stat in batch.component_stats}


def adjudicate_scope(
    new_batch: CalibrationBatch | dict[str, Any],
    old_batch: CalibrationBatch | dict[str, Any] | None,
    *,
    min_component_labels: int | None = None,
    improvement_tolerance: float = DEFAULT_IMPROVEMENT_TOLERANCE,
    generated_at_utc: str | None = None,
    policy_overrides: dict[str, Any] | None = None,
) -> ScopeDecision:
    """Return the deterministic per-component old/new scope decision.

    Accepts :class:`CalibrationBatch` instances or raw dictionaries (the same JSON shape used
    by the sample catalog and HTTP API).  ``old_batch=None`` means there is no incumbent;
    every sufficiently supported component then resolves to the new batch.
    """
    new = new_batch if isinstance(new_batch, CalibrationBatch) else CalibrationBatch.from_dict(new_batch)
    old = None
    if old_batch is not None:
        old = old_batch if isinstance(old_batch, CalibrationBatch) else CalibrationBatch.from_dict(old_batch)

    policy: dict[str, Any] = {
        "min_component_labels": DEFAULT_MIN_COMPONENT_LABELS,
        "improvement_tolerance": DEFAULT_IMPROVEMENT_TOLERANCE,
        "require_new_not_worse": True,
    }
    # Batch-declared policy acts as the base; explicit arguments win; caller overrides last.
    if new.scope_policy:
        policy.update(new.scope_policy)
    if old is not None and old.scope_policy:
        policy.update(old.scope_policy)
    if min_component_labels is not None:
        policy["min_component_labels"] = int(min_component_labels)
    if improvement_tolerance is not None:
        policy["improvement_tolerance"] = float(improvement_tolerance)
    if policy_overrides:
        policy.update(policy_overrides)

    min_support = max(1, int(policy["min_component_labels"]))
    tolerance = float(policy.get("improvement_tolerance", DEFAULT_IMPROVEMENT_TOLERANCE))
    require_not_worse = bool(policy.get("require_new_not_worse", True))

    new_stats = _stat_map(new)
    old_stats = _stat_map(old) if old is not None else {}
    components = sorted(set(new_stats) | set(old_stats))

    old_usable = old is not None and old.status not in BatchStatus.UNUSABLE
    new_usable = new.status not in BatchStatus.UNUSABLE

    default_batch_id = old.batch_id if old is not None and old_usable else new.batch_id
    default_temperature = old.temperature if old is not None and old_usable else new.temperature
    default_digest = old.digest if old is not None and old_usable else new.digest

    assignments: list[ScopeAssignment] = []
    for component in components:
        ns = new_stats.get(component)
        os_ = old_stats.get(component)

        if not new_usable:
            assignments.append(ScopeAssignment(
                component=component,
                batch_id=default_batch_id,
                temperature=default_temperature,
                reason_code=REASON_OLD_NEW_UNUSABLE,
                reason=f"New batch {new.batch_id} is not usable (status={new.status}); keeping incumbent scope.",
                new_label_count=ns.label_count if ns else 0,
                old_label_count=os_.label_count if os_ else 0,
                new_error_rate=ns.error_rate if ns else None,
                old_error_rate=os_.error_rate if os_ else None,
                digest=default_digest,
            ))
            continue

        new_count = ns.label_count if ns is not None else 0
        old_count = os_.label_count if os_ is not None else 0

        # Gate 1: rare-component support floor.  An apparent gain on a handful of labels is
        # not evidence enough to move the component off the validated incumbent.
        if new_count < min_support:
            if old is not None and old_usable:
                assignments.append(ScopeAssignment(
                    component=component,
                    batch_id=old.batch_id,
                    temperature=old.temperature,
                    reason_code=REASON_OLD_RARE_LOW_SUPPORT,
                    reason=(
                        f"New batch has only {new_count} validation labels for {component} "
                        f"(floor={min_support}); improvement is unproven, keeping {old.batch_id} "
                        f"({old_count} labels)."
                    ),
                    new_label_count=new_count,
                    old_label_count=old_count,
                    new_error_rate=ns.error_rate if ns else None,
                    old_error_rate=os_.error_rate if os_ else None,
                    digest=old.digest,
                ))
                continue
            # No incumbent at all: the new batch is the only option, flagged as low support.
            assignments.append(ScopeAssignment(
                component=component,
                batch_id=new.batch_id,
                temperature=new.temperature,
                reason_code=REASON_NEW_FIRST_COMPONENT,
                reason=(
                    f"No incumbent for {component}; adopting {new.batch_id} with only "
                    f"{new_count} labels (floor={min_support}) — treat as provisional."
                ),
                new_label_count=new_count,
                old_label_count=0,
                new_error_rate=ns.error_rate if ns else None,
                old_error_rate=None,
                digest=new.digest,
            ))
            continue

        # Gate 2: component-level quality must not regress.
        new_err = ns.error_rate if ns is not None else None
        old_err = os_.error_rate if os_ is not None else None
        if require_not_worse and old is not None and old_usable and new_err is not None and old_err is not None:
            if new_err > old_err + tolerance:
                assignments.append(ScopeAssignment(
                    component=component,
                    batch_id=old.batch_id,
                    temperature=old.temperature,
                    reason_code=REASON_OLD_NEW_NOT_BETTER,
                    reason=(
                        f"New {component} error {new_err:.4f} is worse than incumbent {old_err:.4f} "
                        f"(tolerance={tolerance}); keeping {old.batch_id}."
                    ),
                    new_label_count=new_count,
                    old_label_count=old_count,
                    new_error_rate=new_err,
                    old_error_rate=old_err,
                    digest=old.digest,
                ))
                continue
            if new_err < old_err - tolerance:
                reason_code = REASON_NEW_VERIFIED_IMPROVEMENT
                reason = (
                    f"{component}: {new_count} labels support new batch; error {new_err:.4f} < "
                    f"incumbent {old_err:.4f}; adopting {new.batch_id}."
                )
            else:
                reason_code = REASON_NEW_VERIFIED_MATCHED
                reason = (
                    f"{component}: {new_count} labels support new batch; error {new_err:.4f} "
                    f"matches incumbent {old_err:.4f} within tolerance; adopting {new.batch_id}."
                )
        elif old is None:
            reason_code = REASON_NEW_FIRST_COMPONENT
            reason = f"{component}: no incumbent; {new_count} labels support {new.batch_id}."
        else:
            reason_code = REASON_NEW_SUPPORTED
            reason = f"{component}: {new_count} labels meet support floor; adopting {new.batch_id}."

        assignments.append(ScopeAssignment(
            component=component,
            batch_id=new.batch_id,
            temperature=new.temperature,
            reason_code=reason_code,
            reason=reason,
            new_label_count=new_count,
            old_label_count=old_count,
            new_error_rate=new_err,
            old_error_rate=old_err,
            digest=new.digest,
        ))

    generated = generated_at_utc or utc_now_iso()
    decision = ScopeDecision(
        decision_id="",
        plan_hash="",
        generated_at_utc=generated,
        new_batch_id=new.batch_id,
        old_batch_id=old.batch_id if old is not None else "",
        default_batch_id=default_batch_id,
        policy=policy,
        assignments=tuple(assignments),
    )
    plan_hash = canonical_sha256(decision.to_dict())
    object.__setattr__(decision, "plan_hash", plan_hash)
    object.__setattr__(decision, "decision_id", f"SCOPE-{plan_hash[:12]}")
    return decision


def route_components(
    decision: ScopeDecision,
    components: list[str] | tuple[str, ...],
) -> dict[str, ScopeAssignment]:
    """Resolve every requested component through a decision, filling the default for unknowns."""
    return {component: decision.assignment_for(component) for component in dict.fromkeys(components)}


def consistency_summary(
    decision: ScopeDecision | None,
    sentence_batch_ids: list[str | None],
    effective_batch_id: str,
) -> dict[str, Any]:
    """Build the traceability/consistency block shared by report and archive.

    The invariant checked here is that every stamped sentence batch is a batch that the
    report snapshot's scope plan actually authorizes and that the archive's effective batch
    pointer is exactly the snapshot pointer used while computing confidences.
    """
    authorized = set(decision.component_map().values()) if decision is not None else {effective_batch_id}
    authorized.add(effective_batch_id)
    used = [bid for bid in sentence_batch_ids if bid]
    unique_used = sorted(set(used))
    mismatched = sorted({bid for bid in unique_used if bid not in authorized})
    return {
        "effective_batch_id": effective_batch_id,
        "plan_id": decision.decision_id if decision is not None else "",
        "plan_hash": decision.plan_hash if decision is not None else "",
        "sentence_batch_ids": list(sentence_batch_ids),
        "unique_sentence_batch_ids": unique_used,
        "all_batches_authorized": not mismatched,
        "mismatched_batch_ids": mismatched,
        "report_archive_batch_consistent": (
            not mismatched
            and all(bid == effective_batch_id or bid in authorized for bid in unique_used)
        ),
    }


__all__ = [
    "DEFAULT_IMPROVEMENT_TOLERANCE",
    "DEFAULT_MIN_COMPONENT_LABELS",
    "adjudicate_scope",
    "consistency_summary",
    "resolve_scope_decision",
    "route_components",
    "utc_now_iso",
]

resolve_scope_decision = adjudicate_scope
