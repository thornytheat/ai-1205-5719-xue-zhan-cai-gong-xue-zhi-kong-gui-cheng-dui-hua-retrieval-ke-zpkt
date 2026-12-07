"""Explicit data contracts for the confidence-calibration batch release subsystem.

A calibration batch packages a fitted temperature scalar (and per-component validation
evidence) together with the governed annotation labels it depends on.  Releases move a
single effective pointer through a crash-recoverable state machine, while the scope
adjudicator splits old/new applicability per blood component so that rare components with
too few labels keep using the proven baseline instead of an unverified "improvement".
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from blood_bank_rag.clause_ground_checker.contracts import CalibrationChoice


class BatchStatus:
    """Lifecycle states of a calibration batch."""

    DRAFT = "DRAFT"
    READY = "READY"
    RELEASING = "RELEASING"
    ACTIVE = "ACTIVE"
    SUPERSEDED = "SUPERSEDED"
    FAILED = "FAILED"
    INTERRUPTED = "INTERRUPTED"
    BLOCKED = "BLOCKED"

    # States from which a batch may serve new reports (through the scope router).
    USABLE = frozenset({ACTIVE, SUPERSEDED, READY})
    # States that must never be selected for a new report.
    UNUSABLE = frozenset({DRAFT, RELEASING, FAILED, INTERRUPTED, BLOCKED})


class ReleaseStatus:
    """States of a single release/switch attempt (retry is idempotent)."""

    RELEASING = "RELEASING"
    INTERRUPTED = "INTERRUPTED"
    FAILED = "FAILED"
    COMPLETED = "COMPLETED"


class LabelStatus:
    ACTIVE = "ACTIVE"
    WITHDRAWN = "WITHDRAWN"


# Scope adjudication reason codes (stable strings surfaced in reports/archives).
REASON_NEW_VERIFIED_IMPROVEMENT = "NEW_VERIFIED_IMPROVEMENT"
REASON_NEW_VERIFIED_MATCHED = "NEW_VERIFIED_MATCHED"
REASON_NEW_SUPPORTED = "NEW_SUPPORTED_BY_LABEL_COUNT"
REASON_NEW_FIRST_COMPONENT = "NEW_FIRST_RELEASE_FOR_COMPONENT"
REASON_OLD_RARE_LOW_SUPPORT = "OLD_RARE_COMPONENT_INSUFFICIENT_LABELS"
REASON_OLD_NEW_NOT_BETTER = "OLD_NEW_BATCH_NOT_BETTER"
REASON_OLD_NEW_UNUSABLE = "OLD_NEW_BATCH_UNUSABLE"
REASON_OLD_NO_STAT = "OLD_BASELINE_FALLBACK"
REASON_DEFAULT_EFFECTIVE = "DEFAULT_EFFECTIVE_BATCH"


def _first_mapping(mapping: dict[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or value == "":
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class ComponentCalibrationStat:
    """Validation evidence for one component inside a calibration batch."""

    component: str
    label_count: int = 0
    error_rate: float | None = None
    ece: float = 0.0
    nll: float = 0.0
    note: str = ""

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ComponentCalibrationStat":
        return cls(
            component=str(_first_mapping(payload, ("component", "component_id", "name"), "UNKNOWN")),
            label_count=_as_int(_first_mapping(
                payload, ("label_count", "sample_count", "num_labels", "labels", "n", "count", "support"), 0)),
            error_rate=(
                None
                if _first_mapping(payload, ("error_rate", "error", "errorRate", "misclassification_rate", "err")) is None
                else _as_float(_first_mapping(
                    payload, ("error_rate", "error", "errorRate", "misclassification_rate", "err")))
            ),
            ece=_as_float(_first_mapping(payload, ("ece", "ece_after", "calibration_error"), 0.0)),
            nll=_as_float(_first_mapping(payload, ("nll", "nll_after", "negative_log_likelihood"), 0.0)),
            note=str(_first_mapping(payload, ("note", "remarks", "comment"), "") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationLabel:
    """A governed annotation/label record; withdrawal propagates to dependent batches."""

    label_id: str
    component: str
    dataset_id: str = ""
    status: str = LabelStatus.ACTIVE
    content_hash: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    created_at_utc: str = ""
    updated_at_utc: str = ""
    withdrawn_at_utc: str | None = None
    withdraw_reason: str = ""

    @classmethod
    def from_dict(cls, payload: dict[str, Any], now: str = "") -> "CalibrationLabel":
        label_id = str(_first_mapping(payload, ("label_id", "annotation_id", "id"), ""))
        if not label_id:
            raise ValueError("Calibration label requires label_id.")
        status = str(_first_mapping(payload, ("status", "state"), LabelStatus.ACTIVE)).upper()
        return cls(
            label_id=label_id,
            component=str(_first_mapping(payload, ("component", "component_id", "scope_component"), "UNKNOWN")),
            dataset_id=str(_first_mapping(payload, ("dataset_id", "dataset", "label_dataset_id"), "")),
            status=status,
            content_hash=str(_first_mapping(payload, ("content_hash", "digest", "sha256"), "")),
            payload={k: v for k, v in payload.items() if k not in {
                "label_id", "annotation_id", "id", "component", "component_id", "scope_component",
                "dataset_id", "dataset", "label_dataset_id", "status", "state",
                "content_hash", "digest", "sha256", "withdrawn_at_utc", "withdraw_reason",
            }},
            created_at_utc=str(_first_mapping(payload, ("created_at_utc", "created_at"), now) or now),
            updated_at_utc=str(_first_mapping(payload, ("updated_at_utc", "updated_at"), now) or now),
            withdrawn_at_utc=_first_mapping(payload, ("withdrawn_at_utc", "withdrawn_at"), None),
            withdraw_reason=str(_first_mapping(payload, ("withdraw_reason", "reason", "withdraw_reason_text"), "") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data


@dataclass(frozen=True)
class CalibrationBatch:
    """An immutable-ish calibration parameter release candidate / released batch."""

    batch_id: str
    temperature: float = 1.35
    status: str = BatchStatus.DRAFT
    sequence: int = 0
    version: str = ""
    overall_error_rate: float | None = None
    overall_ece: float = 0.0
    overall_nll: float = 0.0
    component_stats: tuple[ComponentCalibrationStat, ...] = ()
    label_dependencies: tuple[str, ...] = ()
    label_dataset_id: str = ""
    label_set_digest: str = ""
    parent_batch_id: str | None = None
    scope_policy: dict[str, Any] = field(default_factory=dict)
    digest: str = ""
    created_at_utc: str = ""
    updated_at_utc: str = ""
    released_at_utc: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any], now: str = "") -> "CalibrationBatch":
        batch_id = str(_first_mapping(payload, ("batch_id", "id", "calibration_batch_id"), ""))
        if not batch_id:
            raise ValueError("Calibration batch requires batch_id.")
        stats_raw = _first_mapping(payload, ("component_stats", "components", "per_component", "component_metrics"), []) or []
        stats = tuple(
            s if isinstance(s, ComponentCalibrationStat) else ComponentCalibrationStat.from_dict(dict(s))
            for s in stats_raw
        )
        deps_raw = _first_mapping(payload, ("label_dependencies", "depends_on_labels", "label_ids", "labels"), []) or []
        deps = tuple(str(x) for x in deps_raw)
        policy = dict(_first_mapping(payload, ("scope_policy", "scope", "adjudication_policy", "policy"), {}) or {})
        metadata = dict(_first_mapping(payload, ("metadata", "meta", "extra"), {}) or {})
        return cls(
            batch_id=batch_id,
            temperature=_as_float(_first_mapping(payload, ("temperature", "calibration_temperature", "T"), 1.35), 1.35),
            status=str(_first_mapping(payload, ("status", "state"), BatchStatus.DRAFT)).upper(),
            sequence=_as_int(_first_mapping(payload, ("sequence", "seq", "release_sequence"), 0)),
            version=str(_first_mapping(payload, ("version", "batch_version", "semver"), "") or ""),
            overall_error_rate=(
                None if _first_mapping(payload, ("overall_error_rate", "overall_error", "error_rate", "overall_err")) is None
                else _as_float(_first_mapping(payload, ("overall_error_rate", "overall_error", "error_rate", "overall_err")))
            ),
            overall_ece=_as_float(_first_mapping(payload, ("overall_ece", "ece", "ece_after"), 0.0)),
            overall_nll=_as_float(_first_mapping(payload, ("overall_nll", "nll", "nll_after"), 0.0)),
            component_stats=stats,
            label_dependencies=deps,
            label_dataset_id=str(_first_mapping(payload, ("label_dataset_id", "dataset_id"), "") or ""),
            label_set_digest=str(_first_mapping(payload, ("label_set_digest", "labels_digest", "dataset_digest"), "") or ""),
            parent_batch_id=_first_mapping(payload, ("parent_batch_id", "parent", "previous_batch_id"), None),
            scope_policy=policy,
            digest=str(_first_mapping(payload, ("digest", "batch_digest", "content_digest"), "") or ""),
            created_at_utc=str(_first_mapping(payload, ("created_at_utc", "created_at"), now) or now),
            updated_at_utc=str(_first_mapping(payload, ("updated_at_utc", "updated_at"), now) or now),
            released_at_utc=_first_mapping(payload, ("released_at_utc", "released_at"), None),
            metadata=metadata,
        )

    def stat_for(self, component: str) -> ComponentCalibrationStat | None:
        for stat in self.component_stats:
            if stat.component == component:
                return stat
        return None

    def content_payload(self) -> dict[str, Any]:
        """Stable content used for the batch digest (excludes runtime status/timestamps)."""
        return {
            "batch_id": self.batch_id,
            "temperature": round(float(self.temperature), 6),
            "sequence": self.sequence,
            "version": self.version,
            "overall_error_rate": self.overall_error_rate,
            "overall_ece": self.overall_ece,
            "overall_nll": self.overall_nll,
            "component_stats": [s.to_dict() for s in self.component_stats],
            "label_dependencies": list(self.label_dependencies),
            "label_dataset_id": self.label_dataset_id,
            "label_set_digest": self.label_set_digest,
            "parent_batch_id": self.parent_batch_id,
            "scope_policy": self.scope_policy,
        }

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["component_stats"] = [s.to_dict() for s in self.component_stats]
        data["label_dependencies"] = list(self.label_dependencies)
        return data


@dataclass(frozen=True)
class ScopeAssignment:
    """The adjudicated batch choice for one component."""

    component: str
    batch_id: str
    temperature: float
    reason_code: str
    reason: str
    new_label_count: int = 0
    old_label_count: int = 0
    new_error_rate: float | None = None
    old_error_rate: float | None = None
    digest: str = ""

    def to_choice(self) -> CalibrationChoice:
        return CalibrationChoice(
            batch_id=self.batch_id,
            temperature=self.temperature,
            digest=self.digest,
            reason=self.reason_code,
            component=self.component,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScopeDecision:
    """System-adjudicated old/new applicability map for a release."""

    decision_id: str
    plan_hash: str
    generated_at_utc: str
    new_batch_id: str
    old_batch_id: str
    default_batch_id: str
    policy: dict[str, Any]
    assignments: tuple[ScopeAssignment, ...]

    def assignment_for(self, component: str) -> ScopeAssignment:
        for assignment in self.assignments:
            if assignment.component == component:
                return assignment
        # Unknown component: conservative fallback to the incumbent effective batch.
        return ScopeAssignment(
            component=component,
            batch_id=self.default_batch_id,
            temperature=1.35,
            reason_code=REASON_DEFAULT_EFFECTIVE,
            reason=f"Component {component!r} not covered by scope plan; defaulting to effective batch.",
        )

    def batch_for(self, component: str) -> str:
        return self.assignment_for(component).batch_id

    def component_map(self) -> dict[str, str]:
        return {a.component: a.batch_id for a in self.assignments}

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "plan_hash": self.plan_hash,
            "generated_at_utc": self.generated_at_utc,
            "new_batch_id": self.new_batch_id,
            "old_batch_id": self.old_batch_id,
            "default_batch_id": self.default_batch_id,
            "policy": self.policy,
            "assignments": [a.to_dict() for a in self.assignments],
            "component_batch_map": self.component_map(),
        }


@dataclass(frozen=True)
class ReleaseReceipt:
    """Result of a release attempt or its idempotent retry."""

    release_id: str
    batch_id: str
    status: str
    idempotency_key: str | None
    attempt_seq: int
    previous_batch_id: str | None
    current_batch_id: str | None
    committed: bool
    interruption_stage: str = ""
    error_code: str = ""
    error_message: str = ""
    applied: bool = False
    already_completed: bool = False
    scope_plan_id: str = ""
    scope_plan_hash: str = ""
    retry_count: int = 0
    created_at_utc: str = ""
    updated_at_utc: str = ""
    completed_at_utc: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LabelWithdrawalReceipt:
    """Outcome of withdrawing a governed label and propagating to dependent batches."""

    label_id: str
    status: str
    withdrawn_at_utc: str
    reason: str
    affected_batch_ids: tuple[str, ...]
    blocked_batch_ids: tuple[str, ...]
    previous_effective_batch_id: str | None
    new_effective_batch_id: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "label_id": self.label_id,
            "status": self.status,
            "withdrawn_at_utc": self.withdrawn_at_utc,
            "reason": self.reason,
            "affected_batch_ids": list(self.affected_batch_ids),
            "blocked_batch_ids": list(self.blocked_batch_ids),
            "previous_effective_batch_id": self.previous_effective_batch_id,
            "new_effective_batch_id": self.new_effective_batch_id,
        }


@dataclass(frozen=True)
class CalibrationArchiveRecord:
    """Immutable archive row binding a report's sentence confidences to one batch snapshot."""

    archive_id: str
    report_id: str
    created_at_utc: str
    actor_role: str
    query_timestamp_utc: str
    epoch_hash: str
    effective_batch_id: str
    plan_id: str
    plan_hash: str
    trace: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "archive_id": self.archive_id,
            "report_id": self.report_id,
            "created_at_utc": self.created_at_utc,
            "actor_role": self.actor_role,
            "query_timestamp_utc": self.query_timestamp_utc,
            "epoch_hash": self.epoch_hash,
            "effective_batch_id": self.effective_batch_id,
            "plan_id": self.plan_id,
            "plan_hash": self.plan_hash,
            "calibration_trace": self.trace,
        }
