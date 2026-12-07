"""Explicit data contracts for coldchain_query_core."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class DialogTurn:
    """Single user utterance in a multi-turn QC conversation."""

    turn_id: int
    text: str
    role: str = "LabQC"
    timestamp: str = ""


@dataclass(frozen=True)
class TokenOffsetSpan:
    """Token with exact character and UTF-8 byte offsets in the original string."""

    token: str
    normalized: str
    turn_id: int
    char_start: int
    char_end: int
    byte_start: int
    byte_end: int
    raw_slice: str
    kind: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ColdChainMeasurement:
    """Parsed blood-bank cold-chain temperature, duration, or volume observation."""

    kind: str
    value: float
    unit: str
    range_high: float | None
    turn_id: int
    char_start: int
    char_end: int
    byte_start: int
    byte_end: int
    raw_slice: str
    excursion_flag: bool = False
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ResolvedQuery:
    """Resolved multi-turn query with canonical terms, measurements, and exact spans."""

    latest_turn_id: int
    raw_latest_text: str
    normalized_latest_text: str
    resolved_text: str
    detected_component: str
    anaphora_resolved: bool
    carried_entities: tuple[str, ...]
    query_terms: tuple[str, ...]
    token_spans: tuple[TokenOffsetSpan, ...] = field(default_factory=tuple)
    measurements: tuple[ColdChainMeasurement, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "latest_turn_id": self.latest_turn_id,
            "raw_latest_text": self.raw_latest_text,
            "normalized_latest_text": self.normalized_latest_text,
            "resolved_text": self.resolved_text,
            "detected_component": self.detected_component,
            "anaphora_resolved": self.anaphora_resolved,
            "carried_entities": list(self.carried_entities),
            "query_terms": list(self.query_terms),
            "token_spans": [item.to_dict() for item in self.token_spans],
            "measurements": [item.to_dict() for item in self.measurements],
            "warnings": list(self.warnings),
        }
