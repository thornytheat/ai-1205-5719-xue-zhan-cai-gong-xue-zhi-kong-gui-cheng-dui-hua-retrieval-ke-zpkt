"""Service facade for multi-turn cold-chain query resolution."""

from __future__ import annotations

from typing import Any

from blood_bank_rag.core import BloodBankError, ReasonCode

from .contracts import DialogTurn, ResolvedQuery, TokenOffsetSpan
from .query_resolver import resolve_multiturn_query, tokenize_with_offsets


class ColdChainQueryService:
    """Stateless service resolving multi-turn cold-chain QC inquiries."""

    def resolve_dialog(self, turns: list[dict[str, Any]] | list[DialogTurn]) -> ResolvedQuery:
        if not turns:
            raise BloodBankError(ReasonCode.EMPTY_QUERY, "Conversation turns must not be empty.")
        normalized_turns: list[DialogTurn] = []
        for idx, item in enumerate(turns, start=1):
            if isinstance(item, DialogTurn):
                if not item.text.strip():
                    raise BloodBankError(ReasonCode.EMPTY_QUERY, f"Turn {item.turn_id} text is empty.")
                normalized_turns.append(item)
            else:
                text = str(item.get("text", ""))
                if not text.strip():
                    raise BloodBankError(ReasonCode.EMPTY_QUERY, f"Turn {idx} text is empty.")
                normalized_turns.append(
                    DialogTurn(
                        turn_id=int(item.get("turn_id", idx)),
                        text=text,
                        role=str(item.get("role", "LabQC")),
                        timestamp=str(item.get("timestamp", "")),
                    )
                )
        return resolve_multiturn_query(normalized_turns)

    def inspect_offsets(self, text: str, turn_id: int = 1) -> tuple[str, list[TokenOffsetSpan]]:
        if not text.strip():
            raise BloodBankError(ReasonCode.EMPTY_QUERY, "Text for offset inspection must not be empty.")
        return tokenize_with_offsets(text, turn_id=turn_id)
