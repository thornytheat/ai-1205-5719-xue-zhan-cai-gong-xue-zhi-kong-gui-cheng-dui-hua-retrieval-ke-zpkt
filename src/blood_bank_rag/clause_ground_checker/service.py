"""Service facade for sentence-level clause grounding and calibration."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from blood_bank_rag.core import BloodBankError, ReasonCode

from .contracts import (
    CalibrationSummary,
    ComplianceVerificationReport,
    GroundedEvidence,
)
from .ground_verifier import (
    fit_temperature_scaling,
    verify_sentences_against_evidence,
)


class ClauseGroundCheckerService:
    """Verifies response sentences against active authorized SOP evidence."""

    def __init__(self, grounding_config: dict[str, Any] | None = None) -> None:
        self._config = grounding_config or {}
        self._calibration_temp = float(self._config.get("calibration_temperature", 1.35))

    @property
    def calibration_temperature(self) -> float:
        return self._calibration_temp

    def calibrate_temperature(
        self,
        val_logits: list[float],
        val_labels: list[int],
    ) -> CalibrationSummary:
        if len(val_logits) != len(val_labels) or not val_logits:
            raise BloodBankError(
                ReasonCode.INVALID_ARGUMENT,
                "Calibration logits and labels must be non-empty and of equal length.",
            )
        summary = fit_temperature_scaling(val_logits, val_labels)
        self._calibration_temp = summary.temperature
        return summary

    def verify_response(
        self,
        query_text: str,
        evidences: list[GroundedEvidence] | list[dict[str, Any]],
        draft_sentences: list[str] | None = None,
        blocked_by_policy: bool = False,
        calibration_router: Callable[[str], Any] | None = None,
        calibration_temperature_override: float | None = None,
    ) -> ComplianceVerificationReport:
        if not query_text.strip():
            raise BloodBankError(ReasonCode.EMPTY_QUERY, "Query text must not be empty.")

        effective_temp = (
            float(calibration_temperature_override)
            if calibration_temperature_override is not None
            else self._calibration_temp
        )
        norm_ev = [
            e if isinstance(e, GroundedEvidence) else GroundedEvidence(
                clause_id=str(e["clause_id"]),
                doc_id=str(e["doc_id"]),
                component=str(e.get("component", "UNKNOWN")),
                section=str(e.get("section", "")),
                text=str(e["text"]),
                bm25_raw=float(e.get("bm25_raw", 0.0)),
                dense_cosine=float(e.get("dense_cosine", 0.0)),
                fused_score=float(e.get("fused_score", 0.0)),
            )
            for e in evidences
        ]
        return verify_sentences_against_evidence(
            query_text=query_text,
            evidences=norm_ev,
            draft_sentences=draft_sentences,
            calibration_temp=effective_temp,
            min_ground_score=float(self._config.get("min_ground_score", 0.42)),
            ood_energy_threshold=float(self._config.get("ood_energy_threshold", -1.15)),
            ood_max_sim_threshold=float(self._config.get("ood_max_sim_threshold", 0.22)),
            min_token_overlap=float(self._config.get("min_clause_token_overlap", 0.18)),
            blocked_by_policy=blocked_by_policy,
            calibration_router=calibration_router,
        )
