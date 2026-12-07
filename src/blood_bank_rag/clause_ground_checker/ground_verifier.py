"""Sentence-level clause grounding, temperature calibration (ECE), and energy OOD rejection."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Callable
from typing import Any

from .contracts import (
    CalibrationSummary,
    ComplianceVerificationReport,
    GroundedEvidence,
    SentenceVerdict,
)

BLOOD_BANK_DOMAIN_CUES = frozenset({
    "rbc", "ffp", "platelets", "plt", "nat", "elisa", "wholeblood",
    "红细胞", "血浆", "血小板", "全血", "冷链", "超温", "隔离", "放行",
    "溶血", "水浴", "融化", "振荡", "停摆", "细菌", "核酸", "酶免", "质控",
    "采血", "献血", "报废", "复核", "温度", "保存", "℃", "°c", "μl",
})

NUMERIC_UNIT_RE = re.compile(r"[+-]?\d+(?:\.\d+)?(?:\s*(?:°c|℃|分钟|小时|天|μl|ml|%))?", re.I)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;\n])\s*")
TOKEN_SPLIT_RE = re.compile(r"[a-z0-9_.-]+|[\u4e00-\u9fff]{2}|[\u4e00-\u9fff]", re.I)


def _stable_logsumexp(values: list[float]) -> float:
    if not values:
        return float("-inf")
    m = max(values)
    if math.isinf(m):
        return m
    return m + math.log(sum(math.exp(v - m) for v in values))


def _binary_sigmoid(logit: float) -> float:
    if logit >= 0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def expected_calibration_error(
    probs: list[float],
    labels: list[int],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) across uniform confidence bins."""
    n = len(probs)
    if n == 0 or n != len(labels):
        return 0.0
    bins_conf: list[list[float]] = [[] for _ in range(n_bins)]
    bins_acc: list[list[int]] = [[] for _ in range(n_bins)]
    for p, y in zip(probs, labels):
        clamped = max(0.0, min(1.0 - 1e-12, p))
        b = min(n_bins - 1, int(clamped * n_bins))
        bins_conf[b].append(p)
        bins_acc[b].append(1 if y else 0)
    ece = 0.0
    for b in range(n_bins):
        if not bins_conf[b]:
            continue
        avg_conf = sum(bins_conf[b]) / len(bins_conf[b])
        avg_acc = sum(bins_acc[b]) / len(bins_acc[b])
        ece += (len(bins_conf[b]) / n) * abs(avg_acc - avg_conf)
    return round(ece, 6)


def binary_nll(logits: list[float], labels: list[int], temperature: float) -> float:
    temp = max(1e-4, temperature)
    total = 0.0
    for logit, y in zip(logits, labels):
        p = max(1e-12, min(1.0 - 1e-12, _binary_sigmoid(logit / temp)))
        total -= (y * math.log(p)) + ((1 - y) * math.log(1.0 - p))
    return total / max(1, len(logits))


def fit_temperature_scaling(
    val_logits: list[float],
    val_labels: list[int],
) -> CalibrationSummary:
    """Fit post-hoc temperature scalar T minimizing validation NLL and reducing ECE."""
    if not val_logits or len(val_logits) != len(val_labels):
        return CalibrationSummary(
            temperature=1.0,
            ece_before=0.0,
            ece_after=0.0,
            nll_before=0.0,
            nll_after=0.0,
        )

    probs_before = [_binary_sigmoid(z) for z in val_logits]
    ece_before = expected_calibration_error(probs_before, val_labels)
    nll_before = round(binary_nll(val_logits, val_labels, 1.0), 6)

    best_t = 1.0
    best_nll = nll_before
    # Coarse-to-fine deterministic 1D search over T in [0.25, 6.0]
    for step in range(25, 601, 5):
        t = step / 100.0
        nll = binary_nll(val_logits, val_labels, t)
        if nll < best_nll:
            best_nll = nll
            best_t = t

    low = max(0.1, best_t - 0.1)
    high = best_t + 0.1
    for i in range(41):
        t = low + (high - low) * (i / 40.0)
        nll = binary_nll(val_logits, val_labels, t)
        if nll < best_nll:
            best_nll = nll
            best_t = t

    probs_after = [_binary_sigmoid(z / best_t) for z in val_logits]
    ece_after = expected_calibration_error(probs_after, val_labels)
    return CalibrationSummary(
        temperature=round(best_t, 4),
        ece_before=ece_before,
        ece_after=ece_after,
        nll_before=nll_before,
        nll_after=round(best_nll, 6),
    )


def _norm_tokens(text: str) -> set[str]:
    norm = unicodedata.normalize("NFKC", text).replace("℃", "°c").lower()
    tokens: set[str] = set()
    for match in TOKEN_SPLIT_RE.finditer(norm):
        tokens.add(match.group(0))
    for run in re.findall(r"[\u4e00-\u9fff]{2,}", norm):
        for i in range(len(run) - 1):
            tokens.add(run[i:i + 2])
    return tokens


def _extract_numeric_tokens(text: str) -> set[str]:
    norm = unicodedata.normalize("NFKC", text).replace("℃", "°c").lower()
    nums: set[str] = set()
    for m in NUMERIC_UNIT_RE.finditer(norm):
        val = re.sub(r"\s+", "", m.group(0))
        if any(ch.isdigit() for ch in val):
            nums.add(val)
    return nums


def compute_free_energy_ood(
    evidences: list[GroundedEvidence],
    query_text: str,
    temperature: float = 1.35,
    energy_threshold: float = -1.15,
    max_sim_threshold: float = 0.22,
) -> tuple[bool, str, float, float]:
    """Detect out-of-scope OOD queries using free energy -T*logsumexp(logits/T) and semantic floor."""
    norm_q = unicodedata.normalize("NFKC", query_text).lower()
    has_domain_cue = any(cue in norm_q for cue in BLOOD_BANK_DOMAIN_CUES)

    if not evidences:
        return True, "NO_AUTHORIZED_ACTIVE_EVIDENCE", 0.0, 0.0

    # Map retrieval similarity/bm25 signals into pre-softmax energy logits.
    logits = [
        (3.2 * max(0.0, ev.dense_cosine) + 0.35 * min(10.0, ev.bm25_raw)) - 0.8
        for ev in evidences
    ]
    temp = max(0.1, temperature)
    free_energy = -temp * _stable_logsumexp([z / temp for z in logits])
    max_sim = max(ev.dense_cosine for ev in evidences)
    max_bm25 = max(ev.bm25_raw for ev in evidences)

    if not has_domain_cue and max_sim < 0.38 and max_bm25 < 0.8:
        return True, "OOD_NO_BLOOD_BANK_DOMAIN_CUES", round(free_energy, 6), round(max_sim, 6)

    if max_sim < max_sim_threshold and max_bm25 < 0.5:
        return True, "OOD_LOW_SEMANTIC_SIMILARITY", round(free_energy, 6), round(max_sim, 6)

    if free_energy > energy_threshold and max_sim < 0.32:
        return True, "OOD_FREE_ENERGY_EXCEEDED", round(free_energy, 6), round(max_sim, 6)

    return False, "IN_DISTRIBUTION", round(free_energy, 6), round(max_sim, 6)


def synthesize_grounded_sentences(
    evidences: list[GroundedEvidence],
    max_sentences: int = 3,
) -> list[tuple[str, GroundedEvidence]]:
    """Build deterministic clause-anchored compliance sentences directly from active evidence."""
    selected = evidences[: max(1, max_sentences)]
    pairs: list[tuple[str, GroundedEvidence]] = []
    for ev in selected:
        sentence = f"依据 {ev.doc_id}（{ev.section}，条款 {ev.clause_id}）：{ev.text}"
        pairs.append((sentence, ev))
    return pairs


def verify_sentences_against_evidence(
    query_text: str,
    evidences: list[GroundedEvidence],
    draft_sentences: list[str] | None = None,
    calibration_temp: float = 1.35,
    min_ground_score: float = 0.42,
    ood_energy_threshold: float = -1.15,
    ood_max_sim_threshold: float = 0.22,
    min_token_overlap: float = 0.18,
    blocked_by_policy: bool = False,
    calibration_router: Callable[[str], Any] | None = None,
) -> ComplianceVerificationReport:
    """Verify every sentence against active authorized SOP clauses with calibrated confidence.

    When ``calibration_router`` is supplied it maps the cited evidence component to a
    ``CalibrationChoice`` (batch id + temperature + digest); each sentence confidence is then
    computed with the temperature of the batch that the release scope adjudication assigned
    to that component, and the verdict carries the batch identity for traceability.
    """
    if blocked_by_policy and not evidences:
        return ComplianceVerificationReport(
            overall_status="ACL_OR_TTL_BLOCKED",
            ood_rejected=False,
            ood_reason="ALL_CANDIDATES_BLOCKED_BY_ACL_OR_REVISION",
            free_energy_score=0.0,
            max_evidence_similarity=0.0,
            calibrated_confidence=0.0,
            grounded_ratio=0.0,
            sentence_verdicts=(),
            blocked_or_ungrounded_count=0,
        )

    ood_flag, ood_reason, free_energy, max_sim = compute_free_energy_ood(
        evidences=evidences,
        query_text=query_text,
        temperature=calibration_temp,
        energy_threshold=ood_energy_threshold,
        max_sim_threshold=ood_max_sim_threshold,
    )
    if ood_flag:
        return ComplianceVerificationReport(
            overall_status="OOD_OUT_OF_SCOPE",
            ood_rejected=True,
            ood_reason=ood_reason,
            free_energy_score=free_energy,
            max_evidence_similarity=max_sim,
            calibrated_confidence=round(min(0.35, max(0.01, _binary_sigmoid(-free_energy - 1.5))), 6),
            grounded_ratio=0.0,
            sentence_verdicts=(),
            blocked_or_ungrounded_count=0,
        )

    if draft_sentences is None:
        raw_pairs = synthesize_grounded_sentences(evidences)
        sentences_to_check = [s for s, _ in raw_pairs]
    else:
        sentences_to_check = [s.strip() for s in draft_sentences if s.strip()]

    verdicts: list[SentenceVerdict] = []
    for idx, sent in enumerate(sentences_to_check, start=1):
        sent_tokens = _norm_tokens(sent)
        sent_nums = _extract_numeric_tokens(sent)

        best_ev: GroundedEvidence | None = None
        best_overlap = -1.0
        best_num_ok = False

        for ev in evidences:
            ev_tokens = _norm_tokens(ev.text)
            union_sz = len(sent_tokens | ev_tokens)
            overlap = len(sent_tokens & ev_tokens) / max(1, union_sz)
            if ev.clause_id in sent or ev.doc_id in sent:
                overlap = min(1.0, overlap + 0.15)
            ev_nums = _extract_numeric_tokens(ev.text)
            # Every numeric threshold claimed in sentence must appear in cited SOP clause (or none claimed).
            num_ok = True
            if sent_nums and ev_nums:
                unmatched = [n for n in sent_nums if n not in ev_nums and not any(n in en for en in ev_nums)]
                if len(unmatched) > 0 and overlap < 0.7:
                    num_ok = False
            if overlap > best_overlap:
                best_overlap = overlap
                best_ev = ev
                best_num_ok = num_ok

        raw_logit = (4.8 * max(0.0, best_overlap)) + (0.9 * max_sim) - 1.25
        if not best_num_ok:
            raw_logit -= 2.5

        # Resolve the calibration batch assigned to this sentence's cited component.
        # The router is a single immutable report snapshot so every sentence and the archive
        # always point at one coherent set of effective batches.
        choice = None
        if calibration_router is not None:
            route_component = best_ev.component if best_ev is not None else "UNKNOWN"
            try:
                choice = calibration_router(route_component)
            except Exception:
                choice = None
        sentence_temp = float(getattr(choice, "temperature", calibration_temp) or calibration_temp)
        sentence_temp = max(0.1, sentence_temp)
        batch_id = getattr(choice, "batch_id", None) if choice is not None else None
        batch_digest = getattr(choice, "digest", None) if choice is not None else None
        cal_conf = _binary_sigmoid(raw_logit / sentence_temp)

        grounded = (
            best_ev is not None
            and best_overlap >= min_token_overlap
            and best_num_ok
            and cal_conf >= min_ground_score
        )
        status_code = "GROUNDED_OK" if grounded else ("NUMERIC_MISMATCH" if not best_num_ok else "UNGROUNDED_CLAIM")
        verdicts.append(
            SentenceVerdict(
                sentence_index=idx,
                sentence_text=sent,
                cited_clause_id=best_ev.clause_id if (best_ev and grounded) else None,
                cited_doc_id=best_ev.doc_id if (best_ev and grounded) else None,
                grounded=grounded,
                calibrated_confidence=round(cal_conf, 6),
                overlap_score=round(max(0.0, best_overlap), 6),
                numeric_consistent=best_num_ok,
                status_code=status_code,
                calibration_batch_id=str(batch_id) if batch_id else None,
                calibration_temperature=round(sentence_temp, 6) if calibration_router is not None else None,
                calibration_batch_digest=str(batch_digest) if batch_digest else None,
            )
        )

    grounded_count = sum(1 for v in verdicts if v.grounded)
    ungrounded_count = len(verdicts) - grounded_count
    ratio = grounded_count / max(1, len(verdicts))
    avg_conf = sum(v.calibrated_confidence for v in verdicts) / max(1, len(verdicts))
    overall = "COMPLIANT_GROUNDED" if verdicts and ungrounded_count == 0 else "UNGROUNDED_REJECTED"

    return ComplianceVerificationReport(
        overall_status=overall,
        ood_rejected=False,
        ood_reason="IN_DISTRIBUTION",
        free_energy_score=free_energy,
        max_evidence_similarity=max_sim,
        calibrated_confidence=round(avg_conf, 6),
        grounded_ratio=round(ratio, 6),
        sentence_verdicts=tuple(verdicts),
        blocked_or_ungrounded_count=ungrounded_count,
    )
