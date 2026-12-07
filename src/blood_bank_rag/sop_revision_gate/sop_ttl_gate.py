"""Half-open [effective_from, effective_to) evaluation and SOP overlap detection."""

from __future__ import annotations

from datetime import datetime, timezone

from blood_bank_rag.core import BloodBankError, ReasonCode

from .contracts import (
    RevisionGateBatch,
    RevisionGateDecision,
    RevisionOverlapConflict,
    SopRevisionMeta,
)


def parse_utc_timestamp(ts: str) -> datetime:
    """Parse ISO-8601 timestamp (supporting Z and explicit offsets) into UTC datetime."""
    cleaned = ts.strip()
    if not cleaned:
        raise BloodBankError(ReasonCode.INVALID_ARGUMENT, "Timestamp must not be empty.")
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        raise BloodBankError(
            ReasonCode.INVALID_ARGUMENT,
            f"Invalid ISO-8601 timestamp: {ts!r}",
        ) from exc
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _interval_label(start_str: str, end_str: str | None) -> str:
    end_part = "+inf" if end_str is None else end_str
    return f"[{start_str}, {end_part})"


def detect_revision_overlaps(
    records: list[SopRevisionMeta] | tuple[SopRevisionMeta, ...],
) -> list[RevisionOverlapConflict]:
    """Detect half-open interval overlaps within each SOP family revision chain."""
    by_family: dict[str, list[tuple[datetime, datetime | None, SopRevisionMeta]]] = {}
    for rec in records:
        start_dt = parse_utc_timestamp(rec.effective_from)
        end_dt = parse_utc_timestamp(rec.effective_to) if rec.effective_to else None
        if end_dt is not None and end_dt <= start_dt:
            raise BloodBankError(
                ReasonCode.INVALID_ARGUMENT,
                f"SOP {rec.doc_id} has empty/inverted effective interval [{rec.effective_from}, {rec.effective_to}).",
            )
        by_family.setdefault(rec.family_id, []).append((start_dt, end_dt, rec))

    conflicts: list[RevisionOverlapConflict] = []
    for family_id, items in sorted(by_family.items()):
        ordered = sorted(items, key=lambda x: (x[0], x[2].version, x[2].doc_id))
        for i in range(len(ordered)):
            s1, e1, r1 = ordered[i]
            for j in range(i + 1, len(ordered)):
                s2, e2, r2 = ordered[j]
                # Half-open [s1, e1) and [s2, e2) with s1 <= s2 overlap iff e1 is None or s2 < e1.
                if e1 is None or s2 < e1:
                    if e1 is None:
                        ov_end = r2.effective_to
                    elif e2 is None:
                        ov_end = r1.effective_to
                    else:
                        ov_end = r1.effective_to if e1 <= e2 else r2.effective_to
                    resolution = (
                        f"keep_higher_version:{r2.doc_id}"
                        if r2.version >= r1.version
                        else f"keep_higher_version:{r1.doc_id}"
                    )
                    conflicts.append(
                        RevisionOverlapConflict(
                            family_id=family_id,
                            earlier_doc_id=r1.doc_id,
                            later_doc_id=r2.doc_id,
                            overlap_start=r2.effective_from,
                            overlap_end=ov_end,
                            resolution=resolution,
                        )
                    )
    return conflicts


def evaluate_revision_gate(
    records: list[SopRevisionMeta] | tuple[SopRevisionMeta, ...],
    query_timestamp: str,
    revision_hash: str,
) -> RevisionGateBatch:
    """Filter SOP revisions using half-open [effective_from, effective_to) and revocation chains."""
    query_dt = parse_utc_timestamp(query_timestamp)
    overlaps = detect_revision_overlaps(records)

    parsed: list[tuple[SopRevisionMeta, datetime, datetime | None]] = []
    for rec in sorted(records, key=lambda r: (r.family_id, r.version, r.doc_id)):
        s_dt = parse_utc_timestamp(rec.effective_from)
        e_dt = parse_utc_timestamp(rec.effective_to) if rec.effective_to else None
        parsed.append((rec, s_dt, e_dt))

    # First pass: determine per-family highest non-revoked/non-superseded candidate active at query_dt.
    active_by_family: dict[str, list[SopRevisionMeta]] = {}
    for rec, s_dt, e_dt in parsed:
        status_upper = rec.status.upper()
        in_window = s_dt <= query_dt and (e_dt is None or query_dt < e_dt)
        if status_upper == "ACTIVE" and rec.superseded_by is None and in_window:
            active_by_family.setdefault(rec.family_id, []).append(rec)

    winning_doc_by_family: dict[str, str] = {}
    for family_id, candidates in active_by_family.items():
        winner = max(candidates, key=lambda r: (r.version, r.doc_id))
        winning_doc_by_family[family_id] = winner.doc_id

    decisions: list[RevisionGateDecision] = []
    eligible_ids: list[str] = []
    blocked_ids: list[str] = []

    for rec, s_dt, e_dt in parsed:
        status_upper = rec.status.upper()
        interval_str = _interval_label(rec.effective_from, rec.effective_to)
        if status_upper == "REVOKED":
            decisions.append(
                RevisionGateDecision(
                    doc_id=rec.doc_id,
                    family_id=rec.family_id,
                    version=rec.version,
                    eligible=False,
                    reason_code=ReasonCode.SOP_REVOKED.value,
                    interval_repr=interval_str,
                    superseded_by=rec.superseded_by,
                )
            )
            blocked_ids.append(rec.doc_id)
            continue

        if status_upper == "SUPERSEDED" or rec.superseded_by is not None:
            decisions.append(
                RevisionGateDecision(
                    doc_id=rec.doc_id,
                    family_id=rec.family_id,
                    version=rec.version,
                    eligible=False,
                    reason_code=ReasonCode.SOP_SUPERSEDED.value,
                    interval_repr=interval_str,
                    superseded_by=rec.superseded_by,
                )
            )
            blocked_ids.append(rec.doc_id)
            continue

        if query_dt < s_dt or (e_dt is not None and query_dt >= e_dt):
            decisions.append(
                RevisionGateDecision(
                    doc_id=rec.doc_id,
                    family_id=rec.family_id,
                    version=rec.version,
                    eligible=False,
                    reason_code=ReasonCode.SOP_NOT_EFFECTIVE.value,
                    interval_repr=interval_str,
                    superseded_by=rec.superseded_by,
                )
            )
            blocked_ids.append(rec.doc_id)
            continue

        winner_id = winning_doc_by_family.get(rec.family_id)
        if winner_id is not None and winner_id != rec.doc_id:
            decisions.append(
                RevisionGateDecision(
                    doc_id=rec.doc_id,
                    family_id=rec.family_id,
                    version=rec.version,
                    eligible=False,
                    reason_code=ReasonCode.SOP_OVERLAP_CONFLICT.value,
                    interval_repr=interval_str,
                    superseded_by=winner_id,
                )
            )
            blocked_ids.append(rec.doc_id)
            continue

        decisions.append(
            RevisionGateDecision(
                doc_id=rec.doc_id,
                family_id=rec.family_id,
                version=rec.version,
                eligible=True,
                reason_code=ReasonCode.OK.value,
                interval_repr=interval_str,
                superseded_by=None,
            )
        )
        eligible_ids.append(rec.doc_id)

    return RevisionGateBatch(
        query_timestamp_utc=query_dt.isoformat().replace("+00:00", "Z"),
        revision_hash=revision_hash,
        eligible_doc_ids=tuple(eligible_ids),
        blocked_doc_ids=tuple(blocked_ids),
        decisions=tuple(decisions),
        overlaps=tuple(overlaps),
        cache_hit=False,
    )
