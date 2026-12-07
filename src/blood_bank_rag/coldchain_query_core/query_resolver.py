"""NFKC/CJK/Greek/unit offset-preserving tokenizer and multi-turn query resolver."""

from __future__ import annotations

import re
import unicodedata

from .contracts import (
    ColdChainMeasurement,
    DialogTurn,
    ResolvedQuery,
    TokenOffsetSpan,
)

COMPONENT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("RBC", re.compile(r"(?:悬浮红细胞|红细胞悬液|\bRBC\b|red\s*blood\s*cell)", re.I)),
    ("FFP", re.compile(r"(?:新鲜冰冻血浆|\bFFP\b|fresh\s*frozen\s*plasma|VIII因子)", re.I)),
    ("Platelets", re.compile(r"(?:单采血小板|血小板|\bPlatelets?\b|\bPLT\b|振荡)", re.I)),
    ("NAT_ELISA", re.compile(r"(?:\bNAT\b|\bELISA\b|核酸检测|酶免|物理隔离|隔离库)", re.I)),
    ("WholeBlood", re.compile(r"(?:全血|采血现场|\bWholeBlood\b)", re.I)),
)

ANAPHORA_PATTERN = re.compile(r"(?:该袋|这袋|上述|该批|这批|该血袋|此袋|它)")

WORD_TOKEN_RE = re.compile(
    r"[+-]?\d+(?:\.\d+)?(?:°C|°F|μL|uL|mL|rpm|小时|分钟|天|%|°)?|"
    r"[A-Za-z\u00c0-\u024f][A-Za-z0-9\u00c0-\u024f_/-]*|"
    r"[μΜ][A-Za-z]+|"
    r"[\u4e00-\u9fff]+"
)

TEMP_RANGE_RE = re.compile(
    r"([+-]?\d+(?:\.\d+)?)\s*[~～\-至到]\s*([+-]?\d+(?:\.\d+)?)\s*°C",
    re.I,
)
TEMP_SINGLE_RE = re.compile(r"(<=|>=|<|>)?\s*([+-]?\d+(?:\.\d+)?)\s*°C", re.I)
DURATION_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(分钟|小时|天)")
VOLUME_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(μL|uL|mL)", re.I)

COMPONENT_THRESHOLDS: dict[str, tuple[float, float]] = {
    "RBC": (2.0, 6.0),
    "FFP": (-60.0, -18.0),
    "Platelets": (20.0, 24.0),
}

DOMAIN_BIGRAM_TERMS = frozenset({
    "红细胞", "悬浮红", "血浆", "冰冻血", "血小板", "振荡", "冷链", "超温",
    "隔离", "放行", "解锁", "复核", "报废", "溶血", "水浴", "融化", "细菌",
    "核酸", "酶免", "反应性", "停摆", "停振", "保存", "采集", "全血", "质控",
})


def build_nfkc_alignment(text: str) -> tuple[str, list[tuple[int, int]], list[int]]:
    """Normalize text with NFKC while maintaining exact original [char_start, char_end) and UTF-8 bytes."""
    byte_prefix: list[int] = [0]
    for ch in text:
        byte_prefix.append(byte_prefix[-1] + len(ch.encode("utf-8")))

    norm_chars: list[str] = []
    norm_to_orig: list[tuple[int, int]] = []

    idx = 0
    total_len = len(text)
    while idx < total_len:
        cluster_start = idx
        idx += 1
        while idx < total_len and unicodedata.category(text[idx]).startswith("M"):
            idx += 1
        cluster = text[cluster_start:idx]
        # Map minus sign U+2212 and full-width wave tilde cleanly alongside NFKC.
        mapped_cluster = cluster.replace("\u2212", "-").replace("\uff5e", "~")
        nfkc_piece = unicodedata.normalize("NFKC", mapped_cluster)
        if not nfkc_piece:
            continue
        for out_ch in nfkc_piece:
            if unicodedata.category(out_ch) == "Cf":
                continue
            if unicodedata.category(out_ch).startswith("M") and norm_to_orig:
                prev_s, _ = norm_to_orig[-1]
                norm_to_orig[-1] = (prev_s, idx)
                norm_chars.append(out_ch)
                norm_to_orig.append((prev_s, idx))
            else:
                norm_chars.append(out_ch)
                norm_to_orig.append((cluster_start, idx))

    return "".join(norm_chars), norm_to_orig, byte_prefix


def _orig_span(
    norm_start: int,
    norm_end: int,
    norm_to_orig: list[tuple[int, int]],
    byte_prefix: list[int],
    raw_text: str,
) -> tuple[int, int, int, int, str]:
    if not norm_to_orig or norm_start >= norm_end:
        return 0, 0, 0, 0, ""
    clamped_end = min(norm_end - 1, len(norm_to_orig) - 1)
    char_start = norm_to_orig[norm_start][0]
    char_end = norm_to_orig[clamped_end][1]
    byte_start = byte_prefix[char_start]
    byte_end = byte_prefix[char_end]
    return char_start, char_end, byte_start, byte_end, raw_text[char_start:char_end]


def tokenize_with_offsets(text: str, turn_id: int = 1) -> tuple[str, list[TokenOffsetSpan]]:
    """Tokenize CJK/English/Greek/unit text preserving exact original character & UTF-8 byte spans."""
    norm_text, norm_to_orig, byte_prefix = build_nfkc_alignment(text)
    spans: list[TokenOffsetSpan] = []

    for match in WORD_TOKEN_RE.finditer(norm_text):
        n_start, n_end = match.span()
        piece = match.group(0)
        if re.fullmatch(r"[\u4e00-\u9fff]+", piece):
            # Emit both 2-char overlapping CJK terms and individual characters for recall precision.
            if len(piece) >= 2:
                for pos in range(len(piece) - 1):
                    sub = piece[pos:pos + 2]
                    cs, ce, bs, be, raw_s = _orig_span(
                        n_start + pos, n_start + pos + 2, norm_to_orig, byte_prefix, text
                    )
                    spans.append(
                        TokenOffsetSpan(
                            token=raw_s,
                            normalized=sub,
                            turn_id=turn_id,
                            char_start=cs,
                            char_end=ce,
                            byte_start=bs,
                            byte_end=be,
                            raw_slice=raw_s,
                            kind="cjk_bigram",
                        )
                    )
            for pos, ch in enumerate(piece):
                cs, ce, bs, be, raw_s = _orig_span(
                    n_start + pos, n_start + pos + 1, norm_to_orig, byte_prefix, text
                )
                spans.append(
                    TokenOffsetSpan(
                        token=raw_s,
                        normalized=ch,
                        turn_id=turn_id,
                        char_start=cs,
                        char_end=ce,
                        byte_start=bs,
                        byte_end=be,
                        raw_slice=raw_s,
                        kind="cjk_char",
                    )
                )
        else:
            cs, ce, bs, be, raw_s = _orig_span(
                n_start, n_end, norm_to_orig, byte_prefix, text
            )
            norm_tok = piece.replace("Μ", "μ").replace("uL", "μL").lower()
            spans.append(
                TokenOffsetSpan(
                    token=raw_s,
                    normalized=norm_tok,
                    turn_id=turn_id,
                    char_start=cs,
                    char_end=ce,
                    byte_start=bs,
                    byte_end=be,
                    raw_slice=raw_s,
                    kind="alnum_unit",
                )
            )
    return norm_text, spans


def detect_component_entity(norm_text: str) -> str:
    """Detect primary blood component or NAT/ELISA scope from normalized text."""
    for comp, pattern in COMPONENT_PATTERNS:
        if pattern.search(norm_text):
            return comp
    return "UNKNOWN"


def extract_coldchain_measurements(
    raw_text: str,
    component: str,
    turn_id: int = 1,
) -> list[ColdChainMeasurement]:
    """Extract temperature, duration, and μL/mL unit values with exact source offsets."""
    norm_text, norm_to_orig, byte_prefix = build_nfkc_alignment(raw_text)
    results: list[ColdChainMeasurement] = []
    covered_ranges: list[tuple[int, int]] = []
    bounds = COMPONENT_THRESHOLDS.get(component)

    for match in TEMP_RANGE_RE.finditer(norm_text):
        low = float(match.group(1))
        high = float(match.group(2))
        n_s, n_e = match.span()
        covered_ranges.append((n_s, n_e))
        cs, ce, bs, be, raw_s = _orig_span(n_s, n_e, norm_to_orig, byte_prefix, raw_text)
        results.append(
            ColdChainMeasurement(
                kind="temperature_range",
                value=low,
                range_high=high,
                unit="°C",
                turn_id=turn_id,
                char_start=cs,
                char_end=ce,
                byte_start=bs,
                byte_end=be,
                raw_slice=raw_s,
                excursion_flag=False,
                note=f"target_range [{low}, {high}] °C",
            )
        )

    for match in TEMP_SINGLE_RE.finditer(norm_text):
        n_s, n_e = match.span()
        if any(n_s >= rs and n_e <= re_ for rs, re_ in covered_ranges):
            continue
        op = match.group(1) or ""
        val = float(match.group(2))
        excursion = False
        note = ""
        if bounds is not None and not op:
            b_low, b_high = bounds
            if val < b_low or val > b_high:
                excursion = True
                note = f"outside {component} band [{b_low}, {b_high}] °C"
        cs, ce, bs, be, raw_s = _orig_span(n_s, n_e, norm_to_orig, byte_prefix, raw_text)
        results.append(
            ColdChainMeasurement(
                kind="temperature_point",
                value=val,
                range_high=None,
                unit="°C",
                turn_id=turn_id,
                char_start=cs,
                char_end=ce,
                byte_start=bs,
                byte_end=be,
                raw_slice=raw_s,
                excursion_flag=excursion,
                note=note,
            )
        )

    for match in DURATION_RE.finditer(norm_text):
        val = float(match.group(1))
        unit = match.group(2)
        n_s, n_e = match.span()
        cs, ce, bs, be, raw_s = _orig_span(n_s, n_e, norm_to_orig, byte_prefix, raw_text)
        excursion = (component == "RBC" and unit == "分钟" and val > 30.0) or (
            component == "Platelets" and unit == "小时" and val > 2.0
        )
        results.append(
            ColdChainMeasurement(
                kind="duration",
                value=val,
                range_high=None,
                unit=unit,
                turn_id=turn_id,
                char_start=cs,
                char_end=ce,
                byte_start=bs,
                byte_end=be,
                raw_slice=raw_s,
                excursion_flag=excursion,
                note="duration threshold exceeded" if excursion else "",
            )
        )

    for match in VOLUME_RE.finditer(norm_text):
        val = float(match.group(1))
        unit = match.group(2).replace("uL", "μL")
        n_s, n_e = match.span()
        cs, ce, bs, be, raw_s = _orig_span(n_s, n_e, norm_to_orig, byte_prefix, raw_text)
        results.append(
            ColdChainMeasurement(
                kind="volume_unit",
                value=val,
                range_high=None,
                unit=unit,
                turn_id=turn_id,
                char_start=cs,
                char_end=ce,
                byte_start=bs,
                byte_end=be,
                raw_slice=raw_s,
                excursion_flag=False,
                note="",
            )
        )

    return results


def resolve_multiturn_query(turns: list[DialogTurn]) -> ResolvedQuery:
    """Resolve multi-turn blood-bank QC dialog, preserving exact spans and carrying context."""
    if not turns:
        return ResolvedQuery(
            latest_turn_id=0,
            raw_latest_text="",
            normalized_latest_text="",
            resolved_text="",
            detected_component="UNKNOWN",
            anaphora_resolved=False,
            carried_entities=(),
            query_terms=(),
            warnings=("EMPTY_TURNS",),
        )

    carried_component = "UNKNOWN"
    carried_entities: list[str] = []
    all_measurements: list[ColdChainMeasurement] = []
    all_spans: list[TokenOffsetSpan] = []
    norm_turns: list[str] = []

    for turn in turns:
        norm_text, spans = tokenize_with_offsets(turn.text, turn_id=turn.turn_id)
        norm_turns.append(norm_text)
        all_spans.extend(spans)
        comp = detect_component_entity(norm_text)
        if comp != "UNKNOWN":
            carried_component = comp
            if comp not in carried_entities:
                carried_entities.append(comp)
        turn_measurements = extract_coldchain_measurements(
            turn.text,
            carried_component if comp == "UNKNOWN" else comp,
            turn_id=turn.turn_id,
        )
        all_measurements.extend(turn_measurements)

    latest_turn = turns[-1]
    latest_norm = norm_turns[-1]
    latest_comp = detect_component_entity(latest_norm)
    anaphora_hit = bool(ANAPHORA_PATTERN.search(latest_norm))
    anaphora_resolved = False
    resolved_text = latest_norm

    if latest_comp == "UNKNOWN" and carried_component != "UNKNOWN":
        anaphora_resolved = True
        prefix = f"[{carried_component}] "
        prior_context = " ".join(norm_turns[:-1])
        resolved_text = f"{prefix}{latest_norm} {prior_context}".strip()
    elif anaphora_hit and len(norm_turns) > 1:
        anaphora_resolved = True
        resolved_text = f"[{carried_component}] {latest_norm} {' '.join(norm_turns[:-1])}".strip()

    seen_terms: set[str] = set()
    query_terms: list[str] = []
    # Re-tokenize resolved_text for canonical query terms while retaining exact turn spans.
    _, resolved_spans = tokenize_with_offsets(resolved_text, turn_id=latest_turn.turn_id)
    for sp in resolved_spans:
        tok = sp.normalized
        if sp.kind == "cjk_char" and tok not in {"血", "冻", "温"}:
            continue
        if len(tok) <= 1 and sp.kind != "cjk_char":
            continue
        if tok not in seen_terms:
            seen_terms.add(tok)
            query_terms.append(tok)

    if carried_component != "UNKNOWN" and carried_component.lower() not in seen_terms:
        query_terms.insert(0, carried_component.lower())

    warnings: list[str] = []
    if any(m.excursion_flag for m in all_measurements):
        warnings.append("COLDCHAIN_EXCURSION_DETECTED")

    return ResolvedQuery(
        latest_turn_id=latest_turn.turn_id,
        raw_latest_text=latest_turn.text,
        normalized_latest_text=latest_norm,
        resolved_text=resolved_text,
        detected_component=carried_component,
        anaphora_resolved=anaphora_resolved,
        carried_entities=tuple(carried_entities),
        query_terms=tuple(query_terms),
        token_spans=tuple(all_spans),
        measurements=tuple(all_measurements),
        warnings=tuple(warnings),
    )
