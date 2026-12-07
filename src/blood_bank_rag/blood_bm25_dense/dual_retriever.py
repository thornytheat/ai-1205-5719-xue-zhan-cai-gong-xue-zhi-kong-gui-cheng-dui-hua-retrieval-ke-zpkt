"""Dual BM25 + deterministic dense semantic retrieval, Z-score/RRF fusion, and LogSumExp."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter

from .contracts import ClauseCandidate, RetrievalBatch, RetrievalResultItem

# Semantic domain concept groups mapped to dense embedding coordinates [0..15]
SEMANTIC_CONCEPT_GROUPS: tuple[tuple[int, tuple[str, ...]], ...] = (
    (0, ("rbc", "悬浮红细胞", "红细胞", "2-6", "溶血", "冻结", "0°c")),
    (1, ("ffp", "新鲜冰冻血浆", "冰冻血浆", "-18", "水浴", "37°c", "凝血", "viii")),
    (2, ("platelets", "plt", "血小板", "单采血小板", "20-24", "振荡", "停摆", "swirling", "细菌", "μl")),
    (3, ("nat", "elisa", "核酸", "酶免", "反应性", "复检", "隔离", "物理隔离")),
    (4, ("wholeblood", "全血", "采血", "献血者", "血红蛋白", "双联条码")),
    (5, ("冷链", "超温", "温度", "偏离", "断电", "记录仪", "15分钟", "30分钟", "8.0°c")),
    (6, ("放行", "解锁", "销毁", "报废", "审批", "电子签名", "签核", "双人复核")),
    (7, ("labqc", "质控", "质控员", "transfusiondirector", "主任", "coldchainops", "collectionnurse")),
)

TOKEN_RE = re.compile(r"[+-]?\d+(?:\.\d+)?°c|[a-z0-9_/-]+|μl|[\u4e00-\u9fff]{2}|[\u4e00-\u9fff]", re.I)


def extract_retrieval_tokens(text: str) -> tuple[str, ...]:
    """Extract normalized lexical tokens (CJK bigrams/chars + ASCII/unit tokens)."""
    norm = unicodedata.normalize("NFKC", text).replace("\u2212", "-").replace("\uff5e", "~").lower()
    norm = norm.replace("ul", "μl")
    tokens: list[str] = []
    for raw_match in TOKEN_RE.finditer(norm):
        piece = raw_match.group(0)
        tokens.append(piece)
    # Add overlapping CJK bigrams for contiguous Chinese runs.
    for han_run in re.findall(r"[\u4e00-\u9fff]{2,}", norm):
        for i in range(len(han_run) - 1):
            tokens.append(han_run[i:i + 2])
    return tuple(tokens)


def encode_dense_vector(text: str, dim: int = 64) -> list[float]:
    """Deterministic pure-stdlib 64-D dense semantic + hashed subword embedding (L2-normalized)."""
    norm = unicodedata.normalize("NFKC", text).replace("\u2212", "-").lower()
    vec = [0.0] * dim

    # Semantic concept coordinates (indices 0..15)
    for idx, keywords in SEMANTIC_CONCEPT_GROUPS:
        hits = sum(1 for kw in keywords if kw in norm)
        if hits > 0:
            vec[idx] += 1.6 * math.log1p(hits)
            vec[(idx + 8) % 16] += 0.65 * math.log1p(hits)

    # Signed hashed n-gram coordinates (indices 16..dim-1)
    proj_width = dim - 16
    tokens = extract_retrieval_tokens(norm)
    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        bucket = 16 + (int.from_bytes(digest[:4], "big") % proj_width)
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        weight = 1.25 if len(tok) >= 2 else 0.45
        vec[bucket] += sign * weight

    norm_sq = sum(v * v for v in vec)
    if norm_sq <= 1e-18:
        return vec
    inv = 1.0 / math.sqrt(norm_sq)
    return [v * inv for v in vec]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    na = math.sqrt(sum(a * a for a in vec_a))
    nb = math.sqrt(sum(b * b for b in vec_b))
    if na <= 1e-18 or nb <= 1e-18:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def welford_zscores(values: list[float], eps: float = 1e-9) -> list[float]:
    """Single-pass Welford mean/variance Z-score normalization with zero-variance guard."""
    n = len(values)
    if n == 0:
        return []
    mean = 0.0
    m2 = 0.0
    for idx, val in enumerate(values, start=1):
        delta = val - mean
        mean += delta / idx
        delta2 = val - mean
        m2 += delta * delta2
    variance = m2 / n if n > 0 else 0.0
    std = math.sqrt(max(0.0, variance) + eps)
    if variance <= 1e-15:
        return [0.0 for _ in values]
    return [(val - mean) / std for val in values]


def stabilized_logsumexp(logits: list[float]) -> float:
    """Numerically stable LogSumExp: m + log(sum(exp(x_i - m))), immune to +/-500 overflow."""
    if not logits:
        return float("-inf")
    max_val = max(logits)
    if math.isinf(max_val):
        return max_val
    acc = sum(math.exp(x - max_val) for x in logits)
    return max_val + math.log(acc)


def calibrated_softmax(logits: list[float], temperature: float = 1.0) -> list[float]:
    """Temperature-scaled stable Softmax via max-subtraction."""
    if not logits:
        return []
    temp = max(1e-6, float(temperature))
    scaled = [x / temp for x in logits]
    lse = stabilized_logsumexp(scaled)
    probs = [math.exp(x - lse) for x in scaled]
    total = sum(probs)
    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / len(logits)
        return [uniform for _ in logits]
    return [p / total for p in probs]


def compute_bm25_scores(
    query_tokens: tuple[str, ...],
    candidates: list[ClauseCandidate],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Compute BM25 scores over authorized candidate clauses."""
    n_docs = len(candidates)
    if n_docs == 0 or not query_tokens:
        return [0.0] * n_docs

    doc_tokens = [
        c.tokens if c.tokens else extract_retrieval_tokens(f"{c.component} {c.text}")
        for c in candidates
    ]
    doc_freqs: Counter[str] = Counter()
    for toks in doc_tokens:
        for t in set(toks):
            doc_freqs[t] += 1

    avgdl = sum(len(t) for t in doc_tokens) / max(1, n_docs)
    q_counts = Counter(query_tokens)

    scores: list[float] = []
    for toks in doc_tokens:
        dl = len(toks)
        tf_map = Counter(toks)
        score = 0.0
        for term, qf in q_counts.items():
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            df = doc_freqs.get(term, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / max(1e-9, avgdl)))
            term_score = idf * ((tf * (k1 + 1.0)) / max(1e-9, denom))
            score += term_score * (1.0 + 0.15 * (qf - 1))
        scores.append(score)
    return scores


def fuse_dual_scores(
    query_text: str,
    query_tokens: tuple[str, ...],
    candidates: list[ClauseCandidate],
    index_epoch_hash: str,
    top_k: int = 6,
    bm25_k1: float = 1.5,
    bm25_b: float = 0.75,
    rrf_k: int = 60,
    ips_alpha: float = 0.35,
    w_bm25: float = 0.55,
    w_dense: float = 0.45,
    softmax_temp: float = 0.65,
    bm25_scale_multiplier: float = 1.0,
) -> RetrievalBatch:
    """Execute BM25 + dense scoring, Z-score + RRF + IPS fusion, and calibrated softmax."""
    n = len(candidates)
    if n == 0:
        return RetrievalBatch(
            index_epoch_hash=index_epoch_hash,
            candidate_count=0,
            log_sum_exp=float("-inf"),
            top_k=top_k,
            results=(),
            cache_hit=False,
        )

    bm25_raw = [
        s * bm25_scale_multiplier
        for s in compute_bm25_scores(query_tokens, candidates, k1=bm25_k1, b=bm25_b)
    ]
    q_vec = encode_dense_vector(query_text)
    dense_raw = [
        cosine_similarity(q_vec, encode_dense_vector(f"{c.component} {c.section} {c.text}"))
        for c in candidates
    ]

    bm25_z = welford_zscores(bm25_raw)
    dense_z = welford_zscores(dense_raw)

    bm25_order = sorted(range(n), key=lambda i: (-bm25_raw[i], candidates[i].clause_id))
    dense_order = sorted(range(n), key=lambda i: (-dense_raw[i], candidates[i].clause_id))
    bm25_ranks = [0] * n
    dense_ranks = [0] * n
    for rank, idx in enumerate(bm25_order, start=1):
        bm25_ranks[idx] = rank
    for rank, idx in enumerate(dense_order, start=1):
        dense_ranks[idx] = rank

    fused_scores: list[float] = []
    rrf_scores: list[float] = []
    ips_weights: list[float] = []
    for i, cand in enumerate(candidates):
        rrf = (1.0 / (rrf_k + bm25_ranks[i])) + (1.0 / (rrf_k + dense_ranks[i]))
        # IPS propensity correction boosts buried high-relevance clauses in deep slots.
        ips = 1.0 + ips_alpha * math.log1p(max(0, cand.exposure_position - 1))
        z_combo = w_bm25 * bm25_z[i] + w_dense * dense_z[i]
        fused = (0.55 * z_combo + 25.0 * rrf) * ips
        rrf_scores.append(rrf)
        ips_weights.append(ips)
        fused_scores.append(fused)

    probs = calibrated_softmax(fused_scores, temperature=softmax_temp)
    lse = stabilized_logsumexp([s / max(1e-6, softmax_temp) for s in fused_scores])

    ranked_indices = sorted(
        range(n),
        key=lambda i: (-fused_scores[i], candidates[i].clause_id),
    )[: max(1, top_k)]

    items = tuple(
        RetrievalResultItem(
            clause_id=candidates[i].clause_id,
            doc_id=candidates[i].doc_id,
            component=candidates[i].component,
            section=candidates[i].section,
            text=candidates[i].text,
            bm25_raw=round(bm25_raw[i], 6),
            dense_cosine=round(dense_raw[i], 6),
            bm25_z=round(bm25_z[i], 6),
            dense_z=round(dense_z[i], 6),
            rrf_score=round(rrf_scores[i], 6),
            ips_weight=round(ips_weights[i], 6),
            fused_score=round(fused_scores[i], 6),
            calibrated_prob=round(probs[i], 6),
            bm25_rank=bm25_ranks[i],
            dense_rank=dense_ranks[i],
        )
        for i in ranked_indices
    )

    return RetrievalBatch(
        index_epoch_hash=index_epoch_hash,
        candidate_count=n,
        log_sum_exp=round(lse, 6),
        top_k=top_k,
        results=items,
        cache_hit=False,
    )
