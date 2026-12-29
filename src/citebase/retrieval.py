from __future__ import annotations

"""Hybrid retrieval: Okapi BM25 + signed char-ngram vector cosine + RRF + reranking."""

from collections import Counter
import hashlib
import math
import re
from .chunker import Chunk
from .embeddings import cosine_dense

# Preserves code identifiers, CLI flags, version tags, and dotted paths.
TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_./:-]*")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "me", "my", "of", "on",
    "or", "should", "that", "the", "this", "to", "use", "what", "when",
    "where", "which", "who", "why", "with", "you", "your", "did", "was",
}


def tokenize(text: str, drop_stop: bool = True) -> list[str]:
    raw = [m.group(0).lower().strip(".,;:!?()[]\"'") for m in TOKEN_RE.finditer(text or "")]
    tokens: list[str] = []
    for tok in raw:
        if not tok:
            continue
        if drop_stop and tok in STOPWORDS:
            continue
        tokens.append(tok)
        # Also split snake_case and dotted paths so partial symbol queries match.
        if any(sep in tok for sep in ("_", ".", "/", "-")):
            for part in re.split(r"[_./-]+", tok):
                if len(part) >= 2 and (not drop_stop or part not in STOPWORDS):
                    tokens.append(part)
    return tokens


def _char_ngrams(text: str) -> list[str]:
    toks = tokenize(text, drop_stop=True)
    feats = [f"w:{t}" for t in toks]
    for t in toks:
        if len(t) >= 4:
            for i in range(len(t) - 2):
                feats.append(f"c:{t[i:i+3]}")
    return feats


def _signed_hash_vector(text: str, dim: int = 1024) -> dict[int, float]:
    vec: dict[int, float] = {}
    counts = Counter(_char_ngrams(text))
    for feat, cnt in counts.items():
        h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(h, "big")
        idx = val % dim
        sign = 1.0 if (val >> 8) & 1 else -1.0
        vec[idx] = vec.get(idx, 0.0) + sign * (1.0 + math.log(cnt))
    norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    return {k: v / norm for k, v in vec.items()}


def _sparse_cosine(a: dict[int, float], b: dict[int, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return max(0.0, min(1.0, sum(v * b.get(k, 0.0) for k, v in a.items())))


def _chunk_search_text(c: Chunk) -> str:
    return f"{c.heading} {c.path} {c.version}\n{c.text}"


class HybridIndex:
    """Zero-dependency BM25 + signed hashed-vector index with RRF and lightweight reranking."""

    def __init__(self, chunks: list[Chunk], dim: int = 1024, k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.dim = dim
        self.k1 = k1
        self.b = b
        self._doc_tokens: list[list[str]] = [tokenize(_chunk_search_text(c)) for c in chunks]
        self._doc_tf: list[Counter[str]] = [Counter(t) for t in self._doc_tokens]
        self._doc_len: list[int] = [len(t) for t in self._doc_tokens]
        self._avg_len: float = (sum(self._doc_len) / len(self._doc_len)) if self._doc_len else 1.0
        self._df: Counter[str] = Counter()
        for tf in self._doc_tf:
            for term in tf:
                self._df[term] += 1
        self._n = len(chunks)
        self._vecs: list[dict[int, float]] = [_signed_hash_vector(_chunk_search_text(c), dim) for c in chunks]
        self.has_neural_embeddings: bool = any(c.embedding is not None for c in chunks)

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        return math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))

    def _bm25_scores(self, query: str, eligible: list[int]) -> list[tuple[int, float]]:
        qtoks = tokenize(query)
        scores: list[tuple[int, float]] = []
        for idx in eligible:
            tf = self._doc_tf[idx]
            dl = self._doc_len[idx]
            sc = 0.0
            for qt in qtoks:
                f = tf.get(qt, 0)
                if f == 0:
                    continue
                idf = self._idf(qt)
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / max(1.0, self._avg_len))
                sc += idf * (f * (self.k1 + 1.0)) / denom
            scores.append((idx, sc))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores

    def _vec_scores(
        self,
        query: str,
        eligible: list[int],
        query_embedding: list[float] | None = None,
    ) -> list[tuple[int, float]]:
        if query_embedding is not None and self.has_neural_embeddings:
            scores = []
            for idx in eligible:
                emb = self.chunks[idx].embedding
                sc = cosine_dense(query_embedding, emb) if emb is not None else 0.0
                scores.append((idx, sc))
            scores.sort(key=lambda x: x[1], reverse=True)
            return scores
        qv = _signed_hash_vector(query, self.dim)
        scores = [(idx, _sparse_cosine(qv, self._vecs[idx])) for idx in eligible]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores

    def _rerank_score(self, query: str, idx: int, bm25_norm: float, vec_score: float) -> float:
        c = self.chunks[idx]
        q_terms = set(tokenize(query))
        if not q_terms:
            return 0.0
        doc_terms = set(self._doc_tokens[idx])
        heading_terms = set(tokenize(c.heading))
        cov = len(q_terms & doc_terms) / len(q_terms)
        head_cov = len(q_terms & heading_terms) / len(q_terms)
        # Boost exact code-symbol / backticked identifier matches.
        raw_symbols = re.findall(r"[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z0-9_]+|[A-Za-z]+_[A-Za-z0-9_]+|--[a-z0-9-]+", query)
        lower_text = c.text.lower()
        sym_hits = sum(1 for sym in raw_symbols if sym.lower() in lower_text)
        sym_boost = (sym_hits / len(raw_symbols)) if raw_symbols else 0.0
        return 0.36 * bm25_norm + 0.28 * vec_score + 0.16 * cov + 0.10 * head_cov + 0.10 * sym_boost

    def search(
        self,
        query: str,
        top_k: int = 5,
        *,
        version: str | None = None,
        mode: str = "hybrid_rerank",
        exclude_quarantined: bool = True,
        rrf_k: int = 60,
        query_embedding: list[float] | None = None,
    ) -> list[dict]:
        """Search index using one of: bm25 | vec | hybrid_rrf | hybrid_rerank."""
        eligible = [
            i for i, c in enumerate(self.chunks)
            if (not exclude_quarantined or not c.quarantined)
            and (version is None or c.version == version)
        ]
        if not eligible:
            return []

        bm25 = self._bm25_scores(query, eligible)
        vec = self._vec_scores(query, eligible, query_embedding=query_embedding)
        bm25_map = dict(bm25)
        vec_map = dict(vec)
        max_bm25 = max((s for _, s in bm25), default=0.0) or 1.0

        if mode == "bm25":
            ranked = [(idx, bm25_map[idx] / max_bm25) for idx, _ in bm25[:top_k]]
        elif mode == "vec":
            ranked = [(idx, vec_map[idx]) for idx, _ in vec[:top_k]]
        else:
            bm25_rank = {idx: r for r, (idx, _) in enumerate(bm25, 1)}
            vec_rank = {idx: r for r, (idx, _) in enumerate(vec, 1)}
            fused = [
                (idx, 1.0 / (rrf_k + bm25_rank[idx]) + 1.0 / (rrf_k + vec_rank[idx]))
                for idx in eligible
            ]
            fused.sort(key=lambda x: x[1], reverse=True)
            pool = [idx for idx, _ in fused[: max(top_k * 4, 20)]]
            if mode == "hybrid_rrf":
                max_rrf = fused[0][1] or 1.0
                ranked = [(idx, dict(fused)[idx] / max_rrf) for idx in pool[:top_k]]
            else:
                rescored = [
                    (idx, self._rerank_score(query, idx, bm25_map[idx] / max_bm25, vec_map[idx]))
                    for idx in pool
                ]
                rescored.sort(key=lambda x: x[1], reverse=True)
                ranked = rescored[:top_k]

        return [
            {
                "chunk": self.chunks[idx],
                "score": round(float(score), 4),
                "bm25_raw": round(float(bm25_map[idx]), 4),
                "vec": round(float(vec_map[idx]), 4),
                "citation": self.chunks[idx].citation,
            }
            for idx, score in ranked
        ]
