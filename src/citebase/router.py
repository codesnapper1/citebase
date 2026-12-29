from __future__ import annotations

"""Adaptive cost/latency router: Hybrid RAG vs. Cached Long Context."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RouteDecision:
    strategy: str  # "long_context_cached" | "hybrid_rag"
    corpus_tokens: int
    rag_context_tokens: int
    est_rag_cost_per_1k_usd: float
    est_long_ctx_cost_per_1k_usd: float
    reason: str


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def choose_strategy(
    corpus_tokens: int,
    *,
    rag_context_tokens: int = 1800,
    output_tokens: int = 250,
    input_price_per_1m: float = 0.25,
    cached_input_price_per_1m: float = 0.0625,
    output_price_per_1m: float = 1.50,
    long_context_threshold_tokens: int = 64_000,
) -> RouteDecision:
    """Choose cached long-context for compact slices, hybrid RAG for large corpora."""
    # RAG bills retrieved chunks + output per query (zero whole-corpus cache overhead).
    rag_cost_1k = 1000.0 * (
        (rag_context_tokens / 1_000_000) * input_price_per_1m
        + (output_tokens / 1_000_000) * output_price_per_1m
    )
    # Cached long-context assumes cache hits across 1,000 queries on the full corpus.
    lc_cost_1k = 1000.0 * (
        (corpus_tokens / 1_000_000) * cached_input_price_per_1m
        + (output_tokens / 1_000_000) * output_price_per_1m
    )
    if corpus_tokens <= long_context_threshold_tokens and lc_cost_1k <= rag_cost_1k * 4.0:
        return RouteDecision(
            strategy="long_context_cached",
            corpus_tokens=corpus_tokens,
            rag_context_tokens=rag_context_tokens,
            est_rag_cost_per_1k_usd=round(rag_cost_1k, 4),
            est_long_ctx_cost_per_1k_usd=round(lc_cost_1k, 4),
            reason=f"Corpus ({corpus_tokens:,} tok) fits efficiently in cached long context.",
        )
    return RouteDecision(
        strategy="hybrid_rag",
        corpus_tokens=corpus_tokens,
        rag_context_tokens=rag_context_tokens,
        est_rag_cost_per_1k_usd=round(rag_cost_1k, 4),
        est_long_ctx_cost_per_1k_usd=round(lc_cost_1k, 4),
        reason=f"Hybrid RAG cuts projected input tokens from {corpus_tokens:,} to {rag_context_tokens:,}/query.",
    )
