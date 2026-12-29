from __future__ import annotations

"""Pluggable rerankers: heuristic (zero-dep), local CrossEncoder, and Gemini Decision 2."""

import os
from typing import Any


def make_v1beta_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required for gemini-decision-2.")
    from google import genai

    return genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})


class GeminiDecisionReranker:
    """Calibrated single-pass cross-attention reranker via `gemini-decision-2` (`v1beta`).

    Evaluates all top-K candidate passages in ONE request (0 output tokens) using
    per-candidate `noul` relevance questions over shared input.
    """

    def __init__(self, *, model: str = "gemini-decision-2", client=None):
        self.model = model
        self._client = client

    def _get_client(self):
        if self._client is None:
            self._client = make_v1beta_gemini_client()
        return self._client

    def rerank(self, query: str, hits: list[dict], top_k: int | None = None) -> list[dict]:
        if not hits:
            return []
        blocks = [
            f"[CANDIDATE {i}] ({h['chunk'].citation}, version={h['chunk'].version})\n{h['chunk'].text}"
            for i, h in enumerate(hits)
        ]
        shared_input = f"User question: {query}\n\nCandidate passages:\n\n" + "\n\n".join(blocks)
        questions = {
            f"rel_{i}": {
                "type": "noul",
                "instructions": (
                    f"Does [CANDIDATE {i}] directly contain facts, code, or configuration details "
                    "that help accurately answer the user question?"
                ),
            }
            for i in range(len(hits))
        }
        resp = self._get_client().decisions.create(
            model=self.model,
            input=shared_input,
            questions=questions,
        )
        answers = resp.answers or {}
        scored: list[dict] = []
        for i, h in enumerate(hits):
            ans = answers.get(f"rel_{i}")
            prob = float(getattr(ans, "noul", 0.0) if ans is not None else 0.0)
            scored.append({**h, "rerank_score": round(prob, 4), "score": round(prob, 4)})
        scored.sort(key=lambda x: x["rerank_score"], reverse=True)
        return scored[:top_k] if top_k is not None else scored


class LocalCrossEncoderReranker:
    """Local neural cross-encoder reranker (`sentence-transformers`, zero API calls)."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", cross_encoder: Any = None):
        self.model_name = model_name
        self._ce = cross_encoder

    def _get_model(self):
        if self._ce is None:
            from sentence_transformers import CrossEncoder

            self._ce = CrossEncoder(self.model_name)
        return self._ce

    def rerank(self, query: str, hits: list[dict], top_k: int | None = None) -> list[dict]:
        if not hits:
            return []
        pairs = [(query, f"{h['chunk'].heading}\n{h['chunk'].text}") for h in hits]
        scores = list(self._get_model().predict(pairs))
        scored = [
            {**h, "rerank_score": round(float(sc), 4), "score": round(float(sc), 4)}
            for h, sc in zip(hits, scores)
        ]
        scored.sort(key=lambda x: x["rerank_score"], reverse=True)
        return scored[:top_k] if top_k is not None else scored


def rerank_hits(
    query: str,
    hits: list[dict],
    *,
    backend: str = "heuristic",
    top_k: int | None = None,
    client=None,
) -> list[dict]:
    """Dispatch candidate reranking across heuristic | decision2 | cross_encoder."""
    if backend == "heuristic":
        return hits[:top_k] if top_k is not None else hits
    if backend == "decision2":
        return GeminiDecisionReranker(client=client).rerank(query, hits, top_k=top_k)
    if backend == "cross_encoder":
        return LocalCrossEncoderReranker().rerank(query, hits, top_k=top_k)
    raise ValueError(f"Unsupported reranker backend: {backend}")
