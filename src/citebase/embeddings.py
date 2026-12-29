from __future__ import annotations

"""Optional neural embeddings backend using Gemini `gemini-embedding-2`."""

import math
import os
from typing import Iterable

from .chunker import Chunk

DEFAULT_EMBED_MODEL = "gemini-embedding-2"
DEFAULT_EMBED_DIM = 768


def l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return [0.0 for _ in vec]
    return [v / norm for v in vec]


def cosine_dense(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    # Assume vectors are unit-normalized; clamp for numerical safety.
    return max(0.0, min(1.0, float(dot)))


def format_embed_text(text: str, *, is_query: bool, title: str = "") -> str:
    """Apply Gemini Embedding 2 task-prompt formatting."""
    if is_query:
        return f"task: question answering | query: {text}"
    label = title.strip() or "documentation"
    return f"title: {label} | text: {text}"


def embed_single_gemini(
    client,
    text: str,
    *,
    is_query: bool,
    title: str = "",
    model: str = DEFAULT_EMBED_MODEL,
    dim: int = DEFAULT_EMBED_DIM,
) -> list[float]:
    """Embed ONE string with `gemini-embedding-2`.

    Note: `gemini-embedding-2` aggregates multiple inputs in a list into one vector,
    so callers must issue one request per chunk/query.
    """
    formatted = format_embed_text(text, is_query=is_query, title=title)
    try:
        from google.genai import types

        cfg = types.EmbedContentConfig(output_dimensionality=dim)
    except ImportError:
        cfg = {"output_dimensionality": dim}
    resp = client.models.embed_content(
        model=model,
        contents=formatted,
        config=cfg,
    )
    vals = [float(x) for x in resp.embeddings[0].values]
    return l2_normalize(vals)


def make_gemini_embed_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required when embed_backend='gemini'.")
    from google import genai

    return genai.Client(api_key=api_key)


def embed_chunks_gemini(
    chunks: Iterable[Chunk],
    *,
    model: str = DEFAULT_EMBED_MODEL,
    dim: int = DEFAULT_EMBED_DIM,
    client=None,
) -> int:
    """Embed each non-quarantined chunk individually; skips poisoned chunks."""
    cli = client or make_gemini_embed_client()
    embedded = 0
    for c in chunks:
        if c.quarantined:
            continue
        title = f"{c.path} ({c.version}) {c.heading}".strip()
        c.embedding = embed_single_gemini(cli, c.text, is_query=False, title=title, model=model, dim=dim)
        embedded += 1
    return embedded
