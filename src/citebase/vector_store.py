from __future__ import annotations

"""Real Qdrant vector store backend (embedded local disk, `:memory:`, or remote URL)."""

from pathlib import Path
from typing import Iterable
import uuid

from .chunker import Chunk

_NS = uuid.UUID("9e3d7f2a-4c6b-4b11-8e92-7a0a3c2f5b10")


def chunk_point_id(chunk: Chunk) -> str:
    """Deterministic UUIDv5 so re-indexing the same chunk range is idempotent."""
    return str(uuid.uuid5(_NS, f"{chunk.version}:{chunk.path}:{chunk.start_line}-{chunk.end_line}"))


class QdrantVectorStore:
    """Stores chunk embeddings and metadata payloads inside Qdrant with filtered cosine search."""

    def __init__(
        self,
        *,
        path: str | Path | None = None,
        url: str | None = None,
        api_key: str | None = None,
        collection: str = "citebase_chunks",
        dim: int = 768,
        client=None,
    ):
        from qdrant_client import QdrantClient, models

        self._models = models
        self.collection = collection
        self.dim = dim
        if client is not None:
            self.client = client
        elif url:
            self.client = QdrantClient(url=url, api_key=api_key)
        elif path is not None:
            target = Path(path)
            target.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(target))
        else:
            self.client = QdrantClient(location=":memory:")
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection not in existing:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=self._models.VectorParams(
                    size=self.dim,
                    distance=self._models.Distance.COSINE,
                ),
            )

    def upsert_chunks(self, chunks: Iterable[Chunk]) -> int:
        """Upsert chunks carrying dense embeddings of length `self.dim`."""
        points = []
        for c in chunks:
            if c.embedding is None:
                continue
            if len(c.embedding) != self.dim:
                raise ValueError(f"Expected embedding dim {self.dim}, got {len(c.embedding)} for {c.citation}")
            points.append(self._models.PointStruct(
                id=chunk_point_id(c),
                vector=[float(x) for x in c.embedding],
                payload=c.to_dict() | {"embedding": None},
            ))
        if points:
            self.client.upsert(collection_name=self.collection, points=points)
        return len(points)

    def search(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        version: str | None = None,
        exclude_quarantined: bool = True,
    ) -> list[dict]:
        """Run filtered cosine similarity search in Qdrant."""
        if len(query_embedding) != self.dim:
            raise ValueError(f"Query embedding dim {len(query_embedding)} != collection dim {self.dim}")
        must = []
        if version is not None:
            must.append(self._models.FieldCondition(key="version", match=self._models.MatchValue(value=version)))
        if exclude_quarantined:
            must.append(self._models.FieldCondition(key="quarantined", match=self._models.MatchValue(value=False)))
        qfilter = self._models.Filter(must=must) if must else None

        resp = self.client.query_points(
            collection_name=self.collection,
            query=[float(x) for x in query_embedding],
            query_filter=qfilter,
            limit=top_k,
        )
        out: list[dict] = []
        for pt in resp.points:
            payload = dict(pt.payload or {})
            payload.pop("embedding", None)
            chunk = Chunk.from_dict(payload)
            out.append({
                "chunk": chunk,
                "score": round(max(0.0, min(1.0, float(pt.score))), 4),
                "bm25_raw": 0.0,
                "vec": round(max(0.0, min(1.0, float(pt.score))), 4),
                "citation": chunk.citation,
            })
        return out

    def count(self) -> int:
        return int(self.client.count(collection_name=self.collection, exact=True).count)

    def close(self) -> None:
        self.client.close()
