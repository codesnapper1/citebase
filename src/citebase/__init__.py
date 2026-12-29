"""CiteBase — Self-hosted version-aware docs & codebase Q&A engine."""

from .agent import AgentAnswer, CiteBaseAgent
from .chunker import Chunk, chunk_code, chunk_fixed, chunk_markdown, load_directory
from .engine import Answer, CiteBaseEngine
from .reranker import GeminiDecisionReranker, LocalCrossEncoderReranker, rerank_hits
from .retrieval import HybridIndex
from .router import RouteDecision, choose_strategy
from .security import classify_injection_gemini, scan_chunk_multilayer, scan_chunk_text
from .vector_store import QdrantVectorStore

__all__ = [
    "AgentAnswer",
    "Answer",
    "Chunk",
    "CiteBaseAgent",
    "CiteBaseEngine",
    "GeminiDecisionReranker",
    "HybridIndex",
    "LocalCrossEncoderReranker",
    "QdrantVectorStore",
    "RouteDecision",
    "choose_strategy",
    "chunk_code",
    "chunk_fixed",
    "chunk_markdown",
    "classify_injection_gemini",
    "load_directory",
    "rerank_hits",
    "scan_chunk_multilayer",
    "scan_chunk_text",
]
