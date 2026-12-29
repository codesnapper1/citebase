from __future__ import annotations

"""Optional FastAPI server for CiteBase."""

import os
from pathlib import Path
import threading
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from .engine import CiteBaseEngine

app = FastAPI(title="CiteBase API", version="0.1.0")
INDEX_PATH = Path(os.getenv("CITEBASE_INDEX", ".citebase/index.json"))
ALLOWED_ROOT = Path(os.getenv("CITEBASE_ALLOWED_ROOT", ".")).resolve()
_INDEX_LOCK = threading.Lock()


class IndexRequest(BaseModel):
    path: str
    version: str = "default"
    mode: str = "structure"
    embed_backend: str = "hashed"
    embed_dim: int = Field(default=768, ge=1, le=3072)


class AskRequest(BaseModel):
    query: str
    version: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    use_llm: bool = False


def _load_engine() -> CiteBaseEngine:
    return CiteBaseEngine.load(INDEX_PATH) if INDEX_PATH.is_file() else CiteBaseEngine()


def _resolve_allowed_dir(raw_path: str) -> Path:
    target = Path(raw_path).resolve()
    if not target.is_relative_to(ALLOWED_ROOT):
        raise HTTPException(status_code=403, detail="Directory is outside CITEBASE_ALLOWED_ROOT")
    if not target.is_dir():
        raise HTTPException(status_code=400, detail="Directory not found")
    return target


@app.get("/health")
def health():
    eng = _load_engine()
    return {"status": "ok", "chunks": len(eng.chunks), "versions": sorted(eng.versions())}


@app.post("/index")
def index_docs(req: IndexRequest):
    target = _resolve_allowed_dir(req.path)
    with _INDEX_LOCK:
        eng = _load_engine()
        try:
            stats = eng.add_directory(
                target,
                version=req.version,
                mode=req.mode,
                embed_backend=req.embed_backend,
                embed_dim=req.embed_dim,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        eng.save(INDEX_PATH)
    return stats


@app.post("/ask")
def ask_docs(req: AskRequest):
    eng = _load_engine()
    if not eng.chunks:
        raise HTTPException(status_code=400, detail="Index is empty")
    return eng.ask(req.query, version=req.version, top_k=req.top_k, use_llm=req.use_llm).to_dict()
