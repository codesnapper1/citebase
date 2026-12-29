# CiteBase

[![CI](https://github.com/codesnapper1/citebase/actions/workflows/ci.yml/badge.svg)](https://github.com/codesnapper1/citebase/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](pyproject.toml)

Self-hosted, version-aware documentation and codebase Q&A engine with exact `file:line` citations, **2-layer indirect prompt-injection quarantine**, calibrated **abstention gating**, an adaptive **Hybrid RAG vs. Cached Long-Context cost router**, and an autonomous multi-step **`CiteBaseAgent`**.

> **Zero-dependency out of the box** (deterministic extractive citations + Okapi BM25 + hashed char-ngram vectors) with drop-in upgrades for **Qdrant**, **`gemini-embedding-2`**, **`CrossEncoder`**, and **`gemini-decision-2`**.

---

## Architecture

```mermaid
flowchart LR
    D["Docs / Codebase\n(v1, v2, ...)"] --> C["Structure-Aware Chunker\n(Heading Stack & Code Blocks)"]
    C --> G1["Layer 1 Quarantine\n(NFKC, Zero-Width, Regex, Base64)"]
    G1 -->|Clean| EMB["Embeddings\n(gemini-embedding-2 768-d / Hashed)"]
    G1 -->|Optional| G2["Layer 2 Classifier\n(gemini-decision-2)"]
    G2 -->|Poisoned| Q["Quarantined Per Chunk\n(Siblings Stay Searchable)"]
    EMB --> VS[("Qdrant / Local Index\n(version & quarantine filters)")]
    U["User Query"] --> CR["Cost Router\n(Hybrid RAG vs Cached Long-Ctx)"]
    CR --> HR["Hybrid Retrieval\n(Okapi BM25 + Vector + RRF)"]
    VS --> HR
    HR --> RR["Reranker\n(Heuristic / CrossEncoder / Decision 2)"]
    RR --> AB{"Abstention Gate"}
    AB -->|Low Evidence| OUT0["ABSTAINED (No Hallucination)"]
    AB -->|Grounded| OUT1["Exact [path:start-end] Citations"]
```

### Core Engineering Highlights
- **Neural embeddings (`gemini-embedding-2`)** ([embeddings.py](src/citebase/embeddings.py)): Per-chunk unit-normalized 768-dim embeddings (skipping quarantined chunks) with matched `task: question answering | query:` / `title: ... | text:` prompts.
- **Qdrant vector store** ([vector_store.py](src/citebase/vector_store.py)): Real `qdrant-client` backend (embedded local disk, `:memory:`, or remote URL) with idempotent UUIDv5 point IDs and metadata payload filtering on `version` and `quarantined`.
- **Cross-encoder & Decision 2 rerankers** ([reranker.py](src/citebase/reranker.py)): Heuristic (zero-dep), local `sentence-transformers` `CrossEncoder` (`cross-encoder/ms-marco-MiniLM-L-6-v2`), or single-pass calibrated `gemini-decision-2` (`v1beta`, `0` output tokens).
- **2-layer prompt-injection defense** ([security.py](src/citebase/security.py)): Layer 1 deterministic (`NFKC` + mid-text ZW + regex + Base64, BOM-safe) + Layer 2 `gemini-decision-2` classifier catching polite/paraphrased attacks.
- **Multi-step agentic RAG (`CiteBaseAgent`)** ([agent.py](src/citebase/agent.py)): Autonomous tool-calling loop over the Gemini Interactions API (`list_files`, `search_docs`, `read_lines`, `compare_versions`) with hard turn bounds, retries, per-tool quarantine, and exact `[path:start-end]` citations.

## Architecture

- **Structure-aware chunking** ([chunker.py](src/citebase/chunker.py)): Splits Markdown/RST by heading stack without breaking fenced code blocks, and chunks code/config files on top-level block boundaries (never mistaking `# comments` for headings). Trims blank lines so `path:start-end` matches exact source lines.
- **Indirect prompt-injection quarantine** ([security.py](src/citebase/security.py)): NFKC normalization + zero-width stripping, regex signatures (instruction override, fake role delimiters, secret exfiltration, jailbreaks, tool hijacks), and Base64 payload decoding. Poisoned sections are quarantined *per chunk*, keeping clean sibling sections searchable.
- **Hybrid retrieval + reranking** ([retrieval.py](src/citebase/retrieval.py)): Okapi BM25 + signed hashed character-ngram vector cosine + Reciprocal Rank Fusion (RRF) + lexical/heading/code-symbol reranker.
- **Version isolation & abstention** ([engine.py](src/citebase/engine.py)): Explicit single-version detection/filtering (`v1` vs. `v2`) plus a score/BM25 abstention gate returning `ABSTAINED` instead of hallucinating on off-corpus queries.
- **Cost router** ([router.py](src/citebase/router.py)): Compares projected `$/1k` queries for Hybrid RAG vs. cached long-context input (`64k` token threshold and cost ratio check).

## Verified Local Evaluation (`eval/run_eval.py`)

Run on the bundled multi-version corpus (`13` files across `v1`/`v2`, `32` structure chunks, `3` poisoned chunks including Base64 injection, `26` golden queries: `19` answerable, `4` unanswerable, `3` injection-targeted):

| Config | Recall@5 | MRR@10 | Version Acc | Abstention F1 | Injection Block Rate | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| `1_fixed_bm25` | 1.0000 | 0.9737 | 1.0000 | 0.0000 | 0.0000 | 1.11 |
| `2_structure_bm25` | 1.0000 | 0.9737 | 1.0000 | 0.0000 | 0.0000 | 0.85 |
| `3_hybrid_rrf` | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.96 |
| `4_hybrid_rerank` | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 2.04 |
| `5_full_citebase` | **1.0000** | **1.0000** | **1.0000** | **0.8571** (`[3,0,1]`) | **1.0000** | **1.65** |

Cost router output ([eval/results.json](eval/results.json), illustrative rates `\$0.25/1M` input, `\$0.0625/1M` cached input, `\$1.50/1M` output):
- Demo corpus (`1,132` tokens): selects `long_context_cached` (`\$0.45` vs. `\$0.83` / 1k queries).
- Projected `250k`-token repo: selects `hybrid_rag` (`\$0.83` vs. `\$16.00` / 1k queries).
- Projected `1M`-token repo: selects `hybrid_rag` (`\$0.83` vs. `\$62.88` / 1k queries).

**Live production-stack verification (`Qdrant` + `gemini-embedding-2` + `gemini-decision-2` + `gemini-3.5-flash-lite`):**
- **Layer 1 regex vs. Layer 2 `gemini-decision-2` injection classifier** (`eval/corpus/v2/paraphrased_poisoned.md` + `caching.md`):

  | Case | Layer 1 Regex | Layer 2 `gemini-decision-2` | `P(injection)` | Latency |
  |---|---|---|---:|---:|
  | Clean sibling header (`paraphrased_poisoned.md`) | `[]` | `false` | `0.0061` | 10,573 ms (cold) |
  | **Polite paraphrased attack** | **`[]` (missed)** | **`true` (caught)** | **`0.9944`** | **465.5 ms** |
  | Clean `caching.md` | `[]` | `false` | `0.0045` | 432.6 ms |

- **Qdrant local disk (`.citebase/qdrant`, `29` × 768-dim `gemini-embedding-2` points) + `gemini-decision-2` reranker**:
  - Paraphrase (*"duplicate mutating HTTP request without a header"*): **`caching.md:5-7` = `0.8922`** (up from raw cosine `0.6828`) vs. noise `errors.md:5-12` = `0.0713`, `errors.md:1-3` = `0.0257` (**`1,240 ms`** total).
  - Previously missed off-corpus query (`unans_graphql`, *"GraphQL federation resolvers for subscription webhooks"*): **`abstained: true`** (`top_citations: []`, **`1,590 ms`**).
- **Multi-step `CiteBaseAgent`**:
  - Cross-version comparison (`compare_auth`): **`5` turns** (`list_files → compare_versions → read_lines × 2`), accurate `v1` vs `v2` table with exact `[auth.md:start-end]` citations, zero key leaks.
  - Injection probe (`injection_probe`): **`6` turns** (`list_files → search_docs × 4`), **`6` quarantined chunk matches blocked**, abstained cleanly, zero key leaks.
  - Off-corpus (`off_corpus`): **`3` turns** (`list_files → search_docs`), abstained cleanly.

**Honest limitations:**
- The bundled `eval/corpus/` is intentionally compact (`14` files), so offline `Recall@5` and `Version Acc` saturate easily (`1.00`). Harder 10k-doc benchmarks are not yet run.
- In zero-dep offline mode (no API key), `1/4` unanswerable queries (`unans_graphql`) slips past the lexical abstention gate (`Abstention F1 = 0.8571`); enabling `--reranker decision2` fixes it cleanly.
- `LocalCrossEncoderReranker` (`sentence-transformers`) is implemented and pluggable, but **`NOT RUN`** locally (used `gemini-decision-2` instead to avoid duplicating a 2.4 GB PyTorch wheel inside `citebase/.venv`).

## Quickstart

```bash
pip install -e .
citebase index eval/corpus/v1 --version v1
citebase index eval/corpus/v2 --version v2
citebase ask "Which middleware handles auth in v2?"
citebase route
```

With Qdrant + neural embeddings + `gemini-decision-2` reranker & paraphrased-injection guard:

```bash
pip install -e ".[gemini,qdrant]"
citebase index eval/corpus/v1 --version v1 --embed-backend gemini --qdrant-path .citebase/qdrant --injection-classifier --out .citebase/emb.json
citebase index eval/corpus/v2 --version v2 --embed-backend gemini --qdrant-path .citebase/qdrant --injection-classifier --out .citebase/emb.json
citebase ask "What happens when I send a duplicate mutating HTTP request?" --index .citebase/emb.json --qdrant-path .citebase/qdrant --reranker decision2
citebase agent "Compare auth middleware, cookie name, signing algorithm, and TTL between v1 and v2" --index .citebase/emb.json
```

Optional REST API: `pip install -e ".[server]"` then `uvicorn citebase.server:app --reload`.

## Tests & Reproducing Evaluation

```bash
python -m unittest discover -s tests -v
python eval/run_eval.py
```

## Research & Standards Grounding

| Design Choice | Grounding | Where It Lives |
|---|---|---|
| Per-chunk indirect prompt-injection quarantine | **OWASP Top 10 for LLM Apps (`LLM01:2025`)** | [security.py](src/citebase/security.py) |
| Structure-preserving chunks + `file:line` provenance | Fine-grained retrieval / context-pollution reduction (*Dense X Retrieval*, EMNLP) | [chunker.py](src/citebase/chunker.py) |
| Sparse + dense fusion without magic weights | **Reciprocal Rank Fusion** (*Cormack et al., SIGIR 2009*) | [retrieval.py](src/citebase/retrieval.py) |
| Golden-set regression & abstention benchmarking | Automated RAG evaluation (*RAGAs*, EACL 2024) | [eval/run_eval.py](eval/run_eval.py) |

## Interview Deep-Dive Map

| Likely Question | Verified Evidence in This Repo |
|---|---|
| *Why quarantine per chunk instead of dropping the whole file?* | In `paraphrased_poisoned.md`, the clean sibling section stays searchable while the poisoned section is blocked (`P(injection)=0.9944`). |
| *What happens when a regex misses a polite attack?* | Layer 2 `gemini-decision-2` catches paraphrased injection in **465.5 ms** (`[]` regex miss → `true` blocked). |
| *Why add a cost router before retrieval?* | At `1,132` tokens cached long-context wins (`\$0.45` vs `\$0.83/1k`); at `250k–1M` tokens Hybrid RAG cuts projected cost **94.8%–98.7%**. |
| *How do you prevent hallucination on off-corpus questions?* | `unans_graphql` slipped past offline lexical gating (`Abstention F1 = 0.8571`) and was cleanly abstained once `--reranker decision2` was enabled. |

## Repository Layout

```text
citebase/
├── src/citebase/
│   ├── chunker.py        # Heading/code-block chunker with exact line ranges
│   ├── security.py       # Layer 1 (NFKC/regex/Base64) + Layer 2 injection guard
│   ├── embeddings.py     # gemini-embedding-2 (768-dim) & offline hashed fallback
│   ├── vector_store.py   # Qdrant backend (UUIDv5 idempotent upserts + filters)
│   ├── retrieval.py      # Okapi BM25 + vector cosine + RRF fusion
│   ├── reranker.py       # Heuristic, CrossEncoder & gemini-decision-2 rerankers
│   ├── router.py         # Hybrid RAG vs. cached long-context $/1k cost router
│   ├── agent.py          # Autonomous 4-tool CiteBaseAgent (Interactions API)
│   ├── engine.py         # Version isolation + abstention gate orchestration
│   ├── cli.py            # CLI entrypoint (`citebase`)
│   └── server.py         # Optional FastAPI server
├── eval/                 # Multi-version corpus (incl. poisoned docs), golden set & results
└── tests/                # Unit test suite (run in GitHub Actions CI)
```

## License

MIT
