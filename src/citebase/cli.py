from __future__ import annotations

"""CiteBase CLI: index, ask, route, and eval."""

import argparse
import json
from pathlib import Path
from .agent import CiteBaseAgent
from .engine import CiteBaseEngine
from .vector_store import QdrantVectorStore


def main() -> None:
    p = argparse.ArgumentParser(prog="citebase", description="Self-hosted version-aware docs & repo Q&A engine.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("index", help="Index a docs or source directory.")
    pi.add_argument("path")
    pi.add_argument("--version", default="default")
    pi.add_argument("--mode", choices=["structure", "fixed"], default="structure")
    pi.add_argument("--embed-backend", choices=["hashed", "gemini"], default="hashed")
    pi.add_argument("--embed-dim", type=int, default=768)
    pi.add_argument("--injection-classifier", action="store_true", help="Enable Layer 2 gemini-decision-2 paraphrased-attack detector.")
    pi.add_argument("--qdrant-path", default=None, help="Optional local Qdrant disk directory.")
    pi.add_argument("--qdrant-url", default=None, help="Optional remote Qdrant URL.")
    pi.add_argument("--out", default=".citebase/index.json")

    pa = sub.add_parser("ask", help="Query the indexed docs with inline file:line citations.")
    pa.add_argument("query")
    pa.add_argument("--index", default=".citebase/index.json")
    pa.add_argument("--version", default=None)
    pa.add_argument("--top-k", type=int, default=5)
    pa.add_argument("--mode", choices=["bm25", "vec", "hybrid_rrf", "hybrid_rerank"], default="hybrid_rerank")
    pa.add_argument("--reranker", choices=["heuristic", "decision2", "cross_encoder"], default="heuristic")
    pa.add_argument("--qdrant-path", default=None)
    pa.add_argument("--qdrant-url", default=None)
    pa.add_argument("--use-llm", action="store_true")
    pa.add_argument("--json", action="store_true")

    pr = sub.add_parser("route", help="Estimate Hybrid RAG vs. Cached Long-Context routing cost.")
    pr.add_argument("--index", default=".citebase/index.json")
    pr.add_argument("--version", default=None)

    pag = sub.add_parser("agent", help="Run multi-step tool-calling CiteBase Agent (requires GEMINI_API_KEY).")
    pag.add_argument("query")
    pag.add_argument("--index", default=".citebase/index.json")
    pag.add_argument("--model", default=None)
    pag.add_argument("--max-turns", type=int, default=6)
    pag.add_argument("--json", action="store_true")

    args = p.parse_args()
    if args.cmd == "index":
        out = Path(args.out)
        eng = CiteBaseEngine.load(out) if out.is_file() else CiteBaseEngine()
        vs = QdrantVectorStore(path=args.qdrant_path, url=args.qdrant_url, dim=args.embed_dim) if (args.qdrant_path or args.qdrant_url) else None
        try:
            stats = eng.add_directory(
                args.path,
                version=args.version,
                mode=args.mode,
                embed_backend=args.embed_backend,
                embed_dim=args.embed_dim,
                use_injection_classifier=args.injection_classifier,
                vector_store=vs,
            )
        finally:
            if vs is not None:
                vs.close()
        eng.save(out)
        print(json.dumps(stats, indent=2))
    elif args.cmd == "ask":
        eng = CiteBaseEngine.load(args.index)
        vs = QdrantVectorStore(path=args.qdrant_path, url=args.qdrant_url, dim=eng.embed_dim or 768) if (args.qdrant_path or args.qdrant_url) else None
        try:
            ans = eng.ask(
                args.query,
                version=args.version,
                top_k=args.top_k,
                mode=args.mode,
                use_llm=args.use_llm,
                reranker=args.reranker,
                vector_store=vs,
            )
        finally:
            if vs is not None:
                vs.close()
        if args.json:
            print(json.dumps(ans.to_dict(), indent=2))
        else:
            status = "ABSTAINED" if ans.abstained else "GROUNDED"
            print(f"[{status} | route={ans.route['strategy']} | quarantined={ans.quarantined_matches}]")
            print(ans.answer)
            if ans.citations:
                print("\nCitations:")
                for c in ans.citations:
                    print(f"  - {c['citation']} ({c['version']}, score={c['score']})")
    elif args.cmd == "route":
        eng = CiteBaseEngine.load(args.index)
        print(json.dumps(eng.route(args.version).__dict__, indent=2))
    elif args.cmd == "agent":
        eng = CiteBaseEngine.load(args.index)
        ans = CiteBaseAgent(eng, model=args.model, max_turns=args.max_turns).run(args.query)
        if args.json:
            print(json.dumps(ans.to_dict(), indent=2))
        else:
            status = "ABSTAINED" if ans.abstained else "GROUNDED"
            print(f"[{status} | turns={ans.turns} | tools={len(ans.trace)} | quarantined={ans.quarantined_blocked}]")
            print(ans.answer)
            if ans.trace:
                print("\nTool trace:")
                for t in ans.trace:
                    print(f"  - turn {t['turn']}: {t['tool']}({t['arguments']}) q_blocked={t['quarantined_blocked']}")


if __name__ == "__main__":
    main()
