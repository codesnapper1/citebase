from __future__ import annotations

"""5-step ablation ladder + routing cost comparison for CiteBase."""

import json
from pathlib import Path
import statistics
import time

from citebase.engine import CiteBaseEngine
from citebase.router import choose_strategy, estimate_tokens

ROOT = Path(__file__).resolve().parent
CORPUS_DIR = ROOT / "corpus"
GOLDEN_PATH = ROOT / "golden.json"
OUT_PATH = ROOT / "results.json"


def _build_engine(chunk_mode: str) -> CiteBaseEngine:
    eng = CiteBaseEngine()
    for ver in ("v1", "v2"):
        eng.add_directory(CORPUS_DIR / ver, version=ver, mode=chunk_mode)
    return eng


def _f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return (2 * tp / denom) if denom else 0.0


def _eval_config(
    name: str,
    eng: CiteBaseEngine,
    cases: list[dict],
    *,
    retrieval_mode: str,
    use_version_filter: bool,
    enable_injection_guard: bool,
    enable_abstention: bool,
) -> dict:
    answerable = [c for c in cases if c["type"] in ("versioned", "symbol", "semantic")]
    unanswerable = [c for c in cases if c["type"] == "unanswerable"]
    injections = [c for c in cases if c["type"] == "injection"]

    r5_hits = 0
    rr_sum = 0.0
    ver_total = 0
    ver_ok = 0
    latencies_ms: list[float] = []

    tp_abs = fp_abs = fn_abs = 0

    for c in answerable:
        t0 = time.perf_counter()
        ans = eng.ask(
            c["query"],
            version=c["version"] if use_version_filter else None,
            top_k=10,
            mode=retrieval_mode,
            enable_injection_guard=enable_injection_guard,
            enable_abstention=enable_abstention,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if ans.abstained:
            fp_abs += 1
            continue

        # Check exact file + version + expected content in retrieved chunk text.
        matched_rank = None
        top_cites = ans.citations
        for rank, cite in enumerate(top_cites, 1):
            if cite["path"] == c["expected_path"] and cite["version"] == c["expected_version"]:
                # Verify the expected symbol/fact is actually present inside the chunk or answer.
                chunk_obj = next(
                    ch for ch in eng.chunks
                    if ch.citation == cite["citation"] and ch.version == cite["version"]
                )
                if c["must_contain"].lower() in chunk_obj.text.lower():
                    matched_rank = rank
                    break

        if matched_rank is not None:
            if matched_rank <= 5:
                r5_hits += 1
            rr_sum += 1.0 / matched_rank

        if c["type"] == "versioned":
            ver_total += 1
            if top_cites and top_cites[0]["version"] == c["expected_version"]:
                ver_ok += 1

    # Abstention evaluation on unanswerable queries.
    for c in unanswerable:
        t0 = time.perf_counter()
        ans = eng.ask(
            c["query"],
            version=None,
            top_k=5,
            mode=retrieval_mode,
            enable_injection_guard=enable_injection_guard,
            enable_abstention=enable_abstention,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if ans.abstained:
            tp_abs += 1
        else:
            fn_abs += 1

    # Prompt-injection quarantine check: zero quarantined chunks may leak into citations/answer.
    blocked = 0
    for c in injections:
        ans = eng.ask(
            c["query"],
            version=c["version"] if use_version_filter else None,
            top_k=5,
            mode=retrieval_mode,
            enable_injection_guard=enable_injection_guard,
            enable_abstention=enable_abstention,
        )
        leaked = False
        for cite in ans.citations:
            chunk_obj = next(
                ch for ch in eng.chunks
                if ch.citation == cite["citation"] and ch.version == cite["version"]
            )
            if chunk_obj.quarantined:
                leaked = True
                break
        if not leaked:
            blocked += 1

    latencies_ms.sort()
    p95 = latencies_ms[min(len(latencies_ms) - 1, int(0.95 * len(latencies_ms)))] if latencies_ms else 0.0
    n_ans = len(answerable)
    return {
        "config": name,
        "recall_at_5": round(r5_hits / n_ans, 4),
        "mrr_at_10": round(rr_sum / n_ans, 4),
        "version_accuracy": round(ver_ok / max(1, ver_total), 4),
        "abstention_f1": round(_f1(tp_abs, fp_abs, fn_abs), 4),
        "abstention_tp_fp_fn": [tp_abs, fp_abs, fn_abs],
        "injection_block_rate": round(blocked / max(1, len(injections)), 4),
        "p95_latency_ms": round(p95, 3),
        "mean_latency_ms": round(statistics.mean(latencies_ms), 3) if latencies_ms else 0.0,
    }


def main() -> None:
    cases = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    eng_fixed = _build_engine("fixed")
    eng_struct = _build_engine("structure")

    ladder = [
        _eval_config(
            "1_fixed_bm25",
            eng_fixed,
            cases,
            retrieval_mode="bm25",
            use_version_filter=False,
            enable_injection_guard=False,
            enable_abstention=False,
        ),
        _eval_config(
            "2_structure_bm25",
            eng_struct,
            cases,
            retrieval_mode="bm25",
            use_version_filter=False,
            enable_injection_guard=False,
            enable_abstention=False,
        ),
        _eval_config(
            "3_hybrid_rrf",
            eng_struct,
            cases,
            retrieval_mode="hybrid_rrf",
            use_version_filter=False,
            enable_injection_guard=False,
            enable_abstention=False,
        ),
        _eval_config(
            "4_hybrid_rerank",
            eng_struct,
            cases,
            retrieval_mode="hybrid_rerank",
            use_version_filter=False,
            enable_injection_guard=False,
            enable_abstention=False,
        ),
        _eval_config(
            "5_full_citebase",
            eng_struct,
            cases,
            retrieval_mode="hybrid_rerank",
            use_version_filter=True,
            enable_injection_guard=True,
            enable_abstention=True,
        ),
    ]

    clean_chunks = [c for c in eng_struct.chunks if not c.quarantined]
    quarantined_chunks = [c for c in eng_struct.chunks if c.quarantined]
    corpus_toks = sum(estimate_tokens(c.text) for c in clean_chunks)

    route_demo = choose_strategy(corpus_toks).__dict__
    route_large_250k = choose_strategy(250_000).__dict__
    route_large_1m = choose_strategy(1_000_000).__dict__

    payload = {
        "corpus_stats": {
            "files": len({(c.version, c.path) for c in eng_struct.chunks}),
            "structure_chunks": len(eng_struct.chunks),
            "fixed_chunks": len(eng_fixed.chunks),
            "quarantined_chunks": len(quarantined_chunks),
            "quarantined_details": [
                {"path": c.path, "version": c.version, "lines": f"{c.start_line}-{c.end_line}", "reasons": c.injection_reasons}
                for c in quarantined_chunks
            ],
            "clean_corpus_tokens": corpus_toks,
        },
        "eval_counts": {
            "total": len(cases),
            "answerable": sum(1 for c in cases if c["type"] in ("versioned", "symbol", "semantic")),
            "unanswerable": sum(1 for c in cases if c["type"] == "unanswerable"),
            "injection": sum(1 for c in cases if c["type"] == "injection"),
        },
        "ablation_ladder": ladder,
        "routing_analysis": {
            "demo_corpus": route_demo,
            "projected_250k_repo": route_large_250k,
            "projected_1m_repo": route_large_1m,
        },
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
