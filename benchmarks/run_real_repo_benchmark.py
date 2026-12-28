#!/usr/bin/env python3
"""Reproducible real-codebase CPU retrieval ablation benchmark.

Indexes `local-code-grounding` itself (code_grounding/, scripts/, tests/, config/docs;
excluding benchmarks/ so benchmark questions never leak into the index), plus any
optional `--extra-repo <name>=<path>` repositories, onto a single SQLite WAL + Qdrant
`:memory:` index generation and evaluates 4 clean retrieval ablations on 32 curated,
ground-truth-verified questions:

  1. bm25_only         SQLite FTS5 BM25 lexical search only
  2. ast_symbol_only   Tree-sitter AST chunk symbol/path table only
  3. bm25_plus_ast_rrf Deterministic CPU BM25 + AST symbol RRF fusion
  4. offline_hybrid    Full FastAPI /v1/search pipeline (BM25 + AST + deterministic
                       CPU hash-projection dense proxy + lexical rerank; NOT GPU
                       neural Qwen3 embeddings/reranker)

Also verifies AST `/v1/impact` caller/dependency/test graph resolution on 5 impact
targets from the question set. Zero GPU, Docker, or network required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_PATH = PROJECT_ROOT / "benchmarks" / "self-repo-questions.json"
SELF_REPO_NAME = "local-code-grounding"
SELF_EXCLUDED_PREFIXES = ("benchmarks", "assets", "dist", "build", ".venv")

ABLATION_LABELS = {
    "bm25_only": "SQLite FTS5 BM25 lexical only",
    "ast_symbol_only": "AST chunk symbol/path table only",
    "bm25_plus_ast_rrf": "Deterministic CPU BM25 + AST RRF fusion",
    "offline_hybrid": (
        "BM25 + AST + deterministic CPU hash-projection dense proxy + lexical rerank "
        "(CPU proxy, NOT GPU neural Qwen3 embeddings/reranker)"
    ),
}


_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "does", "for", "from",
        "how", "in", "into", "is", "it", "its", "of", "on", "or", "that", "the",
        "this", "to", "what", "when", "where", "which", "with", "over", "along",
        "against", "before", "after", "between", "across", "back", "its",
    }
)


def _code_tokens(text: str) -> list[str]:
    """Tokenize code and prose, splitting snake_case and CamelCase identifiers."""
    raw = re.findall(r"[A-Za-z0-9]+", text)
    out: list[str] = []
    for tok in raw:
        parts = re.findall(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+", tok)
        if len(parts) > 1:
            for p in parts:
                pl = p.lower()
                if len(pl) >= 2 and pl not in _STOPWORDS:
                    out.append(pl)
        tl = tok.lower()
        if len(tl) >= 2 and tl not in _STOPWORDS:
            out.append(tl)
    return out


def _hash_embed(text: str, dim: int = 64) -> list[float]:
    vec = [0.0] * dim
    tokens = _code_tokens(text)
    if not tokens:
        vec[0] = 1.0
        return vec
    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _lexical_rerank(query: str, documents: list[str]) -> list[dict[str, Any]]:
    q_tokens = set(_code_tokens(query))
    explicit = [t.lower() for t in re.findall(r"`([^`]{2,240})`", query)]
    results = []
    for idx, doc in enumerate(documents):
        doc_lower = doc.lower()
        d_tokens = set(_code_tokens(doc))
        overlap = len(q_tokens & d_tokens) / max(1, len(q_tokens))
        bonus = 0.5 if any(term in doc_lower for term in explicit) else 0.0
        score = min(0.99, round(overlap * 0.8 + bonus, 4))
        results.append({"index": idx, "relevance_score": score})
    results.sort(key=lambda r: r["relevance_score"], reverse=True)
    return results


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * q) - 1))
    return ordered[idx]


def _target_matches(item: dict[str, Any], target: dict[str, str]) -> bool:
    return (
        item.get("repo") == target["repo"]
        and item.get("path") == target["path"]
        and ("symbol" not in target or item.get("symbol") == target["symbol"])
    )


def _first_hit_rank(results: list[dict[str, Any]], targets: list[dict[str, str]]) -> int | None:
    for rank, item in enumerate(results[:10], start=1):
        if any(_target_matches(item, t) for t in targets):
            return rank
    return None


def parse_extra_repos(specs: list[str] | None) -> dict[str, Path]:
    extra: dict[str, Path] = {}
    for spec in specs or []:
        if "=" not in spec:
            raise ValueError(f"--extra-repo must have format <name>=<path>, got {spec!r}")
        name, raw_path = spec.split("=", 1)
        name = name.strip()
        path = Path(raw_path.strip()).expanduser().resolve()
        if not name:
            raise ValueError(f"empty repo name in --extra-repo {spec!r}")
        if name == SELF_REPO_NAME:
            raise ValueError(f"--extra-repo name cannot override {SELF_REPO_NAME!r}")
        if not path.is_dir():
            raise FileNotFoundError(f"--extra-repo path does not exist or is not a directory: {path}")
        extra[name] = path
    return extra


def _count_python_loc(root: Path, subdirs: tuple[str, ...] = ("code_grounding", "scripts", "tests")) -> int:
    total = 0
    for sub in subdirs:
        base = root / sub
        if not base.is_dir():
            continue
        for py_file in sorted(base.rglob("*.py")):
            total += len(py_file.read_text(encoding="utf-8", errors="replace").splitlines())
    return total


def run_benchmark(
    *,
    questions_path: Path = QUESTIONS_PATH,
    extra_repos: dict[str, Path] | None = None,
    dim: int = 64,
    include_records: bool = False,
) -> dict[str, Any]:
    import httpx
    from fastapi.testclient import TestClient
    from qdrant_client import QdrantClient

    from code_grounding import api as api_mod
    from code_grounding import config, indexer as indexer_mod, search as search_mod

    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    if not questions:
        raise ValueError("questions file must not be empty")

    roots: dict[str, Path] = {SELF_REPO_NAME: PROJECT_ROOT.resolve()}
    if extra_repos:
        roots.update(extra_repos)

    def mock_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/embed":
            payload = json.loads(request.content)
            inputs = payload["inputs"]
            if isinstance(inputs, str):
                return httpx.Response(200, json=[_hash_embed(inputs, dim)])
            return httpx.Response(200, json=[_hash_embed(t, dim) for t in inputs])
        if request.url.path == "/v1/rerank":
            payload = json.loads(request.content)
            return httpx.Response(
                200,
                json={"results": _lexical_rerank(payload["query"], payload["documents"])},
            )
        return httpx.Response(404, json={"detail": "not found"})

    with tempfile.TemporaryDirectory(prefix="lcg-real-ablation-") as tmp:
        index_dir = Path(tmp) / "index"
        index_dir.mkdir(parents=True, exist_ok=True)
        saved = {
            "ROOTS": config.ROOTS,
            "EXCLUDED_PREFIXES": config.EXCLUDED_PREFIXES,
            "VECTOR_SIZE": config.VECTOR_SIZE,
            "INDEX_DIR": indexer_mod.INDEX_DIR,
            "CURRENT_DB_LINK_I": indexer_mod.CURRENT_DB_LINK,
            "MANIFEST_PATH": indexer_mod.MANIFEST_PATH,
            "ACTIVATION_HISTORY_PATH": indexer_mod.ACTIVATION_HISTORY_PATH,
            "CURRENT_DB_LINK_S": search_mod.CURRENT_DB_LINK,
        }
        qdrant = QdrantClient(":memory:")
        mock_http = httpx.Client(transport=httpx.MockTransport(mock_handler))
        try:
            config.ROOTS = roots
            config.EXCLUDED_PREFIXES = {SELF_REPO_NAME: SELF_EXCLUDED_PREFIXES}
            config.VECTOR_SIZE = dim
            indexer_mod.INDEX_DIR = index_dir
            indexer_mod.CURRENT_DB_LINK = index_dir / "current.sqlite3"
            indexer_mod.MANIFEST_PATH = index_dir / "manifest.json"
            indexer_mod.ACTIVATION_HISTORY_PATH = index_dir / "activation-history.json"
            search_mod.CURRENT_DB_LINK = index_dir / "current.sqlite3"

            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="Payload indexes have no effect in the local Qdrant",
                    category=UserWarning,
                )
                build_t0 = time.perf_counter()
                idx = indexer_mod.Indexer(interactive_yield_ms=0, qdrant=qdrant, http=mock_http)
                built = idx.build()
                generation = built["generation"]
                idx.validate_generation(generation)
                idx.activate_generation(generation)
                idx.close()
                index_build_ms = round((time.perf_counter() - build_t0) * 1000.0, 2)

            engine = search_mod.SearchEngine(qdrant=qdrant, http=mock_http)
            app = api_mod.create_app(engine=engine)

            with TestClient(app) as client:
                status = client.get("/v1/status").json()

                # Compute exact indexed file & LOC stats from active SQLite DB.
                with engine._db() as conn:
                    indexed_rows = conn.execute(
                        "SELECT DISTINCT repo, path, language FROM chunks ORDER BY repo, path"
                    ).fetchall()
                indexed_py_loc = 0
                indexed_total_loc = 0
                for row in indexed_rows:
                    repo_root = roots.get(row["repo"])
                    if repo_root is None:
                        continue
                    fp = repo_root / row["path"]
                    if fp.is_file():
                        n_lines = len(fp.read_text(encoding="utf-8", errors="replace").splitlines())
                        indexed_total_loc += n_lines
                        if row["language"] == "python":
                            indexed_py_loc += n_lines

                # Verify every ground-truth expected_target exists in the active generation.
                unique_targets: dict[tuple[str, str, str], dict[str, str]] = {}
                for q in questions:
                    for t in q["expected_targets"]:
                        unique_targets[(t["repo"], t["path"], t.get("symbol", ""))] = t
                ordered_keys = sorted(unique_targets)
                target_verify = client.post(
                    "/v1/verify-evidence",
                    json={"targets": [unique_targets[k] for k in ordered_keys], "chunk_ids": []},
                ).json()
                target_flags = target_verify["target_exists"]
                missing_targets = [
                    unique_targets[k]
                    for k, ok in zip(ordered_keys, target_flags, strict=True)
                    if not ok
                ]
                stable_target_resolution_rate = (
                    (len(ordered_keys) - len(missing_targets)) / len(ordered_keys)
                    if ordered_keys
                    else 1.0
                )

                def _run_ablation(mode: str) -> dict[str, Any]:
                    answerable = 0
                    hit_1 = 0
                    hit_5 = 0
                    hit_10 = 0
                    rr_sum = 0.0
                    false_total = 0
                    false_abstained = 0
                    citations_checked = 0
                    citations_correct = 0
                    returned_chunk_ids: list[str] = []
                    latencies_ms: list[float] = []
                    records: list[dict[str, Any]] = []

                    for q in questions:
                        query = q["question"]
                        targets = q["expected_targets"]
                        t0 = time.perf_counter()

                        if mode == "offline_hybrid":
                            resp = client.post("/v1/search", json={"query": query, "top_k": 10})
                            resp.raise_for_status()
                            payload = resp.json()
                            results = payload["results"][:10]
                            abstained = bool(payload["abstain"])
                        else:
                            explicit = search_mod._explicit_terms(query)
                            requested = search_mod._requested_terms(query)
                            with engine._db() as conn:
                                if mode == "bm25_only":
                                    results = engine._lexical(conn, query, None)[:10]
                                    abstained = not results
                                elif mode == "ast_symbol_only":
                                    results = engine._symbol(conn, query, None)[:10]
                                    abstained = not results
                                elif mode == "bm25_plus_ast_rrf":
                                    lexical = engine._lexical(conn, query, None)
                                    symbols = engine._symbol(conn, query, None)
                                    missing = (bool(explicit) and not symbols) or (
                                        bool(requested) and not explicit and not symbols and not lexical
                                    )
                                    if missing:
                                        results = []
                                    else:
                                        results = engine._rrf(symbols, lexical)[:10]
                                    abstained = not results
                                else:
                                    raise ValueError(f"unknown ablation mode: {mode}")

                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        latencies_ms.append(elapsed_ms)

                        rank: int | None = None
                        if targets:
                            answerable += 1
                            rank = _first_hit_rank(results, targets)
                            if rank is not None:
                                hit_10 += 1
                                rr_sum += 1.0 / rank
                                if rank <= 5:
                                    hit_5 += 1
                                if rank == 1:
                                    hit_1 += 1
                        else:
                            false_total += 1
                            if abstained:
                                false_abstained += 1

                        for item in results:
                            citations_checked += 1
                            expected_cit = f"{item['repo']}/{item['path']}:{item['line_start']}-{item['line_end']}"
                            if item.get("citation") == expected_cit:
                                citations_correct += 1
                            returned_chunk_ids.append(str(item["chunk_id"]))

                        if include_records:
                            records.append(
                                {
                                    "id": q["id"],
                                    "category": q["category"],
                                    "first_hit_rank": rank,
                                    "abstained": abstained,
                                    "result_count": len(results),
                                    "top_result": (
                                        f"{results[0]['path']}:{results[0]['symbol']}"
                                        if results
                                        else None
                                    ),
                                    "latency_ms": round(elapsed_ms, 3),
                                }
                            )

                    chunk_verify = client.post(
                        "/v1/verify-evidence",
                        json={"targets": [], "chunk_ids": list(dict.fromkeys(returned_chunk_ids))},
                    ).json()
                    chunk_exists = chunk_verify["chunk_exists"]
                    fabricated = sum(not bool(chunk_exists.get(cid)) for cid in returned_chunk_ids)

                    summary: dict[str, Any] = {
                        "mode": mode,
                        "label": ABLATION_LABELS[mode],
                        "answerable_questions": answerable,
                        "false_premise_questions": false_total,
                        "recall_at_1": round(hit_1 / answerable, 4) if answerable else 1.0,
                        "recall_at_5": round(hit_5 / answerable, 4) if answerable else 1.0,
                        "recall_at_10": round(hit_10 / answerable, 4) if answerable else 1.0,
                        "mrr_at_10": round(rr_sum / answerable, 4) if answerable else 1.0,
                        "hits_at_1": hit_1,
                        "hits_at_5": hit_5,
                        "hits_at_10": hit_10,
                        "abstention_correct": false_abstained,
                        "abstention_accuracy": round(false_abstained / false_total, 4) if false_total else 1.0,
                        "citation_precision": (
                            round(citations_correct / citations_checked, 4) if citations_checked else 1.0
                        ),
                        "citations_checked": citations_checked,
                        "fabricated_paths_or_symbols": fabricated,
                        "query_p50_ms": round(_percentile(latencies_ms, 0.50), 2),
                        "query_p95_ms": round(_percentile(latencies_ms, 0.95), 2),
                    }
                    if include_records:
                        summary["records"] = records
                    return summary

                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message="Local mode performs exact",
                        category=UserWarning,
                    )
                    ablations = {
                        mode: _run_ablation(mode)
                        for mode in ("bm25_only", "ast_symbol_only", "bm25_plus_ast_rrf", "offline_hybrid")
                    }

                # Evaluate AST /v1/impact structural graph resolution across all impact_check specs.
                impact_results: list[dict[str, Any]] = []
                impact_exact_pass = 0
                for q in questions:
                    spec = q.get("impact_check")
                    if not spec:
                        continue
                    resp = client.post(
                        "/v1/impact",
                        json={
                            "target": spec["target"],
                            "repo": spec["repo"],
                            "max_depth": 2,
                        },
                    )
                    resp.raise_for_status()
                    imp = resp.json()
                    def_paths = {d["path"] for d in imp.get("definitions", [])}
                    inbound_paths = {c["path"] for c in imp.get("inbound", [])}
                    test_paths = {t["path"] for t in imp.get("tests", [])}

                    def_ok = spec["expected_definition_path"] in def_paths
                    inbound_ok = set(spec["expected_inbound_paths"]).issubset(inbound_paths)
                    tests_ok = set(spec["expected_test_paths"]).issubset(test_paths)
                    exact_ok = imp.get("resolution") == "exact" and def_ok and inbound_ok and tests_ok
                    if exact_ok:
                        impact_exact_pass += 1
                    impact_results.append(
                        {
                            "id": q["id"],
                            "target": spec["target"],
                            "resolution": imp.get("resolution"),
                            "def_ok": def_ok,
                            "inbound_ok": inbound_ok,
                            "tests_ok": tests_ok,
                            "exact_ok": exact_ok,
                        }
                    )

                ast_impact_exact_rate = (
                    round(impact_exact_pass / len(impact_results), 4) if impact_results else 1.0
                )

            engine.close()

            return {
                "benchmark": "real_repo_cpu_ablation",
                "questions_path": str(questions_path.relative_to(PROJECT_ROOT))
                if questions_path.is_relative_to(PROJECT_ROOT)
                else str(questions_path),
                "question_count": len(questions),
                "repos_indexed": sorted(roots.keys()),
                "corpus": {
                    "generation": generation,
                    "repo_python_loc": _count_python_loc(PROJECT_ROOT),
                    "indexed_files": status["sqlite_files"],
                    "indexed_chunks": status["sqlite_chunks"],
                    "indexed_python_loc": indexed_py_loc,
                    "indexed_total_loc": indexed_total_loc,
                    "graph_symbols": status["graph_symbols"],
                    "graph_references": status["graph_references"],
                    "index_build_ms": index_build_ms,
                    "consistent": status["consistent"],
                },
                "ground_truth": {
                    "unique_targets": len(ordered_keys),
                    "stable_target_resolution_rate": stable_target_resolution_rate,
                    "missing_targets": missing_targets,
                },
                "ablations": ablations,
                "ast_impact": {
                    "checked": len(impact_results),
                    "exact_passed": impact_exact_pass,
                    "ast_impact_exact_rate": ast_impact_exact_rate,
                    "details": impact_results,
                },
            }
        finally:
            mock_http.close()
            qdrant.close()
            config.ROOTS = saved["ROOTS"]
            config.EXCLUDED_PREFIXES = saved["EXCLUDED_PREFIXES"]
            config.VECTOR_SIZE = saved["VECTOR_SIZE"]
            indexer_mod.INDEX_DIR = saved["INDEX_DIR"]
            indexer_mod.CURRENT_DB_LINK = saved["CURRENT_DB_LINK_I"]
            indexer_mod.MANIFEST_PATH = saved["MANIFEST_PATH"]
            indexer_mod.ACTIVATION_HISTORY_PATH = saved["ACTIVATION_HISTORY_PATH"]
            search_mod.CURRENT_DB_LINK = saved["CURRENT_DB_LINK_S"]


def format_markdown_report(result: dict[str, Any]) -> str:
    c = result["corpus"]
    imp = result["ast_impact"]
    lines = [
        f"Real-repo CPU ablation benchmark ({result['question_count']} questions, repos={result['repos_indexed']})",
        (
            f"Corpus: {c['repo_python_loc']} Python LOC across code_grounding/+scripts/+tests/ "
            f"({c['indexed_files']} indexed files, {c['indexed_chunks']} chunks, "
            f"{c['indexed_total_loc']} indexed LOC, {c['graph_symbols']} AST symbols, "
            f"{c['graph_references']} AST refs) | index build+validate+activate: {c['index_build_ms']} ms"
        ),
        (
            f"Ground-truth target resolution: {result['ground_truth']['stable_target_resolution_rate']:.2f} "
            f"({result['ground_truth']['unique_targets']} unique targets) | "
            f"AST /v1/impact exact rate: {imp['ast_impact_exact_rate']:.2f} "
            f"({imp['exact_passed']}/{imp['checked']})"
        ),
        "",
        "| Ablation | Recall@1 | Recall@5 | Recall@10 | MRR@10 | Abstention | Citation Prec. | p50 ms | p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in ("bm25_only", "ast_symbol_only", "bm25_plus_ast_rrf", "offline_hybrid"):
        a = result["ablations"][mode]
        lines.append(
            f"| `{mode}` | {a['recall_at_1']:.3f} ({a['hits_at_1']}/{a['answerable_questions']}) | "
            f"{a['recall_at_5']:.3f} ({a['hits_at_5']}/{a['answerable_questions']}) | "
            f"{a['recall_at_10']:.3f} ({a['hits_at_10']}/{a['answerable_questions']}) | "
            f"{a['mrr_at_10']:.3f} | "
            f"{a['abstention_accuracy']:.3f} ({a['abstention_correct']}/{a['false_premise_questions']}) | "
            f"{a['citation_precision']:.3f} | {a['query_p50_ms']:.2f} | {a['query_p95_ms']:.2f} |"
        )
    lines.append("")
    lines.append(
        "Note: `offline_hybrid` uses a deterministic blake2b CPU hash-projection dense proxy and "
        "lexical overlap reranker, NOT GPU neural Qwen3-Embedding-4B / Qwen3-Reranker-4B models."
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Run reproducible 4-way CPU retrieval ablation benchmark on local-code-grounding."
    )
    ap.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    ap.add_argument(
        "--extra-repo",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Optional additional local repo to index alongside local-code-grounding (repeatable)",
    )
    ap.add_argument("--dim", type=int, default=64, help="CPU hash-projection vector dimension (default: 64)")
    ap.add_argument("--records", action="store_true", help="Include per-question diagnostic records in JSON output")
    ap.add_argument("--json", action="store_true", help="Print full JSON instead of Markdown summary table")
    ap.add_argument("--out", type=Path, default=None, help="Optional path to write full JSON output")
    args = ap.parse_args(argv)

    extra = parse_extra_repos(args.extra_repo)
    result = run_benchmark(
        questions_path=args.questions,
        extra_repos=extra,
        dim=args.dim,
        include_records=args.records or args.out is not None,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_markdown_report(result))

    ok = (
        result["ground_truth"]["stable_target_resolution_rate"] == 1.0
        and result["ast_impact"]["ast_impact_exact_rate"] == 1.0
        and all(a["fabricated_paths_or_symbols"] == 0 for a in result["ablations"].values())
        and all(a["citation_precision"] == 1.0 for a in result["ablations"].values())
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
