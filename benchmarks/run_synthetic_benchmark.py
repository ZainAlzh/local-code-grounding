#!/usr/bin/env python3
"""Run the synthetic multi-language retrieval + structural-graph benchmark.

Supports two modes:
  --offline  Builds, validates, activates, and queries `benchmarks/fixture_repo/`
             fully in-process using Qdrant `:memory:`, a deterministic hash-projection
             embedder, and a lexical-overlap reranker (zero GPU/Docker/network).
  --api-url  Evaluates the same questions against a live HTTP gateway.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_REPO = PROJECT_ROOT / "benchmarks" / "fixture_repo"
QUESTIONS_PATH = PROJECT_ROOT / "benchmarks" / "synthetic-questions.json"


def _load_evaluator():
    spec = importlib.util.spec_from_file_location(
        "retrieval_benchmark", PROJECT_ROOT / "scripts" / "retrieval_benchmark.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _hash_embed(text: str, dim: int) -> list[float]:
    vec = [0.0] * dim
    tokens = re.findall(r"[A-Za-z0-9_]+", text.lower())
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


def _lexical_rerank(query: str, documents: list[str]) -> list[dict]:
    q_tokens = set(re.findall(r"[A-Za-z0-9_./:-]{2,}", query.lower()))
    explicit = [t.lower() for t in re.findall(r"`([^`]{2,240})`", query)]
    results = []
    for idx, doc in enumerate(documents):
        doc_lower = doc.lower()
        d_tokens = set(re.findall(r"[A-Za-z0-9_./:-]{2,}", doc_lower))
        overlap = len(q_tokens & d_tokens) / max(1, len(q_tokens))
        bonus = 0.5 if any(term in doc_lower for term in explicit) else 0.0
        score = min(0.99, round(overlap * 0.7 + bonus, 4))
        results.append({"index": idx, "relevance_score": score})
    results.sort(key=lambda r: r["relevance_score"], reverse=True)
    return results


def run_offline() -> dict:
    import httpx
    from fastapi.testclient import TestClient
    from qdrant_client import QdrantClient

    from code_grounding import api as api_mod
    from code_grounding import config, indexer as indexer_mod, search as search_mod

    dim = 64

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

    with tempfile.TemporaryDirectory(prefix="lcg-synth-") as tmp:
        tmp_dir = Path(tmp)
        index_dir = tmp_dir / "index"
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
            config.ROOTS = {"fixture": FIXTURE_REPO.resolve()}
            config.EXCLUDED_PREFIXES = {}
            config.VECTOR_SIZE = dim
            indexer_mod.INDEX_DIR = index_dir
            indexer_mod.CURRENT_DB_LINK = index_dir / "current.sqlite3"
            indexer_mod.MANIFEST_PATH = index_dir / "manifest.json"
            indexer_mod.ACTIVATION_HISTORY_PATH = index_dir / "activation-history.json"
            search_mod.CURRENT_DB_LINK = index_dir / "current.sqlite3"

            idx = indexer_mod.Indexer(interactive_yield_ms=0, qdrant=qdrant, http=mock_http)
            built = idx.build()
            generation = built["generation"]
            idx.validate_generation(generation)
            idx.activate_generation(generation)
            idx.close()

            engine = search_mod.SearchEngine(qdrant=qdrant, http=mock_http)
            app = api_mod.create_app(engine=engine)
            evaluator = _load_evaluator()
            with TestClient(app) as client:
                def request_fn(method: str, path: str, payload: dict | None = None) -> dict:
                    resp = client.request(method, path, json=payload)
                    resp.raise_for_status()
                    return resp.json()

                result = evaluator.evaluate(
                    questions_path=QUESTIONS_PATH,
                    expected_generation=generation,
                    expected_source_root=PROJECT_ROOT,
                    request_fn=request_fn,
                )
                impact = request_fn(
                    "POST",
                    "/v1/impact",
                    {"target": "settle_invoice", "repo": "fixture", "max_depth": 2},
                )
                outbound_resolved = {
                    p for edge in impact["outbound"] for p in edge.get("resolved_paths", [])
                }
                test_paths = {item["path"] for item in impact["tests"]}
                result["graph_check"] = {
                    "resolution": impact["resolution"],
                    "outbound_includes_limits": "py/billing/limits.py" in outbound_resolved,
                    "tests_include_test_ledger": "py/tests/test_ledger.py" in test_paths,
                }
                result["passed"] = bool(
                    result["passed"]
                    and impact["resolution"] == "exact"
                    and result["graph_check"]["outbound_includes_limits"]
                    and result["graph_check"]["tests_include_test_ledger"]
                )
            engine.close()
            return result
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run synthetic retrieval + graph benchmark.")
    ap.add_argument("--offline", action="store_true", help="Run fully offline in-process (no GPU/Qdrant/Docker)")
    ap.add_argument("--api-url", default="http://127.0.0.1:8765")
    ap.add_argument("--expected-generation", default=None)
    args = ap.parse_args(argv)

    if args.offline:
        result = run_offline()
    else:
        evaluator = _load_evaluator()
        result = evaluator.evaluate(
            questions_path=QUESTIONS_PATH,
            api_url=args.api_url,
            expected_generation=args.expected_generation,
        )
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
