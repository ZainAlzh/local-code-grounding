#!/usr/bin/env python3
"""Verify local embedding and reranking endpoints."""

from __future__ import annotations

import json
import math
import os
import urllib.request

EMBED_URL = os.getenv("CODE_GROUNDING_EMBED_URL", "http://127.0.0.1:8091").rstrip("/")
RERANK_URL = os.getenv("CODE_GROUNDING_RERANK_URL", "http://127.0.0.1:8092").rstrip("/")
RERANK_MODEL = os.getenv("CODE_GROUNDING_RERANK_MODEL", "qwen3-reranker-4b")
VECTOR_SIZE = int(os.getenv("CODE_GROUNDING_VECTOR_SIZE", "2560"))


def get(url: str) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=5) as response:
        return response.status, response.read().decode()


def post(url: str, payload: dict) -> dict | list:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"content-type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def main() -> None:
    embedding_health, _ = get(f"{EMBED_URL}/health")
    reranker_health, _ = get(f"{RERANK_URL}/health")
    vectors = post(
        f"{EMBED_URL}/embed",
        {
            "inputs": [
                "def calculate_total(items): return sum(items)",
                "The service is owned by code-grounding-api.service.",
            ],
            "normalize": True,
            "truncate": True,
        },
    )
    dimensions = [len(vector) for vector in vectors]
    norms = [math.sqrt(sum(value * value for value in vector)) for vector in vectors]
    if dimensions != [VECTOR_SIZE, VECTOR_SIZE]:
        raise SystemExit(f"unexpected embedding dimensions: {dimensions} (expected {VECTOR_SIZE})")
    if not all(abs(norm - 1.0) < 0.01 for norm in norms):
        raise SystemExit(f"embeddings are not normalized: {norms}")

    reranked = post(
        f"{RERANK_URL}/v1/rerank",
        {
            "model": RERANK_MODEL,
            "query": "Which function computes the total?",
            "documents": [
                "The weather is clear today.",
                "def calculate_total(items): return sum(items)",
                "A database migration creates the users table.",
            ],
            "top_n": 3,
        },
    )
    results = reranked.get("results") or reranked.get("data") or []
    if not results or int(results[0]["index"]) != 1:
        raise SystemExit(f"reranker selected the wrong passage: {reranked}")
    print(
        json.dumps(
            {
                "embedding_health": embedding_health,
                "reranker_health": reranker_health,
                "embedding_dimensions": dimensions,
                "embedding_norms": [round(norm, 6) for norm in norms],
                "reranker_order": [int(result["index"]) for result in results],
                "reranker_scores": [
                    round(float(result.get("relevance_score", result.get("score", 0.0))), 6)
                    for result in results
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
