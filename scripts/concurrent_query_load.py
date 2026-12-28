#!/usr/bin/env python3
"""Run a bounded, non-gating concurrent read load against local-code-grounding."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUESTIONS = PROJECT_ROOT / "benchmarks" / "synthetic-questions.json"
API_URL = os.getenv("CODE_GROUNDING_BENCHMARK_API_URL", "http://127.0.0.1:8765").rstrip("/")
MAX_CONCURRENCY = 8
MAX_REQUESTS = 240


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(len(ordered) * quantile) - 1)
    return ordered[index]


def request(method: str, path: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{API_URL}{path}",
        data=data,
        method=method,
        headers={"content-type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"{method} {path} failed with HTTP {exc.code}: {detail}") from exc


def one_query(query: str) -> dict:
    started = time.perf_counter()
    payload = request("POST", "/v1/search", {"query": query, "top_k": 20})
    wall_ms = (time.perf_counter() - started) * 1000
    return {
        "wall_latency_ms": wall_ms,
        "service_latency_ms": float(payload.get("elapsed_ms", wall_ms)),
        "stage_timings_ms": payload.get("stage_timings_ms") or {},
        "abstain": bool(payload.get("abstain")),
        "result_count": len(payload.get("results") or []),
    }


def wait_for_consistent_status(timeout_seconds: float = 30.0) -> tuple[dict, float]:
    started = time.perf_counter()
    deadline = started + timeout_seconds
    while True:
        status = request("GET", "/v1/status")
        if status.get("consistent") and status.get("chunk_delta") == 0:
            return status, time.perf_counter() - started
        if time.perf_counter() >= deadline:
            return status, time.perf_counter() - started
        time.sleep(0.5)


def run(
    *,
    concurrency: int,
    requests_count: int,
    questions_path: Path,
    expected_generation: str | None,
) -> dict:
    if not 1 <= concurrency <= MAX_CONCURRENCY:
        raise ValueError(f"concurrency must be between 1 and {MAX_CONCURRENCY}")
    if not 1 <= requests_count <= MAX_REQUESTS:
        raise ValueError(f"requests must be between 1 and {MAX_REQUESTS}")
    raw_questions = questions_path.read_bytes()
    questions = [item["question"] for item in json.loads(raw_questions)]
    if not questions:
        raise RuntimeError("question set is empty")
    selected = [questions[index % len(questions)] for index in range(requests_count)]

    before, before_wait = wait_for_consistent_status()
    if not before.get("consistent") or before.get("chunk_delta") != 0:
        raise RuntimeError(f"live status is inconsistent before load: {before}")
    if expected_generation and before.get("generation") != expected_generation:
        raise RuntimeError(
            f"expected generation {expected_generation}, got {before.get('generation')}"
        )

    for query in selected[: min(5, len(selected))]:
        one_query(query)

    records: list[dict] = []
    errors: list[str] = []
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="grounding-load") as pool:
        futures = [pool.submit(one_query, query) for query in selected]
        for future in as_completed(futures):
            try:
                records.append(future.result())
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
    elapsed = time.perf_counter() - started

    after_initial = request("GET", "/v1/status")
    if after_initial.get("consistent") and after_initial.get("chunk_delta") == 0:
        after, after_wait = after_initial, 0.0
    else:
        after, after_wait = wait_for_consistent_status()
    stable_generation = after.get("generation") == before.get("generation")
    consistent_after = bool(after.get("consistent")) and after.get("chunk_delta") == 0
    wall = [row["wall_latency_ms"] for row in records]
    service = [row["service_latency_ms"] for row in records]
    stages: dict[str, list[float]] = defaultdict(list)
    for row in records:
        for stage, value in row["stage_timings_ms"].items():
            stages[stage].append(float(value))
    result = {
        "load_test_version": 1,
        "non_gating": True,
        "passed": None,
        "healthy": not errors and stable_generation and consistent_after,
        "active_generation": before.get("generation"),
        "concurrency": concurrency,
        "requests": requests_count,
        "completed": len(records),
        "errors": errors,
        "elapsed_seconds": round(elapsed, 3),
        "status_settle_wait_seconds": {
            "before": round(before_wait, 3),
            "after": round(after_wait, 3),
        },
        "throughput_requests_per_second": round(len(records) / elapsed, 3) if elapsed > 0 else 0.0,
        "questions_sha256": hashlib.sha256(raw_questions).hexdigest(),
        "metrics": {
            "wall_latency_p50_ms": round(percentile(wall, 0.50), 2),
            "wall_latency_p95_ms": round(percentile(wall, 0.95), 2),
            "service_latency_p50_ms": round(percentile(service, 0.50), 2),
            "service_latency_p95_ms": round(percentile(service, 0.95), 2),
            "stage_latency_p95_ms": {
                stage: round(percentile(values, 0.95), 2)
                for stage, values in sorted(stages.items())
            },
        },
        "status_after": {
            "generation": after.get("generation"),
            "consistent": after.get("consistent"),
            "chunk_delta": after.get("chunk_delta"),
        },
        "status_after_initial": {
            "generation": after_initial.get("generation"),
            "consistent": after_initial.get("consistent"),
            "chunk_delta": after_initial.get("chunk_delta"),
        },
    }
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--requests", type=int, default=40)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--expected-generation")
    args = parser.parse_args()
    run(
        concurrency=args.concurrency,
        requests_count=args.requests,
        questions_path=args.questions,
        expected_generation=args.expected_generation,
    )


if __name__ == "__main__":
    main()
