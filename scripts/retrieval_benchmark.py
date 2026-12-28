#!/usr/bin/env python3
"""Stdlib-only live-API retrieval benchmark evaluator.

Intentionally does not import `code_grounding` so the evaluator verifies the live
HTTP service contract and code provenance independently.
"""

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
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_VERSION = 2
DEFAULT_QUESTIONS_PATH = PROJECT_ROOT / "benchmarks" / "synthetic-questions.json"
DEFAULT_DATA_DIR = Path(
    os.getenv("CODE_GROUNDING_DATA_DIR", str(Path.home() / ".local" / "share" / "local-code-grounding"))
)
API_URL = os.getenv("CODE_GROUNDING_BENCHMARK_API_URL", "http://127.0.0.1:8765").rstrip("/")
EXPECTED_SOURCE_ROOT = Path(
    os.getenv("CODE_GROUNDING_EXPECTED_SOURCE_ROOT", str(PROJECT_ROOT))
).resolve()


def _json_request(method: str, path: str, payload: dict | None = None, *, api_url: str = API_URL) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{api_url.rstrip('/')}{path}",
        data=data,
        method=method,
        headers={"content-type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"{method} {path} failed with HTTP {exc.code}: {detail}") from exc


def _target_key(target: dict[str, str]) -> tuple[str, str, str]:
    return target["repo"], target["path"], target.get("symbol", "")


def _target_matches(item: dict, target: dict[str, str]) -> bool:
    return (
        item.get("repo") == target["repo"]
        and item.get("path") == target["path"]
        and ("symbol" not in target or item.get("symbol") == target["symbol"])
    )


def validate_questions(questions: list[dict]) -> None:
    if not questions:
        raise RuntimeError("benchmark question set must not be empty")
    ids = [question.get("id") for question in questions]
    if len(set(ids)) != len(ids) or any(not item for item in ids):
        raise RuntimeError("benchmark question IDs must be present and unique")
    for question in questions:
        if "expected_chunk_ids" in question:
            raise RuntimeError(f"{question['id']} uses generation-specific expected_chunk_ids")
        targets = question.get("expected_targets")
        if not isinstance(targets, list):
            raise RuntimeError(f"{question['id']} expected_targets must be a list")
        for target in targets:
            if set(target) not in ({"repo", "path"}, {"repo", "path", "symbol"}):
                raise RuntimeError(f"{question['id']} has invalid target {target!r}")
            if not all(isinstance(value, str) and value for value in target.values()):
                raise RuntimeError(f"{question['id']} has an empty target field")


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(len(ordered) * quantile) - 1)
    return ordered[index]


def verify_status(
    status: dict,
    expected_generation: str | None,
    *,
    expected_source_root: Path | None = EXPECTED_SOURCE_ROOT,
) -> None:
    if not status.get("consistent") or status.get("chunk_delta") != 0:
        raise RuntimeError(f"live status is inconsistent: {status}")
    if status.get("schema_version") != "2":
        raise RuntimeError(f"live status is not schema v2: {status.get('schema_version')}")
    if expected_generation and status.get("generation") != expected_generation:
        raise RuntimeError(
            f"expected generation {expected_generation}, got {status.get('generation')}"
        )
    if expected_source_root is not None:
        provenance = status.get("code_provenance") or {}
        search_module = Path(provenance.get("search_module", "missing")).resolve()
        expected_mod = expected_source_root.resolve() / "code_grounding" / "search.py"
        if search_module != expected_mod:
            raise RuntimeError(
                f"live API imported unexpected search module: {search_module}; expected {expected_mod}"
            )


def evaluate(
    *,
    questions_path: Path = DEFAULT_QUESTIONS_PATH,
    expected_generation: str | None = None,
    expected_sha256: str | None = None,
    expected_source_root: Path | None = EXPECTED_SOURCE_ROOT,
    request_fn: Callable[[str, str, dict | None], dict] | None = None,
    api_url: str = API_URL,
    output_dir: Path | None = None,
) -> dict:
    req = request_fn or (lambda m, p, body=None: _json_request(m, p, body, api_url=api_url))
    raw_questions = questions_path.read_bytes()
    digest = hashlib.sha256(raw_questions).hexdigest()
    if expected_sha256 and digest != expected_sha256:
        raise RuntimeError(
            f"benchmark questions hash mismatch (expected {expected_sha256}, got {digest})"
        )
    questions = json.loads(raw_questions)
    validate_questions(questions)

    before = req("GET", "/v1/status", None)
    verify_status(before, expected_generation, expected_source_root=expected_source_root)

    unique_targets: dict[tuple[str, str, str], dict[str, str]] = {}
    for question in questions:
        for target in question["expected_targets"]:
            unique_targets[_target_key(target)] = target
    ordered_target_keys = sorted(unique_targets)
    target_verification = req(
        "POST",
        "/v1/verify-evidence",
        {"targets": [unique_targets[key] for key in ordered_target_keys], "chunk_ids": []},
    )
    if target_verification.get("generation") != before.get("generation"):
        raise RuntimeError("target verification used a different active generation")
    target_flags = target_verification.get("target_exists") or []
    if len(target_flags) != len(ordered_target_keys):
        raise RuntimeError("target verification response length mismatch")
    target_exists = dict(zip(ordered_target_keys, map(bool, target_flags), strict=True))

    records = []
    answerable = 0
    retrieval_hits = 0
    false_count = 0
    abstentions = 0
    citations_checked = 0
    citations_correct = 0
    expected_target_count = 0
    resolved_target_count = 0
    latencies: list[float] = []
    stage_latencies: dict[str, list[float]] = defaultdict(list)
    returned_chunk_ids: list[str] = []

    for question in questions:
        targets = question["expected_targets"]
        unresolved = [target for target in targets if not target_exists[_target_key(target)]]
        expected_target_count += len(targets)
        resolved_target_count += len(targets) - len(unresolved)
        started = time.perf_counter()
        payload = req("POST", "/v1/search", {"query": question["question"], "top_k": 20})
        wall_latency_ms = (time.perf_counter() - started) * 1000
        service_latency_ms = float(payload.get("elapsed_ms", wall_latency_ms))
        latencies.append(service_latency_ms)
        for stage, elapsed in (payload.get("stage_timings_ms") or {}).items():
            stage_latencies[stage].append(float(elapsed))
        results = payload.get("results") or []
        top_results = results[:10]
        if targets:
            answerable += 1
            hit = any(
                _target_matches(item, target) for item in top_results for target in targets
            )
            retrieval_hits += int(hit)
        else:
            false_count += 1
            abstentions += int(bool(payload.get("abstain")))
            hit = None
        for item in results:
            citations_checked += 1
            expected_citation = f"{item['repo']}/{item['path']}:{item['line_start']}-{item['line_end']}"
            citations_correct += int(item.get("citation") == expected_citation)
            returned_chunk_ids.append(str(item.get("chunk_id", "")))
        records.append(
            {
                "id": question["id"],
                "category": question["category"],
                "retrieval_hit_at_10": hit,
                "unresolved_targets": unresolved,
                "abstained": bool(payload.get("abstain")),
                "result_count": len(results),
                "candidate_count": payload.get("candidate_count"),
                "top_score": results[0].get("score") if results else None,
                "service_latency_ms": round(service_latency_ms, 2),
                "wall_latency_ms": round(wall_latency_ms, 2),
            }
        )

    chunk_verification = req(
        "POST",
        "/v1/verify-evidence",
        {"targets": [], "chunk_ids": list(dict.fromkeys(returned_chunk_ids))},
    )
    if chunk_verification.get("generation") != before.get("generation"):
        raise RuntimeError("chunk verification used a different active generation")
    chunk_exists = chunk_verification.get("chunk_exists") or {}
    fabricated = sum(not bool(chunk_exists.get(chunk_id)) for chunk_id in returned_chunk_ids)

    after = req("GET", "/v1/status", None)
    verify_status(after, expected_generation, expected_source_root=expected_source_root)
    if after.get("generation") != before.get("generation"):
        raise RuntimeError(
            f"active generation changed during benchmark: {before.get('generation')} -> {after.get('generation')}"
        )

    warm_slice = latencies[5:] if len(latencies) > 5 else latencies
    metrics = {
        "questions": len(questions),
        "answerable_questions": answerable,
        "retrieval_recall_at_10": (retrieval_hits / answerable) if answerable else 1.0,
        "stable_target_resolution_rate": (
            resolved_target_count / expected_target_count if expected_target_count else 1.0
        ),
        "citation_precision": (
            citations_correct / citations_checked if citations_checked else 1.0
        ),
        "fabricated_paths_or_symbols": fabricated,
        "false_premise_questions": false_count,
        "correct_abstention_rate": (abstentions / false_count) if false_count else 1.0,
        "warm_service_latency_p95_ms": round(percentile(warm_slice, 0.95), 2),
        "stage_latency_p95_ms": {
            stage: round(percentile(values[5:] if len(values) > 5 else values, 0.95), 2)
            for stage, values in sorted(stage_latencies.items())
        },
    }
    acceptance = {
        "retrieval_recall_at_10": metrics["retrieval_recall_at_10"] >= 0.90,
        "stable_target_resolution_rate": metrics["stable_target_resolution_rate"] == 1.0,
        "citation_precision": metrics["citation_precision"] >= 0.95,
        "fabricated_paths_or_symbols": metrics["fabricated_paths_or_symbols"] == 0,
        "correct_abstention_rate": metrics["correct_abstention_rate"] >= 0.90,
        "warm_service_latency_p95": metrics["warm_service_latency_p95_ms"] <= 2_000,
    }
    result = {
        "benchmark_version": BENCHMARK_VERSION,
        "active_generation": before.get("generation"),
        "active_sqlite": before.get("sqlite"),
        "code_provenance": before.get("code_provenance"),
        "metrics": metrics,
        "questions_sha256": digest,
        "acceptance": acceptance,
        "passed": all(acceptance.values()),
        "records": records,
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "retrieval-results-v2.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        observed_metrics = {
            **metrics,
            "warm_service_latency_p95": f"{metrics['warm_service_latency_p95_ms']} ms",
        }
        rows = "\n".join(
            f"| {name} | {observed_metrics.get(name, '')} | {'PASS' if passed else 'FAIL'} |"
            for name, passed in acceptance.items()
        )
        (output_dir / "retrieval-report-v2.md").write_text(
            "# Repository grounding retrieval benchmark\n\n"
            f"- Active generation: {before.get('generation')}\n"
            f"- Questions: {len(questions)}\n"
            f"- Overall: {'PASS' if result['passed'] else 'FAIL'}\n\n"
            "| Metric | Observed | Gate |\n"
            "|---|---:|---|\n"
            f"{rows}\n",
            encoding="utf-8",
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Run retrieval benchmark against a live API.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument("--api-url", default=API_URL)
    parser.add_argument("--expected-generation", default=None)
    parser.add_argument("--expected-sha256", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    result = evaluate(
        questions_path=args.questions,
        api_url=args.api_url,
        expected_generation=args.expected_generation,
        expected_sha256=args.expected_sha256,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
