from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCH_SCRIPT = ROOT / "benchmarks" / "run_real_repo_benchmark.py"
QUESTIONS_PATH = ROOT / "benchmarks" / "self-repo-questions.json"


def _load_module():
    spec = importlib.util.spec_from_file_location("run_real_repo_benchmark", BENCH_SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_self_repo_question_set_structure() -> None:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    assert len(questions) == 32
    ids = [q["id"] for q in questions]
    assert len(set(ids)) == 32

    categories = {q["category"] for q in questions}
    assert categories == {
        "exact_symbol_lookup",
        "cross_file_flow",
        "endpoint_ownership",
        "ast_impact",
        "false_premise",
    }
    false_premises = [q for q in questions if not q["expected_targets"]]
    assert len(false_premises) == 5
    impact_checks = [q for q in questions if "impact_check" in q]
    assert len(impact_checks) == 5


def test_real_repo_four_way_cpu_ablation_and_ast_impact() -> None:
    mod = _load_module()
    result = mod.run_benchmark(include_records=True)

    assert result["question_count"] == 32
    assert result["repos_indexed"] == ["local-code-grounding"]
    assert result["corpus"]["consistent"] is True
    assert result["corpus"]["indexed_chunks"] >= 120
    assert result["corpus"]["graph_symbols"] >= 150
    assert result["corpus"]["index_build_ms"] > 0

    assert result["ground_truth"]["stable_target_resolution_rate"] == 1.0
    assert result["ground_truth"]["missing_targets"] == []

    assert result["ast_impact"]["checked"] == 5
    assert result["ast_impact"]["ast_impact_exact_rate"] == 1.0

    ablations = result["ablations"]
    assert list(ablations.keys()) == [
        "bm25_only",
        "ast_symbol_only",
        "bm25_plus_ast_rrf",
        "offline_hybrid",
    ]
    for ab in ablations.values():
        assert ab["citation_precision"] == 1.0
        assert ab["fabricated_paths_or_symbols"] == 0
        assert ab["query_p50_ms"] >= 0.0
        assert ab["query_p95_ms"] >= ab["query_p50_ms"]

    bm25 = ablations["bm25_only"]
    ast_only = ablations["ast_symbol_only"]
    rrf = ablations["bm25_plus_ast_rrf"]
    hybrid = ablations["offline_hybrid"]

    # Deterministic BM25 + AST RRF must improve Rank-1 precision and MRR over either single signal.
    assert rrf["recall_at_1"] > bm25["recall_at_1"]
    assert rrf["recall_at_1"] > ast_only["recall_at_1"]
    assert rrf["mrr_at_10"] > bm25["mrr_at_10"]
    assert rrf["mrr_at_10"] > ast_only["mrr_at_10"]
    assert rrf["recall_at_10"] >= 0.95
    assert rrf["abstention_accuracy"] == 1.0
    assert hybrid["abstention_accuracy"] == 1.0
    assert "NOT GPU" in hybrid["label"]

    report = mod.format_markdown_report(result)
    assert "bm25_plus_ast_rrf" in report
    assert "offline_hybrid" in report


def test_extra_repo_flag_parsing_and_multi_repo_indexing(tmp_path: Path) -> None:
    mod = _load_module()
    extra_dir = tmp_path / "companion_service"
    extra_dir.mkdir()
    (extra_dir / "scheduler.py").write_text(
        "def schedule_batch(items: list[str]) -> int:\n"
        "    return len(items)\n",
        encoding="utf-8",
    )

    parsed = mod.parse_extra_repos([f"companion={extra_dir}"])
    assert parsed == {"companion": extra_dir.resolve()}

    with pytest.raises(ValueError):
        mod.parse_extra_repos(["missing_equals_sign"])
    with pytest.raises(ValueError):
        mod.parse_extra_repos([f"local-code-grounding={extra_dir}"])
    with pytest.raises(FileNotFoundError):
        mod.parse_extra_repos([f"missing={tmp_path / 'does_not_exist'}"])

    base = mod.run_benchmark()
    multi = mod.run_benchmark(extra_repos=parsed)
    assert multi["repos_indexed"] == ["companion", "local-code-grounding"]
    assert multi["corpus"]["indexed_files"] == base["corpus"]["indexed_files"] + 1
    assert multi["corpus"]["indexed_chunks"] >= base["corpus"]["indexed_chunks"] + 1
    assert multi["ground_truth"]["stable_target_resolution_rate"] == 1.0
    assert multi["ast_impact"]["ast_impact_exact_rate"] == 1.0
