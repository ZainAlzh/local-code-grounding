from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_offline_synthetic_retrieval_and_graph_benchmark_passes() -> None:
    spec = importlib.util.spec_from_file_location(
        "run_synthetic_benchmark", ROOT / "benchmarks" / "run_synthetic_benchmark.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    result = mod.run_offline()
    assert result["passed"] is True, result
    assert result["metrics"]["retrieval_recall_at_10"] == 1.0
    assert result["metrics"]["stable_target_resolution_rate"] == 1.0
    assert result["metrics"]["citation_precision"] == 1.0
    assert result["metrics"]["fabricated_paths_or_symbols"] == 0
    assert result["metrics"]["correct_abstention_rate"] == 1.0
    assert result["graph_check"]["resolution"] == "exact"
    assert result["graph_check"]["outbound_includes_limits"] is True
    assert result["graph_check"]["tests_include_test_ledger"] is True
