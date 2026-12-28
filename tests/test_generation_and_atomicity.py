from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from qdrant_client import QdrantClient

from code_grounding import config
import code_grounding.indexer as indexer_module
import code_grounding.search as search_module
from code_grounding.chunking import SourceFile
from code_grounding.indexer import Indexer, initialize_db
from code_grounding.search import SearchEngine


def _mock_embed_http(dim: int = 16) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        inputs = payload["inputs"]
        if isinstance(inputs, str):
            return httpx.Response(200, json=[[1.0] + [0.0] * (dim - 1)])
        return httpx.Response(200, json=[[1.0] + [0.0] * (dim - 1) for _ in inputs])

    return httpx.Client(transport=httpx.MockTransport(handler))


def _configure_temp_env(tmp_path: Path, monkeypatch, repo_dir: Path, *, dim: int = 16) -> Path:
    index_dir = tmp_path / "index"
    index_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "ROOTS", {"app": repo_dir.resolve()})
    monkeypatch.setattr(config, "EXCLUDED_PREFIXES", {})
    monkeypatch.setattr(config, "VECTOR_SIZE", dim)
    monkeypatch.setattr(indexer_module, "INDEX_DIR", index_dir)
    monkeypatch.setattr(indexer_module, "CURRENT_DB_LINK", index_dir / "current.sqlite3")
    monkeypatch.setattr(indexer_module, "MANIFEST_PATH", index_dir / "manifest.json")
    monkeypatch.setattr(indexer_module, "ACTIVATION_HISTORY_PATH", index_dir / "activation-history.json")
    monkeypatch.setattr(search_module, "CURRENT_DB_LINK", index_dir / "current.sqlite3")
    return index_dir


def test_full_generation_lifecycle_rollback_retention_and_cold_search_engine(
    tmp_path: Path, monkeypatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "alpha.py").write_text("def alpha_fn():\n    return 1\n", encoding="utf-8")
    index_dir = _configure_temp_env(tmp_path, monkeypatch, repo)

    qdrant = QdrantClient(":memory:")
    http = _mock_embed_http()
    # Instantiate SearchEngine BEFORE any generation exists (regression test for db_pool deadlock).
    engine = SearchEngine(qdrant=qdrant, http=http)
    assert engine.status()["status"] == "missing"

    idx = Indexer(interactive_yield_ms=0, qdrant=qdrant, http=http)
    try:
        g1 = "20260814T120000Z"
        g2 = "20260814T130000Z"
        g3 = "20260814T140000Z"

        m1 = idx.build(generation=g1)
        assert m1["status"] == "staged"
        assert idx.activate_generation(g1)["status"] == "active"

        # Cold-started SearchEngine now reads g1 cleanly without deadlocking.
        st1 = engine.status()
        assert st1["generation"] == g1
        assert st1["consistent"] is True

        (repo / "beta.py").write_text("def beta_fn():\n    return 2\n", encoding="utf-8")
        idx.build(generation=g2)
        idx.activate_generation(g2)
        # Hot-swap to g2 automatically refreshes pooled SQLite connections.
        assert engine.status()["generation"] == g2
        assert len(engine.find_symbol("beta_fn", "app", 10)["results"]) == 1

        # Rollback to retained g1 works cleanly.
        rb = idx.rollback_generation(g1)
        assert rb["activation"] == "rollback"
        assert engine.status()["generation"] == g1

        # Build & activate g3 -> retention prunes oldest generation (g2) incl. -wal/-shm.
        idx.build(generation=g3)
        act3 = idx.activate_generation(g3)
        assert g2 in act3["retention"]["removed"]
        assert not (index_dir / f"index-{g2}.sqlite3").exists()
        assert not (index_dir / f"index-{g2}.sqlite3-wal").exists()
        assert not (index_dir / f"index-{g2}.sqlite3-shm").exists()
    finally:
        engine.close()
        idx.close()
        http.close()
        qdrant.close()


def test_update_source_is_atomic_when_failure_occurs_after_graph_replace(
    tmp_path: Path, monkeypatch
) -> None:
    """Regression test: replace_file_graph must NOT call executescript() and auto-commit DELETEs."""
    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "mod.py"
    target.write_text("def original_fn():\n    return 1\n", encoding="utf-8")
    _configure_temp_env(tmp_path, monkeypatch, repo)

    qdrant = QdrantClient(":memory:")
    http = _mock_embed_http()
    idx = Indexer(interactive_yield_ms=0, qdrant=qdrant, http=http)
    try:
        g1 = "20260814T120000Z"
        idx.build(generation=g1)
        idx.activate_generation(g1)

        # Modify file, then force _insert_chunks to fail AFTER DELETE + replace_file_graph.
        target.write_text("def updated_fn():\n    return 2\n", encoding="utf-8")
        monkeypatch.setattr(
            idx,
            "_insert_chunks",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("simulated mid-tx crash")),
        )
        src = SourceFile("app", repo.resolve(), target.resolve(), "mod.py", "test", True)
        with pytest.raises(RuntimeError, match="simulated mid-tx crash"):
            idx.update_source(src)

        # Original chunk, file row, and symbol MUST still be intact after rollback!
        conn = sqlite3.connect(indexer_module.CURRENT_DB_LINK.resolve())
        chunks = conn.execute("SELECT symbol FROM chunks").fetchall()
        files = conn.execute("SELECT path FROM files").fetchall()
        syms = conn.execute("SELECT name FROM code_symbols").fetchall()
        conn.close()
        assert [r[0] for r in chunks] == ["original_fn"]
        assert [r[0] for r in files] == ["mod.py"]
        assert [r[0] for r in syms] == ["original_fn"]
        # Qdrant count also matches SQLite (newly uploaded rollback_ids deleted).
        assert qdrant.count(collection_name=f"local_code_chunks_{g1.lower()}", exact=True).count == 1
    finally:
        idx.close()
        http.close()
        qdrant.close()


def test_reconcile_vector_ids_and_removed_root_cleanup(tmp_path: Path, monkeypatch) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "tool.py").write_text("def run_tool():\n    return 42\n", encoding="utf-8")
    _configure_temp_env(tmp_path, monkeypatch, repo)

    qdrant = QdrantClient(":memory:")
    http = _mock_embed_http()
    idx = Indexer(interactive_yield_ms=0, qdrant=qdrant, http=http)
    try:
        g1 = "20260814T120000Z"
        idx.build(generation=g1)
        idx.activate_generation(g1)
        col = f"local_code_chunks_{g1.lower()}"

        # Inject a crash-orphaned point directly into Qdrant.
        from qdrant_client import models

        qdrant.upsert(
            collection_name=col,
            points=[models.PointStruct(id="00000000-0000-0000-0000-000000000099", vector=[1.0] + [0.0] * 15, payload={})],
            wait=True,
        )
        res = idx.reconcile_vector_ids()
        assert res["status"] == "reconciled"
        assert res["orphans_deleted"] == 1
        assert qdrant.count(collection_name=col, exact=True).count == 1

        # Remove repo from ROOTS -> reconcile() cleans it cleanly without KeyError.
        monkeypatch.setattr(config, "ROOTS", {})
        rec = idx.reconcile()
        assert rec["status"] == "reconciled"
        assert rec["changed"] == 1
        assert qdrant.count(collection_name=col, exact=True).count == 0
    finally:
        idx.close()
        http.close()
        qdrant.close()
