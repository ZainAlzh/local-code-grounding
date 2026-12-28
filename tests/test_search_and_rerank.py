from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from threading import Lock

import httpx
from qdrant_client import QdrantClient

from code_grounding import config
import code_grounding.indexer as indexer_module
import code_grounding.search as search_module
from code_grounding.indexer import Indexer
from code_grounding.search import SearchEngine, _fts_query


def _mem_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE chunks (
            chunk_id TEXT PRIMARY KEY, repo TEXT NOT NULL, path TEXT NOT NULL,
            line_start INTEGER NOT NULL, line_end INTEGER NOT NULL, symbol TEXT NOT NULL,
            language TEXT NOT NULL, revision TEXT NOT NULL, dirty INTEGER NOT NULL,
            content_sha256 TEXT NOT NULL, content TEXT NOT NULL, indexed_at TEXT NOT NULL
        )
        """
    )
    rows = [
        ("exact", "app", "src/search.py", 1, 10, "SearchEngine", "python", "abc", 0, "d1", "class SearchEngine: pass", "now"),
        ("fuzzy", "app", "tests/test_search.py", 1, 10, "MySearchEngineWrapper", "python", "abc", 0, "d2", "class MySearchEngineWrapper: pass", "now"),
        ("underscore", "app", "src/other.py", 1, 10, "runXjob", "python", "abc", 0, "d3", "def runXjob(): pass", "now"),
    ]
    conn.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    return conn


def test_fts_and_symbol_lookup_contracts() -> None:
    assert _fts_query("Where is `SearchEngine` implemented?") == '"SearchEngine"'
    assert _fts_query("trace SearchEngine implementation") == '"trace" OR "SearchEngine" OR "implementation"'

    conn = _mem_conn()
    engine = SearchEngine.__new__(SearchEngine)
    assert [r["chunk_id"] for r in engine._symbol(conn, "Where is `SearchEngine` implemented?", None)] == ["exact"]
    assert {r["chunk_id"] for r in engine._symbol(conn, "trace SearchEngine implementation", None)} == {"exact", "fuzzy"}
    assert engine._symbol(conn, "Find `Search`", None) == []
    # LIKE `_` wildcard must be escaped so `run_job` does NOT match `runXjob`.
    assert engine._symbol(conn, "Where is run_job defined?", None) == []
    conn.close()


def test_rerank_contract_empty_guard_and_jinja_template() -> None:
    payloads: list[dict] = []
    lock = Lock()

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        with lock:
            payloads.append(body)
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": i, "relevance_score": 0.9 - i * 0.05}
                    for i in range(len(body["documents"]))
                ]
            },
        )

    engine = SearchEngine.__new__(SearchEngine)
    engine.http = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        assert engine._rerank("anything", []) == []
        candidates = [{"chunk_id": str(i), "content": f"doc {i}"} for i in range(9)]
        out = engine._rerank("where is it?", candidates)
        assert len(out) == 9
        for payload in payloads:
            assert set(payload) == {"model", "query", "documents", "top_n"}
    finally:
        engine.http.close()

    template = (Path(__file__).parents[1] / "qwen3_reranker.jinja").read_text(encoding="utf-8")
    assert "Given a software-engineering question" in template
    assert "Given a web search query" not in template


def test_unquoted_snake_case_does_not_falsely_abstain_and_read_chunk_guards_crlf_and_symlinks(
    tmp_path: Path, monkeypatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    # CRLF file containing an unquoted parameter/call `query_points` (not a top-level symbol name)
    mod = repo / "client.py"
    mod.write_bytes(b"def fetch_vectors(qdrant):\r\n    return qdrant.query_points(limit=10)\r\n")
    other = repo / "notes.md"
    other.write_text("# Notes\nOnly markdown here.\n", encoding="utf-8")

    index_dir = tmp_path / "index"
    index_dir.mkdir()
    dim = 16
    monkeypatch.setattr(config, "ROOTS", {"app": repo.resolve()})
    monkeypatch.setattr(config, "EXCLUDED_PREFIXES", {})
    monkeypatch.setattr(config, "VECTOR_SIZE", dim)
    monkeypatch.setattr(config, "MIN_RERANK_SCORE", 0.18)
    monkeypatch.setattr(indexer_module, "INDEX_DIR", index_dir)
    monkeypatch.setattr(indexer_module, "CURRENT_DB_LINK", index_dir / "current.sqlite3")
    monkeypatch.setattr(indexer_module, "MANIFEST_PATH", index_dir / "manifest.json")
    monkeypatch.setattr(indexer_module, "ACTIVATION_HISTORY_PATH", index_dir / "activation-history.json")
    monkeypatch.setattr(search_module, "CURRENT_DB_LINK", index_dir / "current.sqlite3")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path == "/embed":
            inputs = body["inputs"]
            if isinstance(inputs, str):
                return httpx.Response(200, json=[[1.0] + [0.0] * (dim - 1)])
            return httpx.Response(200, json=[[1.0] + [0.0] * (dim - 1) for _ in inputs])
        if request.url.path == "/v1/rerank":
            return httpx.Response(
                200,
                json={"results": [{"index": i, "relevance_score": 0.85} for i in range(len(body["documents"]))]},
            )
        return httpx.Response(404)

    qdrant = QdrantClient(":memory:")
    http = httpx.Client(transport=httpx.MockTransport(handler))
    idx = Indexer(interactive_yield_ms=0, qdrant=qdrant, http=http)
    engine = SearchEngine(qdrant=qdrant, http=http)
    try:
        g1 = "20260814T120000Z"
        idx.build(generation=g1)
        idx.activate_generation(g1)

        # Unquoted snake_case term found in lexical FTS5 MUST NOT trigger false abstention.
        res = engine.search("how does fetch_vectors call query_points?", language="python")
        assert res["abstain"] is False
        assert res["results"][0]["path"] == "client.py"

        # Explicitly backticked missing symbol MUST still abstain.
        miss = engine.search("Where is `TotallyMissingSymbol_99`?")
        assert miss["abstain"] is True
        assert miss["requested_terms_missing"] is True

        # CRLF file read_chunk MUST report freshness == "current" (no false-stale loop).
        chunk_id = res["results"][0]["chunk_id"]
        chunk = engine.read_chunk(chunk_id)
        assert chunk["freshness"] == "current"
        assert chunk["reindex_queued"] is False

        # Swapping the indexed file for a symlink outside root must NOT leak outside file contents!
        secret = tmp_path / "secret.txt"
        secret.write_text("TOP_SECRET_OUTSIDE_DATA\n", encoding="utf-8")
        mod.unlink()
        mod.symlink_to(secret)
        leaked_check = engine.read_chunk(chunk_id)
        assert leaked_check["freshness"] == "stale"
        assert leaked_check["current_content"] == ""
        assert "TOP_SECRET_OUTSIDE_DATA" not in leaked_check["current_content"]

        # Pasting secret material into an already-indexed file must NOT leak via read_chunk
        # and update_source() must also remove its graph symbols.
        mod.unlink()
        mod.write_text(
            "def fetch_vectors(qdrant):\n    key = '-----BEGIN PRIVATE KEY-----\\nsecret'\n",
            encoding="utf-8",
        )
        secret_check = engine.read_chunk(chunk_id)
        assert secret_check["freshness"] == "stale"
        assert secret_check["current_content"] == ""
        assert "PRIVATE KEY" not in secret_check["current_content"]

        from code_grounding.chunking import SourceFile

        idx.update_source(
            SourceFile(
                repo="app",
                root=repo.resolve(),
                path=mod,
                relative_path="client.py",
                revision="unknown",
                dirty=False,
            )
        )
        with engine._db() as conn:
            sym_count = conn.execute(
                "SELECT COUNT(*) FROM code_symbols WHERE repo='app' AND path='client.py'"
            ).fetchone()[0]
        assert sym_count == 0
    finally:
        engine.close()
        idx.close()
        http.close()
        qdrant.close()


def test_db_pool_does_not_return_closed_conn_on_open_db_failure(tmp_path: Path, monkeypatch) -> None:
    db1 = tmp_path / "g1.sqlite3"
    db2 = tmp_path / "g2.sqlite3"
    for p in (db1, db2):
        c = sqlite3.connect(p)
        c.execute("CREATE TABLE t (x INT)")
        c.commit()
        c.close()
    link = tmp_path / "current.sqlite3"
    link.symlink_to(db1.name)
    monkeypatch.setattr(search_module, "CURRENT_DB_LINK", link)

    engine = SearchEngine(qdrant=QdrantClient(":memory:"), http=httpx.Client())
    try:
        with engine._db() as conn:
            assert conn.execute("SELECT 1").fetchone()[0] == 1
        assert engine.db_pool.qsize() == 1

        # Point active symlink at g2, then force open_db() to fail during stale-connection swap.
        link.unlink()
        link.symlink_to(db2.name)
        real_open = search_module.open_db

        def failing_open(*args, **kwargs):
            raise sqlite3.OperationalError("simulated swap failure")

        monkeypatch.setattr(search_module, "open_db", failing_open)
        try:
            with engine._db():
                pass
            assert False, "expected OperationalError"
        except sqlite3.OperationalError:
            pass

        # Pool must be empty (closed conn must NOT have been returned) and semaphore released!
        assert engine.db_pool.qsize() == 0
        monkeypatch.setattr(search_module, "open_db", real_open)
        with engine._db() as conn:
            assert conn.execute("SELECT 1").fetchone()[0] == 1
    finally:
        engine.close()
