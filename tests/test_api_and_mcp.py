from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from code_grounding import api as api_mod, config, mcp as mcp_mod
import code_grounding.indexer as indexer_module
import code_grounding.search as search_module
from code_grounding.indexer import Indexer
from code_grounding.search import SearchEngine


def test_fastapi_endpoints_and_mcp_tools_end_to_end(tmp_path: Path, monkeypatch) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "calc.py").write_text(
        "def compute_fee(cents):\n    return (cents * 25) // 10000\n",
        encoding="utf-8",
    )
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    dim = 16
    monkeypatch.setattr(config, "ROOTS", {"app": repo.resolve()})
    monkeypatch.setattr(config, "EXCLUDED_PREFIXES", {})
    monkeypatch.setattr(config, "VECTOR_SIZE", dim)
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
                json={"results": [{"index": i, "relevance_score": 0.9} for i in range(len(body["documents"]))]},
            )
        return httpx.Response(404)

    qdrant = QdrantClient(":memory:")
    http = httpx.Client(transport=httpx.MockTransport(handler))
    idx = Indexer(interactive_yield_ms=0, qdrant=qdrant, http=http)
    engine = SearchEngine(qdrant=qdrant, http=http)
    app = api_mod.create_app(engine=engine)
    try:
        g1 = "20260814T120000Z"
        idx.build(generation=g1)
        idx.activate_generation(g1)

        with TestClient(app) as client:
            assert client.get("/metrics").status_code == 200
            status = client.get("/v1/status").json()
            assert status["generation"] == g1
            assert status["consistent"] is True

            # Wire MCP module directly to the in-process TestClient.
            mcp_mod.set_client(client)
            try:
                tools = asyncio.run(mcp_mod.mcp.list_tools())
                tool_names = {t.name for t in tools}
                assert tool_names == {
                    "repo_search",
                    "repo_read",
                    "repo_find_symbol",
                    "repo_impact",
                    "repo_index_status",
                }
                assert "context_pack" not in tool_names

                s = mcp_mod.repo_search("Where is `compute_fee`?")
                assert s["abstain"] is False
                chunk_id = s["results"][0]["chunk_id"]

                chunk = mcp_mod.repo_read(chunk_id)
                assert chunk["freshness"] == "current"

                # Path-traversal chunk_id must be URL-encoded -> 404, NEVER hit /v1/status!
                try:
                    mcp_mod.repo_read("../status")
                    raise AssertionError("expected 404 for traversal chunk_id")
                except Exception as exc:
                    resp = getattr(exc, "response", None)
                    assert resp is not None and resp.status_code == 404

                sym = mcp_mod.repo_find_symbol("compute_fee")
                assert len(sym["results"]) == 1
                imp = mcp_mod.repo_impact("compute_fee", repo="app")
                assert imp["resolution"] == "exact"
                st = mcp_mod.repo_index_status()
                assert st["generation"] == g1
            finally:
                mcp_mod.set_client(None)
    finally:
        engine.close()
        idx.close()
        http.close()
        qdrant.close()
