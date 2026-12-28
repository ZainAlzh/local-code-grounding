from __future__ import annotations

import atexit
import json
from threading import Lock
from urllib.parse import quote

import httpx
from mcp.server.fastmcp import FastMCP

from . import config

mcp = FastMCP(
    "repo-grounding",
    instructions=(
        "Read-only repository evidence tools. Cite returned repo/path:line ranges. "
        "If no supporting evidence is returned, say it was not found. Re-read current "
        "files before editing because indexed content is not mutation authority."
    ),
)

_client_lock = Lock()
_shared_client: httpx.Client | None = None
_shared_client_base_url: str | None = None
_injected_client: httpx.Client | None = None


def set_client(client: httpx.Client | None) -> None:
    """Inject a custom httpx.Client (for testing or in-process ASGI transport)."""
    global _injected_client
    with _client_lock:
        _injected_client = client


def _get_client() -> httpx.Client:
    global _shared_client, _shared_client_base_url
    with _client_lock:
        if _injected_client is not None:
            return _injected_client
        base_url = config.GATEWAY_URL
        if _shared_client is None or _shared_client.is_closed or _shared_client_base_url != base_url:
            if _shared_client is not None and not _shared_client.is_closed:
                _shared_client.close()
            _shared_client = httpx.Client(base_url=base_url, timeout=90)
            _shared_client_base_url = base_url
        return _shared_client


def _close_shared_client() -> None:
    global _shared_client
    with _client_lock:
        if _shared_client is not None and not _shared_client.is_closed:
            _shared_client.close()
        _shared_client = None


atexit.register(_close_shared_client)


@mcp.tool()
def repo_search(
    query: str,
    repo: str | None = None,
    path_prefix: str | None = None,
    language: str | None = None,
    top_k: int = 12,
) -> dict:
    """Hybrid semantic, lexical and symbol search over the indexed active workspace."""
    response = _get_client().post(
        "/v1/search",
        json={
            "query": query,
            "repo": repo,
            "path_prefix": path_prefix,
            "language": language,
            "top_k": top_k,
        },
    )
    response.raise_for_status()
    return response.json()


@mcp.tool()
def repo_read(chunk_id: str) -> dict:
    """Read exact current lines for a search result and report whether its index entry is stale."""
    safe_id = quote(chunk_id, safe="")
    response = _get_client().get(f"/v1/chunks/{safe_id}")
    response.raise_for_status()
    return response.json()


@mcp.tool()
def repo_find_symbol(symbol: str, repo: str | None = None, top_k: int = 20) -> dict:
    """Find exact or partial symbol definitions in the active workspace."""
    params: dict[str, object] = {"symbol": symbol, "top_k": top_k}
    if repo is not None:
        params["repo"] = repo
    response = _get_client().get("/v1/symbols", params=params)
    response.raise_for_status()
    return response.json()


@mcp.tool()
def repo_index_status() -> dict:
    """Report active index generation, indexed roots, counts and freshness."""
    response = _get_client().get("/v1/status")
    response.raise_for_status()
    return response.json()


@mcp.tool()
def repo_impact(
    target: str,
    repo: str | None = None,
    max_depth: int = 2,
    top_k: int = 50,
) -> dict:
    """Find definitions, callers, dependencies, and likely tests for a symbol or path."""
    response = _get_client().post(
        "/v1/impact",
        json={
            "target": target,
            "repo": repo,
            "max_depth": max_depth,
            "top_k": top_k,
        },
    )
    response.raise_for_status()
    return response.json()


@mcp.resource("repo-grounding://status", mime_type="application/json")
def repo_status_resource() -> str:
    """Compatibility resource for clients that do not surface custom MCP tools."""
    return json.dumps(repo_index_status(), indent=2)


@mcp.resource("repo-grounding://search/{query}", mime_type="application/json")
def repo_search_resource(query: str) -> str:
    """Compatibility resource template for hybrid repository search."""
    return json.dumps(repo_search(query=query), indent=2)


@mcp.resource("repo-grounding://symbol/{symbol}", mime_type="application/json")
def repo_symbol_resource(symbol: str) -> str:
    """Compatibility resource template for exact symbol lookup."""
    return json.dumps(repo_find_symbol(symbol=symbol), indent=2)


@mcp.resource("repo-grounding://chunk/{chunk_id}", mime_type="application/json")
def repo_chunk_resource(chunk_id: str) -> str:
    """Compatibility resource template for current-line chunk reads."""
    return json.dumps(repo_read(chunk_id=chunk_id), indent=2)


@mcp.resource("repo-grounding://impact/{target}", mime_type="application/json")
def repo_impact_resource(target: str) -> str:
    """Compatibility resource template for structural code impact lookup."""
    return json.dumps(repo_impact(target=target), indent=2)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
