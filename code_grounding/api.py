from __future__ import annotations

import hashlib
import inspect
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from . import config
from .search import SearchEngine

search_count = Counter("code_grounding_search_total", "Repository search requests")
search_latency = Histogram(
    "code_grounding_search_seconds",
    "Repository search latency",
    buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10),
)
search_stage_latency = Histogram(
    "code_grounding_search_stage_seconds",
    "Repository search latency by fixed-cardinality stage",
    ("stage",),
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5),
)


def code_provenance() -> dict[str, str]:
    """Report the exact live modules so verification cannot silently test a stale install."""
    api_module = Path(__file__).resolve()
    search_module = Path(inspect.getfile(SearchEngine)).resolve()
    return {
        "api_module": str(api_module),
        "api_sha256": hashlib.sha256(api_module.read_bytes()).hexdigest(),
        "search_module": str(search_module),
        "search_sha256": hashlib.sha256(search_module.read_bytes()).hexdigest(),
    }


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4096)
    repo: str | None = None
    path_prefix: str | None = None
    language: str | None = None
    top_k: int = Field(default=12, ge=1, le=20)


class ImpactRequest(BaseModel):
    target: str = Field(min_length=1, max_length=1024)
    repo: str | None = None
    max_depth: int = Field(default=2, ge=1, le=3)
    top_k: int = Field(default=50, ge=1, le=100)


class EvidenceTarget(BaseModel):
    repo: str = Field(min_length=1, max_length=512)
    path: str = Field(min_length=1, max_length=4096)
    symbol: str | None = Field(default=None, max_length=1024)


class EvidenceVerifyRequest(BaseModel):
    targets: list[EvidenceTarget] = Field(default_factory=list, max_length=2000)
    chunk_ids: list[str] = Field(default_factory=list, max_length=2000)


def create_app(engine: SearchEngine | None = None) -> FastAPI:
    """Build the FastAPI grounding gateway without import-time network side effects."""
    state: dict[str, SearchEngine | None] = {"engine": engine}
    owns_engine = engine is None

    def get_engine() -> SearchEngine:
        if state["engine"] is None:
            state["engine"] = SearchEngine()
        return state["engine"]

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if owns_engine and state["engine"] is None:
            state["engine"] = SearchEngine()
        try:
            yield
        finally:
            if owns_engine and state["engine"] is not None:
                state["engine"].close()
                state["engine"] = None

    app = FastAPI(title="Local Code Grounding", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        eng = get_engine()
        checks: dict[str, dict] = {}
        for name, url in {
            "embedder": f"{config.EMBED_URL}/health",
            "reranker": f"{config.RERANK_URL}/health",
            "qdrant": f"{config.QDRANT_URL}/healthz",
        }.items():
            try:
                response = eng.http.get(url, timeout=3)
                checks[name] = {"ok": response.status_code == 200, "status": response.status_code}
            except Exception as exc:
                checks[name] = {"ok": False, "error": type(exc).__name__}
        try:
            status = eng.status()
            checks["index"] = {
                "ok": bool(status.get("generation")) and bool(status.get("consistent")),
                **status,
            }
        except Exception as exc:
            checks["index"] = {"ok": False, "error": str(exc)}
        ok = all(item.get("ok") for item in checks.values())
        if not ok:
            raise HTTPException(status_code=503, detail=checks)
        return {"ok": True, "checks": checks}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/search")
    def search(request: SearchRequest) -> dict:
        search_count.inc()
        started = time.perf_counter()
        try:
            result = get_engine().search(
                query=request.query,
                repo=request.repo,
                path_prefix=request.path_prefix,
                language=request.language,
                top_k=request.top_k,
            )
            for stage, elapsed_ms in result.get("stage_timings_ms", {}).items():
                search_stage_latency.labels(stage=stage).observe(elapsed_ms / 1000)
            return result
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        finally:
            search_latency.observe(time.perf_counter() - started)

    @app.get("/v1/chunks/{chunk_id}")
    def read_chunk(chunk_id: str) -> dict:
        try:
            return get_engine().read_chunk(chunk_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="chunk not found") from exc
        except (RuntimeError, TimeoutError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/v1/verify-evidence")
    def verify_evidence(request: EvidenceVerifyRequest) -> dict:
        try:
            return get_engine().verify_evidence(
                [target.model_dump(exclude_none=True) for target in request.targets],
                request.chunk_ids,
            )
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/v1/impact")
    def impact(request: ImpactRequest) -> dict:
        try:
            return get_engine().impact(
                target=request.target,
                repo=request.repo,
                max_depth=request.max_depth,
                top_k=request.top_k,
            )
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/v1/symbols")
    def find_symbol(
        symbol: str = Query(min_length=1, max_length=512),
        repo: str | None = None,
        top_k: int = Query(default=20, ge=1, le=50),
    ) -> dict:
        try:
            return get_engine().find_symbol(symbol, repo, top_k)
        except (RuntimeError, TimeoutError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/v1/status")
    def status() -> dict:
        return {**get_engine().status(), "code_provenance": code_provenance()}

    return app


app = create_app()
