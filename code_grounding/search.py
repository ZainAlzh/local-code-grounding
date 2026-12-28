from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from queue import Empty, LifoQueue
from threading import BoundedSemaphore, Lock
from typing import Iterator

import httpx
from qdrant_client import QdrantClient, models

from . import config
from .chunking import SourceFile, eligible_path, is_within_root, locate_source, read_text
from .graph import _like_escape, impact as graph_impact
from .indexer import Indexer, open_db

# Module-level bindings kept for callers/tests that monkeypatch search.* directly.
CURRENT_DB_LINK = config.CURRENT_DB_LINK
COLLECTION_ALIAS = config.COLLECTION_ALIAS
EMBED_URL = config.EMBED_URL
EVIDENCE_CHAR_BUDGET = config.EVIDENCE_CHAR_BUDGET
MIN_RERANK_SCORE = config.MIN_RERANK_SCORE
QDRANT_URL = config.QDRANT_URL
RERANK_URL = config.RERANK_URL
RERANK_MODEL = config.RERANK_MODEL
RETRIEVAL_INSTRUCTION = config.RETRIEVAL_INSTRUCTION
ROOTS = config.ROOTS
VECTOR_SIZE = config.VECTOR_SIZE


def _fts_query(query: str) -> str:
    explicit = [term.strip() for term in re.findall(r"`([^`]{2,240})`", query)]
    token_source = " ".join(explicit) if explicit else query
    tokens = re.findall(r"[A-Za-z0-9_./:-]+", token_source)
    return " OR ".join(f'"{token.replace(chr(34), chr(34) * 2)}"' for token in tokens[:32])


def _explicit_terms(query: str) -> list[str]:
    terms = [term.strip() for term in re.findall(r"`([^`]{2,240})`", query)]
    return list(dict.fromkeys(terms))[:8]


def _requested_terms(query: str) -> list[str]:
    explicit = _explicit_terms(query)
    if explicit:
        return explicit
    code_like = [
        token
        for token in re.findall(r"[A-Za-z_][A-Za-z0-9_./:-]{4,}", query)
        if "_" in token or "/" in token or re.search(r"[a-z][A-Z]", token)
    ]
    return list(dict.fromkeys(code_like))[:8]


class SearchEngine:
    def __init__(
        self,
        *,
        qdrant: QdrantClient | None = None,
        http: httpx.Client | None = None,
        pool_size: int = 4,
    ) -> None:
        self._owns_qdrant = qdrant is None
        self._owns_http = http is None
        self.qdrant = qdrant if qdrant is not None else QdrantClient(url=QDRANT_URL, timeout=30)
        self.http = http if http is not None else httpx.Client(timeout=httpx.Timeout(60, connect=5))
        self.refresh_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="stale-refresh"
        )
        self.refresh_lock = Lock()
        self.refreshes: dict[str, Future] = {}
        self._pool_size = max(1, pool_size)
        self._pool_sem = BoundedSemaphore(self._pool_size)
        self.db_pool: LifoQueue[tuple[Path, sqlite3.Connection]] = LifoQueue(maxsize=self._pool_size)

    def close(self) -> None:
        self.refresh_executor.shutdown(wait=False, cancel_futures=True)
        if hasattr(self, "db_pool"):
            while True:
                try:
                    _, conn = self.db_pool.get_nowait()
                except Empty:
                    break
                try:
                    conn.close()
                except Exception:
                    pass
        if getattr(self, "_owns_http", True) and hasattr(self, "http"):
            self.http.close()
        if getattr(self, "_owns_qdrant", True) and hasattr(self, "qdrant"):
            self.qdrant.close()

    def _active_db_link(self) -> Path:
        return CURRENT_DB_LINK

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        """Borrow a live-generation read connection without deadlocking on cold start or errors."""
        link = self._active_db_link()
        if not link.exists():
            raise RuntimeError("repository index has not been built")
        if not hasattr(self, "_pool_sem"):
            conn = open_db(link.resolve())
            try:
                yield conn
            finally:
                conn.close()
            return

        acquired = self._pool_sem.acquire(timeout=30)
        if not acquired:
            raise TimeoutError("timed out waiting for SQLite read connection")
        pooled_path: Path | None = None
        conn: sqlite3.Connection | None = None
        try:
            current = link.resolve(strict=True)
            try:
                pooled_path, conn = self.db_pool.get_nowait()
            except Empty:
                pooled_path, conn = current, open_db(current, check_same_thread=False)
            if pooled_path != current:
                try:
                    conn.close()
                except Exception:
                    pass
                conn = None
                pooled_path = current
                conn = open_db(current, check_same_thread=False)
            yield conn
        finally:
            if conn is not None:
                returned = False
                try:
                    latest = link.resolve(strict=True)
                    if pooled_path != latest:
                        conn.close()
                        conn = open_db(latest, check_same_thread=False)
                        pooled_path = latest
                    self.db_pool.put_nowait((pooled_path, conn))
                    returned = True
                except Exception:
                    try:
                        conn.close()
                    except Exception:
                        pass
                if not returned:
                    pass
            self._pool_sem.release()

    def _embed_query(self, query: str) -> list[float]:
        expected_dim = config.VECTOR_SIZE
        text = f"Instruct: {RETRIEVAL_INSTRUCTION}\nQuery:{query}"
        response = self.http.post(
            f"{config.EMBED_URL}/embed",
            json={"inputs": text, "normalize": True, "truncate": True},
        )
        response.raise_for_status()
        vector = response.json()
        if len(vector) == 1 and isinstance(vector[0], list):
            vector = vector[0]
        if len(vector) != expected_dim:
            raise RuntimeError(f"expected {expected_dim} dimensions, got {len(vector)}")
        return vector

    @staticmethod
    def _row_to_result(row: sqlite3.Row, score: float, source: str) -> dict:
        return {
            "chunk_id": row["chunk_id"],
            "repo": row["repo"],
            "path": row["path"],
            "line_start": row["line_start"],
            "line_end": row["line_end"],
            "symbol": row["symbol"],
            "language": row["language"],
            "revision": row["revision"],
            "dirty": bool(row["dirty"]),
            "content_sha256": row["content_sha256"],
            "content": row["content"],
            "indexed_at": row["indexed_at"],
            "score": score,
            "source": source,
            "citation": f"{row['repo']}/{row['path']}:{row['line_start']}-{row['line_end']}",
            "freshness": "indexed",
        }

    def _queue_refresh(self, full_path: Path) -> bool:
        source = locate_source(full_path)
        if source is None or not eligible_path(full_path, source.root):
            return False
        key = f"{source.repo}/{source.relative_path}"

        def refresh() -> None:
            indexer = Indexer(qdrant=self.qdrant if not self._owns_qdrant else None, http=self.http if not self._owns_http else None)
            try:
                indexer.update_source(source)
            finally:
                indexer.close()

        def finished(_: Future) -> None:
            with self.refresh_lock:
                self.refreshes.pop(key, None)

        with self.refresh_lock:
            existing = self.refreshes.get(key)
            if existing is not None and not existing.done():
                return True
            future = self.refresh_executor.submit(refresh)
            self.refreshes[key] = future
        future.add_done_callback(finished)
        return True

    @staticmethod
    def _filter_sql(
        repo: str | None,
        path_prefix: str | None,
        language: str | None,
        *,
        alias: str = "",
    ) -> tuple[str, list[object]]:
        prefix = f"{alias}." if alias else ""
        clauses: list[str] = []
        params: list[object] = []
        if repo:
            clauses.append(f"{prefix}repo=?")
            params.append(repo)
        if path_prefix:
            clauses.append(f"{prefix}path LIKE ? ESCAPE '\\'")
            params.append(f"{_like_escape(path_prefix)}%")
        if language:
            clauses.append(f"{prefix}language=?")
            params.append(language)
        if not clauses:
            return "", []
        return " AND " + " AND ".join(clauses), params

    def _lexical(
        self,
        conn: sqlite3.Connection,
        query: str,
        repo: str | None,
        path_prefix: str | None = None,
        language: str | None = None,
    ) -> list[dict]:
        expression = _fts_query(query)
        if not expression:
            return []
        filter_sql, filter_params = self._filter_sql(repo, path_prefix, language, alias="c")
        sql = f"""
            SELECT c.*, bm25(chunks_fts) AS rank
            FROM chunks_fts
            JOIN chunks c ON c.chunk_id=chunks_fts.chunk_id
            WHERE chunks_fts MATCH ?{filter_sql}
            ORDER BY rank LIMIT 40
        """
        params: list[object] = [expression, *filter_params]
        try:
            rows = conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return []
        return [self._row_to_result(row, -float(row["rank"]), "lexical") for row in rows]

    def _semantic(
        self,
        conn: sqlite3.Connection,
        query: str,
        repo: str | None,
        path_prefix: str | None = None,
        language: str | None = None,
    ) -> list[dict]:
        must: list[models.FieldCondition] = []
        if repo:
            must.append(models.FieldCondition(key="repo", match=models.MatchValue(value=repo)))
        if language:
            must.append(models.FieldCondition(key="language", match=models.MatchValue(value=language)))
        query_filter = models.Filter(must=must) if must else None
        fetch_limit = 120 if path_prefix else 40
        points = self.qdrant.query_points(
            collection_name=self._collection(conn),
            query=self._embed_query(query),
            query_filter=query_filter,
            limit=fetch_limit,
            search_params=models.SearchParams(hnsw_ef=128, exact=False),
            with_payload=False,
        ).points
        if not points:
            return []
        ids = [str(point.id) for point in points]
        placeholders = ",".join("?" for _ in ids)
        rows = {
            row["chunk_id"]: row
            for row in conn.execute(
                f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})", ids
            )
        }
        out: list[dict] = []
        for point in points:
            row = rows.get(str(point.id))
            if row is None:
                continue
            if path_prefix and not row["path"].startswith(path_prefix):
                continue
            if language and row["language"] != language:
                continue
            out.append(self._row_to_result(row, float(point.score), "semantic"))
            if len(out) >= 40:
                break
        return out

    @staticmethod
    def _metadata(conn: sqlite3.Connection) -> dict[str, str]:
        return {row["key"]: row["value"] for row in conn.execute("SELECT key,value FROM metadata")}

    @classmethod
    def _collection(cls, conn: sqlite3.Connection) -> str:
        return cls._metadata(conn).get("collection", COLLECTION_ALIAS)

    def _symbol(
        self,
        conn: sqlite3.Connection,
        query: str,
        repo: str | None,
        path_prefix: str | None = None,
        language: str | None = None,
    ) -> list[dict]:
        terms = _requested_terms(query)
        if not terms:
            return []
        explicit_terms = set(_explicit_terms(query))
        filter_sql, filter_params = self._filter_sql(repo, path_prefix, language)
        results: dict[str, dict] = {}
        for term in terms:
            if term in explicit_terms:
                symbol_sql = (
                    f"SELECT *, 3 AS symbol_rank FROM chunks WHERE symbol=?{filter_sql} "
                    "ORDER BY path,line_start LIMIT 40"
                )
                exact_rows = list(conn.execute(symbol_sql, [term, *filter_params]))

                if len(exact_rows) < 40:
                    path_sql = (
                        f"SELECT *, 3 AS symbol_rank FROM chunks WHERE path=? AND symbol<>?{filter_sql} "
                        "ORDER BY path,line_start LIMIT ?"
                    )
                    exact_rows.extend(
                        conn.execute(path_sql, [term, term, *filter_params, 40 - len(exact_rows)])
                    )
                for row in sorted(
                    exact_rows, key=lambda item: (item["path"], item["line_start"])
                )[:40]:
                    result = self._row_to_result(row, 3.0, "symbol")
                    result["symbol_score"] = 3
                    results.setdefault(result["chunk_id"], result)
                continue

            esc = _like_escape(term)
            like = f"%{esc}%"
            sql = f"""
                SELECT *,
                    CASE
                        WHEN symbol=? OR path=? THEN 3
                        WHEN symbol LIKE ? ESCAPE '\\' OR path LIKE ? ESCAPE '\\' THEN 2
                        ELSE 1
                    END AS symbol_rank
                FROM chunks
                WHERE (
                    symbol=? OR path=?
                    OR symbol LIKE ? ESCAPE '\\' OR path LIKE ? ESCAPE '\\'
                ){filter_sql}
                ORDER BY symbol_rank DESC, path, line_start LIMIT 40
            """
            params: list[object] = [term, term, like, like, term, term, like, like, *filter_params]
            for row in conn.execute(sql, params):
                result = self._row_to_result(row, float(row["symbol_rank"]), "symbol")
                result["symbol_score"] = int(row["symbol_rank"])
                results.setdefault(result["chunk_id"], result)
        return sorted(
            results.values(),
            key=lambda item: (-item["score"], item["path"], item["line_start"]),
        )[:40]

    @staticmethod
    def _rerank_excerpt(query: str, content: str) -> str:
        if len(content) <= 1_200:
            return content
        terms = sorted(
            {
                token.lower()
                for token in re.findall(r"[A-Za-z_][A-Za-z0-9_./:-]{3,}", query)
                if token.lower()
                not in {
                    "across",
                    "code",
                    "current",
                    "defined",
                    "documentation",
                    "evidence",
                    "exact",
                    "files",
                    "implementation",
                    "lines",
                    "path",
                    "repository",
                    "return",
                    "strongest",
                    "tests",
                    "where",
                    "which",
                }
            },
            key=lambda term: (-len(term), term),
        )
        lowered = content.lower()
        position = next(
            (lowered.find(term) for term in terms if lowered.find(term) >= 0),
            0,
        )
        start = max(0, position - 300)
        end = min(len(content), start + 1_200)
        start = max(0, end - 1_200)
        return content[start:end]

    @staticmethod
    def _rrf(*ranked_sources: list[dict]) -> list[dict]:
        combined: dict[str, dict] = {}
        for source_results in ranked_sources:
            for rank, result in enumerate(source_results, start=1):
                entry = combined.setdefault(result["chunk_id"], dict(result))
                entry["rrf_score"] = entry.get("rrf_score", 0.0) + 1.0 / (60 + rank)
                sources = set(entry.get("sources", []))
                sources.add(result["source"])
                entry["sources"] = sorted(sources)
        return sorted(combined.values(), key=lambda item: item["rrf_score"], reverse=True)

    def _rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        selected = candidates[:24]
        if not selected:
            return []
        batches = [
            (offset, selected[offset : offset + 8])
            for offset in range(0, len(selected), 8)
        ]

        def score_batch(item: tuple[int, list[dict]]) -> list[tuple[int, float]]:
            offset, batch = item
            response = self.http.post(
                f"{config.RERANK_URL}/v1/rerank",
                json={
                    "model": config.RERANK_MODEL,
                    "query": query,
                    "documents": [
                        self._rerank_excerpt(query, row["content"]) for row in batch
                    ],
                    "top_n": len(batch),
                },
            )
            response.raise_for_status()
            payload = response.json()
            results = payload.get("results") or payload.get("data") or []
            return [
                (
                    int(result["index"]) + offset,
                    float(result.get("relevance_score", result.get("score", 0.0))),
                )
                for result in results
            ]

        scored: list[tuple[int, float]] = []
        with ThreadPoolExecutor(
            max_workers=min(3, len(batches)), thread_name_prefix="rerank"
        ) as executor:
            for batch_scores in executor.map(score_batch, batches):
                scored.extend(batch_scores)
        scored.sort(key=lambda item: item[1], reverse=True)
        reranked = []
        for idx, score in scored:
            result = dict(selected[idx])
            result["rerank_score"] = score
            result["score"] = score
            reranked.append(result)
        reranked.sort(
            key=lambda item: (
                item.get("symbol_score", 0) >= 3,
                item["rerank_score"],
            ),
            reverse=True,
        )
        return reranked

    def search(
        self,
        query: str,
        repo: str | None = None,
        path_prefix: str | None = None,
        language: str | None = None,
        top_k: int = 12,
    ) -> dict:
        started = time.perf_counter()
        if not self._active_db_link().exists():
            raise RuntimeError("repository index has not been built")
        explicit = _explicit_terms(query)
        requested = _requested_terms(query)
        stage_started = time.perf_counter()
        with self._db() as conn:
            timings = {"open_db": (time.perf_counter() - stage_started) * 1000}
            stage_started = time.perf_counter()
            lexical = self._lexical(conn, query, repo, path_prefix, language)
            timings["lexical"] = (time.perf_counter() - stage_started) * 1000
            stage_started = time.perf_counter()
            semantic = self._semantic(conn, query, repo, path_prefix, language)
            timings["semantic"] = (time.perf_counter() - stage_started) * 1000
            stage_started = time.perf_counter()
            symbols = self._symbol(conn, query, repo, path_prefix, language)
            timings["symbol"] = (time.perf_counter() - stage_started) * 1000
            # Hard-abstain when explicitly backticked symbols/paths are missing, or when
            # implicit code-like terms miss both symbol definitions and lexical FTS5 matches.
            requested_terms_missing = (bool(explicit) and not symbols) or (
                bool(requested) and not explicit and not symbols and not lexical
            )
            candidates = self._rrf(symbols, lexical, semantic)
            if path_prefix:
                candidates = [item for item in candidates if item["path"].startswith(path_prefix)]
            if language:
                candidates = [item for item in candidates if item["language"] == language]
        stage_started = time.perf_counter()
        reranked = (
            self._rerank(query, candidates)
            if candidates and not requested_terms_missing
            else []
        )
        timings["rerank"] = (time.perf_counter() - stage_started) * 1000
        results = []
        used_chars = 0
        min_score = config.MIN_RERANK_SCORE
        char_budget = config.EVIDENCE_CHAR_BUDGET
        for result in reranked:
            if result["score"] < min_score and result.get("symbol_score", 0) < 3:
                continue
            if len(results) >= max(1, min(top_k, 20)):
                break
            if used_chars + len(result["content"]) > char_budget and results:
                break
            used_chars += len(result["content"])
            results.append(result)
        return {
            "query": query,
            "repo": repo,
            "results": results,
            "candidate_count": len(candidates),
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
            "evidence_characters": used_chars,
            "abstain": not results,
            "abstention_reason": (
                "The requested repository path or symbol was not found."
                if requested_terms_missing
                else "No repository evidence passed the reranker threshold."
                if not results
                else None
            ),
            "requested_terms": requested,
            "requested_terms_missing": requested_terms_missing,
            "stage_timings_ms": {name: round(elapsed, 2) for name, elapsed in timings.items()},
        }

    def read_chunk(self, chunk_id: str) -> dict:
        with self._db() as conn:
            row = conn.execute("SELECT * FROM chunks WHERE chunk_id=?", (chunk_id,)).fetchone()
        if row is None:
            raise KeyError(chunk_id)
        root = config.ROOTS.get(row["repo"])
        current = ""
        current_hash = ""
        stale = True
        full_path: Path | None = None
        if root is not None:
            resolved_root = root.resolve(strict=False)
            candidate = resolved_root / row["path"]
            if is_within_root(candidate, resolved_root) and eligible_path(candidate, resolved_root):
                full_path = candidate
                raw_text = read_text(
                    SourceFile(
                        repo=row["repo"],
                        root=resolved_root,
                        path=candidate,
                        relative_path=row["path"],
                        revision=row["revision"],
                        dirty=bool(row["dirty"]),
                    )
                )
                if raw_text is not None:
                    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
                    lines = normalized.splitlines(keepends=True)
                    current = "".join(lines[row["line_start"] - 1 : row["line_end"]]).rstrip()
                    current_hash = hashlib.sha256(current.encode("utf-8")).hexdigest()
                    stale = current_hash != row["content_sha256"]
                else:
                    current = ""
                    current_hash = ""
                    stale = True
        result = self._row_to_result(row, 1.0, "chunk")
        result["current_content"] = current
        result["current_content_sha256"] = current_hash
        result["freshness"] = "stale" if stale else "current"
        result["reindex_queued"] = self._queue_refresh(full_path) if (stale and full_path is not None) else False
        return result

    def verify_evidence(self, targets: list[dict], chunk_ids: list[str]) -> dict:
        with self._db() as conn:
            metadata = self._metadata(conn)
            target_exists: list[bool] = []
            for target in targets:
                sql = "SELECT 1 FROM chunks WHERE repo=? AND path=?"
                params: list[str] = [target["repo"], target["path"]]
                if target.get("symbol"):
                    sql += " AND symbol=?"
                    params.append(target["symbol"])
                sql += " LIMIT 1"
                target_exists.append(conn.execute(sql, params).fetchone() is not None)

            unique_ids = list(dict.fromkeys(chunk_ids))
            found_ids: set[str] = set()
            for start in range(0, len(unique_ids), 500):
                batch = unique_ids[start : start + 500]
                if not batch:
                    continue
                placeholders = ",".join("?" for _ in batch)
                found_ids.update(
                    row[0]
                    for row in conn.execute(
                        f"SELECT chunk_id FROM chunks WHERE chunk_id IN ({placeholders})",
                        batch,
                    )
                )
        return {
            "generation": metadata.get("generation"),
            "target_exists": target_exists,
            "chunk_exists": {chunk_id: chunk_id in found_ids for chunk_id in unique_ids},
        }

    def find_symbol(self, symbol: str, repo: str | None, top_k: int) -> dict:
        with self._db() as conn:
            esc = _like_escape(symbol)
            sql = "SELECT * FROM chunks WHERE (symbol=? OR symbol LIKE ? ESCAPE '\\')"
            params: list[object] = [symbol, f"%{esc}%"]
            if repo:
                sql += " AND repo=?"
                params.append(repo)
            sql += " ORDER BY CASE WHEN symbol=? THEN 0 ELSE 1 END, path LIMIT ?"
            params.extend([symbol, max(1, min(top_k, 50))])
            rows = conn.execute(sql, params).fetchall()
        return {
            "symbol": symbol,
            "results": [self._row_to_result(row, 1.0, "symbol") for row in rows],
        }

    def impact(
        self,
        target: str,
        repo: str | None = None,
        max_depth: int = 2,
        top_k: int = 50,
    ) -> dict:
        if not self._active_db_link().exists():
            raise RuntimeError("repository index has not been built")
        with self._db() as conn:
            return graph_impact(conn, target, repo, max_depth, top_k)

    def status(self) -> dict:
        link = self._active_db_link()
        if not link.exists():
            return {"generation": None, "status": "missing", "consistent": False}
        with self._db() as conn:
            metadata = self._metadata(conn)
            collection = metadata.get("collection", COLLECTION_ALIAS)
            sqlite_chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
            sqlite_files = conn.execute("SELECT count(*) FROM files").fetchone()[0]
            latest_indexed_at = conn.execute("SELECT max(indexed_at) FROM files").fetchone()[0]
            table_names = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('code_symbols','code_references')"
                )
            }
            graph_symbols = (
                conn.execute("SELECT count(*) FROM code_symbols").fetchone()[0]
                if "code_symbols" in table_names
                else 0
            )
            graph_references = (
                conn.execute("SELECT count(*) FROM code_references").fetchone()[0]
                if "code_references" in table_names
                else 0
            )
        try:
            qdrant_chunks = self.qdrant.count(collection_name=collection, exact=True).count
            qdrant_error = None
        except Exception as exc:
            qdrant_chunks = None
            qdrant_error = f"{type(exc).__name__}: {exc}"
        consistent = qdrant_chunks is not None and qdrant_chunks == sqlite_chunks
        roots = (
            json.loads(metadata["roots_json"])
            if metadata.get("roots_json")
            else {name: str(p) for name, p in config.ROOTS.items()}
        )
        return {
            "generation": metadata.get("generation"),
            "collection": collection,
            "schema_version": metadata.get("schema_version", "legacy"),
            "sqlite": str(link.resolve()),
            "sqlite_chunks": sqlite_chunks,
            "qdrant_chunks": qdrant_chunks,
            "chunk_delta": None if qdrant_chunks is None else qdrant_chunks - sqlite_chunks,
            "sqlite_files": sqlite_files,
            "graph_symbols": graph_symbols,
            "graph_references": graph_references,
            "latest_indexed_at": latest_indexed_at,
            "roots": roots,
            "consistent": consistent,
            "status": "consistent" if consistent else "mismatch",
            "qdrant_error": qdrant_error,
        }
