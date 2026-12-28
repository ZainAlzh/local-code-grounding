from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator

import httpx
from qdrant_client import QdrantClient, models

from . import config
from .chunking import (
    Chunk,
    SourceFile,
    chunk_source,
    discover_files,
    eligible_path,
    locate_source,
    tokenizer,
)
from .graph import ensure_graph_schema, replace_file_graph

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

# Module-level path bindings kept for callers/tests that monkeypatch indexer.* directly.
INDEX_DIR = config.INDEX_DIR
CURRENT_DB_LINK = config.CURRENT_DB_LINK
MANIFEST_PATH = config.MANIFEST_PATH
ACTIVATION_HISTORY_PATH = config.ACTIVATION_HISTORY_PATH
COLLECTION_ALIAS = config.COLLECTION_ALIAS
INDEX_SCHEMA_VERSION = config.INDEX_SCHEMA_VERSION
EMBED_BATCH_TOKEN_BUDGET = config.EMBED_BATCH_TOKEN_BUDGET
EMBED_URLS = config.EMBED_URLS
INTERACTIVE_EMBED_YIELD_MS = config.INTERACTIVE_EMBED_YIELD_MS
QDRANT_URL = config.QDRANT_URL
ROOTS = config.ROOTS
VECTOR_SIZE = config.VECTOR_SIZE


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def open_db(
    path: Path, writable: bool = False, *, check_same_thread: bool = True
) -> sqlite3.Connection:
    if not writable:
        uri = f"{path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(
            uri, uri=True, timeout=30, check_same_thread=check_same_thread
        )
    else:
        conn = sqlite3.connect(path, timeout=60, check_same_thread=check_same_thread)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute(f"PRAGMA mmap_size={config.SQLITE_MMAP_BYTES}")
    conn.execute(f"PRAGMA cache_size=-{config.SQLITE_CACHE_KB}")
    if writable:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    else:
        conn.execute("PRAGMA query_only=ON")
    return conn


def initialize_db(path: Path, generation: str, collection: str) -> sqlite3.Connection:
    conn = open_db(path, writable=True)
    conn.executescript(
        """
        CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE chunks (
            chunk_id TEXT PRIMARY KEY,
            repo TEXT NOT NULL,
            path TEXT NOT NULL,
            line_start INTEGER NOT NULL,
            line_end INTEGER NOT NULL,
            symbol TEXT NOT NULL,
            language TEXT NOT NULL,
            revision TEXT NOT NULL,
            dirty INTEGER NOT NULL,
            content_sha256 TEXT NOT NULL,
            content TEXT NOT NULL,
            indexed_at TEXT NOT NULL
        );
        CREATE INDEX chunks_repo_path ON chunks(repo, path);
        CREATE INDEX chunks_symbol ON chunks(symbol);
        CREATE INDEX chunks_language ON chunks(language);
        CREATE VIRTUAL TABLE chunks_fts USING fts5(
            chunk_id UNINDEXED,
            path,
            symbol,
            content,
            tokenize="unicode61 tokenchars '_./-'"
        );
        CREATE TABLE files (
            repo TEXT NOT NULL,
            path TEXT NOT NULL,
            size INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL,
            file_sha256 TEXT NOT NULL,
            indexed_at TEXT NOT NULL,
            PRIMARY KEY(repo, path)
        );
        """
    )
    ensure_graph_schema(conn)
    conn.execute("INSERT INTO metadata(key,value) VALUES('generation',?)", (generation,))
    conn.execute("INSERT INTO metadata(key,value) VALUES('created_at',?)", (utc_now(),))
    conn.execute("INSERT INTO metadata(key,value) VALUES('collection',?)", (collection,))
    conn.execute(
        "INSERT INTO metadata(key,value) VALUES('schema_version',?)",
        (INDEX_SCHEMA_VERSION,),
    )
    conn.execute(
        "INSERT INTO metadata(key,value) VALUES('roots_json',?)",
        (json.dumps({name: str(p) for name, p in config.ROOTS.items()}, sort_keys=True),),
    )
    conn.commit()
    return conn


def _unlink_sqlite_files(db_path: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(f"{db_path}{suffix}")
        candidate.unlink(missing_ok=True)


class Indexer:
    def __init__(
        self,
        interactive_yield_ms: int = INTERACTIVE_EMBED_YIELD_MS,
        *,
        qdrant: QdrantClient | None = None,
        http: httpx.Client | None = None,
    ) -> None:
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        self._owns_qdrant = qdrant is None
        self._owns_http = http is None
        self.qdrant = qdrant if qdrant is not None else QdrantClient(url=QDRANT_URL, timeout=120)
        self.http = http if http is not None else httpx.Client(timeout=httpx.Timeout(180, connect=10))
        self.interactive_yield_ms = max(0, interactive_yield_ms)

    def close(self) -> None:
        if self._owns_http:
            self.http.close()
        if self._owns_qdrant:
            self.qdrant.close()

    @contextmanager
    def _writer_lock(self) -> Iterator[None]:
        """Serialize cross-process index writes (watcher, API refresh, activation)."""
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        lock_path = INDEX_DIR / ".writer.lock"
        with lock_path.open("a+", encoding="utf-8") as lock_file:
            if fcntl is not None:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _embed(self, texts: list[str], embed_url: str) -> list[list[float]]:
        expected_dim = config.VECTOR_SIZE
        for attempt in range(4):
            try:
                response = self.http.post(
                    f"{embed_url}/embed",
                    json={"inputs": texts, "normalize": True, "truncate": True},
                )
                response.raise_for_status()
                vectors = response.json()
                if len(vectors) != len(texts):
                    raise RuntimeError("embedding response count mismatch")
                if vectors and len(vectors[0]) != expected_dim:
                    raise RuntimeError(f"expected {expected_dim} dimensions, got {len(vectors[0])}")
                return vectors
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
        raise RuntimeError("unreachable")

    @staticmethod
    def _insert_chunks(conn: sqlite3.Connection, chunks: Iterable[Chunk], indexed_at: str) -> None:
        for chunk in chunks:
            conn.execute(
                """
                INSERT OR REPLACE INTO chunks VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    chunk.chunk_id,
                    chunk.repo,
                    chunk.path,
                    chunk.line_start,
                    chunk.line_end,
                    chunk.symbol,
                    chunk.language,
                    chunk.revision,
                    int(chunk.dirty),
                    chunk.content_sha256,
                    chunk.content,
                    indexed_at,
                ),
            )
            conn.execute("DELETE FROM chunks_fts WHERE chunk_id=?", (chunk.chunk_id,))
            conn.execute(
                "INSERT INTO chunks_fts(chunk_id,path,symbol,content) VALUES(?,?,?,?)",
                (chunk.chunk_id, chunk.path, chunk.symbol, chunk.content),
            )

    def _upsert_chunks(
        self, collection: str, chunks: list[Chunk], *, interactive: bool = False
    ) -> None:
        batches: list[list[Chunk]] = []
        batch: list[Chunk] = []
        batch_tokens = 0
        budget = config.EMBED_BATCH_TOKEN_BUDGET

        def flush() -> None:
            nonlocal batch, batch_tokens
            if not batch:
                return
            batches.append(batch)
            batch = []
            batch_tokens = 0

        for chunk in chunks:
            token_count = len(tokenizer().encode(chunk.content, add_special_tokens=False))
            if batch and (len(batch) >= 32 or batch_tokens + token_count > budget):
                flush()
            batch.append(chunk)
            batch_tokens += token_count
        flush()

        urls = config.EMBED_URLS or (config.EMBED_URL,)

        def embed_batch(item: tuple[int, list[Chunk]]) -> list[list[float]]:
            index, items = item
            embed_url = urls[index % len(urls)]
            return self._embed([chunk.content for chunk in items], embed_url)

        indexed_batches = list(enumerate(batches))
        if interactive or len(urls) == 1:
            vectors_by_batch = map(embed_batch, indexed_batches)
            executor = None
        else:
            executor = ThreadPoolExecutor(
                max_workers=len(urls), thread_name_prefix="embedding"
            )
            vectors_by_batch = executor.map(embed_batch, indexed_batches)
        try:
            for current_batch, vectors in zip(batches, vectors_by_batch, strict=True):
                points = [
                    models.PointStruct(id=chunk.chunk_id, vector=vector, payload=chunk.payload())
                    for chunk, vector in zip(current_batch, vectors, strict=True)
                ]
                self.qdrant.upsert(collection_name=collection, points=points, wait=True)
                if interactive and self.interactive_yield_ms and len(batches) > 1:
                    time.sleep(self.interactive_yield_ms / 1000)
        finally:
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)

    @staticmethod
    def _file_record(source: SourceFile) -> tuple[int, int, str]:
        stat = source.path.stat()
        digest = hashlib.sha256(source.path.read_bytes()).hexdigest()
        return stat.st_size, stat.st_mtime_ns, digest

    def build(self, generation: str | None = None) -> dict:
        if generation is None:
            generation = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        db_path, collection = self._paths_for_generation(generation)
        if db_path.exists():
            raise RuntimeError(f"generation already exists: {db_path}")
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        conn = initialize_db(db_path, generation, collection)
        collection_created = False
        try:
            self.qdrant.create_collection(
                collection_name=collection,
                vectors_config=models.VectorParams(
                    size=config.VECTOR_SIZE, distance=models.Distance.COSINE, on_disk=True
                ),
                hnsw_config=models.HnswConfigDiff(m=24, ef_construct=128),
                optimizers_config=models.OptimizersConfigDiff(memmap_threshold=20_000),
                on_disk_payload=True,
            )
            collection_created = True
            for field in ("repo", "path", "language", "symbol"):
                self.qdrant.create_payload_index(
                    collection_name=collection,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                    wait=True,
                )
        except Exception as exc:
            conn.close()
            if collection_created:
                try:
                    self.qdrant.delete_collection(collection_name=collection)
                except Exception:
                    pass
            self._write_json(
                self._generation_manifest_path(generation),
                {
                    "generation": generation,
                    "collection": collection,
                    "sqlite": str(db_path),
                    "schema_version": INDEX_SCHEMA_VERSION,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "failed_at": utc_now(),
                },
            )
            raise

        file_count = chunk_count = 0
        pending_chunks: list[Chunk] = []
        started = time.monotonic()
        try:
            with ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="index-upload"
            ) as upload_executor:
                upload_future = None
                upload_size = 0
                for source in discover_files():
                    try:
                        size, mtime_ns, file_digest = self._file_record(source)
                    except OSError:
                        # Skip files that vanish mid-build rather than aborting the whole generation.
                        continue
                    chunks = chunk_source(source)
                    indexed_at = utc_now()
                    if chunks:
                        self._insert_chunks(conn, chunks, indexed_at)
                        replace_file_graph(conn, source, indexed_at)
                        pending_chunks.extend(chunks)
                        if len(pending_chunks) >= 256:
                            if upload_future is not None:
                                upload_future.result()
                                chunk_count += upload_size
                            upload_batch = pending_chunks
                            pending_chunks = []
                            upload_size = len(upload_batch)
                            upload_future = upload_executor.submit(
                                self._upsert_chunks, collection, upload_batch
                            )
                    conn.execute(
                        "INSERT OR REPLACE INTO files VALUES(?,?,?,?,?,?)",
                        (
                            source.repo,
                            source.relative_path,
                            size,
                            mtime_ns,
                            file_digest,
                            indexed_at,
                        ),
                    )
                    file_count += 1
                    if file_count % 100 == 0:
                        conn.commit()
                        print(
                            json.dumps(
                                {
                                    "event": "index_progress",
                                    "generation": generation,
                                    "files": file_count,
                                    "chunks": chunk_count + upload_size + len(pending_chunks),
                                    "elapsed_seconds": round(time.monotonic() - started, 1),
                                }
                            ),
                            flush=True,
                        )
                if upload_future is not None:
                    upload_future.result()
                    chunk_count += upload_size
                if pending_chunks:
                    self._upsert_chunks(collection, pending_chunks)
                    chunk_count += len(pending_chunks)
                    pending_chunks.clear()
            conn.commit()
            qdrant_count = self.qdrant.count(collection_name=collection, exact=True).count
            sqlite_count = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
            if qdrant_count != sqlite_count or sqlite_count != chunk_count:
                raise RuntimeError(
                    f"index count mismatch qdrant={qdrant_count} sqlite={sqlite_count} expected={chunk_count}"
                )
            manifest = {
                "generation": generation,
                "collection": collection,
                "sqlite": str(db_path),
                "files": file_count,
                "chunks": chunk_count,
                "created_at": utc_now(),
                "elapsed_seconds": round(time.monotonic() - started, 2),
                "roots": {name: str(p) for name, p in config.ROOTS.items()},
                "schema_version": INDEX_SCHEMA_VERSION,
                "status": "staged",
            }
            self._write_json(self._generation_manifest_path(generation), manifest)
            return manifest
        except Exception as exc:
            conn.close()
            if collection_created:
                try:
                    self.qdrant.delete_collection(collection_name=collection)
                except Exception:
                    pass
            self._write_json(
                self._generation_manifest_path(generation),
                {
                    "generation": generation,
                    "collection": collection,
                    "sqlite": str(db_path),
                    "schema_version": INDEX_SCHEMA_VERSION,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "failed_at": utc_now(),
                },
            )
            raise
        finally:
            try:
                conn.close()
            except Exception:
                pass

    @staticmethod
    def _generation_manifest_path(generation: str) -> Path:
        return INDEX_DIR / f"manifest-{generation}.json"

    @staticmethod
    def _write_json(path: Path, payload: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    @staticmethod
    def _metadata(conn: sqlite3.Connection) -> dict[str, str]:
        return {row["key"]: row["value"] for row in conn.execute("SELECT key,value FROM metadata")}

    @staticmethod
    def _paths_for_generation(generation: str) -> tuple[Path, str]:
        if not re.fullmatch(r"\d{8}T\d{6}Z", generation):
            raise ValueError(f"invalid generation: {generation!r}")
        return (
            INDEX_DIR / f"index-{generation}.sqlite3",
            f"local_code_chunks_{generation.lower()}",
        )

    def validate_generation(self, generation: str) -> dict:
        db_path, expected_collection = self._paths_for_generation(generation)
        if not db_path.is_file():
            raise FileNotFoundError(db_path)
        conn = open_db(db_path)
        try:
            metadata = self._metadata(conn)
            collection = metadata.get("collection")
            if metadata.get("generation") != generation:
                raise RuntimeError("SQLite generation metadata does not match requested generation")
            if collection != expected_collection:
                raise RuntimeError(
                    f"SQLite collection metadata mismatch: {collection!r} != {expected_collection!r}"
                )
            if metadata.get("schema_version") != INDEX_SCHEMA_VERSION:
                raise RuntimeError(
                    f"unsupported schema version: {metadata.get('schema_version')!r}"
                )
            sqlite_chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
            sqlite_files = conn.execute("SELECT count(*) FROM files").fetchone()[0]
            graph_symbols = conn.execute("SELECT count(*) FROM code_symbols").fetchone()[0]
            graph_references = conn.execute("SELECT count(*) FROM code_references").fetchone()[0]
        finally:
            conn.close()
        qdrant_chunks = self.qdrant.count(collection_name=collection, exact=True).count
        consistent = sqlite_chunks == qdrant_chunks
        result = {
            "generation": generation,
            "collection": collection,
            "schema_version": metadata["schema_version"],
            "roots": json.loads(metadata["roots_json"]),
            "sqlite": str(db_path),
            "sqlite_files": sqlite_files,
            "sqlite_chunks": sqlite_chunks,
            "qdrant_chunks": qdrant_chunks,
            "chunk_delta": qdrant_chunks - sqlite_chunks,
            "graph_symbols": graph_symbols,
            "graph_references": graph_references,
            "consistent": consistent,
            "status": "validated" if consistent else "mismatch",
        }
        self._write_json(self._generation_manifest_path(generation), result)
        if not consistent:
            raise RuntimeError(
                f"generation mismatch qdrant={qdrant_chunks} sqlite={sqlite_chunks}"
            )
        return result

    def _activate_generation_locked(self, generation: str, *, rollback: bool = False) -> dict:
        validated = self.validate_generation(generation)
        db_path = Path(validated["sqlite"])
        temporary_link = INDEX_DIR / f".current.sqlite3.{os.getpid()}.new"
        temporary_link.unlink(missing_ok=True)
        temporary_link.symlink_to(db_path.name)
        os.replace(temporary_link, CURRENT_DB_LINK)

        alias_warning = None
        try:
            aliases = {item.alias_name for item in self.qdrant.get_aliases().aliases}
            operations = []
            if COLLECTION_ALIAS in aliases:
                operations.append(
                    models.DeleteAliasOperation(
                        delete_alias=models.DeleteAlias(alias_name=COLLECTION_ALIAS)
                    )
                )
            operations.append(
                models.CreateAliasOperation(
                    create_alias=models.CreateAlias(
                        collection_name=validated["collection"], alias_name=COLLECTION_ALIAS
                    )
                )
            )
            self.qdrant.update_collection_aliases(change_aliases_operations=operations)
        except Exception as exc:
            alias_warning = f"{type(exc).__name__}: {exc}"

        try:
            history = json.loads(ACTIVATION_HISTORY_PATH.read_text(encoding="utf-8")).get("generations", [])
        except (OSError, ValueError):
            history = []
        history = [item for item in history if item != generation] + [generation]
        activated_at = utc_now()
        activated = {
            **validated,
            "status": "active",
            "activated_at": activated_at,
            "activation": "rollback" if rollback else "activate",
            "alias_warning": alias_warning,
            "manifest_role": "activation_snapshot",
            "snapshot_at": activated_at,
            "counts_are_live": False,
            "live_status_endpoint": "/v1/status",
        }
        self._write_json(MANIFEST_PATH, activated)
        self._write_json(
            ACTIVATION_HISTORY_PATH,
            {"generations": history[-2:], "updated_at": utc_now()},
        )

        retention = {"kept": history[-2:], "removed": [], "warnings": []}
        for old_generation in history[:-2]:
            old_db, old_collection = self._paths_for_generation(old_generation)
            try:
                self.qdrant.delete_collection(collection_name=old_collection)
                _unlink_sqlite_files(old_db)
                self._generation_manifest_path(old_generation).unlink(missing_ok=True)
                retention["removed"].append(old_generation)
            except Exception as exc:
                retention["warnings"].append(f"{old_generation}: {type(exc).__name__}: {exc}")
        activated["retention"] = retention
        self._write_json(MANIFEST_PATH, activated)
        return activated

    def activate_generation(self, generation: str, *, rollback: bool = False) -> dict:
        with self._writer_lock():
            return self._activate_generation_locked(generation, rollback=rollback)

    def rollback_generation(self, generation: str) -> dict:
        with self._writer_lock():
            try:
                retained = json.loads(ACTIVATION_HISTORY_PATH.read_text(encoding="utf-8")).get("generations", [])
            except (OSError, ValueError):
                retained = []
            if generation not in retained:
                raise RuntimeError(
                    f"rollback target {generation!r} is not one of the retained active generations: {retained}"
                )
            return self._activate_generation_locked(generation, rollback=True)

    def _delete_file_locked(self, repo: str, relative_path: str) -> dict:
        """Delete a file's chunks, FTS, graph rows, and Qdrant points (even if its root was removed)."""
        if not CURRENT_DB_LINK.exists():
            return {"status": "skipped", "reason": "no active generation"}
        conn = open_db(CURRENT_DB_LINK.resolve(), writable=True)
        try:
            metadata = self._metadata(conn)
            collection = metadata.get("collection", COLLECTION_ALIAS)
            old_ids = [
                row[0]
                for row in conn.execute(
                    "SELECT chunk_id FROM chunks WHERE repo=? AND path=?",
                    (repo, relative_path),
                )
            ]
            conn.execute(
                "DELETE FROM chunks_fts WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE repo=? AND path=?)",
                (repo, relative_path),
            )
            conn.execute("DELETE FROM chunks WHERE repo=? AND path=?", (repo, relative_path))
            conn.execute("DELETE FROM files WHERE repo=? AND path=?", (repo, relative_path))
            conn.execute("DELETE FROM code_references WHERE repo=? AND path=?", (repo, relative_path))
            conn.execute("DELETE FROM code_symbols WHERE repo=? AND path=?", (repo, relative_path))
            conn.commit()
            if old_ids:
                self.qdrant.delete(
                    collection_name=collection,
                    points_selector=models.PointIdsList(points=sorted(old_ids)),
                    wait=True,
                )
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        return {"status": "deleted", "repo": repo, "path": relative_path, "chunks": 0}

    def update_source(self, source: SourceFile) -> dict:
        with self._writer_lock():
            if not CURRENT_DB_LINK.exists():
                return {"status": "skipped", "reason": "no active generation"}
            conn = open_db(CURRENT_DB_LINK.resolve(), writable=True)
            new_ids: set[str] = set()
            old_ids: set[str] = set()
            collection = COLLECTION_ALIAS
            try:
                metadata = self._metadata(conn)
                collection = metadata.get("collection", COLLECTION_ALIAS)
                old_ids = {
                    row[0]
                    for row in conn.execute(
                        "SELECT chunk_id FROM chunks WHERE repo=? AND path=?",
                        (source.repo, source.relative_path),
                    )
                }
                chunks = (
                    chunk_source(source)
                    if source.path.exists() and eligible_path(source.path, source.root)
                    else []
                )
                new_ids = {chunk.chunk_id for chunk in chunks}
                if chunks:
                    # Upload first so an embedding failure leaves active SQLite untouched.
                    self._upsert_chunks(collection, chunks, interactive=True)

                ensure_graph_schema(conn)
                conn.execute(
                    "DELETE FROM chunks_fts WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE repo=? AND path=?)",
                    (source.repo, source.relative_path),
                )
                conn.execute(
                    "DELETE FROM chunks WHERE repo=? AND path=?", (source.repo, source.relative_path)
                )
                conn.execute(
                    "DELETE FROM files WHERE repo=? AND path=?",
                    (source.repo, source.relative_path),
                )
                indexed_at = utc_now()
                if chunks:
                    graph_symbols, graph_references = replace_file_graph(conn, source, indexed_at)
                    self._insert_chunks(conn, chunks, indexed_at)
                    size, mtime_ns, file_digest = self._file_record(source)
                    conn.execute(
                        "INSERT OR REPLACE INTO files VALUES(?,?,?,?,?,?)",
                        (source.repo, source.relative_path, size, mtime_ns, file_digest, indexed_at),
                    )
                else:
                    conn.execute(
                        "DELETE FROM code_references WHERE repo=? AND path=?",
                        (source.repo, source.relative_path),
                    )
                    conn.execute(
                        "DELETE FROM code_symbols WHERE repo=? AND path=?",
                        (source.repo, source.relative_path),
                    )
                    graph_symbols, graph_references = 0, 0
                conn.commit()

                stale_ids = sorted(old_ids - new_ids)
                if stale_ids:
                    self.qdrant.delete(
                        collection_name=collection,
                        points_selector=models.PointIdsList(points=stale_ids),
                        wait=True,
                    )
            except Exception:
                conn.rollback()
                rollback_ids = sorted(new_ids - old_ids)
                if rollback_ids:
                    try:
                        self.qdrant.delete(
                            collection_name=collection,
                            points_selector=models.PointIdsList(points=rollback_ids),
                            wait=True,
                        )
                    except Exception:
                        pass
                raise
            finally:
                conn.close()
            return {
                "status": "updated",
                "repo": source.repo,
                "path": source.relative_path,
                "chunks": len(chunks),
                "graph_symbols": graph_symbols,
                "graph_references": graph_references,
                "indexed_at": indexed_at,
            }

    def remove_path(self, path: Path) -> dict:
        source = locate_source(path)
        if source is None:
            return {"status": "skipped", "reason": "outside configured roots"}
        return self.update_source(source)

    def reconcile_vector_ids(self) -> dict:
        """Remove crash-orphaned vectors using active SQLite IDs as authority."""
        with self._writer_lock():
            if not CURRENT_DB_LINK.exists():
                return {"status": "skipped", "reason": "no active generation"}
            conn = open_db(CURRENT_DB_LINK.resolve())
            try:
                metadata = self._metadata(conn)
                collection = metadata.get("collection", COLLECTION_ALIAS)
                sqlite_ids = {row[0] for row in conn.execute("SELECT chunk_id FROM chunks")}
            finally:
                conn.close()
            qdrant_count = self.qdrant.count(collection_name=collection, exact=True).count
            if qdrant_count == len(sqlite_ids):
                return {
                    "status": "consistent",
                    "collection": collection,
                    "sqlite_ids": len(sqlite_ids),
                    "qdrant_ids": qdrant_count,
                    "orphans_deleted": 0,
                    "missing_ids": 0,
                }

            qdrant_ids: set[str] = set()
            offset = None
            while True:
                points, offset = self.qdrant.scroll(
                    collection_name=collection,
                    limit=1_000,
                    offset=offset,
                    with_payload=False,
                    with_vectors=False,
                )
                qdrant_ids.update(str(point.id) for point in points)
                if offset is None:
                    break
            missing_ids = sorted(sqlite_ids - qdrant_ids)
            if missing_ids:
                raise RuntimeError(
                    f"active SQLite has {len(missing_ids)} chunks missing from Qdrant; "
                    "controlled generation rebuild required"
                )
            orphan_ids = sorted(qdrant_ids - sqlite_ids)
            for start in range(0, len(orphan_ids), 256):
                self.qdrant.delete(
                    collection_name=collection,
                    points_selector=models.PointIdsList(points=orphan_ids[start : start + 256]),
                    wait=True,
                )
            final_count = self.qdrant.count(collection_name=collection, exact=True).count
            if final_count != len(sqlite_ids):
                raise RuntimeError(
                    f"post-reconcile mismatch qdrant={final_count} sqlite={len(sqlite_ids)}"
                )
            return {
                "status": "reconciled",
                "collection": collection,
                "sqlite_ids": len(sqlite_ids),
                "qdrant_ids": len(qdrant_ids),
                "orphans_deleted": len(orphan_ids),
                "missing_ids": 0,
            }

    def reconcile(self) -> dict:
        if not CURRENT_DB_LINK.exists():
            return {"status": "skipped", "reason": "no active generation"}
        discovered = {(source.repo, source.relative_path): source for source in discover_files()}
        conn = open_db(CURRENT_DB_LINK.resolve())
        try:
            indexed = {
                (row["repo"], row["path"]): (row["size"], row["mtime_ns"], row["file_sha256"])
                for row in conn.execute("SELECT repo,path,size,mtime_ns,file_sha256 FROM files")
            }
        finally:
            conn.close()
        changed = []
        for key, source in discovered.items():
            try:
                stat = source.path.stat()
            except OSError:
                continue
            existing = indexed.get(key)
            if existing is None or existing[0] != stat.st_size or existing[1] != stat.st_mtime_ns:
                changed.append(self.update_source(source))
        for repo, relative in indexed.keys() - discovered.keys():
            root = config.ROOTS.get(repo)
            if root is None:
                with self._writer_lock():
                    changed.append(self._delete_file_locked(repo, relative))
            else:
                resolved_root = root.resolve(strict=False)
                changed.append(
                    self.update_source(
                        SourceFile(
                            repo=repo,
                            root=resolved_root,
                            path=resolved_root / relative,
                            relative_path=relative,
                            revision="deleted",
                            dirty=False,
                        )
                    )
                )
        return {"status": "reconciled", "changed": len(changed), "details": changed[:50]}
