# local-code-grounding

A self-hosted hybrid repository retrieval, Tree-sitter AST structural code graph, and MCP grounding service built for coding agents. Companion to [`viz`](https://github.com/ZainAlzh/viz) in my local multi-agent stack ([github.com/ZainAlzh](https://github.com/ZainAlzh)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/pipeline-lifecycle-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/pipeline-lifecycle-light.png">
  <img alt="local-code-grounding hybrid AST, FTS5, and Qdrant retrieval pipeline with fail-closed atomic generation swaps and offline synthetic CI metrics" src="assets/pipeline-lifecycle-dark.png">
</picture>

## Why I built this

When coding agents work across large multi-language codebases, plain grep misses conceptual questions and naive vector search hallucinates stale or loosely related files. `local-code-grounding` combines exact AST symbols, SQLite FTS5 lexical search, Qdrant dense embeddings, cross-encoder reranking, and a query-time structural code graph behind a strict, fail-closed generation lifecycle so agents get exact `repo/path:line_start-line_end` citations or an explicit abstention instead of fabricated context.

## Architecture

- **AST-aware chunking & secret/symlink guards (`code_grounding/chunking.py`):** Uses `tree-sitter-language-pack` (Python, TypeScript/JavaScript, Rust, Go, C/C++, Java, etc.) to chunk along top-level definitions (including Python decorators, TS `export` statements, and Rust `pub fn` / `impl` blocks), splits long lines safely by token budget, excludes `.env*` / secret filenames / private key material, and rejects symlinks escaping configured repo roots.
- **Generation-local structural code graph (`code_grounding/graph.py`):** Extracts AST definitions, imports (including relative Python/TS/Rust paths), and syntactic call targets into `code_symbols` and `code_references`. References stay raw at index time and resolve at query time (`POST /v1/impact`), so incremental file updates never leave cross-file links stale.
- **Fail-closed atomic index generations (`code_grounding/indexer.py`):** Full `build` stages a new SQLite WAL database and a dedicated immutable Qdrant collection (`local_code_chunks_<generation>`) without touching the active index. `validate` verifies exact chunk-count parity and schema metadata, `activate` atomically swaps the `current.sqlite3` symlink under a cross-process `flock` write lock (binding searches to the exact SQLite-recorded collection rather than a mutable alias), and `rollback` switches back to the retained previous generation.
- **Hybrid RRF + cross-encoder reranking (`code_grounding/search.py`):** Runs symbol lookup, SQLite FTS5 BM25, and Qdrant cosine search with pushed-down `repo` / `path_prefix` / `language` filters, fuses candidates with Reciprocal Rank Fusion, scores excerpts through an OpenAI/vLLM `/v1/rerank` endpoint (`qwen3_reranker.jinja`), and hard-abstains when explicitly backticked symbols or paths do not exist. `read_chunk` compares live disk hashes against indexed hashes and queues background refreshes when stale.
- **FastAPI gateway + MCP stdio server (`code_grounding/api.py`, `code_grounding/mcp.py`):** Exposes `/health`, `/metrics` (Prometheus), `/v1/status`, `/v1/search`, `/v1/chunks/{id}`, `/v1/symbols`, `/v1/impact`, and `/v1/verify-evidence`, plus a FastMCP server (`code-grounding-mcp`) exposing `repo_search`, `repo_read`, `repo_find_symbol`, `repo_impact`, and `repo_index_status`. Bind the HTTP API to `127.0.0.1` only; it is an unauthenticated local loopback service.

## Quickstart (CPU-only tests & offline synthetic benchmark)

No GPU, Qdrant daemon, or model weights are required to run the full test suite or the end-to-end offline synthetic benchmark:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
python benchmarks/run_synthetic_benchmark.py --offline
```

Verified offline synthetic benchmark output in CI (self-contained Python/TypeScript/Rust fixture with deterministic hash embeddings and lexical overlap reranking; measures real SQLite FTS5, Tree-sitter AST graph, Qdrant `:memory:`, FastAPI gateway, and abstention logic, distinct from live GPU model runs):

| Metric | Result | Gate |
|---|---|---|
| Answerable retrieval recall@10 | `1.00` (9/9) | `>= 0.90` |
| Citation precision | `1.00` | `>= 0.95` |
| Fabricated paths or symbols | `0` | `== 0` |
| False-premise abstention rate | `1.00` (2/2) | `>= 0.80` |
| `/v1/impact` AST graph resolution | `exact` (outbound + test edges) | `exact` |
| Warm in-process service latency p95 | `~1.7-2.0 ms` | `< 500 ms` |
| Automated pytest suite (Linux + macOS) | `20 passed` | all green |

## Running with real local models (Qdrant + TEI + vLLM)

1. Copy the example config and point `[roots]` at the local repositories you want to index read-only:
   ```sh
   cp code-grounding.example.toml code-grounding.toml
   ```
2. Start Qdrant, TEI (`Qwen3-Embedding-4B`), and vLLM (`Qwen3-Reranker-4B`):
   ```sh
   MODEL_DIR=/path/to/models DATA_DIR=./data docker compose up -d
   ```
3. Build, validate, and activate a generation:
   ```sh
   code-grounding build
   code-grounding validate <GENERATION>
   code-grounding activate <GENERATION>
   ```
4. Serve the loopback HTTP gateway and incremental file watcher:
   ```sh
   uvicorn code_grounding.api:app --host 127.0.0.1 --port 8765
   code-grounding watch
   ```
5. Connect your MCP client to `code-grounding-mcp` (stdio transport) pointing at `CODE_GROUNDING_GATEWAY_URL=http://127.0.0.1:8765`.

## Repository layout

- `code_grounding/`: Core package (`config.py`, `chunking.py`, `graph.py`, `indexer.py`, `search.py`, `api.py`, `mcp.py`, `cli.py`).
- `benchmarks/`: Self-contained multi-language fixture repository (`fixture_repo/`), synthetic evaluation questions (`synthetic-questions.json`), and end-to-end offline/live runner (`run_synthetic_benchmark.py`).
- `scripts/`: Generic operational helpers (`retrieval_benchmark.py`, `verify_models.py`, `count_chunks.py`, `concurrent_query_load.py`, `poll_freshness.py`, `mcp_smoke.py`).
- `tests/`: Offline CPU pytest suite covering chunking, AST graph extraction, atomic generation lifecycle, crash rollback, symlink/path security, hybrid retrieval, FastAPI endpoints, MCP tools, and the synthetic benchmark.
- `compose.yaml`, `qwen3_reranker.jinja`, `examples/systemd/`: Parameterized local deployment templates.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
