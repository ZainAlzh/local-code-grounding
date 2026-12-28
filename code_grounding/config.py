from __future__ import annotations

import os
import tomllib
from pathlib import Path

DEFAULT_DATA_DIR = Path.home() / ".local" / "share" / "local-code-grounding"


def _load_toml_config() -> tuple[dict, Path]:
    explicit = os.getenv("CODE_GROUNDING_CONFIG")
    if explicit:
        cfg_path = Path(explicit).expanduser().resolve()
        if not cfg_path.is_file():
            raise FileNotFoundError(f"CODE_GROUNDING_CONFIG not found: {cfg_path}")
        return tomllib.loads(cfg_path.read_text(encoding="utf-8")), cfg_path.parent
    local = Path.cwd() / "code-grounding.toml"
    if local.is_file():
        return tomllib.loads(local.read_text(encoding="utf-8")), local.parent
    return {}, Path.cwd()


def _resolve_path(raw: str | Path, base: Path) -> Path:
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = base / p
    return p.resolve(strict=False)


def _parse_roots_env(raw: str) -> dict[str, Path]:
    roots: dict[str, Path] = {}
    for entry in raw.split(","):
        item = entry.strip()
        if not item:
            continue
        if "=" in item:
            name, path_str = item.split("=", 1)
            name = name.strip()
            path = Path(path_str.strip()).expanduser().resolve(strict=False)
        else:
            path = Path(item).expanduser().resolve(strict=False)
            name = path.name
        if name:
            roots[name] = path
    return roots


_TOML, _TOML_BASE = _load_toml_config()

DATA_DIR = _resolve_path(
    os.getenv("CODE_GROUNDING_DATA_DIR") or _TOML.get("data_dir", DEFAULT_DATA_DIR),
    _TOML_BASE,
)
INDEX_DIR = DATA_DIR / "index"
MODEL_DIR = DATA_DIR / "models"
RUNTIME_DIR = DATA_DIR / "runtime"

EMBED_MODEL_DIR = _resolve_path(
    os.getenv("CODE_GROUNDING_EMBED_MODEL_DIR")
    or _TOML.get("embed_model_dir", MODEL_DIR / "qwen3-embedding-4b"),
    _TOML_BASE,
)
EMBED_URL = os.getenv(
    "CODE_GROUNDING_EMBED_URL", str(_TOML.get("embed_url", "http://127.0.0.1:8091"))
).rstrip("/")
EMBED_URLS = tuple(
    url.strip().rstrip("/")
    for url in os.getenv("CODE_GROUNDING_EMBED_URLS", EMBED_URL).split(",")
    if url.strip()
)
EMBED_BATCH_TOKEN_BUDGET = int(
    os.getenv(
        "CODE_GROUNDING_EMBED_BATCH_TOKEN_BUDGET",
        str(_TOML.get("embed_batch_token_budget", 8192)),
    )
)
RERANK_URL = os.getenv(
    "CODE_GROUNDING_RERANK_URL", str(_TOML.get("rerank_url", "http://127.0.0.1:8092"))
).rstrip("/")
RERANK_MODEL = os.getenv(
    "CODE_GROUNDING_RERANK_MODEL", str(_TOML.get("rerank_model", "qwen3-reranker-4b"))
)
QDRANT_URL = os.getenv(
    "CODE_GROUNDING_QDRANT_URL", str(_TOML.get("qdrant_url", "http://127.0.0.1:6333"))
).rstrip("/")
GATEWAY_URL = os.getenv(
    "CODE_GROUNDING_GATEWAY_URL", str(_TOML.get("gateway_url", "http://127.0.0.1:8765"))
).rstrip("/")

COLLECTION_ALIAS = "local_code_chunks_current"
INDEX_SCHEMA_VERSION = "2"
VECTOR_SIZE = int(
    os.getenv("CODE_GROUNDING_VECTOR_SIZE", str(_TOML.get("vector_size", 2560)))
)
MAX_FILE_BYTES = int(
    os.getenv("CODE_GROUNDING_MAX_FILE_BYTES", str(_TOML.get("max_file_bytes", 1_048_576)))
)
MAX_CHUNK_TOKENS = int(
    os.getenv("CODE_GROUNDING_MAX_CHUNK_TOKENS", str(_TOML.get("max_chunk_tokens", 1536)))
)
EVIDENCE_CHAR_BUDGET = int(
    os.getenv("CODE_GROUNDING_EVIDENCE_CHAR_BUDGET", str(_TOML.get("evidence_char_budget", 72_000)))
)
MIN_RERANK_SCORE = float(
    os.getenv("CODE_GROUNDING_MIN_RERANK_SCORE", str(_TOML.get("min_rerank_score", 0.18)))
)
INTERACTIVE_EMBED_YIELD_MS = int(
    os.getenv(
        "CODE_GROUNDING_INTERACTIVE_EMBED_YIELD_MS",
        str(_TOML.get("interactive_embed_yield_ms", 50)),
    )
)
SQLITE_MMAP_BYTES = int(
    os.getenv("CODE_GROUNDING_SQLITE_MMAP_BYTES", str(_TOML.get("sqlite_mmap_bytes", 67_108_864)))
)
SQLITE_CACHE_KB = int(
    os.getenv("CODE_GROUNDING_SQLITE_CACHE_KB", str(_TOML.get("sqlite_cache_kb", 32_768)))
)

RETRIEVAL_INSTRUCTION = (
    "Given a software-engineering question, retrieve code and documentation "
    "passages necessary to answer it accurately. Prefer exact symbols, current "
    "implementation, configuration ownership, and primary evidence."
)

if os.getenv("CODE_GROUNDING_ROOTS"):
    ROOTS: dict[str, Path] = _parse_roots_env(os.environ["CODE_GROUNDING_ROOTS"])
elif isinstance(_TOML.get("roots"), dict):
    ROOTS = {
        str(name): _resolve_path(path, _TOML_BASE)
        for name, path in _TOML["roots"].items()
    }
else:
    ROOTS = {}

if isinstance(_TOML.get("excluded_prefixes"), dict):
    EXCLUDED_PREFIXES: dict[str, tuple[str, ...]] = {
        str(repo): tuple(str(p).strip("/") for p in prefixes if str(p).strip("/"))
        for repo, prefixes in _TOML["excluded_prefixes"].items()
    }
else:
    EXCLUDED_PREFIXES = {}

CURRENT_DB_LINK = INDEX_DIR / "current.sqlite3"
MANIFEST_PATH = INDEX_DIR / "manifest.json"
ACTIVATION_HISTORY_PATH = INDEX_DIR / "activation-history.json"
