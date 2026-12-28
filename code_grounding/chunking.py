from __future__ import annotations

import hashlib
import os
import re
import subprocess
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator

from . import config

EXCLUDED_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".cache",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    ".scratch",
    "_state",
    ".tmp",
    "venv",
    "__pycache__",
    "node_modules",
    ".next",
    "dist",
    "build",
    "coverage",
    "artifacts",
    "generated",
    "output",
    "outputs",
    "reports",
    "results",
    "data",
    "datasets",
    "models",
    "checkpoints",
    "runtime",
    "site-packages",
    "logs",
    "temp",
    "third_party",
    "tmp",
    "vendor",
}

ALLOWED_SUFFIXES = {
    ".bash",
    ".c",
    ".cc",
    ".cfg",
    ".conf",
    ".cpp",
    ".cs",
    ".css",
    ".fish",
    ".go",
    ".h",
    ".hpp",
    ".html",
    ".ini",
    ".java",
    ".js",
    ".json",
    ".json5",
    ".jsx",
    ".kt",
    ".kts",
    ".md",
    ".mdx",
    ".php",
    ".ps1",
    ".py",
    ".pyi",
    ".rb",
    ".rs",
    ".rst",
    ".scss",
    ".sh",
    ".sql",
    ".svelte",
    ".swift",
    ".toml",
    ".ts",
    ".tsx",
    ".txt",
    ".vue",
    ".xml",
    ".yaml",
    ".yml",
    ".zsh",
}

ALLOWED_NAMES = {
    "Dockerfile",
    "Makefile",
    "Procfile",
    "Justfile",
    "CMakeLists.txt",
}

SECRET_NAME_RE = re.compile(
    r"(^|[._-])(credential|credentials|private[-_]?key|secret|secrets|token|tokens|password|passwd)([._-]|$)",
    re.IGNORECASE,
)
SECRET_CONTENT_RES = [
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{40,}\b"),
]

LANGUAGE_BY_SUFFIX = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cs": "c_sharp",
    ".rb": "ruby",
    ".php": "php",
    ".swift": "swift",
    ".kt": "kotlin",
    ".kts": "kotlin",
}

SYMBOL_NODE_TYPES = {
    "function_definition",
    "function_declaration",
    "function_item",
    "decorated_definition",
    "export_statement",
    "method_definition",
    "method_declaration",
    "class_definition",
    "class_declaration",
    "interface_declaration",
    "struct_item",
    "enum_item",
    "trait_item",
    "impl_item",
    "mod_item",
}

SYMBOL_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?"
    r"(?:def|class|function|interface|struct|enum|trait|impl|fn|func)\s+([A-Za-z_][A-Za-z0-9_]*)",
    re.MULTILINE,
)

# Back-compat bindings for callers importing constants directly from chunking.
ROOTS = config.ROOTS
EXCLUDED_PREFIXES = config.EXCLUDED_PREFIXES
MAX_FILE_BYTES = config.MAX_FILE_BYTES
MAX_CHUNK_TOKENS = config.MAX_CHUNK_TOKENS


@dataclass(frozen=True)
class SourceFile:
    repo: str
    root: Path
    path: Path
    relative_path: str
    revision: str
    dirty: bool


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    repo: str
    path: str
    line_start: int
    line_end: int
    symbol: str
    language: str
    revision: str
    dirty: bool
    content_sha256: str
    content: str

    def payload(self) -> dict:
        return asdict(self)


class _HeuristicTokenizer:
    """Deterministic zero-model fallback tokenizer with exact character offsets."""

    _TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [i for i, _ in enumerate(self._TOKEN_RE.finditer(text))]

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = False,
    ) -> dict:
        matches = list(self._TOKEN_RE.finditer(text))
        out: dict = {"input_ids": list(range(len(matches)))}
        if return_offsets_mapping:
            out["offset_mapping"] = [(m.start(), m.end()) for m in matches]
        return out


class _FastTokenizerAdapter:
    """Thin wrapper around HuggingFace `tokenizers.Tokenizer` matching AutoTokenizer calls."""

    def __init__(self, inner) -> None:
        self._inner = inner

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(self._inner.encode(text, add_special_tokens=add_special_tokens).ids)

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = False,
    ) -> dict:
        enc = self._inner.encode(text, add_special_tokens=add_special_tokens)
        out: dict = {"input_ids": list(enc.ids)}
        if return_offsets_mapping:
            out["offset_mapping"] = list(enc.offsets)
        return out


_tokenizer = None


def tokenizer():
    """Return a local tokenizer: fast tokenizer.json -> optional transformers -> heuristic fallback."""
    global _tokenizer
    if _tokenizer is not None:
        return _tokenizer
    model_dir = config.EMBED_MODEL_DIR
    tok_json = model_dir / "tokenizer.json"
    if tok_json.is_file():
        try:
            from tokenizers import Tokenizer

            _tokenizer = _FastTokenizerAdapter(Tokenizer.from_file(str(tok_json)))
            return _tokenizer
        except Exception:
            pass
    if model_dir.is_dir():
        try:
            from transformers import AutoTokenizer

            _tokenizer = AutoTokenizer.from_pretrained(
                str(model_dir), local_files_only=True, trust_remote_code=False
            )
            return _tokenizer
        except Exception:
            pass
    _tokenizer = _HeuristicTokenizer()
    return _tokenizer


def _git_metadata(root: Path) -> tuple[str, bool]:
    try:
        revision = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=normal"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=30,
            ).strip()
        )
        return revision, dirty
    except (OSError, subprocess.SubprocessError):
        return "non-git", False


def _git_paths(root: Path) -> list[str] | None:
    try:
        raw = subprocess.check_output(
            ["git", "-C", str(root), "ls-files", "-co", "--exclude-standard", "-z"],
            stderr=subprocess.DEVNULL,
            timeout=120,
        )
        return [item.decode("utf-8", "surrogateescape") for item in raw.split(b"\0") if item]
    except (OSError, subprocess.SubprocessError):
        return None


def _active_roots() -> dict[str, Path]:
    return config.ROOTS


def _active_excluded_prefixes() -> dict[str, tuple[str, ...]]:
    return config.EXCLUDED_PREFIXES


def _prefixes_for_root(root: Path) -> tuple[str, ...]:
    resolved_target = root.resolve(strict=False)
    excluded = _active_excluded_prefixes()
    for repo, configured in _active_roots().items():
        if configured == root or configured.resolve(strict=False) == resolved_target:
            return tuple(p.strip("/") for p in excluded.get(repo, ()) if p.strip("/"))
    return ()


def excluded_by_prefix(relative_posix: str, root: Path) -> bool:
    """True if a root-relative POSIX path falls under a configured excluded prefix.

    Matches on a path-segment boundary so `draft` never swallows `drafts/`.
    """
    prefixes = _prefixes_for_root(root)
    if not prefixes:
        return False
    return any(
        relative_posix == prefix or relative_posix.startswith(prefix + "/")
        for prefix in prefixes
    )


def _is_excluded_dir_part(part: str) -> bool:
    lower = part.lower()
    if lower in EXCLUDED_DIRS:
        return True
    if lower.startswith(
        (
            "artifacts_",
            "checkpoints_",
            "logs_",
            "models_",
            "outputs_",
            "results_",
            "runtime_",
        )
    ):
        return True
    if lower.endswith(("-venv", "_venv", ".venv", ".dist-info", ".egg-info")):
        return True
    return False


def is_within_root(path: Path, root: Path) -> bool:
    """Reject symlinks and verify the resolved file stays inside the resolved root."""
    try:
        if path.is_symlink():
            return False
        resolved_root = root.resolve(strict=True)
        resolved_path = path.resolve(strict=True)
        return resolved_path.is_relative_to(resolved_root)
    except OSError:
        return False


def eligible_path_shape(path: Path, root: Path) -> bool:
    """Cheap eligibility check that also works for deleted paths.

    Normalizes both `path` and `root` via `resolve(strict=False)` so symlinked
    parent directories (such as `/var` -> `/private/var` on macOS) compare cleanly.
    """
    try:
        relative = path.relative_to(root)
    except ValueError:
        try:
            relative = path.resolve(strict=False).relative_to(root.resolve(strict=False))
        except ValueError:
            return False
    if excluded_by_prefix(relative.as_posix(), root):
        return False
    if any(_is_excluded_dir_part(part) for part in relative.parts[:-1]):
        return False
    name = path.name
    lower_name = name.lower()
    if re.search(r"\.min\.(?:css|html|js|json|xml)$", lower_name):
        return False
    if lower_name in {
        "bun.lock",
        "composer.lock",
        "package-lock.json",
        "pnpm-lock.yaml",
        "poetry.lock",
        "uv.lock",
        "yarn.lock",
    }:
        return False
    is_sample_env = name.startswith(".env") and name.endswith((".example", ".sample"))
    if name.startswith(".env") and not is_sample_env:
        return False
    if SECRET_NAME_RE.search(name):
        return False
    if (
        name not in ALLOWED_NAMES
        and path.suffix.lower() not in ALLOWED_SUFFIXES
        and not is_sample_env
    ):
        return False
    return True


def eligible_path(path: Path, root: Path) -> bool:
    if not eligible_path_shape(path, root):
        return False
    if not is_within_root(path, root):
        return False
    try:
        return path.is_file() and path.stat().st_size <= config.MAX_FILE_BYTES
    except OSError:
        return False


def discover_watch_directories(roots: Iterable[Path] | None = None) -> list[Path]:
    """Return eligible directories for non-recursive watcher subscriptions."""
    selected: set[Path] = set()
    configured_roots = tuple(roots) if roots is not None else tuple(_active_roots().values())
    for configured_root in configured_roots:
        if not configured_root.exists():
            continue
        root = configured_root.resolve()
        for dirpath, dirnames, _ in os.walk(root, followlinks=False):
            directory = Path(dirpath)
            kept: list[str] = []
            for name in dirnames:
                child = directory / name
                if child.is_symlink():
                    continue
                if eligible_path_shape(child / "__watch_probe__.py", root):
                    kept.append(name)
            dirnames[:] = kept
            if eligible_path_shape(directory / "__watch_probe__.py", root):
                selected.add(directory)
    return sorted(selected, key=str)


def discover_files() -> Iterator[SourceFile]:
    for repo, configured_root in _active_roots().items():
        if not configured_root.exists():
            continue
        root = configured_root.resolve()
        revision, dirty = _git_metadata(root)
        paths = _git_paths(root)
        if paths is None:
            def _walk_candidates(r: Path) -> Iterator[Path]:
                for dirpath, dirnames, filenames in os.walk(r, followlinks=False):
                    directory = Path(dirpath)
                    dirnames[:] = [
                        d
                        for d in dirnames
                        if not (directory / d).is_symlink()
                        and eligible_path_shape(directory / d / "__walk_probe__.py", r)
                    ]
                    for filename in filenames:
                        yield directory / filename

            candidates: Iterable[Path] = _walk_candidates(root)
        else:
            candidates = (root / rel for rel in paths)
        for path in candidates:
            if eligible_path(path, root):
                yield SourceFile(
                    repo=repo,
                    root=root,
                    path=path,
                    relative_path=path.relative_to(root).as_posix(),
                    revision=revision,
                    dirty=dirty,
                )


def locate_source(
    path: Path,
    metadata_cache: dict[Path, tuple[str, bool]] | None = None,
) -> SourceFile | None:
    resolved = path.resolve(strict=False)
    # Longest resolved root prefix wins so nested child roots are never swallowed by parents.
    ordered = sorted(
        ((repo, r.resolve(strict=False)) for repo, r in _active_roots().items()),
        key=lambda item: len(item[1].parts),
        reverse=True,
    )
    for repo, resolved_root in ordered:
        try:
            relative = resolved.relative_to(resolved_root)
        except ValueError:
            continue
        if not eligible_path_shape(resolved, resolved_root):
            return SourceFile(
                repo,
                resolved_root,
                resolved,
                relative.as_posix(),
                "excluded-or-deleted",
                False,
            )
        if metadata_cache is not None and resolved_root in metadata_cache:
            revision, dirty = metadata_cache[resolved_root]
        else:
            revision, dirty = _git_metadata(resolved_root)
            if metadata_cache is not None:
                metadata_cache[resolved_root] = (revision, dirty)
        return SourceFile(repo, resolved_root, resolved, relative.as_posix(), revision, dirty)
    return None


def read_text(source: SourceFile) -> str | None:
    if not is_within_root(source.path, source.root):
        return None
    try:
        raw = source.path.read_bytes()
    except OSError:
        return None
    if b"\0" in raw[:8192]:
        return None
    if len(raw) > 100_000:
        sample_lines = raw.splitlines()
        if len(sample_lines) < 10 or max(map(len, sample_lines), default=0) > 50_000:
            return None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if any(pattern.search(text) for pattern in SECRET_CONTENT_RES):
        return None
    return text


def _symbol_for(text: str) -> str:
    match = SYMBOL_RE.search(text)
    if match:
        return match.group(1)
    heading = re.search(r"^\s{0,3}#{1,6}\s+(.+?)\s*$", text, re.MULTILINE)
    return heading.group(1).strip() if heading else ""


def _line_for_byte(raw: bytes, position: int) -> int:
    return raw.count(b"\n", 0, position) + 1


def _ast_sections(text: str, language: str) -> list[tuple[int, int, str]]:
    try:
        from tree_sitter_language_pack import get_parser

        parser = get_parser(language)
        raw = text.encode("utf-8")
        tree = parser.parse(raw)
    except Exception:
        return []
    symbol_sections: list[tuple[int, int, str]] = []
    for node in tree.root_node.children:
        if node.type not in SYMBOL_NODE_TYPES:
            continue
        start = _line_for_byte(raw, node.start_byte)
        end = _line_for_byte(raw, node.end_byte)
        snippet = raw[node.start_byte : node.end_byte].decode("utf-8", "replace")
        symbol_sections.append((start, end, _symbol_for(snippet)))
    if not symbol_sections:
        return []
    sections: list[tuple[int, int, str]] = []
    cursor = 1
    final_line = text.count("\n") + 1
    for start, end, symbol in sorted(symbol_sections):
        sections.append((cursor, end, symbol))
        cursor = max(cursor, end + 1)
    if sections and cursor <= final_line:
        last_start, _, last_symbol = sections[-1]
        sections[-1] = (last_start, final_line, last_symbol)
    return sections


def _markdown_sections(lines: list[str]) -> list[tuple[int, int, str]]:
    headings = [
        (idx + 1, match.group(1).strip())
        for idx, line in enumerate(lines)
        if (match := re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*$", line))
    ]
    if not headings:
        return []
    sections: list[tuple[int, int, str]] = []
    for idx, (start, title) in enumerate(headings):
        end = headings[idx + 1][0] - 1 if idx + 1 < len(headings) else len(lines)
        sections.append((start, end, title))
    if headings[0][0] > 1:
        sections.insert(0, (1, headings[0][0] - 1, "preamble"))
    return sections


def _config_sections(lines: list[str]) -> list[tuple[int, int, str]]:
    entries = []
    for idx, line in enumerate(lines):
        match = re.match(r"^\s*\[([^\]]+)\]\s*$", line)
        if match:
            entries.append((idx + 1, match.group(1)))
    if not entries:
        return []
    sections = []
    for idx, (start, name) in enumerate(entries):
        end = entries[idx + 1][0] - 1 if idx + 1 < len(entries) else len(lines)
        sections.append((start, end, name))
    if entries[0][0] > 1:
        sections.insert(0, (1, entries[0][0] - 1, "preamble"))
    return sections


def _merge_small_sections(
    lines: list[str],
    sections: list[tuple[int, int, str]],
    target_tokens: int = 1_200,
) -> list[tuple[int, int, str]]:
    merged: list[tuple[int, int, str]] = []
    current_start = 0
    current_end = 0
    current_symbol = ""
    current_tokens = 0
    for start, end, symbol in sections:
        content = "".join(lines[start - 1 : end])
        section_tokens = len(tokenizer().encode(content, add_special_tokens=False))
        if current_start and current_tokens + section_tokens <= target_tokens:
            current_end = end
            current_tokens += section_tokens
            if symbol and symbol not in current_symbol:
                current_symbol = f"{current_symbol} | {symbol}"[:240]
            continue
        if current_start:
            merged.append((current_start, current_end, current_symbol))
        current_start = start
        current_end = end
        current_symbol = symbol
        current_tokens = section_tokens
    if current_start:
        merged.append((current_start, current_end, current_symbol))
    return merged


def _fallback_sections(lines: list[str], width: int = 220, overlap: int = 30) -> list[tuple[int, int, str]]:
    sections = []
    start = 1
    while start <= len(lines):
        end = min(len(lines), start + width - 1)
        sections.append((start, end, ""))
        if end == len(lines):
            break
        start = max(start + 1, end - overlap + 1)
    return sections


def _split_token_limit(
    lines: list[str], start: int, end: int, symbol: str
) -> Iterable[tuple[int, int, str, str]]:
    max_tokens = config.MAX_CHUNK_TOKENS
    soft_budget = max(64, int(max_tokens * 0.9))

    def bounded(
        group: list[str], group_start: int
    ) -> Iterable[tuple[int, int, str, str]]:
        chunk_text = "".join(group).rstrip()
        if not chunk_text:
            return
        token_ids = tokenizer().encode(chunk_text, add_special_tokens=False)
        if len(token_ids) <= max_tokens:
            yield (
                group_start,
                group_start + len(group) - 1,
                symbol or _symbol_for(chunk_text),
                chunk_text,
            )
            return
        if len(group) > 1:
            midpoint = len(group) // 2
            yield from bounded(group[:midpoint], group_start)
            yield from bounded(group[midpoint:], group_start + midpoint)
            return

        encoded = tokenizer()(
            chunk_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        offsets = encoded["offset_mapping"]
        for token_start in range(0, len(offsets), max_tokens):
            token_end = min(len(offsets), token_start + max_tokens)
            char_start = offsets[token_start][0]
            char_end = offsets[token_end - 1][1]
            content = chunk_text[char_start:char_end].strip()
            if content:
                yield (
                    group_start,
                    group_start,
                    symbol or _symbol_for(content),
                    content,
                )

    current_start = start
    current: list[str] = []
    approximate_tokens = 0
    for line_no in range(start, end + 1):
        line = lines[line_no - 1]
        line_tokens = len(tokenizer().encode(line, add_special_tokens=False))
        if current and approximate_tokens + line_tokens > soft_budget:
            yield from bounded(current, current_start)
            current_start = line_no
            current = [line]
            approximate_tokens = line_tokens
        else:
            current.append(line)
            approximate_tokens += line_tokens
    if current:
        yield from bounded(current, current_start)


def chunk_source(source: SourceFile) -> list[Chunk]:
    text = read_text(source)
    if text is None or not text.strip():
        return []
    # Normalize CRLF to LF so line slicing and SHA-256 hashes match cross-platform.
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.splitlines(keepends=True)
    suffix = source.path.suffix.lower()
    language = LANGUAGE_BY_SUFFIX.get(suffix, suffix.lstrip(".") or "text")
    sections = _ast_sections(normalized, language) if language in set(LANGUAGE_BY_SUFFIX.values()) else []
    if not sections and suffix in {".md", ".mdx", ".rst"}:
        sections = _merge_small_sections(lines, _markdown_sections(lines))
    if not sections and suffix in {".toml", ".ini", ".cfg", ".conf"}:
        sections = _merge_small_sections(lines, _config_sections(lines))
    if not sections:
        sections = _fallback_sections(lines)

    chunks: list[Chunk] = []
    covered: set[tuple[int, int, str]] = set()
    for start, end, symbol in sections:
        start = max(1, start)
        end = min(len(lines), max(start, end))
        for c_start, c_end, c_symbol, content in _split_token_limit(lines, start, end, symbol):
            if not content:
                continue
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            dedup_key = (c_start, c_end, digest)
            if dedup_key in covered:
                continue
            covered.add(dedup_key)
            identity = f"{source.repo}\0{source.relative_path}\0{c_start}\0{c_end}\0{digest}"
            chunk_id = str(uuid.uuid5(uuid.NAMESPACE_URL, identity))
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    repo=source.repo,
                    path=source.relative_path,
                    line_start=c_start,
                    line_end=c_end,
                    symbol=c_symbol,
                    language=language,
                    revision=source.revision,
                    dirty=source.dirty,
                    content_sha256=digest,
                    content=content,
                )
            )
    return chunks
