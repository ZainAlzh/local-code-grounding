from __future__ import annotations

import hashlib
import re
import sqlite3
from dataclasses import dataclass
from pathlib import PurePosixPath

from .chunking import LANGUAGE_BY_SUFFIX, SourceFile, eligible_path, read_text

GRAPH_LANGUAGES = {"python", "javascript", "typescript", "tsx", "rust"}


@dataclass(frozen=True)
class SymbolRecord:
    symbol_id: str
    repo: str
    path: str
    name: str
    kind: str
    language: str
    line_start: int
    line_end: int


@dataclass(frozen=True)
class ReferenceRecord:
    reference_id: str
    repo: str
    path: str
    source_symbol: str
    target: str
    kind: str
    language: str
    line_start: int
    line_end: int


_GRAPH_DDL = (
    """
    CREATE TABLE IF NOT EXISTS code_symbols (
        symbol_id TEXT PRIMARY KEY,
        repo TEXT NOT NULL,
        path TEXT NOT NULL,
        name TEXT NOT NULL,
        kind TEXT NOT NULL,
        language TEXT NOT NULL,
        line_start INTEGER NOT NULL,
        line_end INTEGER NOT NULL,
        indexed_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS code_symbols_name ON code_symbols(repo, name)",
    "CREATE INDEX IF NOT EXISTS code_symbols_path ON code_symbols(repo, path)",
    """
    CREATE TABLE IF NOT EXISTS code_references (
        reference_id TEXT PRIMARY KEY,
        repo TEXT NOT NULL,
        path TEXT NOT NULL,
        source_symbol TEXT NOT NULL,
        target TEXT NOT NULL,
        kind TEXT NOT NULL,
        language TEXT NOT NULL,
        line_start INTEGER NOT NULL,
        line_end INTEGER NOT NULL,
        indexed_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS code_references_target ON code_references(repo, target)",
    "CREATE INDEX IF NOT EXISTS code_references_source ON code_references(repo, path, source_symbol)",
)


def ensure_graph_schema(conn: sqlite3.Connection) -> None:
    """Create graph tables using individual statements (never `executescript()`).

    Using `conn.execute` avoids `sqlite3`'s implicit mid-transaction COMMIT on
    `executescript()`, keeping `Indexer.update_source()` atomic and rollback-safe.
    """
    for stmt in _GRAPH_DDL:
        conn.execute(stmt)


def _like_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _identity(*parts: object) -> str:
    return hashlib.sha256("\0".join(map(str, parts)).encode("utf-8")).hexdigest()


def _node_text(raw: bytes, node) -> str:
    return raw[node.start_byte : node.end_byte].decode("utf-8", "replace")


def _name_node(node):
    fields = ("type", "name", "declarator") if node.type == "impl_item" else ("name", "declarator")
    for field in fields:
        child = node.child_by_field_name(field)
        if child is not None:
            return child
    return None


def _call_target(raw: bytes, node) -> str:
    fn = node.child_by_field_name("function")
    text = _node_text(raw, fn if fn is not None else node)
    text = re.sub(r"\s+", "", text)
    text = text.split("(", 1)[0]
    return text[-240:]


def extract_graph(source: SourceFile) -> tuple[list[SymbolRecord], list[ReferenceRecord]]:
    """Extract exact definitions/imports and syntactic calls for the supported languages.

    References deliberately retain raw targets. Resolution is generation-local and happens
    at query time, so an incremental file update cannot leave stored cross-file links stale.
    """
    language = LANGUAGE_BY_SUFFIX.get(source.path.suffix.lower(), "")
    if language not in GRAPH_LANGUAGES:
        return [], []
    text = read_text(source)
    if not text:
        return [], []
    try:
        from tree_sitter_language_pack import get_parser

        raw = text.encode("utf-8")
        tree = get_parser(language).parse(raw)
    except Exception:
        return [], []

    definition_kinds = {
        "function_definition": "function",
        "function_declaration": "function",
        "function_item": "function",
        "method_definition": "method",
        "method_declaration": "method",
        "class_definition": "class",
        "class_declaration": "class",
        "interface_declaration": "interface",
        "struct_item": "struct",
        "enum_item": "enum",
        "trait_item": "trait",
        "mod_item": "module",
        "impl_item": "implementation",
    }
    call_kinds = {"call", "call_expression", "macro_invocation"}
    import_kinds = {
        "import_statement",
        "import_from_statement",
        "use_declaration",
        "mod_item",
    }
    symbols: list[SymbolRecord] = []
    references: list[ReferenceRecord] = []

    def add_ref(node, source_symbol: str, target: str, kind: str) -> None:
        target = target.strip().strip("'\"")
        if not target:
            return
        start = node.start_point[0] + 1
        end = node.end_point[0] + 1
        references.append(
            ReferenceRecord(
                _identity(source.repo, source.relative_path, source_symbol, target, kind, start, end),
                source.repo,
                source.relative_path,
                source_symbol,
                target[:500],
                kind,
                language,
                start,
                end,
            )
        )

    def walk(node, scope: tuple[str, ...] = ()) -> None:
        current_scope = scope
        if node.type in definition_kinds:
            named = _name_node(node)
            name = _node_text(raw, named).strip() if named is not None else ""
            if node.type == "impl_item" and "<" in name:
                name = name.split("<", 1)[0].strip()
            if name and re.match(r"^[A-Za-z_$][A-Za-z0-9_$]*$", name):
                qualified = ".".join((*scope, name)) if scope else name
                start = node.start_point[0] + 1
                end = node.end_point[0] + 1
                symbols.append(
                    SymbolRecord(
                        _identity(source.repo, source.relative_path, qualified, start),
                        source.repo,
                        source.relative_path,
                        qualified,
                        definition_kinds[node.type],
                        language,
                        start,
                        end,
                    )
                )
                current_scope = (*scope, name)

        source_symbol = ".".join(current_scope)
        if node.type in import_kinds:
            statement = _node_text(raw, node)
            targets: list[str] = []
            if language == "python":
                match = re.match(r"\s*from\s+([.\w]+)\s+import\s+", statement)
                if match:
                    targets = [match.group(1)]
                else:
                    match = re.match(r"\s*import\s+(.+)", statement)
                    if match:
                        targets = [part.strip().split()[0] for part in match.group(1).split(",")]
            elif language in {"javascript", "typescript", "tsx"}:
                targets = re.findall(r"(?:from\s+|import\s*\(|require\s*\()\s*['\"]([^'\"]+)", statement)
            else:
                match = re.match(r"\s*(?:pub(?:\([^)]*\))?\s+)?(?:use|mod)\s+([^;{]+)", statement)
                if match:
                    targets = [match.group(1).strip()]
            for target in targets:
                add_ref(node, source_symbol, target, "import")

        if node.type in call_kinds:
            target = _call_target(raw, node)
            if target:
                add_ref(node, source_symbol, target, "call")

        for child in node.children:
            walk(child, current_scope)

    walk(tree.root_node)
    return list({item.symbol_id: item for item in symbols}.values()), list(
        {item.reference_id: item for item in references}.values()
    )


def replace_file_graph(
    conn: sqlite3.Connection, source: SourceFile, indexed_at: str
) -> tuple[int, int]:
    """Replace graph rows for one file inside the caller's active SQLite transaction."""
    conn.execute(
        "DELETE FROM code_references WHERE repo=? AND path=?",
        (source.repo, source.relative_path),
    )
    conn.execute(
        "DELETE FROM code_symbols WHERE repo=? AND path=?",
        (source.repo, source.relative_path),
    )
    symbols, references = (
        extract_graph(source)
        if source.path.exists() and eligible_path(source.path, source.root)
        else ([], [])
    )
    conn.executemany(
        "INSERT INTO code_symbols VALUES(?,?,?,?,?,?,?,?,?)",
        [(*vars(item).values(), indexed_at) for item in symbols],
    )
    conn.executemany(
        "INSERT INTO code_references VALUES(?,?,?,?,?,?,?,?,?,?)",
        [(*vars(item).values(), indexed_at) for item in references],
    )
    return len(symbols), len(references)


def _row(row: sqlite3.Row, confidence: str, reason: str) -> dict:
    item = dict(row)
    item["confidence"] = confidence
    item["reason"] = reason
    item["citation"] = f"{row['repo']}/{row['path']}:{row['line_start']}-{row['line_end']}"
    return item


def _resolve_import(conn: sqlite3.Connection, repo: str, source_path: str, target: str) -> list[str]:
    raw_target = target.split("::{", 1)[0]
    is_relative = raw_target.startswith(".")
    target = (
        raw_target.replace("::", "/")
        if is_relative
        else raw_target.replace("::", "/").replace(".", "/")
    ).strip("/")
    target = target.removeprefix("crate/").removeprefix("self/")
    if not target and not is_relative:
        return []
    candidates: set[str] = set()
    if target:
        candidates.update(
            {target, f"{target}.py", f"{target}/__init__.py", f"{target}.rs", f"{target}/mod.rs"}
        )
    if is_relative:
        base = PurePosixPath(source_path).parent
        clean = raw_target
        if clean.startswith("./") or clean.startswith("../"):
            while clean.startswith("../"):
                base = base.parent
                clean = clean[3:]
            clean = clean.removeprefix("./")
        else:
            leading_dots = len(clean) - len(clean.lstrip("."))
            for _ in range(max(0, leading_dots - 1)):
                base = base.parent
            clean = clean[leading_dots:].replace(".", "/")
        joined = (base / clean).as_posix() if clean else base.as_posix()
        joined = joined.lstrip("./")
        if joined:
            candidates.update(
                {
                    joined,
                    f"{joined}.py",
                    f"{joined}/__init__.py",
                    f"{joined}.rs",
                    f"{joined}/mod.rs",
                    f"{joined}.js",
                    f"{joined}.jsx",
                    f"{joined}.ts",
                    f"{joined}.tsx",
                    f"{joined}/index.ts",
                    f"{joined}/index.js",
                }
            )
    if candidates:
        placeholders = ",".join("?" for _ in candidates)
        rows = conn.execute(
            f"SELECT DISTINCT path FROM files WHERE repo=? AND path IN ({placeholders})",
            (repo, *sorted(candidates)),
        ).fetchall()
        if rows:
            return [row[0] for row in rows]
    if not target:
        return []
    suffix = "/" + _like_escape(target)
    return [
        row[0]
        for row in conn.execute(
            "SELECT DISTINCT path FROM files WHERE repo=? AND "
            "(path=? OR path LIKE ? ESCAPE '\\' OR path LIKE ? ESCAPE '\\') LIMIT 8",
            (repo, target, f"%{suffix}.py", f"%{suffix}.rs"),
        )
    ]


def impact(
    conn: sqlite3.Connection,
    target: str,
    repo: str | None = None,
    max_depth: int = 2,
    top_k: int = 50,
) -> dict:
    max_depth = max(1, min(max_depth, 3))
    top_k = max(1, min(top_k, 100))
    gen_row = conn.execute("SELECT value FROM metadata WHERE key='generation'").fetchone()
    generation = gen_row[0] if gen_row is not None else None
    graph_tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('code_symbols','code_references')"
        )
    }
    if graph_tables != {"code_symbols", "code_references"}:
        return {
            "generation": generation,
            "target": target,
            "repo": repo,
            "max_depth": max_depth,
            "resolution": "unavailable",
            "definitions": [],
            "inbound": [],
            "outbound": [],
            "tests": [],
            "unresolved": [],
            "truncated": False,
            "note": "this legacy generation has no structural graph; activate a schema-v2 generation",
        }
    repo_sql = " AND repo=?" if repo else ""
    repo_args: tuple[object, ...] = (repo,) if repo else ()
    path_like = "/" in target or PurePosixPath(target).suffix.lower() in LANGUAGE_BY_SUFFIX
    esc_target = _like_escape(target)
    if path_like:
        definitions = conn.execute(
            f"SELECT * FROM code_symbols WHERE (path=? OR path LIKE ? ESCAPE '\\'){repo_sql} ORDER BY repo,path,line_start LIMIT ?",
            (target, f"%/{esc_target}", *repo_args, top_k),
        ).fetchall()
    else:
        definitions = conn.execute(
            f"SELECT * FROM code_symbols WHERE (name=? OR name LIKE ? ESCAPE '\\'){repo_sql} "
            f"ORDER BY CASE WHEN name=? THEN 0 ELSE 1 END,repo,path,line_start LIMIT ?",
            (target, f"%.{esc_target}", *repo_args, target, top_k),
        ).fetchall()

    exact_names = sorted({row["name"] for row in definitions})
    leaf_names = sorted({name.rsplit(".", 1)[-1] for name in exact_names} | ({target} if not path_like else set()))
    target_paths = sorted({row["path"] for row in definitions} | ({target} if path_like else set()))
    clauses = []
    args: list[object] = []
    for name in leaf_names:
        clauses.extend(["target=?", "target LIKE ? ESCAPE '\\'"])
        args.extend([name, f"%.{_like_escape(name)}"])
    inbound_rows = []
    if clauses:
        inbound_rows = conn.execute(
            f"SELECT * FROM code_references WHERE ({' OR '.join(clauses)}){repo_sql} ORDER BY repo,path,line_start LIMIT ?",
            (*args, *repo_args, top_k + 1),
        ).fetchall()

    outbound_rows = []
    if definitions and not path_like:
        source_clauses = []
        source_args: list[object] = []
        for row in definitions:
            source_clauses.append(
                "(repo=? AND path=? AND (source_symbol=? OR source_symbol LIKE ? ESCAPE '\\'))"
            )
            source_args.extend([row["repo"], row["path"], row["name"], f"{_like_escape(row['name'])}.%"])
        outbound_rows = conn.execute(
            f"SELECT * FROM code_references WHERE ({' OR '.join(source_clauses)}){repo_sql} ORDER BY repo,path,line_start LIMIT ?",
            (*source_args, *repo_args, top_k + 1),
        ).fetchall()
    elif path_like:
        outbound_rows = conn.execute(
            f"SELECT * FROM code_references WHERE (path=? OR path LIKE ? ESCAPE '\\'){repo_sql} ORDER BY repo,path,line_start LIMIT ?",
            (target, f"%/{esc_target}", *repo_args, top_k + 1),
        ).fetchall()

    def resolve_ref(row: sqlite3.Row, depth: int = 1) -> dict:
        if row["kind"] == "import":
            resolved = _resolve_import(conn, row["repo"], row["path"], row["target"])
        else:
            leaf = row["target"].rsplit(".", 1)[-1]
            resolved = [
                item[0]
                for item in conn.execute(
                    "SELECT DISTINCT path FROM code_symbols WHERE repo=? AND "
                    "(name=? OR name LIKE ? ESCAPE '\\') LIMIT 8",
                    (row["repo"], leaf, f"%.{_like_escape(leaf)}"),
                )
            ]
        if len(resolved) == 1:
            confidence, reason = "high", "raw reference resolves to one indexed definition"
        elif resolved:
            confidence, reason = "ambiguous", "raw reference has multiple indexed candidates"
        else:
            confidence, reason = "unresolved", "no indexed definition matches the raw reference"
        item = _row(row, confidence, reason)
        item["resolved_paths"] = resolved
        item["depth"] = depth
        return item

    inbound = [resolve_ref(row) for row in inbound_rows[:top_k]]
    outbound = [resolve_ref(row) for row in outbound_rows[:top_k]]

    inbound_seen = {edge["reference_id"] for edge in inbound}
    inbound_frontier: set[tuple[str, str]] = {
        (edge["repo"], edge["source_symbol"].rsplit(".", 1)[-1])
        for edge in inbound
        if edge["source_symbol"]
    }
    outbound_seen = {edge["reference_id"] for edge in outbound}
    outbound_frontier: set[tuple[str, str]] = {
        (edge["repo"], path) for edge in outbound for path in edge.get("resolved_paths", [])
    }
    frontier_remaining = False
    for depth in range(2, max_depth + 1):
        next_inbound: set[tuple[str, str]] = set()
        for edge_repo, name in sorted(inbound_frontier):
            if len(inbound) >= top_k:
                frontier_remaining = True
                break
            rows = conn.execute(
                "SELECT * FROM code_references WHERE repo=? AND (target=? OR target LIKE ? ESCAPE '\\') "
                "ORDER BY path,line_start LIMIT ?",
                (edge_repo, name, f"%.{_like_escape(name)}", top_k - len(inbound)),
            ).fetchall()
            for row in rows:
                if row["reference_id"] in inbound_seen:
                    continue
                edge = resolve_ref(row, depth)
                inbound.append(edge)
                inbound_seen.add(row["reference_id"])
                if edge["source_symbol"]:
                    next_inbound.add((edge["repo"], edge["source_symbol"].rsplit(".", 1)[-1]))
                if len(inbound) >= top_k:
                    frontier_remaining = True
                    break
        inbound_frontier = next_inbound

        next_outbound: set[tuple[str, str]] = set()
        for edge_repo, path in sorted(outbound_frontier):
            if len(outbound) >= top_k:
                frontier_remaining = True
                break
            rows = conn.execute(
                "SELECT * FROM code_references WHERE repo=? AND path=? ORDER BY line_start LIMIT ?",
                (edge_repo, path, top_k - len(outbound)),
            ).fetchall()
            for row in rows:
                if row["reference_id"] in outbound_seen:
                    continue
                edge = resolve_ref(row, depth)
                outbound.append(edge)
                outbound_seen.add(row["reference_id"])
                for resolved_path in edge.get("resolved_paths", []):
                    next_outbound.add((edge["repo"], resolved_path))
                if len(outbound) >= top_k:
                    frontier_remaining = True
                    break
        outbound_frontier = next_outbound

    tests: list[dict] = []
    seen_tests: set[tuple[str, str]] = set()
    for edge in inbound:
        path = edge["path"]
        if re.search(r"(^|/)(tests?|__tests__)(/|$)|(?:^|[._-])test(?:[._-]|$)", path, re.I):
            seen_tests.add((edge["repo"], path))
            tests.append({**edge, "confidence": "high", "reason": "test file directly references target"})
    needles = {PurePosixPath(path).stem.lower() for path in target_paths} | {name.lower() for name in leaf_names}
    if len(tests) < top_k and needles:
        for row in conn.execute(
            f"SELECT DISTINCT repo,path FROM files WHERE (lower(path) LIKE '%test%' OR lower(path) LIKE '%spec%'){repo_sql} ORDER BY repo,path LIMIT 500",
            repo_args,
        ):
            if (row["repo"], row["path"]) in seen_tests:
                continue
            if any(needle and needle in row["path"].lower() for needle in needles):
                seen_tests.add((row["repo"], row["path"]))
                tests.append(
                    {
                        "repo": row["repo"],
                        "path": row["path"],
                        "confidence": "heuristic",
                        "reason": "test path shares the target symbol or module name",
                        "citation": f"{row['repo']}/{row['path']}:1",
                    }
                )
                if len(tests) == top_k:
                    break

    unresolved = [edge for edge in (*inbound, *outbound) if edge["confidence"] == "unresolved"]
    resolution = "exact" if len(definitions) == 1 else "ambiguous" if definitions else "unresolved"
    return {
        "generation": generation,
        "target": target,
        "repo": repo,
        "max_depth": max_depth,
        "resolution": resolution,
        "definitions": [_row(row, "exact" if len(definitions) == 1 else "ambiguous", "indexed AST definition") for row in definitions],
        "inbound": inbound,
        "outbound": outbound,
        "tests": tests[:top_k],
        "unresolved": unresolved[:top_k],
        "truncated": (
            len(inbound_rows) > top_k
            or len(outbound_rows) > top_k
            or frontier_remaining
        ),
        "note": "v1 graph covers Python, TypeScript/JavaScript, and Rust; raw references resolve against this generation at query time",
    }
