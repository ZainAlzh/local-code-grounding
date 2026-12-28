from __future__ import annotations

import os
from pathlib import Path

from code_grounding import config
from code_grounding.chunking import (
    SourceFile,
    chunk_source,
    discover_files,
    discover_watch_directories,
    eligible_path,
    eligible_path_shape,
    locate_source,
    read_text,
)


def _make_source(root: Path, rel: str, text: str, *, repo: str = "app") -> SourceFile:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return SourceFile(repo, root.resolve(), path.resolve(), rel, "test", False)


def test_secret_names_and_secret_contents_are_rejected(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    secret_env = root / ".env"
    secret_env.write_text("API_KEY=123\n", encoding="utf-8")
    sample_env = root / ".env.example"
    sample_env.write_text("API_KEY=change-me\n", encoding="utf-8")
    cred_file = root / "aws_credentials.json"
    cred_file.write_text("{}", encoding="utf-8")
    key_file = root / "config.py"
    key_file.write_text("KEY = '-----BEGIN RSA PRIVATE KEY-----\nabc'\n", encoding="utf-8")

    assert eligible_path(secret_env, root) is False
    assert eligible_path(sample_env, root) is True
    assert eligible_path(cred_file, root) is False
    assert eligible_path(key_file, root) is True
    src = SourceFile("repo", root.resolve(), key_file.resolve(), "config.py", "test", False)
    assert read_text(src) is None


def test_symlink_escape_outside_root_is_rejected(tmp_path: Path) -> None:
    outside = tmp_path / "outside.py"
    outside.write_text("SECRET = 'do-not-leak'\n", encoding="utf-8")
    root = tmp_path / "repo"
    root.mkdir()
    link = root / "escaped.py"
    link.symlink_to(outside)

    assert eligible_path(link, root) is False
    src = SourceFile("repo", root.resolve(), link, "escaped.py", "test", False)
    assert read_text(src) is None


def test_excluded_prefixes_match_segment_boundaries_and_nested_roots(
    tmp_path: Path, monkeypatch
) -> None:
    parent = tmp_path / "workspace"
    child = parent / "subrepo"
    (parent / "draft" / "a.py").parent.mkdir(parents=True)
    (parent / "draft" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (parent / "drafts" / "b.py").parent.mkdir(parents=True)
    (parent / "drafts" / "b.py").write_text("x = 2\n", encoding="utf-8")
    (child / "src" / "c.py").parent.mkdir(parents=True)
    (child / "src" / "c.py").write_text("x = 3\n", encoding="utf-8")

    # Symlinked alias to parent verifies symlinked-root path matching.
    alias = tmp_path / "workspace-link"
    alias.symlink_to(parent)

    monkeypatch.setattr(config, "ROOTS", {"parent": alias, "child": child})
    monkeypatch.setattr(config, "EXCLUDED_PREFIXES", {"parent": ("draft", "subrepo")})

    assert eligible_path_shape(parent / "draft" / "a.py", alias) is False
    assert eligible_path_shape(parent / "drafts" / "b.py", alias) is True

    # Nested child root wins over parent root in locate_source().
    located_child = locate_source(child / "src" / "c.py")
    assert located_child is not None
    assert located_child.repo == "child"
    assert located_child.relative_path == "src/c.py"

    located_keep = locate_source(parent / "drafts" / "b.py")
    assert located_keep is not None
    assert located_keep.repo == "parent"
    assert located_keep.revision != "excluded-or-deleted"

    watch_dirs = discover_watch_directories([alias])
    assert all("draft/" not in str(d) and not str(d).endswith("/draft") for d in watch_dirs)
    assert any(str(d).endswith("/drafts") for d in watch_dirs)

    discovered = {(s.repo, s.relative_path) for s in discover_files()}
    assert ("parent", "drafts/b.py") in discovered
    assert ("parent", "draft/a.py") not in discovered
    assert ("child", "src/c.py") in discovered


def test_ast_chunking_handles_decorators_ts_exports_and_rust_pub_fn(tmp_path: Path) -> None:
    py_src = _make_source(
        tmp_path,
        "svc.py",
        "from dataclasses import dataclass\n\n@dataclass\nclass Ledger:\n    total: int\n\n@staticmethod\ndef compute_total(x):\n    return x + 1\n",
    )
    py_chunks = chunk_source(py_src)
    assert {"Ledger", "compute_total"} <= {c.symbol for c in py_chunks}

    ts_src = _make_source(
        tmp_path,
        "client.ts",
        "export interface Summary { total: number }\n\nexport async function submitOrder() { return 1; }\n",
    )
    ts_chunks = chunk_source(ts_src)
    assert {"Summary", "submitOrder"} <= {c.symbol for c in ts_chunks}

    rs_src = _make_source(
        tmp_path,
        "matcher.rs",
        "pub struct Slot { qty: u64 }\n\npub fn match_order(slot: &Slot) -> u64 { slot.qty }\n",
    )
    rs_chunks = chunk_source(rs_src)
    assert {"Slot", "match_order"} <= {c.symbol for c in rs_chunks}


def test_long_single_line_retains_all_token_windows(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(config, "MAX_CHUNK_TOKENS", 64)
    tokens = [f"token_{i:04d}" for i in range(180)]
    long_line = " ".join(tokens) + "\n"
    src = _make_source(tmp_path, "single_line.txt", long_line)
    chunks = chunk_source(src)
    assert len(chunks) >= 3
    joined = " ".join(c.content for c in chunks)
    assert "token_0000" in joined
    assert "token_0179" in joined


def test_crlf_files_produce_stable_lf_hashes(tmp_path: Path) -> None:
    root = tmp_path / "crlf"
    root.mkdir()
    f = root / "mod.py"
    f.write_bytes(b"def alpha():\r\n    return 1\r\n")
    src = SourceFile("app", root.resolve(), f.resolve(), "mod.py", "test", False)
    chunks = chunk_source(src)
    assert len(chunks) == 1
    assert "\r" not in chunks[0].content
    assert chunks[0].symbol == "alpha"
    assert os.path.samefile(src.path, f)
