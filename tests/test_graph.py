from __future__ import annotations

from pathlib import Path

import pytest

from code_grounding.chunking import SourceFile
from code_grounding.graph import extract_graph, impact, replace_file_graph
from code_grounding.indexer import initialize_db


def _source(tmp_path: Path, name: str, text: str, *, repo: str = "repo") -> SourceFile:
    root = tmp_path / repo
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return SourceFile(repo, root.resolve(), path.resolve(), name, "test", False)


def test_python_graph_extracts_definitions_imports_and_calls(tmp_path: Path) -> None:
    source = _source(
        tmp_path,
        "pkg/service.py",
        "from pkg.math import add\n\ndef calculate(value):\n    return add(value, 1)\n",
    )
    symbols, references = extract_graph(source)
    assert {symbol.name for symbol in symbols} == {"calculate"}
    assert any(ref.kind == "import" and ref.target == "pkg.math" for ref in references)
    assert any(ref.kind == "call" and ref.target == "add" for ref in references)


@pytest.mark.parametrize(
    ("name", "text", "definition", "import_target", "call_target"),
    [
        (
            "src/service.ts",
            "import { helper } from './helper'\nexport function run() { return helper() }\n",
            "run",
            "./helper",
            "helper",
        ),
        (
            "src/service.js",
            "import { helper } from './helper.js'\nexport function run() { return helper() }\n",
            "run",
            "./helper.js",
            "helper",
        ),
        (
            "src/service.rs",
            "use crate::helper;\npub struct Engine;\nimpl Engine { pub fn run(&self) { helper(); } }\n",
            "Engine.run",
            "crate::helper",
            "helper",
        ),
    ],
)
def test_supported_graph_languages_and_rust_impl_scoping(
    name: str, text: str, definition: str, import_target: str, call_target: str, tmp_path: Path
) -> None:
    source = _source(tmp_path, name, text)
    symbols, references = extract_graph(source)
    assert definition in {symbol.name for symbol in symbols}
    assert any(ref.kind == "import" and ref.target == import_target for ref in references)
    assert any(ref.kind == "call" and ref.target == call_target for ref in references)


def test_relative_python_import_resolution_and_multi_repo_isolation(tmp_path: Path) -> None:
    db_path = tmp_path / "index-20260814T120000Z.sqlite3"
    conn = initialize_db(
        db_path,
        "20260814T120000Z",
        "local_code_chunks_20260814t120000z",
    )
    limits = _source(tmp_path, "pkg/limits.py", "def check_cap(x):\n    return x > 0\n", repo="alpha")
    ledger = _source(
        tmp_path,
        "pkg/ledger.py",
        "from .limits import check_cap\n\ndef settle_tx(x):\n    return check_cap(x)\n",
        repo="alpha",
    )
    app_a = _source(
        tmp_path,
        "app.py",
        "from pkg.ledger import settle_tx\n\ndef run_a():\n    return settle_tx(1)\n",
        repo="alpha",
    )
    test_a = _source(
        tmp_path,
        "tests/test_ledger.py",
        "from pkg.ledger import settle_tx\n\ndef test_settle():\n    assert settle_tx(1)\n",
        repo="alpha",
    )
    # Second repo shares `app.py` filename and has a symbol with `_` to test LIKE escaping & repo isolation.
    app_b = _source(
        tmp_path,
        "app.py",
        "def settleXtx():\n    return unrelated_call()\n",
        repo="beta",
    )

    for src in (limits, ledger, app_a, test_a, app_b):
        replace_file_graph(conn, src, "2026-08-14T12:00:00+00:00")
        st = src.path.stat()
        conn.execute(
            "INSERT INTO files VALUES(?,?,?,?,?,?)",
            (src.repo, src.relative_path, st.st_size, st.st_mtime_ns, "h", "now"),
        )
    conn.commit()

    # repo=None must NOT confuse `settle_tx` with `settleXtx` (LIKE `_` escaped)
    # and must NOT leak `beta/app.py` outbound calls into `alpha`.
    res = impact(conn, "settle_tx", repo=None, max_depth=2)
    file_res = impact(conn, "pkg/ledger.py", repo="alpha", max_depth=1)
    conn.close()

    assert res["resolution"] == "exact"
    assert [d["repo"] for d in res["definitions"]] == ["alpha"]
    assert any("pkg/limits.py" in e["resolved_paths"] for e in res["outbound"])
    assert not any(e["repo"] == "beta" for e in res["outbound"])
    assert any(item["path"] == "tests/test_ledger.py" for item in res["tests"])
    assert any(item["path"] == "app.py" and item["repo"] == "alpha" for item in res["inbound"])

    # File-level impact resolves relative Python import `from .limits import check_cap` -> `pkg/limits.py`.
    file_imports = [e for e in file_res["outbound"] if e["kind"] == "import"]
    assert any("pkg/limits.py" in e["resolved_paths"] for e in file_imports)
