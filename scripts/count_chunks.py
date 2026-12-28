#!/usr/bin/env python3
"""Count the filtered corpus and planned chunks without calling model services."""

from __future__ import annotations

import json
import time
from collections import Counter

from code_grounding.chunking import chunk_source, discover_files


def main() -> None:
    started = time.monotonic()
    file_count = 0
    chunk_count = 0
    bytes_count = 0
    repositories: Counter[str] = Counter()
    largest: list[tuple[int, str, str]] = []
    for source in discover_files():
        chunks = chunk_source(source)
        size = source.path.stat().st_size
        file_count += 1
        chunk_count += len(chunks)
        bytes_count += size
        repositories[source.repo] += len(chunks)
        largest.append((len(chunks), source.repo, source.relative_path))
        largest = sorted(largest, reverse=True)[:10]
        if len(chunks) >= 50:
            print(
                json.dumps(
                    {
                        "event": "large_file",
                        "chunks": len(chunks),
                        "repo": source.repo,
                        "path": source.relative_path,
                        "bytes": size,
                    }
                ),
                flush=True,
            )
        if file_count % 1_000 == 0:
            print(
                json.dumps(
                    {
                        "files": file_count,
                        "chunks": chunk_count,
                        "elapsed_seconds": round(time.monotonic() - started, 1),
                    }
                ),
                flush=True,
            )
    print(
        json.dumps(
            {
                "files": file_count,
                "chunks": chunk_count,
                "bytes": bytes_count,
                "repository_chunks": dict(repositories),
                "largest_files": [
                    {"chunks": count, "repo": repo, "path": path}
                    for count, repo, path in largest
                ],
                "elapsed_seconds": round(time.monotonic() - started, 2),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
