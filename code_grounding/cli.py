from __future__ import annotations

import argparse
import json
import signal
import threading
import time
from pathlib import Path

from watchfiles import Change, DefaultFilter, watch

from . import config
from .chunking import (
    EXCLUDED_DIRS,
    discover_watch_directories,
    eligible_path,
    eligible_path_shape,
    locate_source,
)
from .indexer import Indexer
from .search import SearchEngine


def cmd_build() -> int:
    indexer = Indexer()
    try:
        print(json.dumps(indexer.build(), indent=2))
        return 0
    finally:
        indexer.close()


def cmd_validate(generation: str) -> int:
    indexer = Indexer()
    try:
        print(json.dumps(indexer.validate_generation(generation), indent=2))
        return 0
    finally:
        indexer.close()


def cmd_activate(generation: str) -> int:
    indexer = Indexer()
    try:
        print(json.dumps(indexer.activate_generation(generation), indent=2))
        return 0
    finally:
        indexer.close()


def cmd_rollback(generation: str) -> int:
    indexer = Indexer()
    try:
        print(json.dumps(indexer.rollback_generation(generation), indent=2))
        return 0
    finally:
        indexer.close()


def cmd_reconcile() -> int:
    indexer = Indexer()
    try:
        print(json.dumps(indexer.reconcile(), indent=2))
        return 0
    finally:
        indexer.close()


def cmd_status() -> int:
    engine = SearchEngine()
    try:
        print(json.dumps(engine.status(), indent=2))
        return 0
    finally:
        engine.close()


def cmd_watch() -> int:
    indexer = Indexer()
    stop_event = threading.Event()
    default_filter = DefaultFilter(ignore_dirs=tuple(sorted(EXCLUDED_DIRS)))

    def _handle_stop(_signum, _frame) -> None:
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle_stop)
        except (ValueError, OSError):
            pass

    def watch_filter(change: Change, raw_path: str) -> bool:
        if not default_filter(change, raw_path):
            return False
        path = Path(raw_path).resolve(strict=False)
        return any(
            eligible_path_shape(path, root.resolve())
            for root in config.ROOTS.values()
            if root.exists()
        )

    try:
        vector_result = indexer.reconcile_vector_ids()
        print(json.dumps({"event": "vector_id_reconcile", **vector_result}), flush=True)
        content_result = indexer.reconcile()
        print(json.dumps({"event": "startup_content_reconcile", **content_result}), flush=True)
        vector_result = indexer.reconcile_vector_ids()
        print(json.dumps({"event": "post_content_vector_reconcile", **vector_result}), flush=True)
        last_reconcile = time.monotonic()
        while not stop_event.is_set():
            watch_directories = discover_watch_directories()
            if not watch_directories:
                raise RuntimeError("no eligible repository directories to watch")
            print(
                json.dumps(
                    {
                        "event": "watch_subscriptions",
                        "directories": len(watch_directories),
                        "recursive": False,
                    }
                ),
                flush=True,
            )
            cycle_started = time.monotonic()
            for changes in watch(
                *[str(path) for path in watch_directories],
                debounce=1000,
                step=500,
                rust_timeout=5000,
                yield_on_timeout=True,
                recursive=False,
                ignore_permission_denied=True,
                watch_filter=watch_filter,
                stop_event=stop_event,
            ):
                # Deduplicate changed paths and inspect current disk state so unordered
                # add+delete bursts are always handled deterministically.
                changed_paths = sorted({Path(raw_path) for _, raw_path in changes}, key=str)
                metadata_cache: dict[Path, tuple[str, bool]] = {}
                for path in changed_paths:
                    source = locate_source(path, metadata_cache)
                    if source is None:
                        continue
                    result = indexer.update_source(source)
                    print(json.dumps({"event": "watch_update", **result}), flush=True)
                if time.monotonic() - last_reconcile >= 600:
                    result = indexer.reconcile()
                    print(json.dumps({"event": "integrity_reconcile", **result}), flush=True)
                    vector_result = indexer.reconcile_vector_ids()
                    print(json.dumps({"event": "vector_id_reconcile", **vector_result}), flush=True)
                    last_reconcile = time.monotonic()
                if time.monotonic() - cycle_started >= 600 or stop_event.is_set():
                    break
    finally:
        indexer.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local hybrid code grounding")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build")
    for command in ("validate", "activate", "rollback"):
        generation_parser = sub.add_parser(command)
        generation_parser.add_argument("generation")
    sub.add_parser("reconcile")
    sub.add_parser("watch")
    sub.add_parser("status")
    args = parser.parse_args(argv)
    handlers = {
        "build": cmd_build,
        "reconcile": cmd_reconcile,
        "watch": cmd_watch,
        "status": cmd_status,
    }
    if args.command == "validate":
        return cmd_validate(args.generation)
    if args.command == "activate":
        return cmd_activate(args.generation)
    if args.command == "rollback":
        return cmd_rollback(args.generation)
    return handlers[args.command]()


if __name__ == "__main__":
    raise SystemExit(main())
