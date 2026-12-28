#!/usr/bin/env python3
"""Poll the localhost gateway until a citation path is present or absent."""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request

GATEWAY_URL = os.getenv("CODE_GROUNDING_GATEWAY_URL", "http://127.0.0.1:8765").rstrip("/")


def search(marker: str) -> dict:
    request = urllib.request.Request(
        f"{GATEWAY_URL}/v1/search",
        data=json.dumps(
            {
                "query": f"Where is `{marker}` defined?",
                "top_k": 12,
            }
        ).encode(),
        headers={"content-type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("state", choices=("present", "absent"))
    parser.add_argument("--marker", default="GROUNDING_FRESHNESS_PROBE_7F6C9A")
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args()
    started = time.perf_counter()
    while time.perf_counter() - started <= args.timeout:
        payload = search(args.marker)
        citations = [result["citation"] for result in payload["results"]]
        found = any(args.path in citation for citation in citations)
        if found == (args.state == "present"):
            print(
                json.dumps(
                    {
                        "path": args.path,
                        "state": args.state,
                        "elapsed_seconds": round(time.perf_counter() - started, 3),
                        "citations": citations,
                        "abstain": payload["abstain"],
                    },
                    indent=2,
                )
            )
            return
        time.sleep(0.25)
    raise SystemExit(f"freshness timeout: path={args.path} state={args.state}")


if __name__ == "__main__":
    main()
