#!/usr/bin/env python3
"""Validate the stdio MCP server and one live gateway-backed tool call."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def run(query: str, path_prefix: str | None) -> None:
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", "code_grounding.mcp"],
    )
    async with stdio_client(parameters) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            tool_names = [tool.name for tool in tools.tools]
            resources = await session.list_resources()
            resource_uris = [str(resource.uri) for resource in resources.resources]
            templates = await session.list_resource_templates()
            template_uris = [str(template.uriTemplate) for template in templates.resourceTemplates]
            expected = {
                "repo_search",
                "repo_read",
                "repo_find_symbol",
                "repo_impact",
                "repo_index_status",
            }
            missing = expected.difference(tool_names)
            if missing:
                raise RuntimeError(f"missing MCP tools: {sorted(missing)}")
            if "repo-grounding://status" not in resource_uris:
                raise RuntimeError(f"missing repo-grounding status resource: {resource_uris}")
            expected_templates = {
                "repo-grounding://search/{query}",
                "repo-grounding://symbol/{symbol}",
                "repo-grounding://chunk/{chunk_id}",
                "repo-grounding://impact/{target}",
            }
            missing_templates = expected_templates.difference(template_uris)
            if missing_templates:
                raise RuntimeError(
                    f"missing MCP resource templates: {sorted(missing_templates)} actual={template_uris}"
                )
            args: dict[str, object] = {"query": query, "top_k": 3}
            if path_prefix:
                args["path_prefix"] = path_prefix
            result = await session.call_tool("repo_search", args)
            if result.isError:
                raise RuntimeError(f"repo_search failed: {result.content}")
            serialized = [item.model_dump(mode="json") for item in result.content]
            print(
                json.dumps(
                    {
                        "tools": tool_names,
                        "resources": resource_uris,
                        "resource_templates": template_uris,
                        "repo_search": serialized,
                    },
                    indent=2,
                )
            )


def main() -> None:
    ap = argparse.ArgumentParser(description="Smoke-test code-grounding stdio MCP server.")
    ap.add_argument("--query", default="Where is `settle_invoice` implemented?")
    ap.add_argument("--path-prefix", default=None)
    args = ap.parse_args()
    asyncio.run(run(args.query, args.path_prefix))


if __name__ == "__main__":
    main()
