"""The agent's only way to the data: the MCP server's seven tools."""

from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Protocol, cast

import httpx2
from mcp.client.client import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult, TextContent

from .plan import WRITE_TOOLS

READ_TOOLS = frozenset({"find_players", "player_stats", "get_watch_list", "watch_list_changes"})
EXPECTED_TOOLS = READ_TOOLS | frozenset(WRITE_TOOLS)
TOOL_SECONDS = 35.0


@dataclass(frozen=True)
class GraphQLCall:
    """One backend call the server made, without its data."""

    operation: str
    ms: int
    outcome: str


@dataclass(frozen=True)
class ToolReply:
    """A tool's result."""

    text: str
    data: dict[str, Any]
    is_error: bool
    code: str | None
    graphql: tuple[GraphQLCall, ...] = ()


class ToolSession(Protocol):
    """What the agent needs from the server."""

    @property
    def model_tools(self) -> list[dict[str, Any]]:
        """The tools, as the model is told about them."""
        ...

    async def call(self, name: str, arguments: dict[str, Any], traceparent: str) -> ToolReply:
        """Call one tool."""
        ...


class McpSession:
    """The real server."""

    def __init__(self, client: Client, model_tools: list[dict[str, Any]], trace: dict[str, str]) -> None:
        self._client = client
        self._model_tools = model_tools
        self._trace = trace

    @property
    def model_tools(self) -> list[dict[str, Any]]:
        """The tools, as the model is told about them."""
        return self._model_tools

    async def call(self, name: str, arguments: dict[str, Any], traceparent: str) -> ToolReply:
        """Call one tool. A lost connection is an error result, so a change can still be checked."""
        self._trace["traceparent"] = traceparent
        try:
            result = await self._client.call_tool(name, arguments, read_timeout_seconds=TOOL_SECONDS)
        except Exception as error:
            text = json.dumps({"error": {"code": "SERVER_UNREACHABLE", "message": type(error).__name__}})
            return ToolReply(text, {}, True, "SERVER_UNREACHABLE")
        return read_result(result)


def read_result(result: CallToolResult) -> ToolReply:
    """Read a tool result without trusting its shape."""
    text = "\n".join(part.text for part in result.content if isinstance(part, TextContent))
    structured: Any = cast("Any", result.structured_content)
    data = cast("dict[str, Any]", structured) if isinstance(structured, dict) else {}
    error: Any = data.get("error")
    code = "REFUSED" if result.is_error else None
    if result.is_error and isinstance(error, dict):
        code = str(cast("dict[str, Any]", error).get("code", "REFUSED"))
    calls: list[GraphQLCall] = []
    summary: Any = (result.meta or {}).get("runpure/graphql")
    for item in cast("list[Any]", summary) if isinstance(summary, list) else []:
        if isinstance(item, dict):
            call = cast("dict[str, Any]", item)
            ms = call.get("ms")
            calls.append(
                GraphQLCall(
                    str(call.get("operation"))[:60],
                    ms if isinstance(ms, int) else 0,
                    str(call.get("outcome"))[:40],
                )
            )
    return ToolReply(text, data, result.is_error, code, tuple(calls))


def contract_id(model_tools: list[dict[str, Any]]) -> str:
    """Names this exact set of tools and descriptions."""
    return hashlib.sha256(json.dumps(model_tools, sort_keys=True).encode()).hexdigest()[:12]


@asynccontextmanager
async def open_session(url: str, http: httpx2.AsyncClient | None = None) -> AsyncGenerator[McpSession]:
    """Connect, and refuse a server that doesn't offer exactly the seven tools."""
    trace: dict[str, str] = {}

    async def add_trace(request: httpx2.Request) -> None:  # noqa: RUF029
        if "traceparent" in trace:
            request.headers["traceparent"] = trace["traceparent"]

    client = http or httpx2.AsyncClient(timeout=TOOL_SECONDS, follow_redirects=False, trust_env=False)
    client.event_hooks = {**client.event_hooks, "request": [*client.event_hooks.get("request", []), add_trace]}
    async with client, Client(streamable_http_client(url, http_client=client)) as mcp:
        tools = (await mcp.list_tools()).tools
        names = {tool.name for tool in tools}
        if names != set(EXPECTED_TOOLS) or len(tools) != len(EXPECTED_TOOLS):
            raise RuntimeError("the server doesn't offer exactly the seven expected tools")
        model_tools = [
            {"name": tool.name, "description": tool.description or "", "input_schema": tool.input_schema}
            for tool in sorted(tools, key=lambda item: item.name)
        ]
        yield McpSession(mcp, model_tools, trace)
