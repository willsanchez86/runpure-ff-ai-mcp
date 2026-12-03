"""Runs the whole HTTP application in this process: no port, no network between client and server."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx2
from mcp.client.client import Client
from mcp.client.streamable_http import streamable_http_client
from starlette.types import ASGIApp

from runpure_ff_ai_mcp.graphql_client.client import GraphQLClient
from runpure_ff_ai_mcp.mcp_server.app import build_app
from runpure_ff_ai_mcp.mcp_server.settings import read_settings

URL = "http://127.0.0.1:8190"


@asynccontextmanager
async def running(app: ASGIApp) -> AsyncGenerator[None]:
    """Start and stop the application the way a web server does."""
    to_app: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    from_app: asyncio.Queue[Any] = asyncio.Queue()
    lifespan: Any = app({"type": "lifespan", "asgi": {"version": "3.0"}}, to_app.get, from_app.put)
    task: asyncio.Task[None] = asyncio.create_task(lifespan)
    await to_app.put({"type": "lifespan.startup"})
    assert (await from_app.get())["type"] == "lifespan.startup.complete"
    try:
        yield
    finally:
        await to_app.put({"type": "lifespan.shutdown"})
        await from_app.get()
        await task


def make_app(client: GraphQLClient, traces: Path, **env: str) -> ASGIApp:
    """The application with test settings."""
    base = {"RUNPURE_TRACE_FOLDER": str(traces), "RUNPURE_MCP_REQUESTS_PER_MINUTE": "5000"}
    return build_app(read_settings({**base, **env}), client)


def http_for(app: ASGIApp, headers: dict[str, str] | None = None) -> httpx2.AsyncClient:
    """An HTTP client that calls the application directly."""
    return httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url=URL, headers=headers or {})


@asynccontextmanager
async def connected(app: ASGIApp, headers: dict[str, str] | None = None) -> AsyncGenerator[Client]:
    """A real MCP client connected to the application."""
    async with (
        running(app),
        http_for(app, headers) as http,
        Client(streamable_http_client(f"{URL}/mcp-server", http_client=http)) as client,
    ):
        yield client
