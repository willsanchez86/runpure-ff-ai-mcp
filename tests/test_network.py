"""The real MCP client, the real web server and a real local port (MA-28, spec section 4.3).

Every other test runs the application without a port, which says nothing about the network.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
from mcp.client.client import Client
from mcp.client.streamable_http import streamable_http_client

from runpure_ff_ai_mcp.agent.loop import Agent, Outcome
from runpure_ff_ai_mcp.agent.session import EXPECTED_TOOLS, open_session
from runpure_ff_ai_mcp.mcp_server.http import in_chunks
from runpure_ff_ai_mcp.tracing.record import Recorder

from .fakes import FakeBackend, ScriptedModel, asks, says, search_reply
from .support import serving
from .test_agent import TODAY

pytestmark = pytest.mark.anyio
NEW = {"mcp-protocol-version": "2026-07-28"}
OLD = {"mcp-protocol-version": "2025-06-18"}


async def raw_reply(url: str, body: object, headers: dict[str, str]) -> tuple[bytes, bytes]:
    """The bytes as they arrive, with no HTTP library in between."""
    port, path = int(url.split(":")[2].split("/")[0]), "/" + url.split("/", 3)[3]
    data = json.dumps(body).encode()
    lines = [
        f"POST {path} HTTP/1.1", f"host: 127.0.0.1:{port}", "content-type: application/json",
        "accept: application/json, text/event-stream", f"content-length: {len(data)}", "connection: close",
        *[f"{name}: {value}" for name, value in headers.items()],
    ]  # fmt: skip
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write("\r\n".join(lines).encode() + b"\r\n\r\n" + data)
    await writer.drain()
    async with asyncio.timeout(5):
        received = await reader.read()
    writer.close()
    head, _, rest = received.partition(b"\r\n\r\n")
    return head.lower(), rest


def unchunk(body: bytes) -> bytes:
    """Read chunked framing strictly; anything else is an error."""
    result = b""
    while True:
        size, _, body = body.partition(b"\r\n")
        length = int(size, 16)
        result, after = result + body[:length], body[length:]
        assert after.startswith(b"\r\n")
        if length == 0:
            assert after == b"\r\n"
            return result
        body = after[2:]


@pytest.mark.parametrize("mode", ["auto", "legacy", "2026-07-28"])
async def test_the_mcp_client_lists_reads_and_changes_over_a_port(tmp_path: Path, mode: str) -> None:
    backend = FakeBackend(["x"])
    backend.replies["SearchPlayers"] = search_reply(*[f"00-{number}" for number in range(50)])
    async with (
        serving(backend.client(), tmp_path) as url,
        httpx2.AsyncClient(timeout=5, trust_env=False) as http,
        Client(streamable_http_client(url, http_client=http), mode=mode) as client,
    ):
        assert {tool.name for tool in (await client.list_tools()).tools} == EXPECTED_TOOLS
        found = await client.call_tool("find_players", {"name": "found", "limit": 50})
        assert len(found.structured_content["items"]) == 50
        added = await client.call_tool("add_to_watch_list", {"player_ids": ["a"]})
        assert added.structured_content["status"] == "applied"
        assert (await client.call_tool("add_to_watch_list", {"player_ids": []})).is_error
        cleared = await client.call_tool("clear_watch_list", {})
        assert cleared.structured_content["watch_list"] == []


@pytest.mark.parametrize("headers", [{}, OLD, NEW])
@pytest.mark.parametrize("method", ["tools/list", "server/discover", "initialize", "no/such"])
async def test_reply_bytes_are_framed_as_they_are_labeled(tmp_path: Path, method: str, headers: dict[str, str]) -> None:
    async with serving(FakeBackend().client(), tmp_path) as url:
        message: dict[str, Any] = {"jsonrpc": "2.0", "id": 1, "method": method, "params": {}}
        head, body = await raw_reply(url, message, headers)
    assert b"transfer-encoding: chunked" in head
    assert b"content-length" not in head
    assert json.loads(unchunk(body))


async def test_the_servers_own_refusals_are_framed_too(tmp_path: Path) -> None:
    async with serving(FakeBackend().client(), tmp_path, RUNPURE_MCP_REQUESTS_PER_MINUTE="1") as url:
        message: dict[str, Any] = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
        await raw_reply(url, message, NEW)
        head, body = await raw_reply(url, message, NEW)
    assert head.startswith(b"http/1.1 429")
    assert json.loads(unchunk(body)) == {"error": "too many requests"}


async def test_the_agent_makes_an_approved_change_over_a_port(tmp_path: Path) -> None:
    backend = FakeBackend(["x"])
    model = ScriptedModel(
        asks(("get_watch_list", {})), asks(("add_to_watch_list", {"player_ids": ["a", "b"]})), says(""), says("Done."),
        asks(("clear_watch_list", {})), says(""),
    )  # fmt: skip
    answers = ["yes", "no"]

    async def ask(_prompt: str) -> str:
        return answers.pop(0)

    async with serving(backend.client(), tmp_path) as url, open_session(url) as session:
        agent = Agent(model, session, ask, Recorder(tmp_path), TODAY)
        changed = await agent.handle("add both")
        assert (changed.outcome, changed.answer, backend.entries) == (Outcome.APPLIED, "Done.", ["x", "a", "b"])
        assert (await agent.handle("clear it")).outcome is Outcome.DECLINED
    assert backend.entries == ["x", "a", "b"]


@pytest.mark.parametrize(("method", "status"), [("HEAD", 200), ("POST", 204), ("GET", 304)])
def test_replies_without_a_body_keep_their_headers(method: str, status: int) -> None:
    start = {"type": "http.response.start", "status": status, "headers": [(b"content-length", b"0")]}
    assert in_chunks(start, method) == start
