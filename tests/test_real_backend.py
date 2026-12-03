"""Every tool against the real backend (MA-1, MA-8, MA-18, MA-20, MA-28).

Needs a local backend with the test identity on, on a throwaway database:
RUNPURE_TEST_BACKEND_URL, LOCAL_MCP_SECRET and LOCAL_MCP_TEST_USER. RUNPURE_TEST_APP_URL (the app's path to the same
account) adds the check that the app and the server share one list. The account's list is cleared.
"""

from __future__ import annotations

import asyncio
import os
import socket
import sys
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx2
import jwt
import pytest

from runpure_ff_ai_mcp.agent.loop import Agent, Outcome
from runpure_ff_ai_mcp.agent.session import open_session
from runpure_ff_ai_mcp.graphql_client.client import BackendError, CallLog, GraphQLClient
from runpure_ff_ai_mcp.graphql_client.credentials import LocalTestAccount
from runpure_ff_ai_mcp.graphql_client.registry import OPERATIONS
from runpure_ff_ai_mcp.tracing.record import Recorder

from .fakes import ScriptedModel, asks, says
from .support import URL, connected, http_for, make_app, running

BACKEND = os.environ.get("RUNPURE_TEST_BACKEND_URL", "")
pytestmark = [
    pytest.mark.anyio,
    pytest.mark.backend,
    pytest.mark.skipif(not BACKEND, reason="RUNPURE_TEST_BACKEND_URL is not set"),
]


def account() -> LocalTestAccount:
    return LocalTestAccount(os.environ["LOCAL_MCP_SECRET"], os.environ["LOCAL_MCP_TEST_USER"])


async def direct(name: str, variables: dict[str, Any], url: str = BACKEND) -> Any:
    """The same operation without any code of the server."""
    async with httpx2.AsyncClient(trust_env=False) as http:
        response = await http.post(
            url,
            json={
                "variables": variables,
                "extensions": {"persistedQuery": {"version": 1, "sha256Hash": OPERATIONS[name].sha256}},
            },
            headers={"authorization": f"Bearer {account().bearer_token()}"},
        )
    return response.json()["data"][name[0].lower() + name[1:]]


async def test_reads_equal_the_direct_queries(tmp_path: Path) -> None:
    since = (datetime.now(UTC).date() - timedelta(days=60)).isoformat()
    top = {
        "metrics": ["TARGETS"],
        "groupBy": "TOTAL",
        "sortBy": "TARGETS",
        "positions": ["WR"],
        "lastWeeks": 4,
        "limit": 5,
    }
    async with connected(make_app(GraphQLClient(BACKEND, account()), tmp_path)) as client:
        for tool, arguments, name, variables in [
            ("find_players", {"name": "mah"}, "SearchPlayers", {"name": "mah", "limit": 20}),
            (
                "find_players",
                {"team": "KC", "position": "DEF"},
                "SearchPlayers",
                {"team": "KC", "position": "DEF", "limit": 20},
            ),
            (
                "player_stats",
                {
                    "metrics": ["TARGETS"],
                    "group_by": "TOTAL",
                    "sort_by": "TARGETS",
                    "positions": ["WR"],
                    "last_weeks": 4,
                    "limit": 5,
                },
                "PlayerStats",
                {"input": top},
            ),
            (
                "player_stats",
                {
                    "metrics": ["POINTS_ALLOWED"],
                    "group_by": "WEEK",
                    "player_ids": ["DEF-KC"],
                    "from_week": 1,
                    "to_week": 3,
                },
                "PlayerStats",
                {
                    "input": {
                        "metrics": ["POINTS_ALLOWED"],
                        "groupBy": "WEEK",
                        "playerIds": ["DEF-KC"],
                        "fromWeek": 1,
                        "toWeek": 3,
                    }
                },
            ),
        ]:
            result = await client.call_tool(tool, arguments)
            assert not result.is_error
            assert result.structured_content == await direct(name, variables)

        found = (await direct("SearchPlayers", {"team": "KC", "limit": 50}))["items"]
        wanted = [player["id"] for player in found if player["id"] != "DEF-KC"][:20] + ["DEF-KC"]
        await client.call_tool("clear_watch_list", {})
        added = await client.call_tool("add_to_watch_list", {"player_ids": wanted})
        assert added.structured_content["status"] == "applied"
        listed = await client.call_tool("get_watch_list", {})
        assert listed.structured_content["watch_list"] == await direct("WatchList", {})
        changes = (await client.call_tool("watch_list_changes", {"since": since})).structured_content
        injury = await direct("InjuryHistory", {"playerIds": wanted, "since": since, "changesOnly": True})
        depth = await direct("DepthChartHistory", {"playerIds": wanted, "since": since})
        for part, players in (("injury", injury["players"]), ("depth_chart", depth["players"])):
            expected = {player["playerId"]: player for player in players}
            returned = {player["playerId"]: player for player in changes[part]}
            assert returned
            assert all(expected[player_id] == player for player_id, player in returned.items())
            left_out = {text.rsplit("(", 1)[1].rstrip(")") for text in changes["left_out"]}
            assert set(expected) - set(returned) <= left_out
        assert changes["not_covered"] == ["DEF-KC"]
        assert (await client.call_tool("clear_watch_list", {})).structured_content["watch_list"] == []


async def test_a_real_refusal_keeps_its_code_and_changes_nothing(tmp_path: Path) -> None:
    async with connected(make_app(GraphQLClient(BACKEND, account()), tmp_path)) as client:
        await client.call_tool("clear_watch_list", {})
        result = await client.call_tool("add_to_watch_list", {"player_ids": ["DEF-KC", "no-such-id"]})
        assert result.structured_content["error"]["code"] == "NOT_FOUND"
        assert (await client.call_tool("get_watch_list", {})).structured_content["watch_list"] == []


@pytest.mark.parametrize("part", ["sub", "aud", "iss", "expired", "too long"])
async def test_a_wrong_local_token_is_refused(part: str) -> None:
    now = int(time.time())
    claims: dict[str, Any] = {
        "iss": "runpure-local-dev",
        "aud": "runpure-ff-backend",
        "sub": os.environ["LOCAL_MCP_TEST_USER"],
        "iat": now,
        "exp": now + 60,
    }
    if part == "expired":
        claims["iat"], claims["exp"] = now - 100, now - 10
    elif part == "too long":
        claims["exp"] = now + 3600
    else:
        claims[part] = "another"

    class Wrong:
        def bearer_token(self) -> str:
            return jwt.encode(claims, os.environ["LOCAL_MCP_SECRET"], algorithm="HS256")

    with pytest.raises(BackendError) as caught:
        await GraphQLClient(BACKEND, Wrong()).run("WatchList", {}, CallLog())
    assert caught.value.code == "SIGN_IN_FAILED"


@pytest.mark.skipif(not os.environ.get("RUNPURE_TEST_APP_URL"), reason="RUNPURE_TEST_APP_URL is not set")
async def test_the_app_path_and_the_server_share_one_list(tmp_path: Path) -> None:
    app_url = os.environ["RUNPURE_TEST_APP_URL"]
    async with connected(make_app(GraphQLClient(BACKEND, account()), tmp_path)) as client:
        await client.call_tool("clear_watch_list", {})
        await client.call_tool("add_to_watch_list", {"player_ids": ["DEF-KC"]})
        assert [entry["playerId"] for entry in await direct("WatchList", {}, app_url)] == ["DEF-KC"]
        await direct("AddToWatchList", {"playerIds": ["DEF-DAL"]}, app_url)
        seen = (await client.call_tool("get_watch_list", {})).structured_content["watch_list"]
        assert {entry["playerId"] for entry in seen} == {"DEF-KC", "DEF-DAL"}
        await client.call_tool("clear_watch_list", {})
        assert await direct("WatchList", {}, app_url) == []


async def test_an_approved_change_end_to_end_with_a_scripted_model(tmp_path: Path) -> None:
    model = ScriptedModel(
        asks(("find_players", {"team": "KC", "position": "DEF"})),
        asks(("add_to_watch_list", {"player_ids": ["DEF-KC", "DEF-DAL"]})),
        says("planned"),
        says("Both are on your list."),
        asks(("remove_from_watch_list", {"player_ids": ["DEF-KC"]})),
        says("planned"),
    )
    answers = ["yes", "no"]

    async def ask(_prompt: str) -> str:
        return answers.pop(0)

    app = make_app(GraphQLClient(BACKEND, account()), tmp_path)
    async with running(app), open_session(f"{URL}/mcp-server", http_for(app)) as session:
        await session.call("clear_watch_list", {}, "")
        agent = Agent(model, session, ask, Recorder(tmp_path), date(2026, 12, 3))
        assert (await agent.handle("watch both")).outcome is Outcome.APPLIED
        assert {entry["playerId"] for entry in await direct("WatchList", {})} == {"DEF-KC", "DEF-DAL"}
        assert (await agent.handle("drop the Chiefs")).outcome is Outcome.DECLINED
        assert {entry["playerId"] for entry in await direct("WatchList", {})} == {"DEF-KC", "DEF-DAL"}
        await session.call("clear_watch_list", {}, "")


def places(folder: Path, trace_id: str) -> list[str]:
    """Where a run's files are."""
    return sorted(file.relative_to(folder).parts[0] for file in folder.rglob(f"{trace_id}.jsonl"))


@asynccontextmanager
async def server_program(traces: Path) -> AsyncGenerator[str]:
    """The server as its own program, started the way the README says, on a free local port."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
    settings = {"RUNPURE_BACKEND_URL": BACKEND, "RUNPURE_MCP_PORT": str(port), "RUNPURE_TRACE_FOLDER": str(traces)}
    program = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "runpure_ff_ai_mcp.mcp_server", env={**os.environ, **settings},
        stderr=asyncio.subprocess.DEVNULL,
    )  # fmt: skip
    try:
        async with asyncio.timeout(20):
            while True:
                try:
                    _, writer = await asyncio.open_connection("127.0.0.1", port)
                except OSError:
                    await asyncio.sleep(0.1)
                    continue
                writer.close()
                break
        yield f"http://127.0.0.1:{port}/mcp-server"
    finally:
        program.terminate()
        await program.wait()


async def test_the_server_program_and_agent_work_over_a_port(tmp_path: Path) -> None:
    model = ScriptedModel(
        asks(("find_players", {"team": "KC", "limit": 50})),
        asks(("add_to_watch_list", {"player_ids": ["DEF-KC", "DEF-DAL"]})),
        says("planned"),
        says("Both are on your list."),
        asks(("clear_watch_list", {})),
        says("planned"),
        asks(("watch_list_changes", {})),
        says("No changes are covered."),
    )
    answers = ["yes", "no"]

    async def ask(_prompt: str) -> str:
        return answers.pop(0)

    async with server_program(tmp_path) as url, open_session(url) as session:
        await session.call("clear_watch_list", {}, "")
        agent = Agent(model, session, ask, Recorder(tmp_path), date(2026, 12, 3))
        changed = await agent.handle("watch both")
        assert (changed.outcome, changed.trace_problem) == (Outcome.APPLIED, None)
        assert {entry["playerId"] for entry in await direct("WatchList", {})} == {"DEF-KC", "DEF-DAL"}
        assert (await agent.handle("clear it")).outcome is Outcome.DECLINED
        assert (await agent.handle("what changed?")).outcome is Outcome.ANSWERED
        assert {entry["playerId"] for entry in await direct("WatchList", {})} == {"DEF-KC", "DEF-DAL"}
        # one run, two programs, one trace id
        assert places(tmp_path, changed.trace_id)[-1] == "server"
        assert len(places(tmp_path, changed.trace_id)) == 2
        await session.call("clear_watch_list", {}, "")
