"""The seven tools, their errors, HTTP limits and the request log (spec section 4; MA-1, MA-6 to MA-8, MA-19)."""

from __future__ import annotations

import json
import logging
import tomllib
from pathlib import Path
from typing import Any

import anyio
import httpx2
import pytest

from runpure_ff_ai_mcp.graphql_client.client import CallLog
from runpure_ff_ai_mcp.mcp_server import changes
from runpure_ff_ai_mcp.mcp_server.http import SlidingLimit
from runpure_ff_ai_mcp.mcp_server.settings import read_settings
from runpure_ff_ai_mcp.mcp_server.tools import TOOL_NAMES
from runpure_ff_ai_mcp.mcp_server.writes import change_list

from .fakes import FakeBackend, search_reply
from .support import connected, http_for, make_app, running

TRACE = "00-" + "ab" * 16 + "-" + "cd" * 8 + "-01"
pytestmark = pytest.mark.anyio


async def call(backend: FakeBackend, tmp_path: Path, tool: str, **arguments: Any) -> Any:
    async with connected(make_app(backend.client(), tmp_path)) as client:
        return await client.call_tool(tool, arguments)


def saved_files(folder: Path) -> list[tuple[str, str]]:
    return [(file.stem, file.read_text(encoding="utf-8")) for file in folder.rglob("*.jsonl")]


async def test_exactly_seven_tools_with_their_annotations(tmp_path: Path) -> None:
    async with connected(make_app(FakeBackend().client(), tmp_path)) as client:
        tools = (await client.list_tools()).tools
    assert {tool.name for tool in tools} == TOOL_NAMES
    assert len(tools) == 7
    for tool in tools:
        hints = tool.annotations
        assert hints is not None
        assert hints.open_world_hint is False
        is_write = "watch_list" in tool.name and tool.name.startswith(("add", "remove", "clear"))
        assert hints.read_only_hint is not is_write
        if is_write:
            assert hints.destructive_hint is (not tool.name.startswith("add"))
            assert hints.idempotent_hint is True
            assert "Ask the person first" in (tool.description or "")


def test_no_database_driver_is_installed() -> None:
    packages = tomllib.loads(Path("uv.lock").read_text(encoding="utf-8"))["package"]
    names = {package["name"] for package in packages}
    banned = {
        "mysqlclient",
        "pymysql",
        "mysql-connector-python",
        "aiomysql",
        "asyncmy",
        "sqlalchemy",
        "psycopg",
        "asyncpg",
    }
    assert not names & banned


async def test_result_is_what_the_backend_sent(tmp_path: Path) -> None:
    backend = FakeBackend()
    backend.replies["SearchPlayers"] = search_reply("00-1", "00-2")
    result = await call(backend, tmp_path, "find_players", name="found")
    assert result.structured_content == search_reply("00-1", "00-2")({})
    assert backend.calls == [("SearchPlayers", {"name": "found", "team": None, "position": None, "limit": 20})]
    assert result.meta["runpure/graphql"][0]["operation"] == "SearchPlayers"


@pytest.mark.parametrize(
    ("tool", "arguments", "named"),
    [
        ("find_players", {}, "name"),
        ("find_players", {"name": "x"}, "name"),
        ("find_players", {"name": "x" * 65}, "name"),
        ("find_players", {"position": "LB"}, "position"),
        ("find_players", {"team": "kc'; --"}, "team"),
        ("find_players", {"name": "ab", "limit": 51}, "limit"),
        ("add_to_watch_list", {"player_ids": []}, "player_ids"),
        ("add_to_watch_list", {"player_ids": ["a"] * 51}, "player_ids"),
        ("add_to_watch_list", {"player_ids": ["x" * 17]}, "player_ids"),
        ("remove_from_watch_list", {"player_ids": ["bad\nid"]}, "player_ids"),
        ("watch_list_changes", {"since": "yesterday"}, "since"),
        ("player_stats", {"metrics": [], "group_by": "WEEK", "player_ids": ["a"]}, "metrics"),
        ("player_stats", {"metrics": ["FANTASY_POINTS"], "group_by": "WEEK", "player_ids": ["a"]}, "metrics"),
        (
            "player_stats",
            {"metrics": ["TARGETS", "POINTS_ALLOWED"], "group_by": "WEEK", "player_ids": ["a"]},
            "metrics",
        ),
        ("player_stats", {"metrics": ["TARGETS"], "group_by": "SEASON", "player_ids": ["a"]}, "group_by"),
        ("player_stats", {"metrics": ["TARGETS"], "group_by": "WEEK"}, "sort_by"),
        ("player_stats", {"metrics": ["TARGETS"], "group_by": "WEEK", "sort_by": "CARRIES"}, "sort_by"),
        (
            "player_stats",
            {"metrics": ["TARGETS"], "group_by": "WEEK", "player_ids": ["a"], "from_week": 1},
            "from_week",
        ),
        (
            "player_stats",
            {"metrics": ["TARGETS"], "group_by": "WEEK", "player_ids": ["a"], "from_week": 3, "to_week": 2},
            "from_week",
        ),
        (
            "player_stats",
            {
                "metrics": ["TARGETS"],
                "group_by": "WEEK",
                "player_ids": ["a"],
                "from_week": 1,
                "to_week": 2,
                "last_weeks": 2,
            },
            "last_weeks",
        ),
        (
            "player_stats",
            {"metrics": ["TARGETS"], "group_by": "WEEK", "player_ids": ["a"], "last_weeks": 19},
            "last_weeks",
        ),
    ],
)
async def test_bad_arguments_name_the_argument_and_never_reach_the_backend(
    tmp_path: Path, tool: str, arguments: dict[str, Any], named: str
) -> None:
    backend = FakeBackend()
    result = await call(backend, tmp_path, tool, **arguments)
    assert result.is_error
    assert named in result.content[0].text
    assert backend.calls == []


async def test_backend_refusal_is_passed_on_with_its_code(tmp_path: Path) -> None:
    backend = FakeBackend()
    backend.fail["AddToWatchList"] = "LIMIT_REACHED"
    result = await call(backend, tmp_path, "add_to_watch_list", player_ids=["a"])
    assert result.is_error
    assert result.structured_content["error"]["code"] == "LIMIT_REACHED"
    assert backend.writes() == ["AddToWatchList"]


# ------------------------------------------------------------------ writes


@pytest.mark.parametrize(
    ("tool", "arguments", "left"),
    [
        ("add_to_watch_list", {"player_ids": ["c"]}, ["a", "b", "c"]),
        ("remove_from_watch_list", {"player_ids": ["a"]}, ["b"]),
        ("clear_watch_list", {}, []),
    ],
)
async def test_a_write_is_confirmed_by_reading_back(
    tmp_path: Path, tool: str, arguments: dict[str, Any], left: list[str]
) -> None:
    backend = FakeBackend(["a", "b"])
    result = await call(backend, tmp_path, tool, **arguments)
    assert result.structured_content["status"] == "applied"
    assert [entry["playerId"] for entry in result.structured_content["watch_list"]] == left
    assert backend.names()[-1] == "WatchList"


TIMEOUT = httpx2.ReadTimeout("slow")
LOST = httpx2.ReadError("lost")
GARBLED = httpx2.Response(200, text="garbled")


@pytest.mark.parametrize(
    ("problem", "status"),
    [
        (("after_applying", TIMEOUT), "applied"),
        (("after_applying", LOST), "applied"),
        (("after_applying", GARBLED), "applied"),
        # the write could still arrive after the list was read
        (TIMEOUT, "unknown"),
        (LOST, "unknown"),
        # the backend answered, so nothing is still on its way
        (GARBLED, "not_applied"),
        (httpx2.ConnectError("refused"), "not_applied"),
    ],
)
async def test_unclear_write_is_read_once_and_never_retried(problem: Any, status: str) -> None:
    backend = FakeBackend(["a"])
    backend.fail["AddToWatchList"] = [problem]
    result = await change_list(backend.client(), "add", ["b"], CallLog())
    assert result["status"] == status
    assert backend.names() == ["AddToWatchList", "WatchList"]


async def test_unclear_write_that_cannot_be_read_back_is_unknown() -> None:
    backend = FakeBackend(["a"])
    backend.fail["AddToWatchList"] = ("after_applying", TIMEOUT)
    backend.fail["WatchList"] = httpx2.Response(500, json={"error": "x"})
    result = await change_list(backend.client(), "add", ["b"], CallLog())
    assert result["status"] == "unknown"
    assert backend.writes() == ["AddToWatchList"]


async def test_a_confirmed_write_the_list_does_not_show_is_unknown() -> None:
    backend = FakeBackend(["a"])
    backend.replies["AddToWatchList"] = lambda _v: {"changed": ["b"], "unchanged": [], "watchList": []}
    assert (await change_list(backend.client(), "add", ["b"], CallLog()))["status"] == "unknown"


# ----------------------------------------------------------------- changes


def history(backend: FakeBackend, size: int) -> None:
    nothing: list[Any] = []
    coverage = {"first": None, "last": None, "latestReport": None}
    backend.replies["InjuryHistory"] = lambda variables: {
        "notCovered": [item for item in variables["playerIds"] if item.startswith("DEF-")],
        "unknownIds": [],
        "players": [
            {"playerId": item, "name": "n" * size, "coverage": coverage, "weeks": nothing}
            for item in variables["playerIds"]
            if not item.startswith("DEF-")
        ],
    }
    depth = {"firstSnapshot": None, "lastSnapshot": None, "startsAfterSince": False, "unmatchedRows": 0}
    backend.replies["DepthChartHistory"] = lambda variables: {
        "notCovered": [item for item in variables["playerIds"] if item.startswith("DEF-")],
        "unknownIds": [],
        "players": [
            {"playerId": item, "name": "n", "coverage": depth, "baseline": None, "changes": nothing}
            for item in variables["playerIds"]
            if not item.startswith("DEF-")
        ],
    }


async def test_changes_for_500_entries_stay_bounded_and_name_who_was_left_out(tmp_path: Path) -> None:
    backend = FakeBackend([f"00-{number:07d}" for number in range(500)])
    history(backend, 1000)
    result = await call(backend, tmp_path, "watch_list_changes")
    data = result.structured_content
    assert data["truncated"] is True
    assert len(data["injury"]) == len(data["depth_chart"])
    assert len(data["injury"]) + len(data["left_out"]) == 500
    assert "00-0000499" in data["left_out"][-1]
    assert len(json.dumps([data["injury"], data["depth_chart"]])) <= changes.MAX_CHARACTERS + 4_000
    assert len(result.content[0].text) < 70_000
    assert all(len(variables["playerIds"]) <= 50 for name, variables in backend.calls if name != "WatchList")


async def test_changes_report_team_defenses_once_and_read_every_batch(tmp_path: Path) -> None:
    backend = FakeBackend([*[f"00-{number}" for number in range(60)], "DEF-KC"])
    history(backend, 1)
    data = (await call(backend, tmp_path, "watch_list_changes", since="2026-11-01")).structured_content
    assert data["not_covered"] == ["DEF-KC"]
    assert data["truncated"] is False
    assert len(data["injury"]) == 60
    assert backend.names().count("InjuryHistory") == 2
    assert all(variables["changesOnly"] for name, variables in backend.calls if name == "InjuryHistory")


async def test_default_start_is_14_days_before_the_reference_date(tmp_path: Path) -> None:
    backend = FakeBackend(["00-1"])
    history(backend, 1)
    app = make_app(backend.client(), tmp_path, RUNPURE_REFERENCE_DATE="2026-11-20")
    async with connected(app) as client:
        result = await client.call_tool("watch_list_changes", {})
    assert result.structured_content["since"] == "2026-11-06"


# -------------------------------------------------------------------- HTTP


async def post(app: Any, headers: dict[str, str] | None = None, content: bytes = b"{}") -> httpx2.Response:
    base = {"content-type": "application/json", "accept": "application/json, text/event-stream"}
    async with running(app), http_for(app) as http:
        return await http.post("/mcp-server", content=content, headers={**base, **(headers or {})})


async def test_over_the_limit_is_refused_and_logged(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, "runpure.mcp")
    app = make_app(FakeBackend().client(), tmp_path, RUNPURE_MCP_REQUESTS_PER_MINUTE="2")
    async with running(app), http_for(app) as http:
        statuses = [
            (await http.post("/mcp-server", content=b"{}", headers={"traceparent": TRACE})).status_code
            for _ in range(3)
        ]
    assert statuses[-1] == 429
    lines = [json.loads(record.message) for record in caplog.records if record.name == "runpure.mcp"]
    assert len(lines) == 3
    assert lines[-1]["outcome"] == "rate_limited"
    assert all(line["trace"] == "ab" * 16 for line in lines)


def test_the_limit_frees_up_after_a_minute() -> None:
    now = [0.0]
    limit = SlidingLimit(1, lambda: now[0])
    assert limit.allow("a")
    assert not limit.allow("a")
    assert limit.allow("b")
    now[0] = 60.0
    assert limit.allow("a")


@pytest.mark.parametrize("header", [{"host": "evil.example"}, {"origin": "https://evil.example"}])
async def test_foreign_host_and_origin_are_refused(tmp_path: Path, header: dict[str, str]) -> None:
    response = await post(make_app(FakeBackend().client(), tmp_path), header)
    assert response.status_code in (403, 421)


async def test_large_body_is_refused(tmp_path: Path) -> None:
    response = await post(make_app(FakeBackend().client(), tmp_path), content=b"x" * 1_100_000)
    assert response.status_code == 413


@pytest.mark.parametrize(
    "value", ["", "garbage", TRACE.upper(), TRACE + "x", "00-" + "0" * 32 + "-" + "cd" * 8 + "-01"]
)
async def test_malformed_traceparent_is_ignored(tmp_path: Path, value: str, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, "runpure.mcp")
    await post(make_app(FakeBackend().client(), tmp_path), {"traceparent": value})
    lines = [json.loads(record.message) for record in caplog.records if record.name == "runpure.mcp"]
    assert lines[-1]["trace"] == "-"


async def test_log_lines_hold_no_arguments_and_server_trace_has_the_same_id(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, "runpure.mcp")
    backend = FakeBackend()
    backend.replies["SearchPlayers"] = search_reply("00-1")
    async with connected(make_app(backend.client(), tmp_path), {"traceparent": TRACE}) as client:
        await client.call_tool("find_players", {"name": "Secretname"})
        await client.call_tool("find_players", {"position": "LB"})
    lines = [json.loads(record.message) for record in caplog.records if record.name == "runpure.mcp"]
    tools = [line for line in lines if line["tool"] == "find_players"]
    assert [line["outcome"] for line in tools] == ["ok", "REFUSED"]
    assert all(line["trace"] == "ab" * 16 for line in lines)
    assert "Secretname" not in caplog.text
    ((stem, text),) = saved_files(tmp_path)
    assert stem == "ab" * 16
    assert "graphql_call" in text
    assert "Secretname" not in text
    assert "fake-test-token-value" not in text


async def test_slow_tool_is_stopped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("runpure_ff_ai_mcp.mcp_server.tools.TOOL_SECONDS", 0.05)
    backend = FakeBackend()

    async def wait(_name: str) -> None:
        await anyio.sleep(5)

    backend.before = wait
    result = await call(backend, tmp_path, "get_watch_list")
    assert result.structured_content["error"]["code"] == "TIMEOUT"


@pytest.mark.parametrize(
    "env",
    [
        {"RUNPURE_MCP_HOST": "0.0.0.0"},  # noqa: S104
        {"RUNPURE_BACKEND_URL": "https://example.com/graphql"},
        {"RUNPURE_BACKEND_URL": "http://127.0.0.1.evil.example/graphql"},
        {"RUNPURE_MCP_PATH": "no-slash"},
        {"RUNPURE_MCP_PORT": "x"},
        {"RUNPURE_MCP_REQUESTS_PER_MINUTE": "0"},
    ],
)
async def test_unsafe_settings_are_refused(env: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="RUNPURE_"):
        read_settings(env)
