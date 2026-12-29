"""The seven tools. Each one is a thin, checked call to the backend (spec section 4.1)."""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo

import anyio
from mcp.server.mcpserver import Context, MCPServer
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import Field

from ..graphql_client.client import BackendError, CallLog, GraphQLClient
from ..tracing.record import Recorder, fail, parse_traceparent, put, trace_id_of
from .changes import list_changes
from .http import RECORD_HEADER, RECORDS, RequestRecord
from .metrics import Metric, Position, same_family
from .writes import change_list

logger = logging.getLogger("runpure.mcp")
TOOL_SECONDS = 28.0
GRAPHQL_META = "runpure/graphql"
DEFAULT_DAYS = 14

PlayerId = Annotated[str, Field(pattern=r"^[\x20-\x7e]{1,16}$", description="A player ID, or DEF-<team>.")]
PlayerIds = Annotated[
    list[PlayerId],
    Field(min_length=1, max_length=50, description="1 to 50 IDs from find_players or the watch list."),
]
IsoDate = Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$", description="YYYY-MM-DD, at most 365 days ago.")]
Week = Annotated[int, Field(ge=1, le=18)]

READ = ToolAnnotations(read_only_hint=True, open_world_hint=False)
ADD = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
DESTROY = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=True, open_world_hint=False)

TOOL_NAMES = frozenset(
    {
        "find_players",
        "player_stats",
        "get_watch_list",
        "watch_list_changes",
        "add_to_watch_list",
        "remove_from_watch_list",
        "clear_watch_list",
    }
)
"""The only tools this server has."""

ASK_FIRST = "Ask the person first before removing anything, clearing the list, or changing more than one entry."


FIND_PLAYERS = "Find NFL players and team defenses in the current season's list by name, team or position."
PLAYER_STATS = (
    "Regular-season stats by week or added up over weeks, filtered, sorted and limited. No fantasy points. "
    "The result says which weeks it covers and whether the last one is complete."
)
WATCH_LIST_CHANGES = (
    "What changed for the watch list since a date (default: 14 days ago): injury status compared week to week, and "
    "depth-chart position from dated snapshots. NO_REPORT and NOT_COMPARABLE mean unknown, never unchanged. "
    "Team defenses are not covered. No news and no predictions."
)


class BadArgumentError(Exception):
    """An argument that breaks a rule across arguments; the backend isn't called."""


@dataclass(frozen=True)
class ToolDeps:
    """What the tools need."""

    client: GraphQLClient
    recorder: Recorder
    reference_date: date | None = None

    def today(self) -> date:
        """The fixed reference date, or today in the NFL's calendar."""
        return self.reference_date or datetime.now(ZoneInfo("America/New_York")).date()


async def _run(
    deps: ToolDeps, ctx: Context[Any, Any], tool: str, work: Callable[[CallLog], Awaitable[Any]]
) -> CallToolResult:
    """Run a tool inside its span, with a time limit, and turn any failure into a clear error result."""
    headers = ctx.headers or {}
    record = RECORDS.get(headers.get(RECORD_HEADER.decode(), ""), RequestRecord())
    record.tool = tool
    log = CallLog()
    remote = parse_traceparent(headers.get("traceparent"))
    with deps.recorder.span("tool_call", tool, remote=remote, new_run=remote is None, tool=tool) as span:
        error: tuple[str, str] | None = None
        data: Any = None
        try:
            with anyio.fail_after(TOOL_SECONDS):
                data = await work(log)
        except BadArgumentError as problem:
            error = ("BAD_INPUT", str(problem))
        except BackendError as problem:
            error = (problem.code, str(problem))
        except TimeoutError:
            error = ("TIMEOUT", "the request took too long; for a change, read the list to see what happened")
        except Exception as problem:
            # the type is logged; the text could hold anything
            logger.error("tool %s failed: %s", tool, type(problem).__name__)
            error = ("INTERNAL_ERROR", "the server failed; for a change, read the list to see what happened")
        for call in log.calls:
            deps.recorder.note(
                "graphql_call",
                call.operation,
                operation=call.operation,
                duration_ms=call.duration_ms,
                outcome=call.outcome,
            )
        record.outcome = error[0] if error else "ok"
        put(span, outcome=record.outcome)
        if error:
            fail(span, error[0])
    record.trace_problem = deps.recorder.failure_of(trace_id_of(span))
    summary = [{"operation": call.operation, "ms": call.duration_ms, "outcome": call.outcome} for call in log.calls]
    payload = {"error": {"code": error[0], "message": error[1]}} if error else data
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload, ensure_ascii=False, separators=(",", ":")))],
        structured_content=payload,
        is_error=error is not None,
        _meta={GRAPHQL_META: summary},
    )


def add_tools(server: MCPServer[Any], deps: ToolDeps) -> None:
    """Register exactly the seven tools."""

    async def find_players(
        ctx: Context[Any, Any],
        name: Annotated[str | None, Field(min_length=2, max_length=64, description="Part of a name.")] = None,
        team: Annotated[str | None, Field(pattern=r"^[A-Z]{2,3}$", description="A team code, such as KC.")] = None,
        position: Annotated[Position | None, Field(description="DEF is a team defense.")] = None,
        limit: Annotated[int, Field(ge=1, le=50)] = 20,
    ) -> CallToolResult:
        async def work(log: CallLog) -> Any:
            if name is None and team is None and position is None:
                raise BadArgumentError("give a name, a team or a position")
            return await deps.client.run(
                "SearchPlayers", {"name": name, "team": team, "position": position, "limit": limit}, log
            )

        return await _run(deps, ctx, "find_players", work)

    async def player_stats(
        ctx: Context[Any, Any],
        metrics: Annotated[
            list[Metric],
            Field(
                min_length=1,
                max_length=12,
                description="Stats of one kind: offense, kicking or team defense.",
            ),
        ],
        group_by: Annotated[
            Literal["WEEK", "TOTAL"], Field(description="TOTAL adds up each player's weeks before sorting.")
        ],
        season: Annotated[int | None, Field(ge=1999, le=2100, description="Default: the current season.")] = None,
        from_week: Annotated[Week | None, Field(description="Use with to_week.")] = None,
        to_week: Week | None = None,
        last_weeks: Annotated[
            Week | None,
            Field(description="The most recent weeks with stats; not with from_week and to_week."),
        ] = None,
        player_ids: PlayerIds | None = None,
        positions: Annotated[list[Position] | None, Field(min_length=1, max_length=6)] = None,
        sort_by: Annotated[Metric | None, Field(description="One of metrics. Needed without player_ids.")] = None,
        direction: Literal["ASC", "DESC"] = "DESC",
        limit: Annotated[int, Field(ge=1, le=50)] = 10,
    ) -> CallToolResult:
        async def work(log: CallLog) -> Any:
            if (from_week is None) != (to_week is None):
                raise BadArgumentError("from_week and to_week go together")
            if from_week is not None and to_week is not None and from_week > to_week:
                raise BadArgumentError("from_week must not be after to_week")
            if last_weeks is not None and from_week is not None:
                raise BadArgumentError("last_weeks can't be used with from_week and to_week")
            if sort_by is not None and sort_by not in metrics:
                raise BadArgumentError("sort_by must be one of metrics")
            if sort_by is None and player_ids is None:
                raise BadArgumentError("sort_by is needed without player_ids")
            if not same_family(list(metrics)):
                raise BadArgumentError("metrics must all be offense, all kicking or all team defense")
            stats_input: dict[str, Any] = {
                "season": season, "fromWeek": from_week, "toWeek": to_week, "lastWeeks": last_weeks,
                "playerIds": player_ids, "positions": positions, "metrics": metrics, "groupBy": group_by,
                "sortBy": sort_by, "direction": direction, "limit": limit,
            }  # fmt: skip
            given = {key: value for key, value in stats_input.items() if value is not None}
            return await deps.client.run("PlayerStats", {"input": given}, log)

        return await _run(deps, ctx, "player_stats", work)

    async def get_watch_list(ctx: Context[Any, Any]) -> CallToolResult:
        async def work(log: CallLog) -> Any:
            return {"watch_list": await deps.client.run("WatchList", {}, log)}

        return await _run(deps, ctx, "get_watch_list", work)

    async def watch_list_changes(ctx: Context[Any, Any], since: IsoDate | None = None) -> CallToolResult:
        async def work(log: CallLog) -> Any:
            start = since or (deps.today() - timedelta(days=DEFAULT_DAYS)).isoformat()
            return await list_changes(deps.client, start, log)

        return await _run(deps, ctx, "watch_list_changes", work)

    async def add_to_watch_list(ctx: Context[Any, Any], player_ids: PlayerIds) -> CallToolResult:
        return await _run(deps, ctx, "add_to_watch_list", lambda log: change_list(deps.client, "add", player_ids, log))

    async def remove_from_watch_list(ctx: Context[Any, Any], player_ids: PlayerIds) -> CallToolResult:
        return await _run(
            deps,
            ctx,
            "remove_from_watch_list",
            lambda log: change_list(deps.client, "remove", player_ids, log),
        )

    async def clear_watch_list(ctx: Context[Any, Any]) -> CallToolResult:
        return await _run(deps, ctx, "clear_watch_list", lambda log: change_list(deps.client, "clear", [], log))

    catalog: list[tuple[Callable[..., Any], ToolAnnotations, str]] = [
        (find_players, READ, FIND_PLAYERS),
        (player_stats, READ, PLAYER_STATS),
        (get_watch_list, READ, "The signed-in person's watch list."),
        (watch_list_changes, READ, WATCH_LIST_CHANGES),
        (add_to_watch_list, ADD, f"Add 1 to 50 players or team defenses to the watch list; all or none. {ASK_FIRST}"),
        (remove_from_watch_list, DESTROY, f"Remove 1 to 50 entries from the watch list. {ASK_FIRST}"),
        (clear_watch_list, DESTROY, f"Remove every entry from the watch list. {ASK_FIRST}"),
    ]
    for function, hints, description in catalog:
        server.add_tool(function, description=description, annotations=hints, structured_output=False)
