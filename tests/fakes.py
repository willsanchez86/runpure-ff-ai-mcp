"""A stand-in backend and a scripted model. No network, no real data, no real account."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any, Literal, cast

import httpx2

from runpure_ff_ai_mcp.agent.model import ModelError, ModelReply, ToolRequest
from runpure_ff_ai_mcp.graphql_client.client import GraphQLClient
from runpure_ff_ai_mcp.graphql_client.registry import OPERATIONS

BY_HASH = {operation.sha256: name for name, operation in OPERATIONS.items()}
SECRET = "unit-test-secret-" + "0" * 40


class FixedToken:
    """A credential source that gives a fixed, fake token."""

    def bearer_token(self) -> str:
        """Return the fake token."""
        return "fake-test-token-value"


class FakeBackend:
    """Keeps a watch list in memory and answers by operation hash."""

    def __init__(self, entries: list[str] | None = None) -> None:
        self.entries: list[str] = list(entries or [])
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.fail: dict[str, Any] = {}
        self.replies: dict[str, Callable[[dict[str, Any]], Any]] = {}
        self.before: Callable[[str], Awaitable[None]] | None = None

    def client(self) -> GraphQLClient:
        """A GraphQL client that talks to this backend."""
        http = httpx2.AsyncClient(transport=httpx2.MockTransport(self._handle), timeout=2)
        return GraphQLClient("http://127.0.0.1:4000/graphql", FixedToken(), http)

    def names(self) -> list[str]:
        """The operations called, in order."""
        return [name for name, _ in self.calls]

    def writes(self) -> list[str]:
        """The changes called, in order."""
        return [name for name in self.names() if OPERATIONS[name].is_write]

    def _list(self) -> list[dict[str, Any]]:
        return [
            {
                "playerId": item,
                "kind": "TEAM_DEFENSE" if item.startswith("DEF-") else "PLAYER",
                "name": f"Name {item}",
                "position": "WR",
                "team": "KC",
                "addedAt": "2026-12-01T00:00:00.000Z",
            }
            for item in self.entries
        ]

    def _change(self, name: str, ids: list[str]) -> dict[str, Any]:
        if name == "AddToWatchList":
            changed = [item for item in ids if item not in self.entries]
            self.entries += changed
        elif name == "RemoveFromWatchList":
            changed = [item for item in ids if item in self.entries]
            self.entries = [item for item in self.entries if item not in ids]
        else:
            changed, self.entries = self.entries, []
        return {
            "changed": changed,
            "unchanged": [item for item in ids if item not in changed],
            "watchList": self._list(),
        }

    async def _handle(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        name = BY_HASH[body["extensions"]["persistedQuery"]["sha256Hash"]]
        assert "query" not in body
        variables = body["variables"]
        self.calls.append((name, variables))
        if self.before:
            await self.before(name)
        planned: Any = self.fail.get(name)
        problem: Any = planned
        if isinstance(planned, list):
            queue = cast("list[Any]", planned)
            problem = queue.pop(0) if queue else None
        if isinstance(problem, tuple):
            when, problem = cast("tuple[str, Any]", problem)
            assert when == "after_applying"
            self._change(name, variables.get("playerIds", []))
        if isinstance(problem, Exception):
            raise problem
        if isinstance(problem, httpx2.Response):
            return problem
        if isinstance(problem, str):
            return httpx2.Response(
                200,
                json={"errors": [{"message": f"refused: {problem}", "extensions": {"code": problem}}], "data": None},
            )
        if name in self.replies:
            data = self.replies[name](variables)
        elif name == "WatchList":
            data = self._list()
        else:
            data = self._change(name, variables.get("playerIds", []))
        return httpx2.Response(200, json={"data": {name[0].lower() + name[1:]: data}})


def search_reply(*player_ids: str) -> Callable[[dict[str, Any]], Any]:
    """A `searchPlayers` result with these IDs."""

    def reply(_variables: dict[str, Any]) -> Any:
        empty = dict.fromkeys(
            (
                "jerseyNumber",
                "age",
                "yearsExp",
                "gameStatus",
                "practiceStatus",
                "rosterStatus",
                "rosterStatusDescription",
            )
        )
        items = [{"id": item, "name": f"Found {item}", "position": "WR", "team": "KC", **empty} for item in player_ids]
        return {"items": items, "truncated": False}

    return reply


def says(text: str, *, stop: str = "end_turn", tokens: int = 10) -> ModelReply:
    """A reply with text only."""
    return ModelReply(stop, [{"type": "text", "text": text}], text, (), tokens, 5)


def asks(*calls: tuple[str, Any], stop: str = "tool_use", tokens: int = 10) -> ModelReply:
    """A reply that asks for tools."""
    requests = tuple(ToolRequest(f"call-{index}", name, arguments) for index, (name, arguments) in enumerate(calls))
    content = [
        {"type": "tool_use", "id": item.request_id, "name": item.name, "input": item.arguments} for item in requests
    ]
    return ModelReply(stop, content, "", requests, tokens, 5)


class ScriptedModel:
    """Gives fixed replies in order and keeps what it was sent."""

    name = "scripted-model"

    def __init__(self, *replies: ModelReply | Exception | Literal["hang"]) -> None:
        self._replies = list(replies)
        self.seen: list[tuple[list[Any], str]] = []
        self.max_tokens: list[int] = []
        self.on_reply: Callable[[], object] | None = None
        self.hanging = asyncio.Event()

    async def reply(
        self,
        system: str,
        messages: list[Any],
        tools: list[Any],
        choice: Literal["auto", "none"],
        seconds: float,
        max_tokens: int,
    ) -> ModelReply:
        """Return the next reply."""
        self.seen.append((json.loads(json.dumps(messages)), choice))
        self.max_tokens.append(max_tokens)
        if self.on_reply:
            self.on_reply()
        if not self._replies:
            raise ModelError("the script is finished")
        item = self._replies.pop(0)
        if item == "hang":
            self.hanging.set()
            await asyncio.sleep(60)
        if isinstance(item, Exception):
            raise item
        assert isinstance(item, ModelReply)
        return item

    def results(self, call: int) -> list[dict[str, Any]]:
        """The tool results in the last message of a call."""
        return [part for part in self.seen[call][0][-1]["content"] if part["type"] == "tool_result"]
