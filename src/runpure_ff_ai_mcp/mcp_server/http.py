"""HTTP layer: request limit, time limit, reply framing and one log line per request (spec section 4.3)."""

from __future__ import annotations

import json
import logging
import secrets
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import anyio
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ..tracing.record import parse_traceparent

logger = logging.getLogger("runpure.mcp")
RECORD_HEADER = b"x-runpure-request"
REQUEST_SECONDS = 30.0


@dataclass
class RequestRecord:
    """What the log line says."""

    trace_id: str | None = None
    tool: str | None = None
    outcome: str | None = None
    trace_problem: str | None = None


RECORDS: dict[str, RequestRecord] = {}
"""Requests being handled, by a server-made key."""


class SlidingLimit:
    """At most `limit` requests per caller in any 60 seconds."""

    def __init__(self, limit: int, clock: Callable[[], float] = time.monotonic) -> None:
        self._limit = limit
        self._clock = clock
        self._seen: dict[str, deque[float]] = {}

    def allow(self, caller: str) -> bool:
        """Count one request; False when the caller is over the limit."""
        now = self._clock()
        times = self._seen.setdefault(caller, deque())
        while times and now - times[0] >= 60:
            times.popleft()
        if len(times) >= self._limit:
            return False
        times.append(now)
        return True


def in_chunks(start: Message, method: str) -> Message:
    """Leave out the length, so the web server sends the body in chunks (standard HTTP/1.1).

    On the owner's machine, replies to MCP requests that carry a length arrive labeled as chunked without being chunked
    (spec section 4.3). Replies that can't have a body keep their headers.
    """
    if method == "HEAD" or start["status"] in (204, 304):
        return start
    kept = [pair for pair in start.get("headers", []) if pair[0].lower() != b"content-length"]
    return {**start, "headers": kept}


class RequestGate:
    """Wraps the MCP app."""

    def __init__(self, app: ASGIApp, limit: SlidingLimit, seconds: float = REQUEST_SECONDS) -> None:
        self._app = app
        self._limit = limit
        self._seconds = seconds

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Limit, time and log one request."""
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        started = time.perf_counter()
        headers: list[tuple[bytes, bytes]] = [pair for pair in scope["headers"] if pair[0] != RECORD_HEADER]
        remote = parse_traceparent(dict(headers).get(b"traceparent", b"").decode("latin-1"))
        record = RequestRecord(trace_id=f"{remote.trace_id:032x}" if remote else None)
        key = secrets.token_hex(8)
        RECORDS[key] = record
        status = 500
        begun = False

        async def watched(message: Message) -> None:
            nonlocal status, begun
            if message["type"] == "http.response.start":
                status = message["status"]
                begun = True
                message = in_chunks(message, scope["method"])
            await send(message)

        try:
            caller = (scope.get("client") or ("unknown", 0))[0]
            if not self._limit.allow(caller):
                record.outcome = "rate_limited"
                await _reply(watched, 429, "too many requests", retry_after=60)
                return
            with anyio.move_on_after(self._seconds) as timer:
                await self._app({**scope, "headers": [*headers, (RECORD_HEADER, key.encode())]}, receive, watched)
            if timer.cancelled_caught:
                record.outcome = "timeout"
                if not begun:
                    await _reply(watched, 504, "the request took too long")
        finally:
            del RECORDS[key]
            line = {
                "tool": record.tool or f"({scope['method'].lower()})",
                "outcome": record.outcome or ("ok" if status < 400 else f"http_{status}"),
                "status": status,
                "ms": round((time.perf_counter() - started) * 1000),
                "trace": record.trace_id or "-",
            }
            if record.trace_problem:
                line["trace_not_saved"] = record.trace_problem
            logger.info(json.dumps(line))


async def _reply(send: Send, status: int, message: str, retry_after: int | None = None) -> None:
    body = json.dumps({"error": message}).encode()
    headers = [(b"content-type", b"application/json")]
    if retry_after:
        headers.append((b"retry-after", str(retry_after).encode()))
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})
