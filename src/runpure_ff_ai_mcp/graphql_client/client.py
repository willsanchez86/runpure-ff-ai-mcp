"""Calls the backend by operation hash, with bounded time and size and clear failures (spec section 4.2)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx2
from pydantic import TypeAdapter, ValidationError

from .credentials import BackendCredentialSource
from .models import DepthResult, InjuryResult, SearchResult, StatsResult, WatchChange, WatchEntry
from .registry import OPERATIONS

MAX_REPLY_BYTES = 4 * 1024 * 1024
KNOWN_CODES = frozenset({"BAD_INPUT", "NOT_FOUND", "LIMIT_REACHED", "ACCOUNT_REQUIRED"})


class BackendError(Exception):
    """A failed call. `maybe_applied` is true when a write could have reached the database."""

    def __init__(self, code: str, message: str, *, maybe_applied: bool = False, sent: bool = True) -> None:
        super().__init__(message)
        self.code = code
        self.maybe_applied = maybe_applied
        self.sent = sent


@dataclass(frozen=True)
class CallSummary:
    """One call, without its data; goes into the agent's trace."""

    operation: str
    duration_ms: int
    outcome: str


@dataclass
class CallLog:
    """The calls one tool made, in order."""

    calls: list[CallSummary] = field(default_factory=list[CallSummary])


class GraphQLClient:
    """Runs registered operations."""

    def __init__(
        self,
        url: str,
        credentials: BackendCredentialSource,
        http: httpx2.AsyncClient | None = None,
        *,
        timeout_seconds: float = 10.0,
    ) -> None:
        self._url = url
        self._credentials = credentials
        # no environment proxies: the test identity works only from this machine
        self._http = http or httpx2.AsyncClient(timeout=timeout_seconds, follow_redirects=False, trust_env=False)

    async def aclose(self) -> None:
        """Close the connection pool."""
        await self._http.aclose()

    async def run(self, name: str, variables: dict[str, Any], log: CallLog) -> Any:
        """Run one operation; a read that times out or loses its connection is tried once more, a write never."""
        operation = OPERATIONS[name]
        try:
            return await self._once(name, variables, log)
        except BackendError as error:
            if operation.is_write or error.code not in ("TIMEOUT", "NETWORK"):
                raise
        return await self._once(name, variables, log)

    async def _once(self, name: str, variables: dict[str, Any], log: CallLog) -> Any:
        started = time.perf_counter()
        outcome = "CANCELED"
        try:
            data = await self._send(name, variables)
            outcome = "ok"
            return data
        except BackendError as error:
            outcome = error.code
            raise
        finally:
            log.calls.append(CallSummary(name, round((time.perf_counter() - started) * 1000), outcome))

    async def _send(self, name: str, variables: dict[str, Any]) -> Any:
        operation = OPERATIONS[name]
        body = {
            "operationName": name,
            "variables": variables,
            "extensions": {"persistedQuery": {"version": 1, "sha256Hash": operation.sha256}},
        }
        headers = {
            "authorization": f"Bearer {self._credentials.bearer_token()}",
            "accept": "application/json",
        }
        write = operation.is_write
        try:
            async with self._http.stream("POST", self._url, json=body, headers=headers) as response:
                raw = bytearray()
                async for chunk in response.aiter_bytes():
                    raw.extend(chunk)
                    if len(raw) > MAX_REPLY_BYTES:
                        raise BackendError("BAD_REPLY", "the backend's reply is too large", maybe_applied=write)
                status = response.status_code
        except (httpx2.ConnectError, httpx2.ConnectTimeout):
            raise BackendError("NETWORK", "the backend can't be reached", maybe_applied=False, sent=False) from None
        except httpx2.TimeoutException:
            raise BackendError("TIMEOUT", "the backend didn't answer in time", maybe_applied=write) from None
        except httpx2.HTTPError:
            raise BackendError("NETWORK", "the connection to the backend failed", maybe_applied=write) from None
        return self._read(status, bytes(raw), name, write)

    @staticmethod
    def _read(status: int, raw: bytes, name: str, write: bool) -> Any:
        if status == 401:
            raise BackendError("SIGN_IN_FAILED", "the backend refused the sign-in")
        if status == 429:
            raise BackendError("RATE_LIMITED", "the backend is limiting requests")
        try:
            reply = json.loads(raw)
        except ValueError:
            reply = None
        if not isinstance(reply, dict):
            raise BackendError("BAD_REPLY", "the backend's reply is malformed", maybe_applied=write)
        payload: dict[str, Any] = reply  # pyright: ignore[reportUnknownVariableType]
        errors = payload.get("errors")
        if errors:
            raise _graphql_error(errors, write)
        if status != 200:
            raise BackendError("BACKEND_ERROR", "the backend failed", maybe_applied=write)
        data = payload.get("data")
        if not isinstance(data, dict):
            raise BackendError("BAD_REPLY", "the backend's reply is malformed", maybe_applied=write)
        field_name = name[0].lower() + name[1:]
        try:
            value: Any = data[field_name]  # pyright: ignore[reportUnknownVariableType]
            ADAPTERS[name].validate_python(value)
        except (KeyError, ValidationError):
            raise BackendError("BAD_REPLY", "the backend's reply is malformed", maybe_applied=write) from None
        return value  # pyright: ignore[reportUnknownVariableType]


ADAPTERS: dict[str, TypeAdapter[Any]] = {
    "SearchPlayers": TypeAdapter(SearchResult),
    "PlayerStats": TypeAdapter(StatsResult),
    "InjuryHistory": TypeAdapter(InjuryResult),
    "DepthChartHistory": TypeAdapter(DepthResult),
    "WatchList": TypeAdapter(list[WatchEntry]),
    "AddToWatchList": TypeAdapter(WatchChange),
    "RemoveFromWatchList": TypeAdapter(WatchChange),
    "ClearWatchList": TypeAdapter(WatchChange),
}
"""Checks each operation's reply."""


def _graphql_error(errors: Any, write: bool) -> BackendError:
    """The backend's own code and message for a refusal; a fixed message for anything else."""
    first: Any = errors[0] if isinstance(errors, list) and errors else {}  # pyright: ignore[reportUnknownVariableType]
    extensions: Any = first.get("extensions") if isinstance(first, dict) else None  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
    code: Any = extensions.get("code") if isinstance(extensions, dict) else None  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
    if code in KNOWN_CODES:
        message = str(first.get("message", ""))[:300]  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
        if code == "NOT_FOUND" and isinstance(extensions.get("playerIds"), list):  # pyright: ignore[reportUnknownMemberType]
            message += ": " + ", ".join(str(item)[:16] for item in extensions["playerIds"][:50])  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
        return BackendError(str(code), message)  # pyright: ignore[reportUnknownArgumentType]
    return BackendError("BACKEND_ERROR", "the backend failed", maybe_applied=write)
