"""Limits for one request (spec section 6.3). Provisional values (O5)."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

MAX_REPLY_TOKENS = 8_000
MIN_REPLY_TOKENS = 512

CallPurpose = Literal["model", "execution", "check"]
"""Who wanted a call to the server: the model, the approved plan, or the program reading the list."""


@dataclass(frozen=True)
class Limits:
    """The most one request may use."""

    model_calls: int = 10
    tool_calls: int = 20
    seconds: float = 120.0
    tokens: int = 60_000
    planned_entries: int = 100
    change_seconds: float = 30.0
    """Kept for making the changes: they aren't started with less time than this."""


class LimitReachedError(Exception):
    """A limit was reached; `name` says which."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.name = name


def _no_calls() -> dict[CallPurpose, int]:
    return {"model": 0, "execution": 0, "check": 0}


@dataclass
class Budget:
    """What one request has used. Time spent waiting for approval isn't counted."""

    limits: Limits
    clock: Callable[[], float] = time.monotonic
    model_calls: int = 0
    unmeasured_model_calls: int = 0
    tool_calls: int = 0
    proposed_writes: int = 0
    server_calls: dict[CallPurpose, int] = field(default_factory=_no_calls)
    tokens: int = 0
    _sized: int = 0
    _context: int = 0
    _waited: float = 0.0
    _started: float = field(init=False)

    def __post_init__(self) -> None:
        """Start the clock."""
        self._started = self.clock()

    def waited(self, seconds: float) -> None:
        """Leave this time out."""
        self._waited += seconds

    def seconds_left(self) -> float:
        """Time remaining."""
        return self.limits.seconds - (self.clock() - self._started - self._waited)

    def planning_seconds(self, *, changes: bool) -> float:
        """Time remaining for planning. With changes planned, the time to make them is kept back."""
        return self.seconds_left() - (self.limits.change_seconds if changes else 0.0)

    def check_seconds(self, *, changes: bool) -> None:
        """Stop when planning has no time left."""
        if self.planning_seconds(changes=changes) <= 0:
            raise LimitReachedError("seconds")

    def start_model_call(self, size: int, *, keep_one: bool, changes: bool) -> int:
        """Count a model call and return the longest reply it may give.

        `size` is the size in bytes of everything sent. With changes planned, one call is kept for the closing answer.
        """
        if self.model_calls >= self.limits.model_calls - int(keep_one):
            raise LimitReachedError("model_calls")
        self.check_seconds(changes=changes)
        room = self.limits.tokens - self.tokens - self._estimate(size)
        if room < MIN_REPLY_TOKENS:
            raise LimitReachedError("tokens")
        self.model_calls += 1
        self.unmeasured_model_calls += 1
        self._sized = size
        return min(MAX_REPLY_TOKENS, room)

    def end_model_call(self, tokens: int) -> None:
        """Count the tokens a call reported."""
        self.unmeasured_model_calls -= 1
        self.tokens += tokens
        self._context = tokens

    def _estimate(self, size: int) -> int:
        """Tokens the next call is likely to send: what the last call held, plus half of the bytes added since."""
        return self._context + max(0, size - self._sized) // 2

    def start_tool_call(self, *, changes: bool) -> None:
        """Count a tool call the model asked for."""
        if self.tool_calls >= self.limits.tool_calls:
            raise LimitReachedError("tool_calls")
        self.check_seconds(changes=changes)
        self.tool_calls += 1

    def start_server_call(self, purpose: CallPurpose) -> None:
        """Count a call that is really sent to the server."""
        self.server_calls[purpose] += 1
