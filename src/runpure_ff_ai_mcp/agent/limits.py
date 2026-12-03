"""Limits for one request (spec section 6.3). Provisional values (O5)."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Limits:
    """The most one request may use."""

    model_calls: int = 10
    tool_calls: int = 20
    seconds: float = 120.0
    tokens: int = 60_000
    planned_entries: int = 100


class LimitReachedError(Exception):
    """A limit was reached; `name` says which."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.name = name


@dataclass
class Budget:
    """What one request has used. Time spent waiting for approval isn't counted."""

    limits: Limits
    clock: Callable[[], float] = time.monotonic
    model_calls: int = 0
    tool_calls: int = 0
    tokens: int = 0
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

    def start_model_call(self, *, keep_one: bool) -> None:
        """Count a model call. With changes planned, one call is kept for the closing answer."""
        if self.model_calls >= self.limits.model_calls - int(keep_one):
            raise LimitReachedError("model_calls")
        self.check()
        self.model_calls += 1

    def start_tool_call(self) -> None:
        """Count a tool call the model asked for."""
        if self.tool_calls >= self.limits.tool_calls:
            raise LimitReachedError("tool_calls")
        self.check()
        self.tool_calls += 1

    def add_tokens(self, count: int) -> None:
        """Count the tokens of one model call."""
        self.tokens += count
        if self.tokens > self.limits.tokens:
            raise LimitReachedError("tokens")

    def check(self) -> None:
        """Stop when the time or the tokens are used up."""
        if self.seconds_left() <= 0:
            raise LimitReachedError("seconds")
        if self.tokens >= self.limits.tokens:
            raise LimitReachedError("tokens")
