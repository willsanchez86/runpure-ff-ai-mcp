"""One call to the model. The agent depends only on `Model`; the Claude API is one implementation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol, cast

import anthropic


@dataclass(frozen=True)
class ToolRequest:
    """A tool call the model asked for."""

    request_id: str
    name: str
    arguments: Any


@dataclass(frozen=True)
class ModelReply:
    """One reply. `content` goes back to the model unchanged."""

    stop_reason: str | None
    content: Any
    text: str
    requests: tuple[ToolRequest, ...]
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    @property
    def tokens(self) -> int:
        """Every token this call used."""
        return self.input_tokens + self.output_tokens + self.cache_read_tokens + self.cache_write_tokens


class ModelError(Exception):
    """The model service failed. The message never holds headers or keys."""


class Model(Protocol):
    """What the agent needs from a model."""

    @property
    def name(self) -> str:
        """The configured model's ID."""
        ...

    async def reply(
        self,
        system: str,
        messages: list[Any],
        tools: list[Any],
        choice: Literal["auto", "none"],
        seconds: float,
        max_tokens: int,
    ) -> ModelReply:
        """Ask for one reply of at most `max_tokens`."""
        ...


class ClaudeModel:
    """The Claude API."""

    def __init__(self, name: str, effort: str | None = None, client: anthropic.AsyncAnthropic | None = None) -> None:
        self._name = name
        self._effort = effort
        # a retried call costs tokens the run limit can't see, so the agent doesn't retry
        self._client = client or anthropic.AsyncAnthropic(max_retries=0)

    @property
    def name(self) -> str:
        """The configured model's ID."""
        return self._name

    async def reply(
        self,
        system: str,
        messages: list[Any],
        tools: list[Any],
        choice: Literal["auto", "none"],
        seconds: float,
        max_tokens: int,
    ) -> ModelReply:
        """Ask Claude for one reply of at most `max_tokens`."""
        options: dict[str, Any] = {
            "model": self._name,
            "max_tokens": max_tokens,
            "system": system,
            "messages": messages,
            "tools": tools,
            "tool_choice": {"type": choice},
            "cache_control": {"type": "ephemeral"},
            "timeout": max(1.0, seconds),
        }
        if self._effort:
            options["output_config"] = {"effort": self._effort}
        try:
            create: Any = self._client.messages.create
            message = cast("anthropic.types.Message", await create(**options))
        except anthropic.APIStatusError as error:
            raise ModelError(f"the model service answered with status {error.status_code}") from None
        except anthropic.AnthropicError as error:
            raise ModelError(f"the model service failed: {type(error).__name__}") from None
        requests: list[ToolRequest] = []
        texts: list[str] = []
        for block in message.content:
            if block.type == "text":
                texts.append(block.text)
            elif block.type == "tool_use":
                requests.append(ToolRequest(block.id, block.name, cast("Any", block.input)))
        usage = message.usage
        return ModelReply(
            stop_reason=message.stop_reason,
            content=message.content,
            text="\n".join(texts),
            requests=tuple(requests),
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_input_tokens or 0,
            cache_write_tokens=usage.cache_creation_input_tokens or 0,
        )
