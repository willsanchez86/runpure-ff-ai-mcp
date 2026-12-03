"""Spans, the attribute allowlist, and one cleaned JSON Lines file per run."""

from __future__ import annotations

import json
import logging
import re
from collections import OrderedDict
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from opentelemetry import context as otel_context
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor, TracerProvider
from opentelemetry.trace import (
    NonRecordingSpan,
    SpanContext,
    StatusCode,
    TraceFlags,
    set_span_in_context,
)

from .clean import environment_secrets, scrub

logger = logging.getLogger("runpure.trace")
KEPT_FAILURES = 1_000

Kind = Literal["request", "model_call", "tool_call", "graphql_call", "approval", "write"]
COUNTED: tuple[Kind, ...] = ("model_call", "tool_call", "graphql_call", "approval")

ALLOWED = frozenset(
    {
        "kind", "phase", "outcome", "error_type", "error_message", "user_message", "answer", "outcome_line",
        "model", "stop_reason", "reply", "tool_requests", "input_tokens", "output_tokens", "cache_read_tokens",
        "cache_write_tokens", "total_tokens", "model_calls", "tool_calls", "tool", "arguments", "result",
        "is_error", "operation", "duration_ms", "required", "prompt", "response", "decision", "plan_hash",
        "stage", "operations", "reference_date", "prompt_version", "tool_contract", "run_label", "limit",
        "waited_ms", "unmeasured_model_calls", "proposed_writes", "server_calls_model", "server_calls_execution",
        "server_calls_check",
    }
)  # fmt: skip
"""The only attributes that are ever written. Headers, tokens and environment values have no name here."""

_TRACEPARENT = re.compile(r"00-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})")


def parse_traceparent(value: str | None) -> SpanContext | None:
    """Read an untrusted `traceparent` header; None unless it has exactly the standard form."""
    match = _TRACEPARENT.fullmatch(value or "")
    if not match:
        return None
    trace_id, span_id = int(match[1], 16), int(match[2], 16)
    if trace_id == 0 or span_id == 0:
        return None
    return SpanContext(trace_id, span_id, is_remote=True, trace_flags=TraceFlags(TraceFlags.SAMPLED))


def traceparent(span: Span) -> str:
    """The header value that carries this span to the server."""
    context = span.get_span_context()
    return f"00-{context.trace_id:032x}-{context.span_id:016x}-01"


def trace_id_of(span: Span) -> str:
    """The span's trace id as text."""
    return f"{span.get_span_context().trace_id:032x}"


class FileProcessor(SpanProcessor):
    """Collects a run's spans and writes them as one file when its first span ends.

    A file that can't be written never stops the work being traced: the failure is logged and kept for `failure_of`.
    """

    def __init__(self, folder: Path) -> None:
        self._folder = folder
        self._runs: dict[int, list[ReadableSpan]] = {}
        self._roots: dict[int, int] = {}
        self._failures: OrderedDict[str, str] = OrderedDict()

    def on_start(self, span: Span, parent_context: otel_context.Context | None = None) -> None:
        """Remember the first span of a run."""
        context = span.get_span_context()
        self._roots.setdefault(context.trace_id, context.span_id)

    def on_end(self, span: ReadableSpan) -> None:
        """Keep the span; write the file when the run's first span ends."""
        context = span.context
        if context is None:
            return
        self._runs.setdefault(context.trace_id, []).append(span)
        if self._roots.get(context.trace_id) == context.span_id:
            spans = self._runs.pop(context.trace_id)
            del self._roots[context.trace_id]
            trace_id = f"{context.trace_id:032x}"
            try:
                self._write(trace_id, spans)
            except Exception as problem:
                # the type is logged; the text could hold anything
                logger.error("trace %s was not saved: %s", trace_id, type(problem).__name__)
                self._failures[trace_id] = type(problem).__name__
                while len(self._failures) > KEPT_FAILURES:
                    self._failures.popitem(last=False)

    def failure_of(self, trace_id: str) -> str | None:
        """Why this run's file wasn't saved, once; None when it was."""
        return self._failures.pop(trace_id, None)

    def _write(self, trace_id: str, spans: list[ReadableSpan]) -> None:
        secrets = environment_secrets()
        records = [_record(span) for span in sorted(spans, key=lambda item: item.start_time or 0)]
        counts = {kind: sum(1 for record in records if record["kind"] == kind) for kind in COUNTED}
        head = {"record": "run", "trace_id": trace_id, "counts": counts}
        folder = self._folder / datetime.now(UTC).strftime("%Y-%m-%d")
        folder.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(_scrubbed(item, secrets), ensure_ascii=False) for item in [head, *records]]
        # append: the server may handle several requests of one run
        with (folder / f"{trace_id}.jsonl").open("a", encoding="utf-8", newline="\n") as file:
            file.write("\n".join(lines) + "\n")


def _record(span: ReadableSpan) -> dict[str, object]:
    attributes = {key: value for key, value in (span.attributes or {}).items() if key in ALLOWED}
    started, ended = span.start_time or 0, span.end_time or 0
    context = span.context
    return {
        "record": "span",
        "kind": attributes.pop("kind", "unknown"),
        "name": span.name,
        "span_id": f"{context.span_id:016x}" if context else None,
        "parent_id": f"{span.parent.span_id:016x}" if span.parent else None,
        "started": datetime.fromtimestamp(started / 1e9, UTC).isoformat(),
        "ms": round((ended - started) / 1e6),
        "status": "error" if span.status.status_code is StatusCode.ERROR else "ok",
        **attributes,
    }


_IDENTIFIERS = frozenset({"trace_id", "span_id", "parent_id", "plan_hash"})


def _scrubbed(record: Mapping[str, object], secrets: list[str]) -> dict[str, object]:
    return {
        key: scrub(value, secrets) if isinstance(value, str) and key not in _IDENTIFIERS else value
        for key, value in record.items()
    }


class Recorder:
    """Starts spans whose attributes are checked and cleaned."""

    def __init__(self, folder: Path) -> None:
        self._provider = TracerProvider(resource=Resource.create({}), shutdown_on_exit=False)
        self._files = FileProcessor(folder)
        self._provider.add_span_processor(self._files)
        self._tracer = self._provider.get_tracer("runpure")

    @contextmanager
    def span(
        self,
        kind: Kind,
        name: str,
        *,
        remote: SpanContext | None = None,
        new_run: bool = False,
        **attributes: object,
    ) -> Generator[Span]:
        """Run a block inside a span. An exception is recorded by its type only."""
        context = otel_context.Context() if new_run or remote else None
        if remote:
            context = set_span_in_context(NonRecordingSpan(remote), context)
        span: Span = self._tracer.start_span(name, context=context)  # pyright: ignore[reportAssignmentType]
        put(span, kind=kind, **attributes)
        token = otel_context.attach(set_span_in_context(span, context))
        try:
            yield span
        except BaseException as error:
            fail(span, type(error).__name__)
            raise
        finally:
            otel_context.detach(token)
            span.end()

    def failure_of(self, trace_id: str) -> str | None:
        """Why this run's file wasn't saved, once; None when it was."""
        return self._files.failure_of(trace_id)

    def note(self, kind: Kind, name: str, **attributes: object) -> None:
        """Record something that has no duration."""
        with self.span(kind, name) as span:
            put(span, **attributes)


def put(span: Span, **attributes: object) -> None:
    """Set attributes. A name that isn't allowed is a programming error."""
    for key, value in attributes.items():
        if key not in ALLOWED:
            raise ValueError(f"attribute not allowed in traces: {key}")
        if value is None:
            continue
        span.set_attribute(key, value if isinstance(value, bool | int | float) else scrub(str(value)))


def fail(span: Span, error_type: str, message: str | None = None) -> None:
    """Mark the span as failed."""
    span.set_status(StatusCode.ERROR)
    put(span, error_type=error_type, error_message=message)
