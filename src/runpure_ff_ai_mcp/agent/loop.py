"""One request, from the person's message to the answer (spec sections 6.1 and 6.2).

PLANNING -> POLICY -> (AWAITING_APPROVAL) -> EXECUTING -> VERIFYING -> ANSWER. The model proposes; this code decides.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from datetime import date
from enum import StrEnum
from typing import Any, Literal, cast

from opentelemetry.sdk.trace import Span

from ..tracing.record import Recorder, fail, put, trace_id_of, traceparent
from .limits import Budget, CallPurpose, LimitReachedError, Limits
from .model import Model, ModelError, ModelReply, ToolRequest
from .plan import (
    TOOL_FOR,
    WRITE_TOOLS,
    Approval,
    InvalidWriteError,
    Operation,
    Plan,
    PlanBuilder,
    PlanChangedError,
    list_after,
    material_change,
)
from .prompt import PROMPT_VERSION, system_prompt
from .session import EXPECTED_TOOLS, ToolReply, ToolSession, contract_id

AskPerson = Callable[[str], Awaitable[str | None]]
"""Shows a prompt and returns the reply; None when the person is gone."""


class Outcome(StrEnum):
    """How a request ended."""

    ANSWERED = "answered"
    APPLIED = "applied"
    PARTLY_APPLIED = "partly_applied"
    NOT_APPLIED = "not_applied"
    UNKNOWN = "unknown"
    DECLINED = "declined"
    LIST_CHANGED = "list_changed"
    CANCELED = "canceled"
    STOPPED_AT_LIMIT = "stopped_at_limit"
    MODEL_FAILED = "model_failed"
    SIGN_IN_FAILED = "sign_in_failed"
    SERVER_FAILED = "server_failed"
    FAILED = "failed"


@dataclass(frozen=True)
class RunResult:
    """What the person sees."""

    outcome: Outcome
    answer: str
    outcome_line: str | None
    trace_id: str
    trace_problem: str | None = None
    """Why the trace file wasn't saved; never changes the outcome."""


class DroppedError(Exception):
    """The request ends and its plan is dropped."""

    def __init__(self, outcome: Outcome, line: str) -> None:
        super().__init__(line)
        self.outcome = outcome
        self.line = line


@dataclass
class _Request:
    """The state of the request being handled."""

    budget: Budget
    builder: PlanBuilder
    span: Span
    messages: list[Any]
    limit: str | None = None
    names: dict[str, str] = field(default_factory=dict[str, str])
    plan: Plan = field(default_factory=lambda: Plan(()))
    before: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    results: list[tuple[Operation, str, str | None]] = field(default_factory=list[tuple[Operation, str, str | None]])


class Agent:
    """Holds one conversation."""

    def __init__(
        self,
        model: Model,
        tools: ToolSession,
        ask: AskPerson,
        recorder: Recorder,
        today: date,
        limits: Limits | None = None,
        run_label: str | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._model = model
        self._tools = tools
        self._ask = ask
        self._recorder = recorder
        self._today = today
        self._limits = limits or Limits()
        self._run_label = run_label
        self._clock = clock
        self._history: list[Any] = []
        self._note: str | None = None

    async def handle(self, message: str) -> RunResult:
        """Handle one message. Every path ends with a result, and with a trace file unless it can't be saved."""
        with self._recorder.span(
            "request",
            "request",
            new_run=True,
            user_message=message,
            model=self._model.name,
            reference_date=self._today.isoformat(),
            prompt_version=PROMPT_VERSION,
            tool_contract=contract_id(self._tools.model_tools),
            run_label=self._run_label,
        ) as span:
            content: list[Any] = [{"type": "text", "text": message}]
            if self._note:
                content.insert(0, {"type": "text", "text": self._note})
            request = _Request(
                budget=Budget(self._limits, self._clock),
                builder=PlanBuilder(self._limits.planned_entries),
                span=span,
                messages=[*self._history, {"role": "user", "content": content}],
            )
            result = await self._guarded(request)
            budget = request.budget
            put(
                span,
                outcome=result.outcome.value,
                answer=result.answer,
                outcome_line=result.outcome_line,
                model_calls=budget.model_calls,
                unmeasured_model_calls=budget.unmeasured_model_calls,
                tool_calls=budget.tool_calls,
                proposed_writes=budget.proposed_writes,
                server_calls_model=budget.server_calls["model"],
                server_calls_execution=budget.server_calls["execution"],
                server_calls_check=budget.server_calls["check"],
                total_tokens=budget.tokens,
                limit=request.limit,
            )
        return replace(result, trace_problem=self._recorder.failure_of(result.trace_id))

    async def _guarded(self, request: _Request) -> RunResult:
        """Turn every way of failing into a truthful result."""
        try:
            return await self._run(request)
        except DroppedError as dropped:
            return self._drop(request, dropped.outcome, dropped.line)
        except LimitReachedError as reached:
            request.limit = reached.name
            line = f"Stopped at a limit ({reached.name}). Nothing was changed."
            return self._drop(request, Outcome.STOPPED_AT_LIMIT, line)
        except ModelError as error:
            fail(request.span, "ModelError", str(error))
            return self._drop(
                request, Outcome.MODEL_FAILED, f"The model couldn't be used: {error}. Nothing was changed."
            )
        except asyncio.CancelledError:
            task = asyncio.current_task()
            if task is not None:
                task.uncancel()
            return await self._after_cancel(request)
        except Exception as error:
            # only the type: the text could hold anything
            fail(request.span, type(error).__name__)
            return await self._after_error(request, type(error).__name__)

    async def _run(self, request: _Request) -> RunResult:
        answer = await self._plan(request)
        plan = request.builder.freeze()
        if not plan.operations:
            self._keep(request)
            return RunResult(Outcome.ANSWERED, answer, None, trace_id_of(request.span))

        # the changes aren't started, and the person isn't asked, without time left to make them
        request.budget.check_seconds(changes=True)
        before = await self._read_list(request, "before")
        request.plan, request.before = plan, before
        approval = await self._approve(request, plan, before)
        if not approval.approved:
            return await self._declined(request, before)
        if approval.asked:
            now = await self._read_list(request, "recheck")
            changed = material_change(plan, ids(before), ids(now))
            if changed:
                return self._approval_expired(request, plan, changed, before, now)
            request.before = before = now
        await self._execute(request, plan, approval)
        return await self._report(request, plan, before)

    # ------------------------------------------------------------ planning

    async def _plan(self, request: _Request) -> str:
        """Let the model read and propose until it ends its turn."""
        while True:
            reply = await self._ask_model(request, "planning", "auto")
            if request.budget.tokens > self._limits.tokens:
                raise LimitReachedError("tokens")
            if reply.stop_reason == "end_turn" and not reply.requests:
                request.messages.append({"role": "assistant", "content": reply.content})
                return reply.text
            if reply.stop_reason != "tool_use" or not reply.requests:
                reason = {"max_tokens": "was cut off", "refusal": "was refused"}.get(
                    reply.stop_reason or "", "was incomplete"
                )
                raise DroppedError(Outcome.MODEL_FAILED, f"The model's reply {reason}. Nothing was changed.")
            request.messages.append({"role": "assistant", "content": reply.content})
            results = [await self._answer_tool(request, wanted) for wanted in reply.requests]
            request.messages.append({"role": "user", "content": results})

    async def _answer_tool(self, request: _Request, wanted: ToolRequest) -> dict[str, Any]:
        """Run a read, or record a proposed write."""
        if wanted.name not in EXPECTED_TOOLS:
            raise DroppedError(
                Outcome.MODEL_FAILED, "The model asked for a tool that doesn't exist. Nothing was changed."
            )
        given: Any = wanted.arguments
        if not isinstance(given, dict):
            raise DroppedError(Outcome.MODEL_FAILED, "The model's tool call was malformed. Nothing was changed.")
        arguments = cast("dict[str, Any]", given)
        request.budget.start_tool_call(changes=not request.builder.empty)
        if wanted.name in WRITE_TOOLS:
            text, is_error = self._propose(request, wanted.name, arguments)
        else:
            seconds = request.budget.planning_seconds(changes=not request.builder.empty)
            reply = await self._call(request, wanted.name, arguments, "planning", seconds)
            if reply.code == "SIGN_IN_FAILED":
                raise DroppedError(
                    Outcome.SIGN_IN_FAILED, "Sign-in failed. Sign in and try again. Nothing was changed."
                )
            request.names.update(names_in(reply.data))
            text, is_error = reply.text, reply.is_error
        return {"type": "tool_result", "tool_use_id": wanted.request_id, "content": text, "is_error": is_error}

    def _propose(self, request: _Request, tool: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        try:
            operation = request.builder.propose(tool, arguments)
        except InvalidWriteError as problem:
            self._recorder.note(
                "write", "refused", stage="refused", tool=tool, arguments=to_json(arguments), error_message=str(problem)
            )
            return to_json({"status": "refused", "executed": False, "problem": str(problem)}), True
        request.budget.proposed_writes += 1
        self._recorder.note(
            "write", "proposed", stage="proposed", tool=tool, arguments=to_json(list(operation.player_ids))
        )
        if request.builder.entries > self._limits.planned_entries:
            raise LimitReachedError("planned_entries")
        return to_json({"status": "proposed", "executed": False}), False

    # ------------------------------------------------------------ approval

    async def _approve(self, request: _Request, plan: Plan, before: list[dict[str, Any]]) -> Approval:
        """Ask once for the whole plan when the rules require it."""
        digest = plan.digest()
        if not plan.needs_approval():
            self._recorder.note("approval", "not required", required=False, decision="not_required", plan_hash=digest)
            return Approval(digest, approved=True, asked=False)
        names = {**request.names, **names_in({"watch_list": before})}
        prompt = describe_plan(plan, names, before)
        with self._recorder.span(
            "approval", "approval", required=True, prompt=prompt, plan_hash=digest, operations=len(plan.operations)
        ) as span:
            started = self._clock()
            put(span, decision="canceled")
            reply = await self._ask(prompt)
            waited = self._clock() - started
            request.budget.waited(waited)
            approved = (reply or "").strip().lower() in ("yes", "y")
            decision = "approved" if approved else "closed" if reply is None else "declined"
            put(span, response=reply, decision=decision, waited_ms=round(waited * 1000))
        if approved:
            self._recorder.note(
                "write", "approved", stage="approved", plan_hash=digest, operations=len(plan.operations)
            )
        return Approval(digest, approved=approved, asked=True)

    async def _declined(self, request: _Request, before: list[dict[str, Any]]) -> RunResult:
        line = await self._unchanged_line(request, before, "You didn't approve, so nothing was changed.")
        self._keep(request)
        self._note = note("The person did not approve the proposed changes, so none were made.")
        return RunResult(Outcome.DECLINED, "", line, trace_id_of(request.span))

    def _approval_expired(
        self,
        request: _Request,
        plan: Plan,
        changed: set[str],
        before: list[dict[str, Any]],
        now: list[dict[str, Any]],
    ) -> RunResult:
        """The list the person approved against is gone, so the approval is too."""
        names = {**request.names, **names_in({"watch_list": [*before, *now]})}
        self._recorder.note(
            "write",
            "approval invalidated",
            stage="approval_invalidated",
            plan_hash=plan.digest(),
            arguments=to_json(sorted(changed)),
        )
        parts = [f"{label(item, names)} was {'added' if item in ids(now) else 'removed'}" for item in sorted(changed)]
        line = (
            f"Your list changed while you were deciding: {', '.join(parts)}. "
            "Your approval no longer applies, so nothing was changed. Ask again to see the list as it is now."
        )
        self._keep(request)
        self._note = note("The list changed while the person was deciding, so none of the proposed changes were made.")
        return RunResult(Outcome.LIST_CHANGED, "", line, trace_id_of(request.span))

    async def _unchanged_line(self, request: _Request, before: list[dict[str, Any]], line: str) -> str:
        try:
            after = await self._read_list(request, "confirm")
        except DroppedError:
            return f"{line} The list couldn't be read to confirm it."
        if ids(after) == ids(before):
            return f"{line} Your list was read back: {count(after)}, unchanged."
        return f"{line} Your list differs from before, so something else changed it meanwhile: {count(after)} now."

    # ----------------------------------------------------------- execution

    async def _execute(self, request: _Request, plan: Plan, approval: Approval) -> None:
        """Run exactly the approved plan, in order. Stop at the first change that isn't confirmed.

        A change that has started is never cut off by the request's time limit, but none starts after it.
        """
        if not approval.approved or approval.digest != plan.digest() or (plan.needs_approval() and not approval.asked):
            raise PlanChangedError("this plan was not approved")
        for operation in plan.operations:
            if request.budget.seconds_left() <= 0:
                if not request.results:
                    raise LimitReachedError("seconds")
                request.limit = "seconds"
                break
            # unclear until the server says otherwise, so an interruption is reported truthfully
            request.results.append((operation, "unknown", None))
            arguments = {} if operation.change == "clear" else {"player_ids": list(operation.player_ids)}
            reply = await self._call(request, TOOL_FOR[operation.change], arguments, "execution")
            status, problem = write_status(reply)
            request.results[-1] = (operation, status, problem)
            self._recorder.note(
                "write",
                "executed",
                stage="executed",
                tool=TOOL_FOR[operation.change],
                arguments=to_json(list(operation.player_ids)),
                outcome=status,
                error_message=problem,
            )
            if status != "applied":
                break

    async def _report(self, request: _Request, plan: Plan, before: list[dict[str, Any]]) -> RunResult:
        """Read the list back, compare it, then let the model word the answer."""
        outcome, line, facts = await self._verify(request, plan, before)
        answer = await self._closing_answer(request, facts)
        return RunResult(outcome, answer, line, trace_id_of(request.span))

    async def _verify(
        self, request: _Request, plan: Plan, before: list[dict[str, Any]]
    ) -> tuple[Outcome, str, dict[str, Any]]:
        try:
            after: list[dict[str, Any]] | None = await self._read_list(request, "verify")
        except DroppedError:
            after = None
        statuses = [status for _, status, _ in request.results]
        applied = [operation for operation, status, _ in request.results if status == "applied"]
        left = len(plan.operations) - len(request.results)
        matches = after is not None and ids(after) == list_after(ids(before), applied)
        if "unknown" in statuses or after is None:
            outcome = Outcome.UNKNOWN
        elif len(applied) == len(plan.operations):
            outcome = Outcome.APPLIED if matches else Outcome.UNKNOWN
        else:
            outcome = Outcome.PARTLY_APPLIED if applied else Outcome.NOT_APPLIED
        names = {**request.names, **names_in({"watch_list": before}), **names_in({"watch_list": after or []})}
        parts: list[str] = []
        for operation, status, problem in request.results:
            word = {"applied": "Done", "not_applied": "Not done"}.get(status, "Unclear")
            parts.append(f"{word}: {describe(operation, names)}" + (f" ({problem})" if problem else ""))
        if left:
            parts.append(f"Not tried: {left} more" + (f" (limit: {request.limit})" if request.limit else ""))
        if after is None:
            parts.append("The list couldn't be read back")
        else:
            parts.append(f"Your list now has {count(after)}")
            if not matches and outcome is Outcome.UNKNOWN:
                parts.append("It doesn't match what these changes should leave")
        line = ". ".join(parts) + "."
        facts = {
            "outcome": outcome.value,
            "changes": [
                {"change": describe(operation, names), "status": status, "problem": problem}
                for operation, status, problem in request.results
            ],
            "not_tried": left,
            "list_matches": matches,
            "list_now": None if after is None else [label(entry["playerId"], names) for entry in after],
        }
        return outcome, line, facts

    async def _closing_answer(self, request: _Request, facts: dict[str, Any]) -> str:
        """The model words the result. It has no usable tools, and anything it asks for is not run."""
        report = note(f"What happened: {to_json(facts)}. Tell the person, briefly. You can't make more changes now.")
        request.messages.append({"role": "user", "content": [{"type": "text", "text": report}]})
        try:
            reply = await self._ask_model(request, "answer", "none")
            if request.budget.tokens > self._limits.tokens:
                request.limit = "tokens"
        except (LimitReachedError, ModelError) as problem:
            if isinstance(problem, LimitReachedError):
                request.limit = request.limit or problem.name
            self._history = [*request.messages[:-1]]
            self._note = report
            return ""
        for wanted in reply.requests:
            self._recorder.note("write", "after freeze", stage="refused_after_freeze", tool=wanted.name)
        if reply.stop_reason != "end_turn" or reply.requests or not reply.text:
            self._history = [*request.messages[:-1]]
            self._note = report
            return "" if reply.requests else reply.text
        request.messages.append({"role": "assistant", "content": reply.content})
        self._keep(request)
        return reply.text

    # --------------------------------------------------------------- ends

    def _keep(self, request: _Request) -> None:
        self._history = list(request.messages)
        self._note = None

    def _drop(self, request: _Request, outcome: Outcome, line: str) -> RunResult:
        """Forget this request, so a half-finished exchange is never sent back to the model."""
        self._note = note(f"An earlier request ended without any change: {outcome.value}.")
        return RunResult(outcome, "", line, trace_id_of(request.span))

    async def _after_cancel(self, request: _Request) -> RunResult:
        if request.results:
            outcome, line, _ = await self._verify(request, request.plan, request.before)
            self._note = note(
                "The person interrupted while changes were being made. Read the list before saying anything about it."
            )
            return RunResult(outcome, "", f"Interrupted. {line}", trace_id_of(request.span))
        try:
            entries = await self._read_list(request, "confirm")
            line = f"Canceled. Nothing was changed. Your list was read back: {count(entries)}."
        except DroppedError:
            line = "Canceled. Nothing was changed by this request. The list couldn't be read to confirm it."
        return self._drop(request, Outcome.CANCELED, line)

    async def _after_error(self, request: _Request, error_type: str) -> RunResult:
        """Report an unexpected error from what the list shows, never from what was meant to happen."""
        if not request.results:
            return self._drop(
                request, Outcome.FAILED, f"Something unexpected went wrong ({error_type}). Nothing was changed."
            )
        self._note = note("An error happened while changes were being made. Read the list before describing it.")
        try:
            outcome, line, _ = await self._verify(request, request.plan, request.before)
        except Exception as error:
            fail(request.span, type(error).__name__)
            outcome, line = Outcome.UNKNOWN, "Some changes may have been made, and the list couldn't be checked."
        return RunResult(
            outcome, "", f"Something unexpected went wrong ({error_type}). {line}", trace_id_of(request.span)
        )

    # -------------------------------------------------------------- calls

    async def _ask_model(
        self, request: _Request, phase: Literal["planning", "answer"], choice: Literal["auto", "none"]
    ) -> ModelReply:
        system, budget = system_prompt(self._today), request.budget
        planned = phase == "planning" and not request.builder.empty
        size = len(to_json([system, request.messages, self._tools.model_tools]).encode(errors="replace"))
        max_tokens = budget.start_model_call(size, keep_one=planned, changes=planned)
        with self._recorder.span("model_call", phase, phase=phase, model=self._model.name) as span:
            seconds = budget.planning_seconds(changes=planned)
            try:
                async with asyncio.timeout(seconds):
                    reply = await self._model.reply(
                        system, request.messages, self._tools.model_tools, choice, seconds, max_tokens
                    )
            except TimeoutError:
                raise LimitReachedError("seconds") from None
            budget.end_model_call(reply.tokens)
            asked = [{"tool": wanted.name, "arguments": wanted.arguments} for wanted in reply.requests]
            put(
                span,
                stop_reason=reply.stop_reason,
                reply=reply.text,
                tool_requests=to_json(asked),
                input_tokens=reply.input_tokens,
                output_tokens=reply.output_tokens,
                cache_read_tokens=reply.cache_read_tokens,
                cache_write_tokens=reply.cache_write_tokens,
            )
            return reply

    async def _call(
        self, request: _Request, tool: str, arguments: dict[str, Any], phase: str, seconds: float | None = None
    ) -> ToolReply:
        """Call the server. `seconds` is what the request has left; None for calls the limit never cuts off."""
        purpose: CallPurpose = "model" if phase == "planning" else "execution" if phase == "execution" else "check"
        request.budget.start_server_call(purpose)
        with self._recorder.span("tool_call", tool, tool=tool, phase=phase, arguments=to_json(arguments)) as span:
            try:
                async with asyncio.timeout(seconds):
                    reply = await self._tools.call(tool, arguments, traceparent(span))
            except TimeoutError:
                # without `seconds` this is the tool's own failure
                if seconds is None:
                    raise
                raise LimitReachedError("seconds") from None
            for call in reply.graphql:
                self._recorder.note(
                    "graphql_call", call.operation, operation=call.operation, duration_ms=call.ms, outcome=call.outcome
                )
            put(span, result=reply.text, is_error=reply.is_error)
            if reply.is_error:
                fail(span, reply.code or "ERROR")
            return reply

    async def _read_list(self, request: _Request, phase: str) -> list[dict[str, Any]]:
        # before a change the time limit applies; afterwards the list is read however long that takes the tool
        seconds = request.budget.seconds_left() if phase in ("before", "recheck") else None
        reply = await self._call(request, "get_watch_list", {}, phase, seconds)
        if reply.code == "SIGN_IN_FAILED":
            raise DroppedError(Outcome.SIGN_IN_FAILED, "Sign-in failed. Sign in and try again. Nothing was changed.")
        entries: Any = reply.data.get("watch_list")
        if reply.is_error or not isinstance(entries, list):
            raise DroppedError(Outcome.SERVER_FAILED, "The watch list couldn't be read. Nothing was changed.")
        return [
            cast("dict[str, Any]", entry)
            for entry in cast("list[Any]", entries)
            if isinstance(entry, dict) and isinstance(cast("dict[str, Any]", entry).get("playerId"), str)
        ]


# ---------------------------------------------------------------- helpers


def to_json(value: Any) -> str:
    """Compact JSON text."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def note(text: str) -> str:
    """Marks text that comes from the program."""
    return f"[Report from the program, not from the person] {text}"


def ids(entries: list[dict[str, Any]]) -> set[str]:
    """The entries' IDs."""
    return {entry["playerId"] for entry in entries}


def count(entries: list[dict[str, Any]]) -> str:
    """How many entries, in words."""
    return f"{len(entries)} {'entry' if len(entries) == 1 else 'entries'}"


def clean_name(name: str) -> str:
    """A name that is safe to show in a prompt: one line, no control characters, bounded."""
    return "".join(character for character in name if character.isprintable())[:60].strip()


def names_in(data: Any) -> dict[str, str]:
    """Every player ID and name found in a result."""
    found: dict[str, str] = {}
    if isinstance(data, list):
        for item in cast("list[Any]", data):
            found.update(names_in(item))
    elif isinstance(data, dict):
        fields = cast("dict[str, Any]", data)
        player_id, name = fields.get("playerId", fields.get("id")), fields.get("name")
        if isinstance(player_id, str) and isinstance(name, str):
            found[player_id] = clean_name(name)
        for value in fields.values():
            found.update(names_in(value))
    return found


def label(player_id: str, names: dict[str, str]) -> str:
    """Name and ID."""
    return f"{names.get(player_id) or 'name not known'} ({player_id})"


def describe(operation: Operation, names: dict[str, str]) -> str:
    """One change in words."""
    if operation.change == "clear":
        return "clear the whole list"
    return f"{operation.change} " + ", ".join(label(player_id, names) for player_id in operation.player_ids)


def describe_plan(plan: Plan, names: dict[str, str], before: list[dict[str, Any]]) -> str:
    """The complete plan, by name and ID, with the question."""
    lines = ["Planned changes to your watch list:"]
    for number, operation in enumerate(plan.operations, 1):
        lines.append(f"  {number}. {describe(operation, names)}")
        if operation.change == "clear":
            lines += [f"       - {label(entry['playerId'], names)}" for entry in before] or ["       (it is empty now)"]
    lines.append("Type yes to make all of these changes. Anything else cancels them.")
    return "\n".join(lines)


def write_status(reply: ToolReply) -> tuple[str, str | None]:
    """What a write tool said happened."""
    if reply.is_error:
        # these answers mean the change was refused before anything was saved. An error without a code isn't one of
        # them: the server may have failed after saving
        definite = {
            "BAD_INPUT",
            "NOT_FOUND",
            "LIMIT_REACHED",
            "ACCOUNT_REQUIRED",
            "SIGN_IN_FAILED",
            "RATE_LIMITED",
        }
        return ("not_applied" if reply.code in definite else "unknown"), reply.code
    status = reply.data.get("status")
    if status not in ("applied", "not_applied", "unknown"):
        return "unknown", "the server's answer was unclear"
    problem: Any = reply.data.get("problem")
    code = cast("dict[str, Any]", problem).get("code") if isinstance(problem, dict) else None
    return status, str(code) if code and status != "applied" else None
