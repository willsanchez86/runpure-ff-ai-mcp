"""Confirmed defects of 2026-12-03, kept as tests: trace failures, unexpected errors, a list that changed, budgets.

Spec sections 6.1 to 6.4; MA-8, MA-14, MA-24 to MA-27.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from runpure_ff_ai_mcp.agent.limits import MAX_REPLY_TOKENS, Limits
from runpure_ff_ai_mcp.agent.loop import Agent, Outcome, RunResult
from runpure_ff_ai_mcp.agent.model import ModelError
from runpure_ff_ai_mcp.agent.session import ToolReply
from runpure_ff_ai_mcp.tracing.record import Recorder

from .fakes import ScriptedModel, asks, says
from .test_agent import CLEAR, TODAY, World, add, remove, world

pytestmark = pytest.mark.anyio
Call = Callable[[str, dict[str, Any], str], Any]
# A file where a folder should be: Windows raises the first, Linux the second.
FOLDER_BLOCKED = {"FileExistsError", "NotADirectoryError"}


def one_add() -> ScriptedModel:
    return ScriptedModel(asks(add("a")), says("planned"), says("ok"))


def request_record(w: World, result: RunResult) -> dict[str, Any]:
    return next(line for line in w.trace(result) if line.get("kind") == "request")


def spans(w: World, result: RunResult, kind: str) -> list[dict[str, Any]]:
    return [line for line in w.trace(result) if line.get("kind") == kind]


# --------------------------------------------------------------- trace failures


async def test_a_server_trace_that_cannot_be_saved_changes_no_outcome(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    (tmp_path / "server").write_text("a file where the folder should be")
    async with world(tmp_path, one_add()) as w:
        result = await w.say()
    assert (result.outcome, w.backend.entries) == (Outcome.APPLIED, ["a"])
    assert "Done: add" in (result.outcome_line or "")
    # the failure is still visible: in the log, and on the request's own line
    assert any(result.trace_id in record.message for record in caplog.records if record.name == "runpure.trace")
    lines = [json.loads(record.message) for record in caplog.records if record.name == "runpure.mcp"]
    (line,) = [line for line in lines if line["tool"] == "add_to_watch_list"]
    assert line["outcome"] == "ok"
    assert line["trace_not_saved"] in FOLDER_BLOCKED


async def test_an_agent_trace_that_cannot_be_saved_changes_no_outcome(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    blocked = tmp_path / "blocked"
    blocked.write_text("a file where the folder should be")
    async with world(tmp_path, one_add()) as w:
        agent = Agent(w.model, w.session, w.person.ask, Recorder(blocked), TODAY)
        result = await agent.handle("please")
    assert (result.outcome, result.answer, w.backend.entries) == (Outcome.APPLIED, "ok", ["a"])
    assert result.trace_problem in FOLDER_BLOCKED
    assert any(result.trace_id in record.message for record in caplog.records if record.name == "runpure.trace")


async def test_a_saved_trace_reports_no_problem(tmp_path: Path) -> None:
    async with world(tmp_path, one_add()) as w:
        assert (await w.say()).trace_problem is None


def test_only_the_kind_of_trace_failure_is_kept(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    blocked = tmp_path / "private-name"
    blocked.write_text("x")
    recorder = Recorder(blocked)
    with recorder.span("request", "request", new_run=True, user_message="something private"):
        pass
    assert "private" not in caplog.text


# ------------------------------------------------------------ unexpected errors


async def test_an_error_without_a_code_is_never_reported_as_not_done(tmp_path: Path) -> None:
    async with world(tmp_path, one_add()) as w:
        real: Call = w.session.call

        async def crash_after_saving(name: str, arguments: dict[str, Any], traceparent: str) -> ToolReply:
            reply = await real(name, arguments, traceparent)
            return ToolReply("tool failed", {}, True, "REFUSED") if name.startswith("add") else reply

        w.session.call = crash_after_saving
        result = await w.say()
    assert (result.outcome, w.backend.entries) == (Outcome.UNKNOWN, ["a"])
    assert "Unclear: add" in (result.outcome_line or "")
    assert "now has 1 entry" in (result.outcome_line or "")


async def test_a_server_tool_that_crashes_after_saving_is_not_a_definite_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Broken(Recorder):
        calls = 0

        def failure_of(self, trace_id: str) -> str | None:
            self.calls += 1
            # the server's second call is the change; it has already been saved
            if self.calls == 2:
                raise RuntimeError("bug after the change")
            return super().failure_of(trace_id)

    monkeypatch.setattr("runpure_ff_ai_mcp.mcp_server.app.Recorder", Broken)
    async with world(tmp_path, one_add()) as w:
        result = await w.say()
    assert (result.outcome, w.backend.entries) == (Outcome.UNKNOWN, ["a"])


async def test_an_unexpected_error_between_changes_is_reported_from_the_list(tmp_path: Path) -> None:
    model = ScriptedModel(asks(add("a"), add("b"), add("c")), says(""), says("ok"))
    async with world(tmp_path, model, "yes") as w:
        real: Call = w.session.call
        seen: list[str] = []

        async def fail_second_write(name: str, arguments: dict[str, Any], traceparent: str) -> ToolReply:
            seen.append(name)
            if seen.count("add_to_watch_list") == 2 and name.startswith("add"):
                raise RuntimeError("bug")
            return await real(name, arguments, traceparent)

        w.session.call = fail_second_write
        result = await w.say()
        error = request_record(w, result)["error_type"]
    assert (result.outcome, w.backend.entries) == (Outcome.UNKNOWN, ["a"])
    line = result.outcome_line or ""
    for part in ("RuntimeError", "Done: add", "Unclear: add", "Not tried: 1 more", "now has 1 entry"):
        assert part in line
    assert error == "RuntimeError"


async def test_an_unexpected_error_before_any_change_says_nothing_changed(tmp_path: Path) -> None:
    async with world(tmp_path, ScriptedModel(asks(add("a")), RuntimeError("bug")), entries=["x"]) as w:
        result = await w.say()
        assert (result.outcome, w.backend.writes()) == (Outcome.FAILED, [])
        assert "Nothing was changed" in (result.outcome_line or "")
        assert "bug" not in (result.outcome_line or "")


async def test_an_unexpected_error_while_checking_is_unknown(tmp_path: Path) -> None:
    async with world(tmp_path, one_add()) as w:
        real: Call = w.session.call

        async def fail_checks(name: str, arguments: dict[str, Any], traceparent: str) -> ToolReply:
            if name == "get_watch_list" and w.backend.writes():
                raise RuntimeError("bug")
            return await real(name, arguments, traceparent)

        w.session.call = fail_checks
        result = await w.say()
    assert (result.outcome, w.backend.entries) == (Outcome.UNKNOWN, ["a"])
    assert "couldn't be checked" in (result.outcome_line or "")


async def test_the_agent_works_after_an_unexpected_error(tmp_path: Path) -> None:
    async with world(tmp_path, ScriptedModel(RuntimeError("bug"), says("Hello."))) as w:
        await w.say("first")
        assert (await w.say("second")).answer == "Hello."


# --------------------------------------------- the list changed while deciding


MATTERS: list[tuple[tuple[str, Any], list[str], list[str]]] = [
    ((CLEAR, {}), ["x"], ["x", "new"]),
    ((CLEAR, {}), ["x", "y"], ["x"]),
    (remove("x"), ["x", "y"], ["y"]),
    (add("a", "b"), ["x"], ["x", "a"]),
]


@pytest.mark.parametrize(("planned", "start", "then"), MATTERS)
async def test_a_change_that_matters_ends_the_approval(
    tmp_path: Path, planned: tuple[str, Any], start: list[str], then: list[str]
) -> None:
    async with world(tmp_path, ScriptedModel(asks(planned), says("planned")), "yes", entries=start) as w:
        w.person.on_ask = lambda: setattr(w.backend, "entries", list(then))
        result = await w.say()
        stages = [line["stage"] for line in spans(w, result, "write")]
    assert (result.outcome, w.backend.entries, w.backend.writes()) == (Outcome.LIST_CHANGED, then, [])
    (changed,) = set(start) ^ set(then)
    assert f"({changed})" in (result.outcome_line or "")
    assert "nothing was changed" in (result.outcome_line or "")
    assert stages[-1] == "approval_invalidated"
    assert len(w.person.prompts) == 1


async def test_a_change_to_other_entries_keeps_the_approval(tmp_path: Path) -> None:
    async with world(tmp_path, ScriptedModel(asks(remove("x")), says(""), says("ok")), "yes", entries=["x"]) as w:
        w.person.on_ask = lambda: w.backend.entries.append("other")
        result = await w.say()
    assert (result.outcome, w.backend.entries) == (Outcome.APPLIED, ["other"])


async def test_nothing_runs_when_the_list_cannot_be_read_again(tmp_path: Path) -> None:
    async with world(tmp_path, ScriptedModel(asks((CLEAR, {})), says("")), "yes", entries=["x"]) as w:
        w.person.on_ask = lambda: w.backend.fail.__setitem__("WatchList", "INTERNAL_ERROR")
        result = await w.say()
    assert (result.outcome, w.backend.entries, w.backend.writes()) == (Outcome.SERVER_FAILED, ["x"], [])


async def test_the_check_is_not_a_lock(tmp_path: Path) -> None:
    """Known limit: an entry added after the second read and before the clear is still removed, unseen."""
    async with world(tmp_path, ScriptedModel(asks((CLEAR, {})), says(""), says("ok")), "yes", entries=["x"]) as w:

        async def add_just_before(name: str) -> None:
            if name == "ClearWatchList":
                w.backend.entries.append("too late to see")

        w.backend.before = add_just_before
        result = await w.say()
    assert (result.outcome, w.backend.entries) == (Outcome.APPLIED, [])


# ---------------------------------------------------------------------- budgets


async def test_every_real_call_is_counted_by_purpose(tmp_path: Path) -> None:
    model = ScriptedModel(
        asks(("get_watch_list", {}), *[add(f"p{item}") for item in range(19)]), says("planned"), says("ok")
    )
    async with world(tmp_path, model, "yes") as w:
        result = await w.say()
        record, calls = request_record(w, result), spans(w, result, "tool_call")
    assert record["tool_calls"] == 20
    assert record["proposed_writes"] == 19
    assert record["server_calls_model"] == 1
    assert record["server_calls_execution"] == 19
    assert record["server_calls_check"] == 3
    assert len(calls) == 1 + 19 + 3
    assert [call["phase"] for call in calls if call["phase"] not in ("planning", "execution")] == [
        "before", "recheck", "verify",
    ]  # fmt: skip
    assert (record["model_calls"], record["unmeasured_model_calls"]) == (3, 0)


async def test_a_failed_model_call_is_counted_with_unknown_tokens(tmp_path: Path) -> None:
    async with world(tmp_path, ScriptedModel(ModelError("status 529"))) as w:
        record = request_record(w, await w.say())
    assert (record["model_calls"], record["unmeasured_model_calls"], record["total_tokens"]) == (1, 1, 0)


async def test_a_model_call_that_does_not_fit_is_not_made(tmp_path: Path) -> None:
    async with world(tmp_path, ScriptedModel(says("x")), limits=Limits(tokens=600)) as w:
        result = await w.say()
    assert (result.outcome, w.model.seen) == (Outcome.STOPPED_AT_LIMIT, [])
    assert "tokens" in (result.outcome_line or "")


async def test_the_longest_reply_shrinks_with_the_tokens_left(tmp_path: Path) -> None:
    model = ScriptedModel(asks(("get_watch_list", {}), tokens=54_000), says("ok"))
    async with world(tmp_path, model) as w:
        await w.say()
    # 60,000 - 54,005 used; the second call resends those 54,005, so it can't fit
    assert model.max_tokens == [MAX_REPLY_TOKENS]
    smaller = ScriptedModel(asks(("get_watch_list", {}), tokens=27_000), says("ok"))
    async with world(tmp_path, smaller) as w:
        assert (await w.say()).outcome is Outcome.ANSWERED
    assert smaller.max_tokens[0] == MAX_REPLY_TOKENS
    assert smaller.max_tokens[1] < 60_000 - 2 * 27_000


async def test_the_closing_answer_is_left_out_when_it_does_not_fit(tmp_path: Path) -> None:
    async with world(tmp_path, ScriptedModel(asks(add("a")), says("planned", tokens=40_000), says("late"))) as w:
        result = await w.say()
        limit = request_record(w, result)["limit"]
    assert (result.outcome, result.answer, limit) == (Outcome.APPLIED, "", "tokens")
    assert "Your list now has 1 entry" in (result.outcome_line or "")


async def test_passing_the_token_limit_in_the_last_call_is_recorded(tmp_path: Path) -> None:
    async with world(tmp_path, ScriptedModel(asks(add("a")), says(""), says("late", tokens=99_999))) as w:
        result = await w.say()
        record = request_record(w, result)
    assert (result.outcome, record["limit"]) == (Outcome.APPLIED, "tokens")


async def test_a_slow_read_stops_at_the_time_limit(tmp_path: Path) -> None:
    model = ScriptedModel(asks(("get_watch_list", {})), asks(("get_watch_list", {})), says("fine"))
    async with world(tmp_path, model, limits=Limits(seconds=0.5, change_seconds=0.1)) as w:

        async def slow(_name: str) -> None:
            await asyncio.sleep(1.5)

        w.backend.before = slow
        started = time.perf_counter()
        result = await w.say()
        assert time.perf_counter() - started < 1.2
        assert (result.outcome, w.backend.writes()) == (Outcome.STOPPED_AT_LIMIT, [])
        w.backend.before = None
        assert (await w.say()).answer == "fine"


async def test_changes_do_not_start_without_time_to_make_them(tmp_path: Path) -> None:
    now = [0.0]
    model = ScriptedModel(asks(add("a", "b")), says("planned"))
    async with world(tmp_path, model, "yes", clock=lambda: now[0]) as w:
        # the second call ends with 20 of the 120 seconds left; 30 are kept for the changes
        model.on_reply = lambda: now.__setitem__(0, now[0] + 50.0)
        result = await w.say()
    assert (result.outcome, w.person.prompts, w.backend.writes()) == (Outcome.STOPPED_AT_LIMIT, [], [])


async def test_no_change_starts_after_the_time_limit_but_one_in_progress_finishes(tmp_path: Path) -> None:
    now = [0.0]
    model = ScriptedModel(asks(add("a"), add("b"), add("c")), says(""), says("ok"))
    async with world(tmp_path, model, "yes", clock=lambda: now[0]) as w:

        async def slow(name: str) -> None:
            if name == "AddToWatchList":
                now[0] += 70.0

        w.backend.before = slow
        result = await w.say()
        record = request_record(w, result)
    assert (result.outcome, w.backend.entries) == (Outcome.PARTLY_APPLIED, ["a", "b"])
    assert "Not tried: 1 more (limit: seconds)" in (result.outcome_line or "")
    # the list is read back although the time is used up, and the wording by the model is left out
    assert "Your list now has 2 entries" in (result.outcome_line or "")
    assert (record["limit"], result.answer, record["server_calls_check"]) == ("seconds", "", 3)


async def test_time_used_up_before_the_first_change_changes_nothing(tmp_path: Path) -> None:
    now = [0.0]
    model = ScriptedModel(asks((CLEAR, {})), says(""))
    async with world(tmp_path, model, "yes", entries=["x"], clock=lambda: now[0]) as w:
        reads: list[str] = []

        async def slow(name: str) -> None:
            reads.append(name)
            if reads.count("WatchList") == 2:
                now[0] += 500.0

        w.backend.before = slow
        result = await w.say()
    assert (result.outcome, w.backend.entries, w.backend.writes()) == (Outcome.STOPPED_AT_LIMIT, ["x"], [])
