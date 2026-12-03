"""The command line: type a message, get an answer."""

from __future__ import annotations

import asyncio
import os
import re
import sys
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from ..tracing.record import Recorder
from .loop import Agent
from .model import ClaudeModel
from .session import open_session


async def ask_person(prompt: str) -> str | None:
    """Show a prompt and wait; None when the input is closed."""
    print(prompt)
    try:
        return await asyncio.to_thread(input, "> ")
    except EOFError:
        return None


async def converse() -> None:
    """Read messages until the person leaves."""
    model = os.environ.get("RUNPURE_AGENT_MODEL")
    if not model:
        sys.exit("settings: RUNPURE_AGENT_MODEL must name a Claude model")
    url = os.environ.get("RUNPURE_MCP_URL", "http://127.0.0.1:8190/mcp-server")
    if not re.match(r"http://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?/", url):
        sys.exit("settings: RUNPURE_MCP_URL must be a local address until Phase 6")
    reference = os.environ.get("RUNPURE_REFERENCE_DATE")
    today = date.fromisoformat(reference) if reference else datetime.now(ZoneInfo("America/New_York")).date()
    recorder = Recorder(Path(os.environ.get("RUNPURE_TRACE_FOLDER", "traces")))
    async with open_session(url) as session:
        agent = Agent(
            ClaudeModel(model, os.environ.get("RUNPURE_AGENT_EFFORT") or None),
            session,
            ask_person,
            recorder,
            today,
            run_label=os.environ.get("RUNPURE_RUN_LABEL") or None,
        )
        print("Ask about NFL players or your watch list. Type quit to leave.")
        while True:
            message = await ask_person("")
            if message is None or message.strip().lower() in ("quit", "exit"):
                return
            if not message.strip():
                continue
            result = await agent.handle(message.strip())
            if result.answer:
                print(f"\n{result.answer}")
            if result.outcome_line:
                print(f"\n[{result.outcome_line}]")
            saved = f" was NOT saved: {result.trace_problem}" if result.trace_problem else ""
            print(f"[trace {result.trace_id}{saved}]\n")


def main() -> None:
    """Start the conversation."""
    try:
        asyncio.run(converse())
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
