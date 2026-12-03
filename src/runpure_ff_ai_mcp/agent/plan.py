"""The plan of changes for one request, and when it needs approval (spec section 6.1; D15)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal

Change = Literal["add", "remove", "clear"]
WRITE_TOOLS: dict[str, Change] = {
    "add_to_watch_list": "add",
    "remove_from_watch_list": "remove",
    "clear_watch_list": "clear",
}
TOOL_FOR: dict[Change, str] = {change: tool for tool, change in WRITE_TOOLS.items()}
_PLAYER_ID = re.compile(r"[\x20-\x7e]{1,16}")
MAX_IDS = 50


class InvalidWriteError(Exception):
    """The proposed change has bad arguments; it never enters the plan."""


class PlanChangedError(Exception):
    """The plan isn't the one that was approved."""


@dataclass(frozen=True)
class Operation:
    """One change, in the order it was proposed."""

    change: Change
    player_ids: tuple[str, ...] = ()

    @property
    def size(self) -> int:
        """Entries named; clearing the list counts as one."""
        return len(self.player_ids) or 1


@dataclass(frozen=True)
class Plan:
    """An ordered list of changes that can't be edited."""

    operations: tuple[Operation, ...]

    def digest(self) -> str:
        """Identifies exactly these changes in this order."""
        content = [[operation.change, list(operation.player_ids)] for operation in self.operations]
        return hashlib.sha256(json.dumps(content).encode()).hexdigest()

    def needs_approval(self) -> bool:
        """True for any removal, any clear, or more than one distinct added entry."""
        if any(operation.change != "add" for operation in self.operations):
            return True
        return len({player_id for operation in self.operations for player_id in operation.player_ids}) > 1


@dataclass(frozen=True)
class Approval:
    """Permission for the one plan with this digest."""

    digest: str
    approved: bool
    asked: bool


@dataclass
class PlanBuilder:
    """Collects proposals until the plan is frozen."""

    max_entries: int
    _operations: list[Operation] = field(default_factory=list[Operation])

    @property
    def empty(self) -> bool:
        """True when nothing was proposed."""
        return not self._operations

    @property
    def entries(self) -> int:
        """Entries proposed so far."""
        return sum(operation.size for operation in self._operations)

    def propose(self, tool: str, arguments: dict[str, Any]) -> Operation:
        """Check one proposal and add it."""
        operation = check_write(tool, arguments)
        self._operations.append(operation)
        return operation

    def freeze(self) -> Plan:
        """The finished plan."""
        return Plan(tuple(self._operations))


def check_write(tool: str, arguments: dict[str, Any]) -> Operation:
    """Turn a write tool's arguments into a change, or refuse them."""
    change = WRITE_TOOLS[tool]
    if change == "clear":
        if arguments:
            raise InvalidWriteError("clear_watch_list takes no arguments")
        return Operation("clear")
    if set(arguments) != {"player_ids"}:
        raise InvalidWriteError(f"{tool} takes player_ids and nothing else")
    ids: Any = arguments["player_ids"]
    if not isinstance(ids, list) or not 1 <= len(ids) <= MAX_IDS:  # pyright: ignore[reportUnknownArgumentType]
        raise InvalidWriteError(f"player_ids must be a list of 1 to {MAX_IDS} IDs")
    checked: list[str] = []
    for item in ids:  # pyright: ignore[reportUnknownVariableType]
        if not isinstance(item, str) or not _PLAYER_ID.fullmatch(item):
            raise InvalidWriteError("each player ID is 1 to 16 plain characters")
        if item not in checked:
            checked.append(item)
    return Operation(change, tuple(checked))


def material_change(plan: Plan, shown: set[str], now: set[str]) -> set[str]:
    """Entries whose change since the prompt means the approval no longer holds.

    Clearing affects every entry, so any difference counts. Otherwise only entries named in the plan count.
    """
    changed = shown ^ now
    if any(operation.change == "clear" for operation in plan.operations):
        return changed
    return changed & {player_id for operation in plan.operations for player_id in operation.player_ids}


def list_after(before: set[str], operations: list[Operation]) -> set[str]:
    """The IDs the list should hold after these changes."""
    result = set(before)
    for operation in operations:
        if operation.change == "add":
            result |= set(operation.player_ids)
        elif operation.change == "remove":
            result -= set(operation.player_ids)
        else:
            result.clear()
    return result
