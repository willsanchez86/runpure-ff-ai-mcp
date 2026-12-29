"""Runs one watch-list change and reports what really happened (spec section 4.2)."""

from __future__ import annotations

from typing import Any, Literal

from ..graphql_client.client import BackendError, CallLog, GraphQLClient

Change = Literal["add", "remove", "clear"]
_OPERATION: dict[Change, str] = {
    "add": "AddToWatchList",
    "remove": "RemoveFromWatchList",
    "clear": "ClearWatchList",
}


def reflects(change: Change, player_ids: list[str], entries: list[dict[str, Any]]) -> bool:
    """True when the list looks the way this change should leave it."""
    present = {entry["playerId"] for entry in entries}
    if change == "add":
        return present.issuperset(player_ids)
    if change == "remove":
        return present.isdisjoint(player_ids)
    return not present


async def change_list(client: GraphQLClient, change: Change, player_ids: list[str], log: CallLog) -> dict[str, Any]:
    """Make the change once, read the list back, and report `applied`, `not_applied` or `unknown`.

    A write is never sent twice. After an unclear failure the list is read once. `unknown` is reported, not
    `not_applied`, when the write could still arrive after that read.
    """
    variables: dict[str, Any] = {} if change == "clear" else {"playerIds": player_ids}
    failure: BackendError | None = None
    result: dict[str, Any] = {}
    try:
        result = await client.run(_OPERATION[change], variables, log)
    except BackendError as error:
        # a refusal is definite: nothing was applied
        if not error.maybe_applied and error.sent:
            raise
        failure = error
    try:
        entries = await client.run("WatchList", {}, log)
    except BackendError:
        status = "not_applied" if failure is not None and not failure.sent else "unknown"
        return _report(status, change, player_ids, result, None, failure)
    if reflects(change, player_ids, entries):
        # a write that was never sent can't be what made the list look like this
        status = "not_applied" if failure is not None and not failure.sent else "applied"
    elif failure is None or failure.code == "TIMEOUT" or (failure.code == "NETWORK" and failure.sent):
        status = "unknown"
    else:
        status = "not_applied"
    return _report(status, change, player_ids, result, entries, failure)


def _report(
    status: str,
    change: Change,
    player_ids: list[str],
    result: dict[str, Any],
    entries: list[dict[str, Any]] | None,
    failure: BackendError | None,
) -> dict[str, Any]:
    return {
        "status": status,
        "change": change,
        "requested": player_ids,
        "changed": result.get("changed"),
        "unchanged": result.get("unchanged"),
        "watch_list": entries,
        "problem": None if failure is None else {"code": failure.code, "message": str(failure)},
    }
