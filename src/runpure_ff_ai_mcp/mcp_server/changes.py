"""`watch_list_changes`: both histories for the whole list, within a fixed size (spec section 4.1)."""

from __future__ import annotations

import json
from typing import Any

from ..graphql_client.client import CallLog, GraphQLClient

BATCH = 50
MAX_CHARACTERS = 30_000


async def list_changes(client: GraphQLClient, since: str, log: CallLog) -> dict[str, Any]:
    """Read the list, then both histories in batches, in list order, until everything fits or the size is reached."""
    entries: list[dict[str, Any]] = await client.run("WatchList", {}, log)
    result: dict[str, Any] = {
        "since": since,
        "entries": len(entries),
        "injury": [],
        "depth_chart": [],
        "not_covered": [],
        "unknown_ids": [],
        "truncated": False,
        "left_out": [],
    }
    used = 0
    for start in range(0, len(entries), BATCH):
        batch = entries[start : start + BATCH]
        if result["truncated"]:
            result["left_out"] += [_label(entry) for entry in batch]
            continue
        player_ids = [entry["playerId"] for entry in batch]
        injury = await client.run("InjuryHistory", {"playerIds": player_ids, "since": since, "changesOnly": True}, log)
        depth = await client.run("DepthChartHistory", {"playerIds": player_ids, "since": since}, log)
        # notCovered and unknownIds may differ between the two reads; keep each once, in list order
        for source, target in (("notCovered", "not_covered"), ("unknownIds", "unknown_ids")):
            found = {*injury[source], *depth[source]}
            result[target] += [player_id for player_id in player_ids if player_id in found]
        injuries = {player["playerId"]: player for player in injury["players"]}
        depths = {player["playerId"]: player for player in depth["players"]}
        for entry in batch:
            player_id = entry["playerId"]
            parts = [part for part in (injuries.get(player_id), depths.get(player_id)) if part]
            size = sum(len(json.dumps(part)) for part in parts)
            if result["truncated"] or used + size > MAX_CHARACTERS:
                if parts:
                    result["truncated"] = True
                    result["left_out"].append(_label(entry))
                continue
            used += size
            if player_id in injuries:
                result["injury"].append(injuries[player_id])
            if player_id in depths:
                result["depth_chart"].append(depths[player_id])
    return result


def _label(entry: dict[str, Any]) -> str:
    return f"{entry['name']} ({entry['playerId']})"
