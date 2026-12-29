"""The shape of every reply. A reply that doesn't fit is malformed, and nothing is guessed (spec section 4.2)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict


class Reply(BaseModel):
    """Base: exact types, no unknown fields."""

    model_config = ConfigDict(extra="forbid", strict=True)


class FoundPlayer(Reply):
    """A search match."""

    id: str
    name: str
    position: str
    team: str | None
    jerseyNumber: int | None  # noqa: N815
    age: int | None
    yearsExp: int | None  # noqa: N815
    gameStatus: str | None  # noqa: N815
    practiceStatus: str | None  # noqa: N815
    rosterStatus: str | None  # noqa: N815
    rosterStatusDescription: str | None  # noqa: N815


class SearchResult(Reply):
    """Search matches."""

    items: list[FoundPlayer]
    truncated: bool


class StatValue(Reply):
    """One metric's value."""

    metric: str
    value: float | int | None


class StatRow(Reply):
    """One player's week or total."""

    playerId: str  # noqa: N815
    name: str
    position: str
    team: str | None
    week: int | None
    weeksPlayed: int  # noqa: N815
    values: list[StatValue]


class StatsResult(Reply):
    """Stats and the weeks they cover."""

    season: int
    fromWeek: int  # noqa: N815
    toWeek: int  # noqa: N815
    lastWeekComplete: bool  # noqa: N815
    truncated: bool
    unknownIds: list[str]  # noqa: N815
    rows: list[StatRow]


class SeasonWeek(Reply):
    """A week of a season."""

    season: int
    week: int


Listing = Literal["LISTED", "NOT_LISTED", "NO_REPORT"]


class InjurySnapshot(Reply):
    """The week a status is compared with."""

    season: int
    week: int
    team: str
    listing: Listing
    gameStatus: str | None  # noqa: N815
    practiceStatus: str | None  # noqa: N815
    primaryInjury: str | None  # noqa: N815


class InjuryWeek(Reply):
    """One game week."""

    season: int
    week: int
    gameType: str  # noqa: N815
    gameDate: str | None  # noqa: N815
    team: str
    teamInferred: bool  # noqa: N815
    listing: Listing
    gameStatus: str | None  # noqa: N815
    practiceStatus: str | None  # noqa: N815
    primaryInjury: str | None  # noqa: N815
    comparison: Literal["CHANGED", "SAME", "NOT_COMPARABLE"]
    previous: InjurySnapshot | None


class InjuryCoverage(Reply):
    """What the injury data covers."""

    first: SeasonWeek | None
    last: SeasonWeek | None
    latestReport: SeasonWeek | None  # noqa: N815


class PlayerInjuries(Reply):
    """One player's injury weeks."""

    playerId: str  # noqa: N815
    name: str
    coverage: InjuryCoverage
    weeks: list[InjuryWeek]


class InjuryResult(Reply):
    """Injury history."""

    notCovered: list[str]  # noqa: N815
    unknownIds: list[str]  # noqa: N815
    players: list[PlayerInjuries]


class DepthSlot(Reply):
    """One place on a depth chart."""

    team: str
    formation: str
    position: str
    slot: int
    rank: int


class DepthBaseline(Reply):
    """The snapshot changes are measured from."""

    observedAt: str  # noqa: N815
    slots: list[DepthSlot]


class DepthChange(Reply):
    """A change between two snapshots."""

    observedAt: str  # noqa: N815
    previousObservedAt: str  # noqa: N815
    before: list[DepthSlot]
    after: list[DepthSlot]


class DepthCoverage(Reply):
    """What the depth-chart data covers."""

    firstSnapshot: str | None  # noqa: N815
    lastSnapshot: str | None  # noqa: N815
    startsAfterSince: bool  # noqa: N815
    unmatchedRows: int  # noqa: N815


class PlayerDepth(Reply):
    """One player's depth-chart changes."""

    playerId: str  # noqa: N815
    name: str
    coverage: DepthCoverage
    baseline: DepthBaseline | None
    changes: list[DepthChange]


class DepthResult(Reply):
    """Depth-chart history."""

    notCovered: list[str]  # noqa: N815
    unknownIds: list[str]  # noqa: N815
    players: list[PlayerDepth]


class WatchEntry(Reply):
    """One watch-list entry."""

    playerId: str  # noqa: N815
    kind: Literal["PLAYER", "TEAM_DEFENSE"]
    name: str
    position: str
    team: str | None
    addedAt: str  # noqa: N815


class WatchChange(Reply):
    """What one change did."""

    changed: list[str]
    unchanged: list[str]
    watchList: list[WatchEntry]  # noqa: N815
