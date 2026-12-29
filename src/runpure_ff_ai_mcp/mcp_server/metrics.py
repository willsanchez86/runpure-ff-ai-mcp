"""The stat names the backend accepts, by kind (spec section 2.3)."""

from __future__ import annotations

from typing import Literal, get_args

Offense = Literal[
    "TARGETS", "RECEPTIONS", "RECEIVING_YARDS", "RECEIVING_TDS", "CARRIES", "RUSHING_YARDS", "RUSHING_TDS",
    "COMPLETIONS", "ATTEMPTS", "PASSING_YARDS", "PASSING_TDS", "INTERCEPTIONS_THROWN", "SACKS_TAKEN", "FUMBLES",
    "FUMBLES_LOST",
]  # fmt: skip
Kicking = Literal["FIELD_GOALS_MADE", "FIELD_GOALS_MISSED", "FIELD_GOALS_MADE_50_PLUS", "EXTRA_POINTS_MADE"]
Defense = Literal[
    "DEFENSE_SACKS", "DEFENSE_INTERCEPTIONS", "DEFENSE_FUMBLE_RECOVERIES", "DEFENSE_TDS", "DEFENSE_SAFETIES",
    "POINTS_ALLOWED", "YARDS_ALLOWED",
]  # fmt: skip
Metric = Literal[Offense, Kicking, Defense]
Position = Literal["QB", "RB", "WR", "TE", "K", "DEF"]

FAMILIES: dict[str, frozenset[str]] = {
    "offense": frozenset(get_args(Offense)),
    "kicking": frozenset(get_args(Kicking)),
    "team defense": frozenset(get_args(Defense)),
}


def same_family(metrics: list[str]) -> bool:
    """True when every metric is of one kind."""
    return any(family.issuperset(metrics) for family in FAMILIES.values())
