"""Render anonymized harness comparison tables for Graded runs.

Inputs
------
Each :class:`HarnessRun` records one Graded run: an opaque harness
identifier, whether the run targeted a public repo or a private repo, whether
the delivery was accepted, its wall time in seconds and its cost.

Model
-----
Harness identifiers never appear in the output.  Every distinct identifier is
mapped to an anonymous label (``Harness A``, ``Harness B``, ... ``Harness AA``)
in sorted identifier order, so labels are stable for a given input set and
consistent across tables.  One table covers all runs, followed by one table
per repo visibility that has runs.  For each harness in a table::

    acceptance_rate = accepted / runs
    median_wall_s   = median(wall_time_s)
    mean_cost       = sum(cost) / runs
    cost_index      = mean_cost / min(mean_cost over the table's harnesses)

so the cheapest harness in a table has a cost index of ``1.00``.  The cost
index is ``None`` when the cheapest mean cost is zero.  Rows are ranked by
acceptance rate (descending), then median wall time and cost index
(ascending), then label.

All arithmetic uses :class:`decimal.Decimal`; floats are rejected so results
are exact and deterministic.  Only the Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "SIGNATURE",
    "VISIBILITIES",
    "HarnessRun",
    "LeaderboardRow",
    "LeaderboardTable",
    "anonymous_label",
    "build_leaderboard",
    "render_leaderboard_markdown",
]

VISIBILITIES = ("public", "private")
SIGNATURE = "The Ormas team"

_RATIO = Decimal("0.0001")
_TENTHS = Decimal("0.1")
_CENTS = Decimal("0.01")
_ALL_SCOPE = "All Graded runs"
_SCOPE_TITLES = {"public": "Public repo runs", "private": "Private repo runs"}


def _to_decimal(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite")
    if number < 0:
        raise ValueError(f"{name} must not be negative")
    return number


@dataclass(frozen=True)
class HarnessRun:
    """One Graded run attributed to a harness.

    ``wall_time_s`` and ``cost`` accept ``Decimal``, ``int`` or numeric ``str``
    values and are normalized to ``Decimal``.  Raises ``TypeError`` for wrong
    types (including floats) and ``ValueError`` for empty identifiers, unknown
    visibilities and negative or non-finite numbers.
    """

    harness_id: str
    visibility: str
    accepted: bool
    wall_time_s: Decimal
    cost: Decimal

    def __post_init__(self) -> None:
        if not isinstance(self.harness_id, str):
            raise TypeError("harness_id must be a str")
        if not self.harness_id.strip():
            raise ValueError("harness_id must not be empty")
        if not isinstance(self.visibility, str):
            raise TypeError("visibility must be a str")
        if self.visibility not in VISIBILITIES:
            raise ValueError(f"visibility must be one of {VISIBILITIES}, got {self.visibility!r}")
        if not isinstance(self.accepted, bool):
            raise TypeError("accepted must be a bool")
        object.__setattr__(self, "wall_time_s", _to_decimal("wall_time_s", self.wall_time_s))
        object.__setattr__(self, "cost", _to_decimal("cost", self.cost))


@dataclass(frozen=True)
class LeaderboardRow:
    """Aggregated metrics for one anonymized harness within a table."""

    rank: int
    label: str
    runs: int
    accepted: int
    acceptance_rate: Decimal
    median_wall_time_s: Decimal
    cost_index: Decimal | None


@dataclass(frozen=True)
class LeaderboardTable:
    """A ranked comparison table for one scope of runs."""

    title: str
    rows: tuple[LeaderboardRow, ...]


def anonymous_label(index: int) -> str:
    """Return the anonymous label for the zero-based ``index`` (A..Z, AA..)."""
    if isinstance(index, bool) or not isinstance(index, int):
        raise TypeError("index must be an int")
    if index < 0:
        raise ValueError("index must not be negative")
    letters = ""
    number = index + 1
    while number:
        number, remainder = divmod(number - 1, 26)
        letters = chr(ord("A") + remainder) + letters
    return f"Harness {letters}"


def _median(values: Sequence[Decimal]) -> Decimal:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def _build_table(
    title: str, runs: Sequence[HarnessRun], labels: dict[str, str]
) -> LeaderboardTable:
    grouped: dict[str, list[HarnessRun]] = {}
    for run in runs:
        grouped.setdefault(run.harness_id, []).append(run)
    mean_costs = {
        harness_id: sum((run.cost for run in group), Decimal(0)) / len(group)
        for harness_id, group in grouped.items()
    }
    cheapest = min(mean_costs.values())
    stats = []
    for harness_id, group in grouped.items():
        accepted = sum(1 for run in group if run.accepted)
        cost_index = None
        if cheapest != 0:
            cost_index = (mean_costs[harness_id] / cheapest).quantize(
                _CENTS, rounding=ROUND_HALF_UP
            )
        stats.append(
            (
                labels[harness_id],
                len(group),
                accepted,
                (Decimal(accepted) / len(group)).quantize(_RATIO, rounding=ROUND_HALF_UP),
                _median([run.wall_time_s for run in group]).quantize(
                    _TENTHS, rounding=ROUND_HALF_UP
                ),
                cost_index,
            )
        )
    stats.sort(
        key=lambda item: (
            -item[3],
            item[4],
            item[5] is None,
            item[5] if item[5] is not None else Decimal(0),
            item[0],
        )
    )
    rows = tuple(LeaderboardRow(rank, *item) for rank, item in enumerate(stats, start=1))
    return LeaderboardTable(title=title, rows=rows)


def build_leaderboard(runs: Iterable[HarnessRun]) -> tuple[LeaderboardTable, ...]:
    """Return the overall table followed by one table per repo visibility.

    Raises ``TypeError`` if any item is not a :class:`HarnessRun` and
    ``ValueError`` if there are no runs.
    """
    collected = list(runs)
    if not collected:
        raise ValueError("at least one run is required")
    for run in collected:
        if not isinstance(run, HarnessRun):
            raise TypeError(f"runs must contain HarnessRun items, got {type(run).__name__}")
    harness_ids = sorted({run.harness_id for run in collected})
    labels = {harness_id: anonymous_label(i) for i, harness_id in enumerate(harness_ids)}
    tables = [_build_table(_ALL_SCOPE, collected, labels)]
    for visibility in VISIBILITIES:
        scoped = [run for run in collected if run.visibility == visibility]
        if scoped:
            tables.append(_build_table(_SCOPE_TITLES[visibility], scoped, labels))
    return tuple(tables)


def _percent(value: Decimal) -> str:
    return f"{(value * 100).quantize(_TENTHS, rounding=ROUND_HALF_UP)}%"


def render_leaderboard_markdown(tables: Sequence[LeaderboardTable]) -> str:
    """Render ``tables`` as a signed Markdown report ending with a newline."""
    if not tables:
        raise ValueError("at least one table is required")
    lines = [
        "# Graded harness leaderboard",
        "",
        "Harnesses are anonymized. Cost index is mean cost per run relative to "
        "the cheapest harness in the same table (1.00 = cheapest).",
    ]
    for table in tables:
        lines.extend(
            [
                "",
                f"## {table.title}",
                "",
                "| Rank | Harness | Runs | Accepted | Acceptance rate "
                "| Median wall time (s) | Cost index |",
                "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in table.rows:
            cost_index = "n/a" if row.cost_index is None else str(row.cost_index)
            lines.append(
                f"| {row.rank} | {row.label} | {row.runs} | {row.accepted} "
                f"| {_percent(row.acceptance_rate)} | {row.median_wall_time_s} "
                f"| {cost_index} |"
            )
    lines.extend(["", f"— {SIGNATURE}"])
    return "\n".join(lines) + "\n"
