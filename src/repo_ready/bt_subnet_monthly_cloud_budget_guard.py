"""Project month-to-date subnet infrastructure spend against a hard monthly ceiling.

Inputs
------
The caller supplies the calendar month, the hard monthly budget ceiling and
one spend amount per elapsed day (day 1 first).  Spend from public repo and
private repo jobs, Graded or not, is aggregated by the caller before it
reaches this module; the guard only sees daily totals.

Model
-----
Projection uses the linear month-to-date run rate::

    spend_to_date   = sum(daily_spend)
    daily_run_rate  = spend_to_date / days_elapsed
    projected_spend = daily_run_rate * days_in_month
    utilization     = projected_spend / ceiling

The alert tier is the highest configured :class:`AlertTier` whose threshold is
at or below the projected utilization.  Once actual spend to date exceeds the
ceiling the status is ``breached`` regardless of the tiers, because the
ceiling is hard.  ``daily_allowance`` is what may still be spent per remaining
day without exceeding the ceiling (``None`` on the last day of the month).

All arithmetic uses :class:`decimal.Decimal`; floats are rejected so results
are exact and deterministic.  Money is rounded half-up to cents and ratios to
four decimal places.  Only the Python standard library is used.
"""

from __future__ import annotations

import calendar
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

__all__ = [
    "BREACHED",
    "DEFAULT_TIERS",
    "AlertTier",
    "BudgetProjection",
    "project_monthly_spend",
    "render_budget_markdown",
]

BREACHED = "breached"
_CENTS = Decimal("0.01")
_RATIO = Decimal("0.0001")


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


def _money(value: Decimal) -> Decimal:
    return value.quantize(_CENTS, rounding=ROUND_HALF_UP)


def _ratio(value: Decimal) -> Decimal:
    return value.quantize(_RATIO, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class AlertTier:
    """An alert level reached once projected utilization meets ``threshold``.

    ``threshold`` is a fraction of the ceiling, e.g. ``Decimal("0.9")`` for 90%.
    """

    name: str
    threshold: Decimal

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("tier name must be a non-empty string")
        if self.name == BREACHED:
            raise ValueError(f"tier name {BREACHED!r} always means a hard ceiling breach")
        object.__setattr__(self, "threshold", _to_decimal("threshold", self.threshold))


DEFAULT_TIERS: tuple[AlertTier, ...] = (
    AlertTier("ok", Decimal("0")),
    AlertTier("watch", Decimal("0.75")),
    AlertTier("warning", Decimal("0.9")),
    AlertTier("critical", Decimal("1")),
)


@dataclass(frozen=True)
class BudgetProjection:
    """Month-to-date position and end-of-month projection for one ceiling."""

    year: int
    month: int
    days_elapsed: int
    days_in_month: int
    ceiling: Decimal
    spend_to_date: Decimal
    daily_run_rate: Decimal
    projected_spend: Decimal
    projected_utilization: Decimal
    remaining_budget: Decimal
    daily_allowance: Decimal | None
    status: str

    @property
    def breached(self) -> bool:
        return self.status == BREACHED


def _validate_tiers(tiers: Sequence[AlertTier]) -> tuple[AlertTier, ...]:
    ordered = tuple(tiers)
    if not ordered:
        raise ValueError("at least one alert tier is required")
    for tier in ordered:
        if not isinstance(tier, AlertTier):
            raise TypeError(f"tiers must be AlertTier instances, got {type(tier).__name__}")
    if ordered[0].threshold != 0:
        raise ValueError("the first alert tier must have threshold 0")
    names = [tier.name for tier in ordered]
    if len(set(names)) != len(names):
        raise ValueError("alert tier names must be unique")
    for lower, upper in zip(ordered, ordered[1:]):
        if upper.threshold <= lower.threshold:
            raise ValueError("alert tier thresholds must be strictly increasing")
    return ordered


def _validate_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def project_monthly_spend(
    year: int,
    month: int,
    daily_spend: Sequence[Decimal | int | str],
    ceiling: Decimal | int | str,
    tiers: Sequence[AlertTier] = DEFAULT_TIERS,
) -> BudgetProjection:
    """Project end-of-month spend and classify it against the alert tiers.

    ``daily_spend`` holds one non-negative amount per elapsed day, starting at
    day 1; its length is the number of elapsed days and must be between 1 and
    the number of days in the month.  ``ceiling`` must be positive.
    """
    year = _validate_int("year", year)
    month = _validate_int("month", month)
    if not 1 <= year <= 9999:
        raise ValueError("year must be between 1 and 9999")
    if not 1 <= month <= 12:
        raise ValueError("month must be between 1 and 12")
    if isinstance(daily_spend, (str, bytes)):
        raise TypeError("daily_spend must be a sequence of amounts, not a string")
    days_in_month = calendar.monthrange(year, month)[1]
    amounts = [_to_decimal(f"daily_spend[{index}]", value) for index, value in enumerate(daily_spend)]
    days_elapsed = len(amounts)
    if days_elapsed == 0:
        raise ValueError("daily_spend must contain at least one day")
    if days_elapsed > days_in_month:
        raise ValueError(f"daily_spend has {days_elapsed} days but {year:04d}-{month:02d} has {days_in_month}")
    limit = _to_decimal("ceiling", ceiling)
    if limit == 0:
        raise ValueError("ceiling must be positive")
    ordered_tiers = _validate_tiers(tiers)

    spend_to_date = sum(amounts, Decimal(0))
    run_rate = spend_to_date / days_elapsed
    projected = run_rate * days_in_month
    utilization = projected / limit
    remaining = limit - spend_to_date
    days_left = days_in_month - days_elapsed
    allowance = _money(max(remaining, Decimal(0)) / days_left) if days_left else None

    if spend_to_date > limit:
        status = BREACHED
    else:
        status = ordered_tiers[0].name
        for tier in ordered_tiers:
            if utilization >= tier.threshold:
                status = tier.name

    return BudgetProjection(
        year=year,
        month=month,
        days_elapsed=days_elapsed,
        days_in_month=days_in_month,
        ceiling=_money(limit),
        spend_to_date=_money(spend_to_date),
        daily_run_rate=_money(run_rate),
        projected_spend=_money(projected),
        projected_utilization=_ratio(utilization),
        remaining_budget=_money(remaining),
        daily_allowance=allowance,
        status=status,
    )


def render_budget_markdown(projection: BudgetProjection) -> str:
    """Render a projection as a short Markdown status note."""
    allowance = "n/a" if projection.daily_allowance is None else str(projection.daily_allowance)
    percent = _money(projection.projected_utilization * 100)
    lines = [
        f"## Monthly infrastructure budget: {projection.year:04d}-{projection.month:02d}",
        "",
        f"- Status: **{projection.status}**",
        f"- Days elapsed: {projection.days_elapsed} of {projection.days_in_month}",
        f"- Spend to date: {projection.spend_to_date} of {projection.ceiling} ceiling",
        f"- Daily run rate: {projection.daily_run_rate}",
        f"- Projected month-end spend: {projection.projected_spend} ({percent}% of ceiling)",
        f"- Remaining budget: {projection.remaining_budget}",
        f"- Daily allowance for remaining days: {allowance}",
        "",
        "The Ormas team",
    ]
    return "\n".join(lines) + "\n"
