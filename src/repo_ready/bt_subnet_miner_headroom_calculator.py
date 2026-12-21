"""Recommend concurrency and daily claim caps for a subnet miner.

Inputs
------
:class:`MinerHistory` describes one lane of work, either public repo or
private repo, over a trailing window: how many claims settled, how many of
those were accepted as Graded, the mean hours from claim to settlement, and
the miner's current load.  :class:`HeadroomPolicy` holds the tunable limits.

Model
-----
::

    settled_per_day = settled_claims / window_days
    acceptance_rate = accepted_claims / settled_claims

The first matching rule sets the status:

``probation``
    ``settled_claims < min_settled_claims``: too little history to scale.
``restricted``
    ``acceptance_rate < acceptance_floor``.
``expand``
    ``acceptance_rate >= target_acceptance_rate``; the multiplier is
    ``growth_factor``.
``reduce``
    otherwise; the multiplier is ``acceptance_rate / target_acceptance_rate``.

``probation`` and ``restricted`` lanes get a concurrency of one and
``probation_daily_claims`` per day.  Other lanes get::

    daily_claim_cap = floor(settled_per_day * multiplier)
    concurrency     = ceil(daily_claim_cap * mean_hours_to_settle / 24)

Both are at least one and at most the policy maximum, and concurrency never
exceeds the daily claim cap.  ``claimable_now`` is the smaller of the free
concurrency slots and the claims left today.

Comparisons and rounding to whole claims use exact rational arithmetic, and
floats are rejected, so equal inputs always give equal results.  Only the
Python standard library is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from fractions import Fraction

__all__ = [
    "HeadroomPolicy",
    "HeadroomRecommendation",
    "MinerHistory",
    "calculate_headroom",
    "render_headroom_markdown",
]

_RATIO = Decimal("0.0001")
_MAX_DECIMAL_PLACES = 12
_MAX_HOURS = Decimal("8760")
_MAX_GROWTH = Decimal("10")
_VISIBILITY_LABELS = {"public": "public repo", "private": "private repo"}


def _check_int(name: str, value: object, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def _to_decimal(name: str, value: object, maximum: Decimal) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite")
    if not 0 <= number <= maximum:
        raise ValueError(f"{name} must be between 0 and {maximum}")
    # Bounds the size of the exact fraction built from this value.
    if number.as_tuple().exponent < -_MAX_DECIMAL_PLACES:
        raise ValueError(f"{name} must have at most {_MAX_DECIMAL_PLACES} decimal places")
    return number


def _round_ratio(value: Fraction) -> Decimal:
    exact = Decimal(value.numerator) / Decimal(value.denominator)
    return exact.quantize(_RATIO, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class MinerHistory:
    """Settled history and current load for one lane.

    ``mean_hours_to_settle`` accepts a ``Decimal``, ``int`` or numeric ``str``
    above zero and at most 8760.  Raises ``TypeError`` for wrong types and
    ``ValueError`` for out-of-range or inconsistent values.
    """

    repo_visibility: str
    window_days: int
    settled_claims: int
    accepted_claims: int
    mean_hours_to_settle: Decimal
    in_flight_claims: int = 0
    claimed_today: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.repo_visibility, str):
            raise TypeError("repo_visibility must be a str")
        if self.repo_visibility not in _VISIBILITY_LABELS:
            raise ValueError("repo_visibility must be 'public' or 'private'")
        _check_int("window_days", self.window_days, 1)
        for name in ("settled_claims", "accepted_claims", "in_flight_claims", "claimed_today"):
            _check_int(name, getattr(self, name), 0)
        if self.accepted_claims > self.settled_claims:
            raise ValueError("accepted_claims must not exceed settled_claims")
        hours = _to_decimal("mean_hours_to_settle", self.mean_hours_to_settle, _MAX_HOURS)
        if hours == 0:
            raise ValueError("mean_hours_to_settle must be above zero")
        object.__setattr__(self, "mean_hours_to_settle", hours)


@dataclass(frozen=True)
class HeadroomPolicy:
    """Limits applied to every recommendation."""

    min_settled_claims: int = 5
    probation_daily_claims: int = 1
    max_concurrency: int = 8
    max_daily_claims: int = 50
    acceptance_floor: Decimal = Decimal("0.50")
    target_acceptance_rate: Decimal = Decimal("0.80")
    growth_factor: Decimal = Decimal("1.25")

    def __post_init__(self) -> None:
        for name in (
            "min_settled_claims",
            "probation_daily_claims",
            "max_concurrency",
            "max_daily_claims",
        ):
            _check_int(name, getattr(self, name), 1)
        if self.probation_daily_claims > self.max_daily_claims:
            raise ValueError("probation_daily_claims must not exceed max_daily_claims")
        for name, maximum in (
            ("acceptance_floor", Decimal("1")),
            ("target_acceptance_rate", Decimal("1")),
            ("growth_factor", _MAX_GROWTH),
        ):
            object.__setattr__(self, name, _to_decimal(name, getattr(self, name), maximum))
        if self.target_acceptance_rate == 0:
            raise ValueError("target_acceptance_rate must be above zero")
        if self.acceptance_floor > self.target_acceptance_rate:
            raise ValueError("acceptance_floor must not exceed target_acceptance_rate")
        if self.growth_factor < 1:
            raise ValueError("growth_factor must be at least 1")


@dataclass(frozen=True)
class HeadroomRecommendation:
    """Recommended limits for one lane."""

    repo_visibility: str
    status: str
    settled_per_day: Decimal
    acceptance_rate: Decimal | None
    recommended_concurrency: int
    daily_claim_cap: int
    available_slots: int
    remaining_today: int
    claimable_now: int

    def to_dict(self) -> dict:
        """Return a JSON-friendly dict with Decimals rendered as strings."""
        result = {}
        for item in fields(self):
            value = getattr(self, item.name)
            result[item.name] = str(value) if isinstance(value, Decimal) else value
        return result


def calculate_headroom(
    history: MinerHistory, policy: HeadroomPolicy | None = None
) -> HeadroomRecommendation:
    """Return the :class:`HeadroomRecommendation` for ``history``."""
    policy = HeadroomPolicy() if policy is None else policy
    per_day = Fraction(history.settled_claims, history.window_days)
    rate = (
        Fraction(history.accepted_claims, history.settled_claims)
        if history.settled_claims
        else None
    )
    target = Fraction(policy.target_acceptance_rate)

    multiplier = None
    if history.settled_claims < policy.min_settled_claims:
        status = "probation"
    elif rate < Fraction(policy.acceptance_floor):
        status = "restricted"
    elif rate >= target:
        status, multiplier = "expand", Fraction(policy.growth_factor)
    else:
        status, multiplier = "reduce", rate / target

    if multiplier is None:
        daily_cap, concurrency = policy.probation_daily_claims, 1
    else:
        daily_cap = min(max(math.floor(per_day * multiplier), 1), policy.max_daily_claims)
        in_progress = daily_cap * Fraction(history.mean_hours_to_settle) / 24
        concurrency = min(max(math.ceil(in_progress), 1), policy.max_concurrency, daily_cap)

    slots = max(concurrency - history.in_flight_claims, 0)
    remaining = max(daily_cap - history.claimed_today, 0)
    return HeadroomRecommendation(
        repo_visibility=history.repo_visibility,
        status=status,
        settled_per_day=_round_ratio(per_day),
        acceptance_rate=None if rate is None else _round_ratio(rate),
        recommended_concurrency=concurrency,
        daily_claim_cap=daily_cap,
        available_slots=slots,
        remaining_today=remaining,
        claimable_now=min(slots, remaining),
    )


def render_headroom_markdown(recommendation: HeadroomRecommendation) -> str:
    """Render ``recommendation`` as a Markdown report ending with a newline."""
    rate = recommendation.acceptance_rate
    rows = [
        ("Lane", _VISIBILITY_LABELS[recommendation.repo_visibility]),
        ("Status", recommendation.status),
        ("Settled claims per day", str(recommendation.settled_per_day)),
        ("Graded acceptance rate", "n/a" if rate is None else f"{rate * 100:.2f}%"),
        ("Recommended concurrency", str(recommendation.recommended_concurrency)),
        ("Daily claim cap", str(recommendation.daily_claim_cap)),
        ("Free concurrency slots", str(recommendation.available_slots)),
        ("Claims left today", str(recommendation.remaining_today)),
        ("Claimable now", str(recommendation.claimable_now)),
    ]
    lines = ["# Miner headroom", "", "| Metric | Value |", "| --- | --- |"]
    lines.extend(f"| {label} | {value} |" for label, value in rows)
    lines.extend(["", "The Ormas team"])
    return "\n".join(lines) + "\n"
