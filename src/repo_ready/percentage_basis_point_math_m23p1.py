"""Exact basis-point allocations with deterministic largest-remainder rounding.

Pure standard library.  One basis point (bps) is 1/10000 of a whole, so 100%
is :data:`BPS_TOTAL` basis points.

- :func:`split_by_basis_points` splits a non-negative amount into shares whose
  basis points sum to exactly 10000.  Every share is a whole number of
  ``quantum`` units and the shares always sum exactly to the amount.  Rounding
  uses the largest-remainder method: each share first receives the floor of
  its exact entitlement, then the leftover units go one by one to the shares
  with the largest fractional remainders.  Ties go to the earlier share, so the
  result is deterministic.
- :func:`percent_to_basis_points` and :func:`basis_points_to_percent` convert
  between percentages and basis points without any rounding; a percentage that
  is not a whole number of basis points is rejected.

All arithmetic is exact (``fractions.Fraction`` and ``decimal.Decimal``); no
floating point is used.
"""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from fractions import Fraction

__all__ = [
    "BPS_TOTAL",
    "basis_points_to_percent",
    "percent_to_basis_points",
    "split_by_basis_points",
    "validate_basis_points",
]

#: Basis points in a whole (100%).
BPS_TOTAL = 10000

_DEFAULT_QUANTUM = Decimal("0.01")


def validate_basis_points(value: object) -> int:
    """Return ``value`` as a basis-point count in ``0..10000``.

    Raises :class:`TypeError` for non-integers (booleans included) and
    :class:`ValueError` for integers outside the range.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"basis points must be an int, got {value!r}")
    if not 0 <= value <= BPS_TOTAL:
        raise ValueError(f"basis points must be between 0 and {BPS_TOTAL}, got {value}")
    return value


def _to_decimal(value: object, name: str) -> Decimal:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a number, got {value!r}")
    if isinstance(value, Decimal):
        number = value
    elif isinstance(value, int):
        number = Decimal(value)
    elif isinstance(value, str):
        try:
            number = Decimal(value.strip())
        except InvalidOperation:
            raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    else:
        raise TypeError(f"{name} must be a Decimal, int or str, got {value!r}")
    if not number.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def split_by_basis_points(
    amount: Decimal | int | str,
    shares_bps: Sequence[int],
    *,
    quantum: Decimal | str = _DEFAULT_QUANTUM,
) -> list[Decimal]:
    """Split ``amount`` into shares proportional to ``shares_bps``.

    ``shares_bps`` must be a non-empty sequence of basis points in ``0..10000``
    that sum to exactly 10000.  ``amount`` must be non-negative and a whole
    multiple of ``quantum`` (a positive value, default ``0.01``).  The returned
    list has one Decimal per share, in the same order, and its sum equals
    ``amount`` exactly.

    Raises :class:`TypeError` or :class:`ValueError` for malformed, empty,
    negative, non-quantized or mis-summing inputs.
    """
    total = _to_decimal(amount, "amount")
    if total < 0:
        raise ValueError(f"amount must not be negative, got {amount!r}")
    step = _to_decimal(quantum, "quantum")
    if step <= 0:
        raise ValueError(f"quantum must be positive, got {quantum!r}")

    if isinstance(shares_bps, (str, bytes)) or not isinstance(shares_bps, Sequence):
        raise TypeError("shares_bps must be a sequence of ints")
    if len(shares_bps) == 0:
        raise ValueError("shares_bps must not be empty")
    shares = [validate_basis_points(bps) for bps in shares_bps]
    if sum(shares) != BPS_TOTAL:
        raise ValueError(f"shares_bps must sum to {BPS_TOTAL}, got {sum(shares)}")

    units = Fraction(total) / Fraction(step)
    if units.denominator != 1:
        raise ValueError(f"amount {amount!r} is not a whole multiple of quantum {quantum!r}")
    total_units = units.numerator

    exact = [Fraction(total_units * bps, BPS_TOTAL) for bps in shares]
    floors = [entitlement.numerator // entitlement.denominator for entitlement in exact]
    leftover = total_units - sum(floors)

    # Largest remainder first; ties resolved by the earlier share index.
    order = sorted(
        range(len(shares)),
        key=lambda i: (-(exact[i] - floors[i]), i),
    )
    for i in order[:leftover]:
        floors[i] += 1

    return [Decimal(units_i) * step for units_i in floors]


def percent_to_basis_points(percent: Decimal | int | str) -> int:
    """Convert a percentage in ``0..100`` to whole basis points exactly.

    ``"12.34"`` becomes ``1234``.  A percentage with more than two decimal
    places (it would need a fractional basis point) is rejected.
    """
    value = _to_decimal(percent, "percent")
    if value < 0 or value > 100:
        raise ValueError(f"percent must be between 0 and 100, got {percent!r}")
    bps = Fraction(value) * 100
    if bps.denominator != 1:
        raise ValueError(f"percent {percent!r} is not a whole number of basis points")
    return int(bps)


def basis_points_to_percent(bps: int) -> Decimal:
    """Convert basis points in ``0..10000`` to a percentage, e.g. ``1234`` -> ``12.34``."""
    count = validate_basis_points(bps)
    return Decimal(count).scaleb(-2)
