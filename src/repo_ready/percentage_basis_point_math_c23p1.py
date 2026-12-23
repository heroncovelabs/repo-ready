"""Exact basis-point arithmetic and largest-remainder allocation on Decimals.

One basis point (bp) is one hundredth of a percent, so ``10_000`` bp is the
whole.  All arithmetic is carried out on exact rationals
(:class:`fractions.Fraction`) and converted back to :class:`decimal.Decimal`
by construction rather than by context rounding, so results never depend on
the active decimal context.

:func:`allocate_by_basis_points` splits a total into shares at a fixed number
of decimal places using the largest-remainder method: every share is first
floored to the smallest unit, then the leftover units go one at a time to the
shares with the largest discarded remainders, ties going to the earlier
position.  The shares therefore always sum exactly to the total and the
output is fully deterministic.

Floats and booleans are rejected; only the Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
from fractions import Fraction

__all__ = [
    "BASIS_POINTS_PER_WHOLE",
    "allocate_by_basis_points",
    "basis_points_of",
    "basis_points_to_percent",
    "percent_to_basis_points",
]

BASIS_POINTS_PER_WHOLE = 10_000
_MAX_PLACES = 28


def _to_fraction(name: str, value: object) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int)):
        raise TypeError(f"{name} must be a Decimal or int, got {type(value).__name__}")
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}")
    return Fraction(value)


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _check_places(places: object) -> int:
    _check_int("places", places)
    if not 0 <= places <= _MAX_PLACES:
        raise ValueError(f"places must be between 0 and {_MAX_PLACES}, got {places}")
    return places


def _units_to_decimal(units: int, places: int) -> Decimal:
    # String construction is exact regardless of the decimal context.
    return Decimal(f"{units}E-{places}")


def basis_points_to_percent(bps: int) -> Decimal:
    """Return ``bps`` expressed as an exact percentage (``125`` -> ``1.25``)."""
    _check_int("bps", bps)
    return _units_to_decimal(bps, 2)


def percent_to_basis_points(percent: Decimal | int) -> int:
    """Return the whole number of basis points in ``percent``.

    Raises :class:`ValueError` when ``percent`` is finer than one basis point.
    """
    scaled = _to_fraction("percent", percent) * 100
    if scaled.denominator != 1:
        raise ValueError(f"percent {percent} is not a whole number of basis points")
    return scaled.numerator


def basis_points_of(amount: Decimal | int, bps: int, places: int = 2) -> Decimal:
    """Return ``amount * bps / 10_000`` rounded half-even to ``places`` decimals."""
    exact = _to_fraction("amount", amount) * _check_int("bps", bps) / BASIS_POINTS_PER_WHOLE
    places = _check_places(places)
    units = round(exact * 10**places)
    return _units_to_decimal(units, places)


def allocate_by_basis_points(
    total: Decimal | int, weights_bps: Sequence[int], places: int = 2
) -> list[Decimal]:
    """Split ``total`` into shares proportional to ``weights_bps``.

    ``weights_bps`` must be non-negative ints summing to exactly ``10_000``,
    and ``total`` must be representable at ``places`` decimals.  The returned
    shares are in input order, each quantized to ``places`` decimals, and sum
    exactly to ``total``.  Negative totals are supported.
    """
    exact_total = _to_fraction("total", total)
    places = _check_places(places)
    if isinstance(weights_bps, (str, bytes)) or not isinstance(weights_bps, Sequence):
        raise TypeError(
            f"weights_bps must be a sequence of ints, got {type(weights_bps).__name__}"
        )
    if not weights_bps:
        raise ValueError("weights_bps must not be empty")
    for index, weight in enumerate(weights_bps):
        _check_int(f"weights_bps[{index}]", weight)
        if weight < 0:
            raise ValueError(f"weights_bps[{index}] must be non-negative, got {weight}")
    weight_sum = sum(weights_bps)
    if weight_sum != BASIS_POINTS_PER_WHOLE:
        raise ValueError(
            f"weights_bps must sum to {BASIS_POINTS_PER_WHOLE}, got {weight_sum}"
        )

    scaled_total = exact_total * 10**places
    if scaled_total.denominator != 1:
        raise ValueError(f"total {total} has more than {places} decimal places")
    total_units = scaled_total.numerator

    floors: list[int] = []
    remainders: list[int] = []
    for weight in weights_bps:
        share, remainder = divmod(total_units * weight, BASIS_POINTS_PER_WHOLE)
        floors.append(share)
        remainders.append(remainder)

    leftover = total_units - sum(floors)
    by_remainder = sorted(range(len(floors)), key=lambda i: (-remainders[i], i))
    for index in by_remainder[:leftover]:
        floors[index] += 1

    return [_units_to_decimal(units, places) for units in floors]
