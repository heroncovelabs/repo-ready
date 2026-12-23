"""Exact Decimal basis-point math with largest-remainder allocation.

One basis point (bp) is one hundredth of a percent, so a whole is
:data:`BASIS_POINTS_PER_WHOLE` (10 000) basis points.

``percent_to_basis_points`` converts a percentage such as ``Decimal("12.34")``
into an integer number of basis points and rejects values that are not a whole
number of basis points.  ``apply_basis_points`` returns the exact Decimal share
of an amount.  ``allocate_by_basis_points`` splits an amount into shares that
are whole multiples of a quantum (``0.01`` by default) and always sum exactly
to the amount: every share is first rounded toward zero, then the leftover
quanta go one each to the largest remainders, ties broken by the lower index.

All arithmetic is done on integers or with an exactness-trapping Decimal
context, so results never depend on the ambient Decimal context and identical
input always yields identical output.  Floats and booleans are rejected
explicitly.  Only the standard library is used.
"""

from __future__ import annotations

from decimal import Decimal, Inexact, localcontext
from fractions import Fraction
from typing import List, Sequence, Union

__all__ = [
    "BASIS_POINTS_PER_PERCENT",
    "BASIS_POINTS_PER_WHOLE",
    "DEFAULT_QUANTUM",
    "allocate_by_basis_points",
    "apply_basis_points",
    "percent_to_basis_points",
]

BASIS_POINTS_PER_PERCENT = 100
BASIS_POINTS_PER_WHOLE = 10_000
DEFAULT_QUANTUM = Decimal("0.01")

Number = Union[Decimal, int]


def _to_decimal(value: object, name: str) -> Decimal:
    """Return ``value`` as a finite Decimal, rejecting floats, bools and others."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int)):
        raise TypeError(f"{name} must be a Decimal or int, got {type(value).__name__}")
    result = Decimal(value)
    if not result.is_finite():
        raise ValueError(f"{name} must be finite, got {result}")
    return result


def _check_basis_points(value: object, name: str) -> int:
    """Return ``value`` as a basis-point count within ``0..BASIS_POINTS_PER_WHOLE``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if not 0 <= value <= BASIS_POINTS_PER_WHOLE:
        raise ValueError(
            f"{name} must be between 0 and {BASIS_POINTS_PER_WHOLE}, got {value}"
        )
    return value


def percent_to_basis_points(percent: Number) -> int:
    """Convert a percentage in ``[0, 100]`` to an exact integer basis-point count."""
    value = _to_decimal(percent, "percent")
    scaled = Fraction(value) * BASIS_POINTS_PER_PERCENT
    if scaled.denominator != 1:
        raise ValueError(f"percent {value} is not a whole number of basis points")
    return _check_basis_points(scaled.numerator, "basis points")


def apply_basis_points(amount: Number, basis_points: int) -> Decimal:
    """Return the exact share of ``amount`` represented by ``basis_points``."""
    value = _to_decimal(amount, "amount")
    bps = _check_basis_points(basis_points, "basis_points")
    with localcontext() as ctx:
        ctx.traps[Inexact] = True
        # bps has at most 5 digits, so the product needs at most 5 more digits.
        ctx.prec = len(value.as_tuple().digits) + 5
        return (value * bps).scaleb(-4)


def allocate_by_basis_points(
    amount: Number,
    basis_points: Sequence[int],
    quantum: Decimal = DEFAULT_QUANTUM,
) -> List[Decimal]:
    """Split ``amount`` by ``basis_points`` into quantum multiples summing exactly.

    ``basis_points`` must be a non-empty sequence of ints in
    ``0..BASIS_POINTS_PER_WHOLE`` that sums to :data:`BASIS_POINTS_PER_WHOLE`.
    ``amount`` must be an exact multiple of the positive ``quantum``.  Negative
    amounts are allocated by magnitude and then negated, so ``-x`` splits as
    the mirror image of ``x``.
    """
    value = _to_decimal(amount, "amount")
    if not isinstance(quantum, Decimal):
        raise TypeError(f"quantum must be a Decimal, got {type(quantum).__name__}")
    step = _to_decimal(quantum, "quantum")
    if step <= 0:
        raise ValueError(f"quantum must be positive, got {step}")
    if isinstance(basis_points, (str, bytes)) or not isinstance(basis_points, Sequence):
        raise TypeError("basis_points must be a sequence of ints")
    if not basis_points:
        raise ValueError("basis_points must not be empty")
    weights = [
        _check_basis_points(bps, f"basis_points[{index}]")
        for index, bps in enumerate(basis_points)
    ]
    if sum(weights) != BASIS_POINTS_PER_WHOLE:
        raise ValueError(
            f"basis_points must sum to {BASIS_POINTS_PER_WHOLE}, got {sum(weights)}"
        )

    units = Fraction(value) / Fraction(step)
    if units.denominator != 1:
        raise ValueError(f"amount {value} is not a multiple of quantum {step}")
    sign = -1 if units < 0 else 1
    total_units = abs(units.numerator)

    floors: List[int] = []
    remainders: List[int] = []
    for weight in weights:
        floor, remainder = divmod(total_units * weight, BASIS_POINTS_PER_WHOLE)
        floors.append(floor)
        remainders.append(remainder)

    leftover = total_units - sum(floors)
    order = sorted(range(len(weights)), key=lambda index: (-remainders[index], index))
    for index in order[:leftover]:
        floors[index] += 1

    with localcontext() as ctx:
        ctx.traps[Inexact] = True
        ctx.prec = len(str(total_units)) + len(step.as_tuple().digits) + 10
        return [Decimal(sign * share) * step for share in floors]
