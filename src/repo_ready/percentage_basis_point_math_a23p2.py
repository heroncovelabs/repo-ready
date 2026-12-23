"""Split a Decimal amount by basis-point shares so the parts sum exactly.

One basis point is 0.01%, so the shares of a split must sum to exactly
:data:`TOTAL_BASIS_POINTS` (10000).  Amounts are allocated in whole multiples
of ``quantum`` (one cent by default) using largest-remainder rounding:

1. each share first receives its exact quota rounded down to the quantum;
2. the quanta left over go one each to the shares with the largest discarded
   remainders, ties going to the share listed first.

A negative total is allocated as the mirror image of the positive total.

The arithmetic is done with integers and :class:`fractions.Fraction`, so
results do not depend on the active :mod:`decimal` context.  Floats are
rejected.  Only the Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable
from decimal import Decimal, InvalidOperation
from fractions import Fraction

__all__ = ["TOTAL_BASIS_POINTS", "allocate_basis_points"]

TOTAL_BASIS_POINTS = 10_000


def _to_decimal(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite")
    return number


def _times_quantum(units: int, quantum: Decimal) -> Decimal:
    """Return ``units * quantum`` without rounding to the decimal context."""
    _, digits, exponent = quantum.as_tuple()
    coefficient = units * int("".join(map(str, digits)))
    sign = 1 if coefficient < 0 else 0
    return Decimal((sign, Decimal(abs(coefficient)).as_tuple().digits, exponent))


def allocate_basis_points(
    total: Decimal | int | str,
    shares: Iterable[Decimal | int | str],
    *,
    quantum: Decimal | int | str = Decimal("0.01"),
) -> tuple[Decimal, ...]:
    """Split ``total`` according to ``shares`` expressed in basis points.

    Returns one amount per share, in input order.  Each amount is a multiple of
    ``quantum``, carries its exponent, differs from the exact quota by less
    than one quantum, and the amounts sum to exactly ``total``.  A zero share
    always receives zero.  Fractional basis points are allowed.

    Raises ``TypeError`` for floats, bools or other unsupported types and
    ``ValueError`` if a value is not a finite decimal, a share is negative,
    the shares do not sum to 10000, ``quantum`` is not positive or ``total``
    is not a whole multiple of ``quantum``.
    """
    step = _to_decimal("quantum", quantum)
    if step <= 0:
        raise ValueError("quantum must be positive")

    weights = []
    for index, share in enumerate(shares):
        weight = _to_decimal(f"shares[{index}]", share)
        if weight < 0:
            raise ValueError(f"shares[{index}] must not be negative")
        weights.append(Fraction(weight))
    if sum(weights) != TOTAL_BASIS_POINTS:
        raise ValueError(f"shares must sum to exactly {TOTAL_BASIS_POINTS} basis points")

    total_units = Fraction(_to_decimal("total", total)) / Fraction(step)
    if total_units.denominator != 1:
        raise ValueError("total must be a whole multiple of quantum")
    magnitude = abs(total_units.numerator)
    sign = -1 if total_units < 0 else 1

    quotas = [magnitude * weight / TOTAL_BASIS_POINTS for weight in weights]
    units = [quota.numerator // quota.denominator for quota in quotas]
    # sorted() is stable, so equal remainders keep input order.
    by_remainder = sorted(
        range(len(quotas)), key=lambda i: quotas[i] - units[i], reverse=True
    )
    for i in by_remainder[: magnitude - sum(units)]:
        units[i] += 1

    return tuple(_times_quantum(sign * count, step) for count in units)
