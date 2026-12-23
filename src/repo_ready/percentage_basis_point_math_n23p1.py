"""Split a Decimal amount by basis-point shares so the parts sum exactly.

Model
-----
One basis point is 1/100 of a percent, so shares must total 10,000.  The
amount is counted in whole multiples of ``quantum`` (cents by default)::

    units        = |total| / quantum
    base_i       = floor(units * share_i / 10000)
    remainder_i  = (units * share_i) mod 10000

The units left after summing every ``base_i`` go one each to the shares with
the largest remainders.  Equal remainders are resolved in input order, earlier
first.  A negative total is allocated as its absolute value and then negated,
so ``allocate(-x, s)`` mirrors ``allocate(x, s)``.

All arithmetic uses integers and exact rationals, so results do not depend on
the active :mod:`decimal` context.  Floats are rejected.  Only the Python
standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable
from decimal import Decimal, InvalidOperation
from fractions import Fraction

__all__ = ["BASIS_POINTS_TOTAL", "allocate_by_basis_points"]

BASIS_POINTS_TOTAL = 10_000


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


def _check_shares(shares_bps: Iterable[int]) -> tuple[int, ...]:
    shares = tuple(shares_bps)
    for share in shares:
        if isinstance(share, bool) or not isinstance(share, int):
            raise TypeError(f"shares must be ints, got {type(share).__name__}")
        if share < 0:
            raise ValueError("shares must not be negative")
    if sum(shares) != BASIS_POINTS_TOTAL:
        raise ValueError(
            f"shares must sum to {BASIS_POINTS_TOTAL} basis points, got {sum(shares)}"
        )
    return shares


def allocate_by_basis_points(
    total: Decimal | int | str,
    shares_bps: Iterable[int],
    quantum: Decimal | int | str = Decimal("0.01"),
) -> tuple[Decimal, ...]:
    """Return one amount per share, in input order, summing exactly to ``total``.

    Each amount is a multiple of ``quantum``, carries the exponent of
    ``quantum`` and differs from its exact proportional value by less than one
    ``quantum``.  A zero share always receives zero.

    Raises ``TypeError`` for floats, bools or other unsupported types and
    ``ValueError`` if ``total`` is not finite or not a multiple of ``quantum``,
    ``quantum`` is not a positive finite decimal, or the shares are negative
    or do not sum to 10,000.
    """
    amount = _to_decimal("total", total)
    step = _to_decimal("quantum", quantum)
    if step <= 0:
        raise ValueError("quantum must be positive")
    shares = _check_shares(shares_bps)

    ratio = Fraction(amount) / Fraction(step)
    if ratio.denominator != 1:
        raise ValueError(f"total {amount} is not a multiple of quantum {step}")
    units = abs(ratio.numerator)

    parts = [divmod(units * share, BASIS_POINTS_TOTAL) for share in shares]
    counts = [base for base, _ in parts]
    # sorted() is stable, so equal remainders keep their input order.
    by_remainder = sorted(range(len(parts)), key=lambda i: -parts[i][1])
    for index in by_remainder[: units - sum(counts)]:
        counts[index] += 1

    _, step_digits, exponent = step.as_tuple()
    coefficient = int("".join(map(str, step_digits)))
    negative = ratio < 0
    # The tuple constructor is exact; Decimal multiplication would round.
    return tuple(
        Decimal((
            int(negative and count > 0),
            Decimal(count * coefficient).as_tuple().digits,
            exponent,
        ))
        for count in counts
    )
