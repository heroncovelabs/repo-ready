"""Exact Decimal allocation of an amount by basis-point shares.

One basis point is 1/10000 of the whole, so a complete split must use shares
that sum to ``TOTAL_BASIS_POINTS`` (10000).  ``allocate_by_basis_points``
splits an amount into one Decimal per share, each a whole number of
``quantum`` units, using the largest-remainder method: every share first gets
the floor of its exact entitlement, then the leftover units go to the shares
with the largest fractional remainders.  Ties go to the lower index, so the
output is deterministic and the returned shares always sum exactly to the
input amount.

All arithmetic is integer arithmetic on the unit count, so no Decimal context
precision or rounding can affect the result.
"""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

TOTAL_BASIS_POINTS = 10_000
DEFAULT_QUANTUM = Decimal("0.01")


def allocate_by_basis_points(
    amount: Decimal | int,
    shares_bps: Sequence[int],
    quantum: Decimal = DEFAULT_QUANTUM,
) -> list[Decimal]:
    """Split ``amount`` into shares proportional to ``shares_bps``.

    ``amount`` must be a finite, non-negative ``Decimal`` or ``int`` that is an
    exact multiple of ``quantum``.  ``shares_bps`` must be non-empty, contain
    only non-negative ``int`` values (``bool`` is rejected) and sum to exactly
    ``TOTAL_BASIS_POINTS``.  ``quantum`` must be a positive power of ten such as
    ``Decimal("0.01")`` or ``Decimal("1")``.

    Returns one ``Decimal`` per share, in input order, with the exponent of
    ``quantum``; their sum equals ``amount`` exactly.

    Raises ``TypeError`` for wrongly typed arguments and ``ValueError`` for
    invalid values.
    """
    if isinstance(amount, bool) or not isinstance(amount, (Decimal, int)):
        raise TypeError("amount must be a Decimal or int")
    if not isinstance(quantum, Decimal):
        raise TypeError("quantum must be a Decimal")
    if isinstance(shares_bps, (str, bytes)) or not isinstance(shares_bps, Sequence):
        raise TypeError("shares_bps must be a sequence of ints")

    value = Decimal(amount)
    if not value.is_finite():
        raise ValueError("amount must be finite")
    if value < 0:
        raise ValueError("amount must be non-negative")

    quantum = _validate_quantum(quantum)
    shares = list(shares_bps)
    _validate_shares(shares)

    units = _to_units(value, quantum)
    floors = [units * bps // TOTAL_BASIS_POINTS for bps in shares]
    remainders = [units * bps % TOTAL_BASIS_POINTS for bps in shares]
    leftover = units - sum(floors)

    # Largest remainder first; equal remainders resolve to the lower index.
    order = sorted(range(len(shares)), key=lambda i: (-remainders[i], i))
    for index in order[:leftover]:
        floors[index] += 1

    exponent = quantum.as_tuple().exponent
    assert isinstance(exponent, int)
    return [_from_units(count, exponent) for count in floors]


def _validate_quantum(quantum: Decimal) -> Decimal:
    """Return ``quantum`` normalized so its coefficient is 1 (e.g. 10 -> 1E+1)."""
    if not quantum.is_finite():
        raise ValueError("quantum must be finite")
    normalized = quantum.normalize()
    sign, digits, exponent = normalized.as_tuple()
    if sign or digits != (1,) or not isinstance(exponent, int):
        raise ValueError("quantum must be a positive power of ten")
    return normalized


def _validate_shares(shares: list[object]) -> None:
    if not shares:
        raise ValueError("shares_bps must not be empty")
    for bps in shares:
        if isinstance(bps, bool) or not isinstance(bps, int):
            raise TypeError("shares_bps entries must be ints")
        if bps < 0:
            raise ValueError("shares_bps entries must be non-negative")
    if sum(shares) != TOTAL_BASIS_POINTS:  # type: ignore[arg-type]
        raise ValueError(f"shares_bps must sum to {TOTAL_BASIS_POINTS}")


def _to_units(value: Decimal, quantum: Decimal) -> int:
    """Return ``value / quantum`` as an int, exactly."""
    _, digits, exponent = value.as_tuple()
    assert isinstance(exponent, int)
    coefficient = int("".join(str(digit) for digit in digits)) if digits else 0
    quantum_exponent = quantum.as_tuple().exponent
    assert isinstance(quantum_exponent, int)
    shift = exponent - quantum_exponent
    if shift >= 0:
        return coefficient * 10**shift
    factor = 10 ** (-shift)
    if coefficient % factor:
        raise ValueError("amount must be an exact multiple of quantum")
    return coefficient // factor


def _from_units(count: int, exponent: int) -> Decimal:
    """Return ``count`` units of ``10**exponent`` as an exact Decimal."""
    digits = tuple(int(digit) for digit in str(count))
    return Decimal((0, digits, exponent))
