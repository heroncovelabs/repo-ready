"""Split a Decimal amount into basis-point shares that sum exactly.

One basis point is 1/100 of a percent, so a full allocation is 10000 basis
points.  The total is counted in whole units of ``quantum`` (cents by
default) and each share first receives the floor of its exact entitlement.
The units left over go one each to the shares with the largest remainders
(the largest-remainder, or Hamilton, method).  Equal remainders are resolved
in favor of the share listed first.

All arithmetic is integer arithmetic, so results do not depend on the active
:mod:`decimal` context.  Floats are rejected.  Only the Python standard
library is used.
"""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal, InvalidOperation

__all__ = ["BASIS_POINTS_PER_WHOLE", "allocate_basis_points"]

BASIS_POINTS_PER_WHOLE = 10_000
# Bounds the size of the integers built from inputs such as "1E+999999999".
_MAX_MAGNITUDE = 1_000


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
    if (abs(number.adjusted()) > _MAX_MAGNITUDE
            or abs(number.as_tuple().exponent) > _MAX_MAGNITUDE):
        raise ValueError(f"{name} is out of the supported range")
    return number


def _validate_basis_points(basis_points: Sequence[int]) -> tuple[int, ...]:
    if isinstance(basis_points, (str, bytes)) or not isinstance(basis_points, Sequence):
        raise TypeError(
            f"basis_points must be a sequence of int, got {type(basis_points).__name__}"
        )
    shares = tuple(basis_points)
    for share in shares:
        if isinstance(share, bool) or not isinstance(share, int):
            raise TypeError(f"basis_points entries must be int, got {type(share).__name__}")
        if share < 0:
            raise ValueError("basis_points entries must not be negative")
    if sum(shares) != BASIS_POINTS_PER_WHOLE:
        raise ValueError(f"basis_points must sum to {BASIS_POINTS_PER_WHOLE}")
    return shares


def allocate_basis_points(
    total: Decimal | int | str,
    basis_points: Sequence[int],
    quantum: Decimal | int | str = Decimal("0.01"),
) -> tuple[Decimal, ...]:
    """Split ``total`` according to ``basis_points``.

    Returns one amount per entry of ``basis_points``, in the same order.  Each
    amount is a multiple of ``quantum``, carries its exponent, differs from the
    exact entitlement by less than one ``quantum``, and together they sum to
    ``total``.  A zero entry always receives zero.

    Raises ``TypeError`` for unsupported types and ``ValueError`` if ``total``
    is negative or not a multiple of ``quantum``, if ``quantum`` is not
    positive, or if the entries are negative or do not sum to 10000.
    """
    amount = _to_decimal("total", total)
    step = _to_decimal("quantum", quantum)
    if step == 0:
        raise ValueError("quantum must be positive")
    shares = _validate_basis_points(basis_points)

    amount_num, amount_den = amount.as_integer_ratio()
    step_num, step_den = step.as_integer_ratio()
    units, excess = divmod(amount_num * step_den, amount_den * step_num)
    if excess:
        raise ValueError("total must be a multiple of quantum")

    parts = [divmod(units * share, BASIS_POINTS_PER_WHOLE) for share in shares]
    allocated = [floor for floor, _ in parts]
    # sorted() is stable, so equal remainders keep their input order.
    by_remainder = sorted(range(len(parts)), key=lambda i: -parts[i][1])
    for index in by_remainder[: units - sum(allocated)]:
        allocated[index] += 1

    # Building from a tuple is exact; Decimal multiplication would round to
    # the context precision.
    _, step_digits, exponent = step.as_tuple()
    coefficient = int("".join(map(str, step_digits)))
    return tuple(
        Decimal((0, Decimal(count * coefficient).as_tuple().digits, exponent))
        for count in allocated
    )
