"""Convert length, mass and temperature values with exact Decimal factors.

Units
-----
Unit symbols are case-sensitive.

* length: ``mm``, ``cm``, ``m``, ``km``, ``in``, ``ft``, ``yd``, ``mi``
* mass: ``mg``, ``g``, ``kg``, ``t`` (metric tonne), ``oz``, ``lb``
* temperature: ``C``, ``F``, ``K``

Model
-----
Each unit maps to its dimension's base unit (metre, kilogram, kelvin) as::

    base = (value + offset) * numerator / denominator

where ``offset`` is non-zero only for Celsius and Fahrenheit.  A conversion is
evaluated exactly up to a single final division, which is rounded half-even to
:data:`PRECISION` significant digits.  The caller's decimal context has no
effect.  Physical plausibility (negative lengths, temperatures below absolute
zero) is not checked.  Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import (
    MAX_EMAX,
    MAX_PREC,
    MIN_EMIN,
    ROUND_05UP,
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    Underflow,
)

__all__ = [
    "PRECISION",
    "IncompatibleDimensionError",
    "UnknownUnitError",
    "convert",
    "dimension_of",
]

PRECISION = 50


class UnknownUnitError(ValueError):
    """Raised for a unit symbol that is not supported."""


class IncompatibleDimensionError(ValueError):
    """Raised when converting between units of different dimensions."""


@dataclass(frozen=True)
class _Unit:
    dimension: str
    numerator: Decimal
    denominator: Decimal = Decimal(1)
    offset: Decimal = Decimal(0)


_UNITS: dict[str, _Unit] = {
    "mm": _Unit("length", Decimal("0.001")),
    "cm": _Unit("length", Decimal("0.01")),
    "m": _Unit("length", Decimal("1")),
    "km": _Unit("length", Decimal("1000")),
    "in": _Unit("length", Decimal("0.0254")),
    "ft": _Unit("length", Decimal("0.3048")),
    "yd": _Unit("length", Decimal("0.9144")),
    "mi": _Unit("length", Decimal("1609.344")),
    "mg": _Unit("mass", Decimal("0.000001")),
    "g": _Unit("mass", Decimal("0.001")),
    "kg": _Unit("mass", Decimal("1")),
    "t": _Unit("mass", Decimal("1000")),
    "oz": _Unit("mass", Decimal("0.028349523125")),
    "lb": _Unit("mass", Decimal("0.45359237")),
    "C": _Unit("temperature", Decimal(1), offset=Decimal("273.15")),
    "F": _Unit("temperature", Decimal(5), Decimal(9), Decimal("459.67")),
    "K": _Unit("temperature", Decimal(1)),
}


def _context(precision: int, rounding: str = ROUND_HALF_EVEN) -> Context:
    return Context(
        prec=precision,
        rounding=rounding,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        traps=[InvalidOperation, DivisionByZero, Overflow, Underflow],
    )


def _lookup(symbol: object) -> _Unit:
    if not isinstance(symbol, str):
        raise TypeError(f"unit must be a str, got {type(symbol).__name__}")
    try:
        return _UNITS[symbol]
    except KeyError:
        raise UnknownUnitError(f"unknown unit: {symbol!r}") from None


def _to_decimal(value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"value must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"value is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"value must be finite, got {value!r}")
    return number


def dimension_of(unit: str) -> str:
    """Return ``"length"``, ``"mass"`` or ``"temperature"`` for *unit*.

    Raises ``TypeError`` if *unit* is not a ``str`` and
    :class:`UnknownUnitError` if it is not supported.
    """
    return _lookup(unit).dimension


def convert(value: Decimal | int | str, from_unit: str, to_unit: str) -> Decimal:
    """Convert *value* from *from_unit* to *to_unit*.

    Raises ``TypeError`` for floats, bools or other value types and for non-str
    units, ``ValueError`` for unparsable or non-finite values and for results
    outside the :mod:`decimal` exponent range,
    :class:`UnknownUnitError` for unsupported units and
    :class:`IncompatibleDimensionError` when the dimensions differ.
    """
    number = _to_decimal(value)
    source = _lookup(from_unit)
    target = _lookup(to_unit)
    if source.dimension != target.dimension:
        raise IncompatibleDimensionError(
            f"cannot convert {source.dimension} ({from_unit!r}) "
            f"to {target.dimension} ({to_unit!r})"
        )

    # result = (number * factor + shift) / divisor
    exact = _context(MAX_PREC)
    factor = exact.multiply(source.numerator, target.denominator)
    divisor = exact.multiply(source.denominator, target.numerator)
    shift = exact.subtract(
        exact.multiply(source.offset, factor),
        exact.multiply(target.offset, divisor),
    )
    try:
        dividend = exact.multiply(number, factor)
        if shift:
            # An exact sum would hold every digit between the two exponents.
            # ROUND_05UP with guard digits keeps the final rounding correct.
            guarded = _context(PRECISION + 10, ROUND_05UP)
            dividend = guarded.add(dividend, shift)
        return _context(PRECISION).divide(dividend, divisor)
    except (Overflow, Underflow):
        raise ValueError(f"value is out of the supported exponent range: {value!r}") from None
