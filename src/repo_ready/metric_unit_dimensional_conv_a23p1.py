"""Convert length, mass and temperature values with exact Decimal factors.

Conversions between units of different dimensions (for example metres to
kilograms) raise :class:`IncompatibleDimensionError`.  Floats and booleans are
rejected so results never depend on binary rounding.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, localcontext

PRECISION = 50


class UnitConversionError(ValueError):
    """Raised for invalid values or unknown units."""


class IncompatibleDimensionError(UnitConversionError):
    """Raised when source and target units have different dimensions."""


# Exact factors to the base unit of each dimension (metre, kilogram).
_LENGTH: dict[str, Decimal] = {
    "nm": Decimal("1E-9"),
    "um": Decimal("1E-6"),
    "mm": Decimal("0.001"),
    "cm": Decimal("0.01"),
    "m": Decimal("1"),
    "km": Decimal("1000"),
    "in": Decimal("0.0254"),
    "ft": Decimal("0.3048"),
    "yd": Decimal("0.9144"),
    "mi": Decimal("1609.344"),
}
_MASS: dict[str, Decimal] = {
    "ug": Decimal("1E-9"),
    "mg": Decimal("1E-6"),
    "g": Decimal("0.001"),
    "kg": Decimal("1"),
    "t": Decimal("1000"),
    "oz": Decimal("0.028349523125"),
    "lb": Decimal("0.45359237"),
}
_TEMPERATURE = frozenset({"C", "F", "K"})

_DIMENSIONS: dict[str, str] = {
    **{u: "length" for u in _LENGTH},
    **{u: "mass" for u in _MASS},
    **{u: "temperature" for u in _TEMPERATURE},
}

_ABSOLUTE_ZERO_C = Decimal("-273.15")


def supported_units() -> dict[str, tuple[str, ...]]:
    """Return supported unit symbols per dimension, sorted."""
    result: dict[str, list[str]] = {}
    for unit, dim in _DIMENSIONS.items():
        result.setdefault(dim, []).append(unit)
    return {dim: tuple(sorted(units)) for dim, units in sorted(result.items())}


def dimension_of(unit: str) -> str:
    """Return ``length``, ``mass`` or ``temperature`` for a unit symbol."""
    if not isinstance(unit, str):
        raise UnitConversionError("unit must be a string")
    try:
        return _DIMENSIONS[unit]
    except KeyError:
        raise UnitConversionError(f"unknown unit: {unit!r}") from None


def _to_decimal(value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise UnitConversionError(
            "value must be a Decimal, int or numeric string"
        )
    try:
        number = Decimal(value.strip() if isinstance(value, str) else value)
    except InvalidOperation:
        raise UnitConversionError(f"invalid numeric value: {value!r}") from None
    if not number.is_finite():
        raise UnitConversionError("value must be finite")
    return number


def _to_celsius(value: Decimal, unit: str) -> Decimal:
    if unit == "C":
        return value
    if unit == "K":
        return value - Decimal("273.15")
    return (value - 32) * 5 / 9


def _from_celsius(value: Decimal, unit: str) -> Decimal:
    if unit == "C":
        return value
    if unit == "K":
        return value + Decimal("273.15")
    return value * 9 / 5 + 32


def convert(value: Decimal | int | str, from_unit: str, to_unit: str) -> Decimal:
    """Convert ``value`` from ``from_unit`` to ``to_unit``.

    Raises :class:`UnitConversionError` for bad values or unknown units,
    :class:`IncompatibleDimensionError` for mismatched dimensions, and
    rejects temperatures below absolute zero.
    """
    number = _to_decimal(value)
    src = dimension_of(from_unit)
    dst = dimension_of(to_unit)
    if src != dst:
        raise IncompatibleDimensionError(
            f"cannot convert {src} ({from_unit}) to {dst} ({to_unit})"
        )
    with localcontext() as ctx:
        ctx.prec = PRECISION
        if src == "temperature":
            celsius = _to_celsius(number, from_unit)
            if celsius < _ABSOLUTE_ZERO_C:
                raise UnitConversionError("temperature below absolute zero")
            result = _from_celsius(celsius, to_unit)
        else:
            table = _LENGTH if src == "length" else _MASS
            result = number * table[from_unit] / table[to_unit]
        result = +result
    if result == 0:
        return Decimal(0)
    return result
