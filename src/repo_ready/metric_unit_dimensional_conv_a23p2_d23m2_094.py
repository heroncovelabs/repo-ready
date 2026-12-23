"""Convert length, mass and temperature values with exact Decimal factors."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, localcontext
from typing import Union

Number = Union[Decimal, int, str]

_D = Decimal

# unit -> (dimension, factor to base unit); bases: metre, kilogram
_LINEAR: dict[str, tuple[str, Decimal]] = {
    "mm": ("length", _D("0.001")),
    "cm": ("length", _D("0.01")),
    "m": ("length", _D("1")),
    "km": ("length", _D("1000")),
    "in": ("length", _D("0.0254")),
    "ft": ("length", _D("0.3048")),
    "yd": ("length", _D("0.9144")),
    "mi": ("length", _D("1609.344")),
    "mg": ("mass", _D("0.000001")),
    "g": ("mass", _D("0.001")),
    "kg": ("mass", _D("1")),
    "oz": ("mass", _D("0.028349523125")),
    "lb": ("mass", _D("0.45359237")),
}
_TEMPERATURE = ("C", "F", "K")
_PRECISION = 60


class UnitConversionError(ValueError):
    """Raised for unknown units, incompatible dimensions or invalid values."""


def dimension_of(unit: str) -> str:
    """Return 'length', 'mass' or 'temperature' for a unit symbol."""
    if not isinstance(unit, str):
        raise UnitConversionError("unit must be a string")
    if unit in _LINEAR:
        return _LINEAR[unit][0]
    if unit in _TEMPERATURE:
        return "temperature"
    raise UnitConversionError(f"unknown unit: {unit!r}")


def _to_decimal(value: Number) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise UnitConversionError("value must be Decimal, int or str")
    try:
        result = value if isinstance(value, Decimal) else Decimal(value.strip() if isinstance(value, str) else value)
    except InvalidOperation as exc:
        raise UnitConversionError(f"invalid numeric value: {value!r}") from exc
    if not result.is_finite():
        raise UnitConversionError("value must be finite")
    return result


def _temp_to_kelvin(value: Decimal, unit: str) -> Decimal:
    if unit == "K":
        return value
    if unit == "C":
        return value + _D("273.15")
    return (value + _D("459.67")) * _D(5) / _D(9)


def _temp_from_kelvin(kelvin: Decimal, unit: str) -> Decimal:
    if unit == "K":
        return kelvin
    if unit == "C":
        return kelvin - _D("273.15")
    return kelvin * _D(9) / _D(5) - _D("459.67")


def convert(value: Number, from_unit: str, to_unit: str) -> Decimal:
    """Convert ``value`` between units of the same dimension."""
    number = _to_decimal(value)
    src = dimension_of(from_unit)
    dst = dimension_of(to_unit)
    if src != dst:
        raise UnitConversionError(f"incompatible dimensions: {src} -> {dst}")
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        if src == "temperature":
            kelvin = _temp_to_kelvin(number, from_unit)
            if kelvin < 0:
                raise UnitConversionError("temperature below absolute zero")
            result = _temp_from_kelvin(kelvin, to_unit)
        else:
            result = number * _LINEAR[from_unit][1] / _LINEAR[to_unit][1]
        result = result.normalize() if result != 0 else _D(0)
    return result
