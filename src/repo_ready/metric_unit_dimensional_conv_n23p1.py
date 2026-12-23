"""Exact length, mass, and temperature conversion with dimension checking.

All arithmetic is carried out with :class:`fractions.Fraction` built from exact
:class:`decimal.Decimal` factors, so the only rounding happens once, when the
final result is rendered as a ``Decimal`` under a fixed context. Results are
therefore independent of the caller's ambient decimal context.
"""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Context, Decimal, InvalidOperation
from fractions import Fraction
from typing import Union

__all__ = [
    "IncompatibleDimensionError",
    "UnitConversionError",
    "UnknownUnitError",
    "convert",
    "dimension_of",
    "supported_units",
]

Number = Union[Decimal, int, str]

RESULT_CONTEXT = Context(prec=34, rounding=ROUND_HALF_EVEN)

LENGTH = "length"
MASS = "mass"
TEMPERATURE = "temperature"

# Factors to the base unit of each dimension (metre, kilogram).
_LINEAR_FACTORS: dict[str, tuple[str, Decimal]] = {
    "nm": (LENGTH, Decimal("1e-9")),
    "um": (LENGTH, Decimal("1e-6")),
    "mm": (LENGTH, Decimal("0.001")),
    "cm": (LENGTH, Decimal("0.01")),
    "m": (LENGTH, Decimal("1")),
    "km": (LENGTH, Decimal("1000")),
    "in": (LENGTH, Decimal("0.0254")),
    "ft": (LENGTH, Decimal("0.3048")),
    "yd": (LENGTH, Decimal("0.9144")),
    "mi": (LENGTH, Decimal("1609.344")),
    "ug": (MASS, Decimal("1e-9")),
    "mg": (MASS, Decimal("1e-6")),
    "g": (MASS, Decimal("0.001")),
    "kg": (MASS, Decimal("1")),
    "t": (MASS, Decimal("1000")),
    "oz": (MASS, Decimal("0.028349523125")),
    "lb": (MASS, Decimal("0.45359237")),
}

# Temperature scales as affine maps to kelvin: kelvin = (value + offset) * scale.
_TEMPERATURE_SCALES: dict[str, tuple[Fraction, Fraction]] = {
    "K": (Fraction(0), Fraction(1)),
    "C": (Fraction(Decimal("273.15")), Fraction(1)),
    "F": (Fraction(Decimal("459.67")), Fraction(5, 9)),
}


class UnitConversionError(ValueError):
    """Raised when a conversion request is invalid."""


class UnknownUnitError(UnitConversionError):
    """Raised when a unit symbol is not supported."""


class IncompatibleDimensionError(UnitConversionError):
    """Raised when converting between units of different dimensions."""


def supported_units() -> tuple[str, ...]:
    """Return all supported unit symbols in a stable, sorted order."""
    return tuple(sorted([*_LINEAR_FACTORS, *_TEMPERATURE_SCALES]))


def dimension_of(unit: str) -> str:
    """Return the dimension (``length``, ``mass`` or ``temperature``) of ``unit``."""
    if not isinstance(unit, str):
        raise UnknownUnitError(f"unit must be a string, got {type(unit).__name__}")
    if unit in _LINEAR_FACTORS:
        return _LINEAR_FACTORS[unit][0]
    if unit in _TEMPERATURE_SCALES:
        return TEMPERATURE
    raise UnknownUnitError(f"unknown unit: {unit!r}")


def _to_fraction(value: Number) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(
            f"value must be Decimal, int or str, got {type(value).__name__}"
        )
    if isinstance(value, str):
        try:
            value = Decimal(value.strip())
        except InvalidOperation:
            raise UnitConversionError(f"invalid numeric value: {value!r}") from None
    if isinstance(value, Decimal) and not value.is_finite():
        raise UnitConversionError(f"value must be finite, got {value}")
    return Fraction(value)


def _render(exact: Fraction) -> Decimal:
    return RESULT_CONTEXT.divide(Decimal(exact.numerator), Decimal(exact.denominator))


def _convert_temperature(value: Fraction, from_unit: str, to_unit: str) -> Fraction:
    from_offset, from_scale = _TEMPERATURE_SCALES[from_unit]
    kelvin = (value + from_offset) * from_scale
    if kelvin < 0:
        raise UnitConversionError(
            f"temperature {_render(value)} {from_unit} is below absolute zero"
        )
    to_offset, to_scale = _TEMPERATURE_SCALES[to_unit]
    return kelvin / to_scale - to_offset


def convert(value: Number, from_unit: str, to_unit: str) -> Decimal:
    """Convert ``value`` from ``from_unit`` to ``to_unit``.

    ``value`` may be a ``Decimal``, ``int`` or numeric string; floats are
    rejected because they cannot represent decimal quantities exactly.
    Raises :class:`IncompatibleDimensionError` when the units measure different
    dimensions and :class:`UnitConversionError` for temperatures below absolute
    zero or non-finite values.
    """
    from_dimension = dimension_of(from_unit)
    to_dimension = dimension_of(to_unit)
    if from_dimension != to_dimension:
        raise IncompatibleDimensionError(
            f"cannot convert {from_dimension} ({from_unit}) "
            f"to {to_dimension} ({to_unit})"
        )
    exact = _to_fraction(value)
    if from_dimension == TEMPERATURE:
        result = _convert_temperature(exact, from_unit, to_unit)
    else:
        from_factor = Fraction(_LINEAR_FACTORS[from_unit][1])
        to_factor = Fraction(_LINEAR_FACTORS[to_unit][1])
        result = exact * from_factor / to_factor
    return _render(result)
