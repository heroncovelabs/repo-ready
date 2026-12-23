"""Convert length, mass, and temperature values using exact Decimal factors.

Linear units are defined by an exact Decimal factor to the SI base unit of
their dimension (metre, kilogram). Temperature units are affine and are
defined by an exact offset and scale to kelvin. All arithmetic is carried out
with exact rationals and rounded once, under a fixed precision, so results do
not depend on the caller's global Decimal context.
"""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Context, Decimal, InvalidOperation, localcontext
from fractions import Fraction
from typing import Union

__all__ = [
    "IncompatibleDimensionError",
    "RESULT_PRECISION",
    "UnknownUnitError",
    "convert",
    "dimension_of",
    "supported_units",
]

Number = Union[Decimal, int, str]

RESULT_PRECISION = 28

LENGTH = "length"
MASS = "mass"
TEMPERATURE = "temperature"

# Exact factor from each unit to the SI base unit of its dimension. Literals
# avoid import-time arithmetic under whatever Decimal context is active.
_LINEAR_FACTORS: dict[str, tuple[str, Decimal]] = {
    "mm": (LENGTH, Decimal("0.001")),
    "cm": (LENGTH, Decimal("0.01")),
    "m": (LENGTH, Decimal("1")),
    "km": (LENGTH, Decimal("1000")),
    "in": (LENGTH, Decimal("0.0254")),
    "ft": (LENGTH, Decimal("0.3048")),
    "yd": (LENGTH, Decimal("0.9144")),
    "mi": (LENGTH, Decimal("1609.344")),
    "mg": (MASS, Decimal("0.000001")),
    "g": (MASS, Decimal("0.001")),
    "kg": (MASS, Decimal("1")),
    "t": (MASS, Decimal("1000")),
    "oz": (MASS, Decimal("0.028349523125")),
    "lb": (MASS, Decimal("0.45359237")),
}

# kelvin = (value + offset) * scale, with exact rational offset and scale.
_TEMPERATURE_AFFINE: dict[str, tuple[Fraction, Fraction]] = {
    "K": (Fraction(0), Fraction(1)),
    "C": (Fraction(Decimal("273.15")), Fraction(1)),
    "F": (Fraction(Decimal("459.67")), Fraction(5, 9)),
}


class UnknownUnitError(ValueError):
    """Raised when a unit symbol is not supported."""


class IncompatibleDimensionError(ValueError):
    """Raised when converting between units of different dimensions."""


def supported_units() -> dict[str, tuple[str, ...]]:
    """Return the supported unit symbols grouped by dimension, sorted."""
    grouped: dict[str, list[str]] = {LENGTH: [], MASS: [], TEMPERATURE: []}
    for unit, (dimension, _factor) in _LINEAR_FACTORS.items():
        grouped[dimension].append(unit)
    grouped[TEMPERATURE].extend(_TEMPERATURE_AFFINE)
    return {dimension: tuple(sorted(units)) for dimension, units in grouped.items()}


def dimension_of(unit: str) -> str:
    """Return the dimension name (``length``, ``mass``, ``temperature``) of a unit."""
    if not isinstance(unit, str):
        raise TypeError(f"unit must be a str, got {type(unit).__name__}")
    if unit in _LINEAR_FACTORS:
        return _LINEAR_FACTORS[unit][0]
    if unit in _TEMPERATURE_AFFINE:
        return TEMPERATURE
    raise UnknownUnitError(f"unknown unit: {unit!r}")


def convert(value: Number, from_unit: str, to_unit: str) -> Decimal:
    """Convert ``value`` from ``from_unit`` to ``to_unit``.

    ``value`` may be a Decimal, int, or numeric string; floats are rejected
    because they cannot represent most decimal quantities exactly.

    Raises:
        TypeError: if ``value`` or a unit has an unsupported type.
        ValueError: if ``value`` is not a finite number, or a temperature is
            below absolute zero.
        UnknownUnitError: if a unit symbol is not supported.
        IncompatibleDimensionError: if the units measure different dimensions.
    """
    exact = _to_fraction(value)
    source_dimension = dimension_of(from_unit)
    target_dimension = dimension_of(to_unit)
    if source_dimension != target_dimension:
        raise IncompatibleDimensionError(
            f"cannot convert {source_dimension} ({from_unit}) "
            f"to {target_dimension} ({to_unit})"
        )

    if source_dimension == TEMPERATURE:
        result = _convert_temperature(exact, from_unit, to_unit)
    else:
        source_factor = Fraction(_LINEAR_FACTORS[from_unit][1])
        target_factor = Fraction(_LINEAR_FACTORS[to_unit][1])
        result = exact * source_factor / target_factor
    return _to_decimal(result)


def _convert_temperature(value: Fraction, from_unit: str, to_unit: str) -> Fraction:
    source_offset, source_scale = _TEMPERATURE_AFFINE[from_unit]
    kelvin = (value + source_offset) * source_scale
    if kelvin < 0:
        raise ValueError(f"temperature {value} {from_unit} is below absolute zero")
    target_offset, target_scale = _TEMPERATURE_AFFINE[to_unit]
    return kelvin / target_scale - target_offset


def _to_fraction(value: Number) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(
            f"value must be a Decimal, int, or str, got {type(value).__name__}"
        )
    if isinstance(value, str):
        try:
            value = Decimal(value.strip())
        except InvalidOperation:
            raise ValueError(f"value is not a valid number: {value!r}") from None
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError(f"value must be finite, got {value}")
    return Fraction(value)


def _to_decimal(value: Fraction) -> Decimal:
    with localcontext(Context(prec=RESULT_PRECISION, rounding=ROUND_HALF_EVEN)):
        return Decimal(value.numerator) / Decimal(value.denominator)
