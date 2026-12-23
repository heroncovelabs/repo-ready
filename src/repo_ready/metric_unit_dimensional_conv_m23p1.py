"""Exact conversion between metric units of length, mass and temperature.

Length and mass are scaled by exact :class:`~decimal.Decimal` factors relative
to a base unit (metre and kilogram).  Temperature is affine rather than purely
multiplicative, so each temperature unit defines a Decimal offset and scale
relative to kelvin.

Conversions between units of different dimensions (for example metres to
grams) raise :class:`IncompatibleDimensionError`; unknown unit names raise
:class:`UnknownUnitError`; malformed or non-finite values raise
:class:`InvalidValueError`.  All errors derive from :class:`UnitConversionError`,
which is a :class:`ValueError`.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, localcontext
from enum import Enum
from typing import Final

__all__ = [
    "Dimension",
    "IncompatibleDimensionError",
    "InvalidValueError",
    "UnitConversionError",
    "UnknownUnitError",
    "convert",
    "dimension_of",
    "is_compatible",
    "supported_units",
]


class Dimension(Enum):
    """Physical quantity that a unit measures."""

    LENGTH = "length"
    MASS = "mass"
    TEMPERATURE = "temperature"


class UnitConversionError(ValueError):
    """Base class for all errors raised by this module."""


class UnknownUnitError(UnitConversionError):
    """Raised when a unit name is not one of the supported units."""


class IncompatibleDimensionError(UnitConversionError):
    """Raised when converting between units of different dimensions."""


class InvalidValueError(UnitConversionError):
    """Raised when a value cannot be represented as a finite Decimal."""


# Multiplicative factors: value_in_base_unit = value * factor.
# Base units are the metre (length) and the kilogram (mass).
_LINEAR_FACTORS: Final[dict[str, tuple[Dimension, Decimal]]] = {
    "km": (Dimension.LENGTH, Decimal("1000")),
    "m": (Dimension.LENGTH, Decimal("1")),
    "cm": (Dimension.LENGTH, Decimal("0.01")),
    "mm": (Dimension.LENGTH, Decimal("0.001")),
    "t": (Dimension.MASS, Decimal("1000")),
    "kg": (Dimension.MASS, Decimal("1")),
    "g": (Dimension.MASS, Decimal("0.001")),
    "mg": (Dimension.MASS, Decimal("0.000001")),
}

# Temperature: kelvin = value * scale + offset.  Kelvin is the base unit.
_KELVIN_OFFSET: Final[Decimal] = Decimal("273.15")
_TEMPERATURE_UNITS: Final[dict[str, tuple[Decimal, Decimal]]] = {
    "K": (Decimal("1"), Decimal("0")),
    "C": (Decimal("1"), _KELVIN_OFFSET),
}

_UNIT_DIMENSIONS: Final[dict[str, Dimension]] = {
    **{name: dim for name, (dim, _) in _LINEAR_FACTORS.items()},
    **{name: Dimension.TEMPERATURE for name in _TEMPERATURE_UNITS},
}

# Enough digits to make every intermediate quotient of metric powers of ten exact.
_PRECISION: Final[int] = 60


def supported_units() -> tuple[str, ...]:
    """Return every supported unit name in sorted order."""
    return tuple(sorted(_UNIT_DIMENSIONS))


def dimension_of(unit: str) -> Dimension:
    """Return the dimension measured by ``unit``.

    Raises :class:`UnknownUnitError` if ``unit`` is not supported.  Unit names
    are case-sensitive and are not stripped of whitespace.
    """
    if not isinstance(unit, str):
        raise TypeError(f"unit must be a str, not {type(unit).__name__}")
    try:
        return _UNIT_DIMENSIONS[unit]
    except KeyError:
        raise UnknownUnitError(
            f"unknown unit {unit!r}; supported units: {', '.join(supported_units())}"
        ) from None


def is_compatible(from_unit: str, to_unit: str) -> bool:
    """Return True when both units measure the same dimension."""
    return dimension_of(from_unit) is dimension_of(to_unit)


def _to_decimal(value: Decimal | int | str) -> Decimal:
    if isinstance(value, bool):
        raise TypeError("value must be a Decimal, int or str, not bool")
    if isinstance(value, Decimal):
        number = value
    elif isinstance(value, int):
        number = Decimal(value)
    elif isinstance(value, str):
        try:
            number = Decimal(value.strip())
        except InvalidOperation:
            raise InvalidValueError(f"cannot parse {value!r} as a decimal number") from None
    else:
        raise TypeError(
            f"value must be a Decimal, int or str, not {type(value).__name__}"
        )
    if not number.is_finite():
        raise InvalidValueError(f"value must be finite, got {value!r}")
    return number


def _to_base(value: Decimal, unit: str) -> Decimal:
    """Express ``value`` in the base unit of its dimension (m, kg or K)."""
    if unit in _TEMPERATURE_UNITS:
        scale, offset = _TEMPERATURE_UNITS[unit]
        return value * scale + offset
    _, factor = _LINEAR_FACTORS[unit]
    return value * factor


def _from_base(value: Decimal, unit: str) -> Decimal:
    """Express a base-unit value (m, kg or K) in ``unit``."""
    if unit in _TEMPERATURE_UNITS:
        scale, offset = _TEMPERATURE_UNITS[unit]
        return (value - offset) / scale
    _, factor = _LINEAR_FACTORS[unit]
    return value / factor


def convert(value: Decimal | int | str, from_unit: str, to_unit: str) -> Decimal:
    """Convert ``value`` from ``from_unit`` to ``to_unit``.

    ``value`` may be a :class:`~decimal.Decimal`, an ``int`` or a decimal
    string; floats are rejected so that binary rounding never enters the
    result.  The return value is a :class:`~decimal.Decimal`.

    Raises :class:`UnknownUnitError` for unsupported units,
    :class:`IncompatibleDimensionError` when the units measure different
    dimensions, :class:`InvalidValueError` for non-numeric or non-finite
    values, and :class:`TypeError` for values of an unsupported Python type.
    """
    source_dimension = dimension_of(from_unit)
    target_dimension = dimension_of(to_unit)
    if source_dimension is not target_dimension:
        raise IncompatibleDimensionError(
            f"cannot convert {from_unit!r} ({source_dimension.value}) "
            f"to {to_unit!r} ({target_dimension.value})"
        )
    number = _to_decimal(value)
    if from_unit == to_unit:
        return number
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        return _from_base(_to_base(number, from_unit), to_unit)
