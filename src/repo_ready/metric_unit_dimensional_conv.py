"""Exact conversion of metric length, mass and temperature values.

Length and mass conversions multiply by exact :class:`~decimal.Decimal`
factors relative to a base unit (metre and kilogram).  Temperature is affine,
so Celsius and Kelvin are converted with an offset instead of a factor.

Converting between dimensions (for example metres to kilograms) raises
:class:`DimensionMismatchError`; unknown unit symbols raise
:class:`UnknownUnitError`.  Results are never rounded implicitly.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, localcontext
from enum import Enum
from typing import Final, Union

__all__ = [
    "Dimension",
    "DimensionMismatchError",
    "InvalidValueError",
    "UnitError",
    "UnknownUnitError",
    "convert",
    "unit_dimension",
]

Numeric = Union[int, str, Decimal]

_CONVERSION_PRECISION: Final[int] = 50
_ABSOLUTE_ZERO_C: Final[Decimal] = Decimal("-273.15")
_KELVIN_OFFSET: Final[Decimal] = Decimal("273.15")


class Dimension(str, Enum):
    """Physical dimension a unit symbol measures."""

    LENGTH = "length"
    MASS = "mass"
    TEMPERATURE = "temperature"


class UnitError(ValueError):
    """Base class for all unit conversion errors."""


class UnknownUnitError(UnitError):
    """Raised when a unit symbol is not recognised."""


class DimensionMismatchError(UnitError):
    """Raised when source and target units measure different dimensions."""


class InvalidValueError(UnitError):
    """Raised when a value cannot be converted exactly (bad type, NaN, infinity, out of range)."""


# Length factors are relative to the metre; mass factors relative to the kilogram.
_LENGTH_FACTORS: Final[dict[str, Decimal]] = {
    "nm": Decimal("0.000000001"),
    "um": Decimal("0.000001"),
    "mm": Decimal("0.001"),
    "cm": Decimal("0.01"),
    "m": Decimal("1"),
    "km": Decimal("1000"),
}

_MASS_FACTORS: Final[dict[str, Decimal]] = {
    "ug": Decimal("0.000000001"),
    "mg": Decimal("0.000001"),
    "g": Decimal("0.001"),
    "kg": Decimal("1"),
    "t": Decimal("1000"),
}

_TEMPERATURE_UNITS: Final[frozenset[str]] = frozenset({"C", "K"})

_FACTOR_TABLES: Final[dict[Dimension, dict[str, Decimal]]] = {
    Dimension.LENGTH: _LENGTH_FACTORS,
    Dimension.MASS: _MASS_FACTORS,
}


def unit_dimension(unit: str) -> Dimension:
    """Return the dimension measured by ``unit``.

    Unit symbols are case-sensitive and must match exactly.
    """
    if not isinstance(unit, str):
        raise UnknownUnitError(f"unit symbol must be a string, got {type(unit).__name__}")
    if unit in _LENGTH_FACTORS:
        return Dimension.LENGTH
    if unit in _MASS_FACTORS:
        return Dimension.MASS
    if unit in _TEMPERATURE_UNITS:
        return Dimension.TEMPERATURE
    raise UnknownUnitError(f"unknown unit symbol: {unit!r}")


def _coerce_value(value: object) -> Decimal:
    """Convert an accepted input type into a finite :class:`Decimal`.

    ``float`` and ``bool`` are rejected because their binary representation
    is not exact; pass a ``str`` or ``Decimal`` instead.
    """
    if isinstance(value, bool) or isinstance(value, float):
        raise InvalidValueError(
            f"value must be int, str or Decimal, got {type(value).__name__}"
        )
    if isinstance(value, Decimal):
        number = value
    elif isinstance(value, int):
        number = Decimal(value)
    elif isinstance(value, str):
        try:
            number = Decimal(value.strip())
        except InvalidOperation as exc:
            raise InvalidValueError(f"not a decimal number: {value!r}") from exc
    else:
        raise InvalidValueError(
            f"value must be int, str or Decimal, got {type(value).__name__}"
        )
    if not number.is_finite():
        raise InvalidValueError(f"value must be finite, got {value!r}")
    return number


def _convert_temperature(value: Decimal, source: str, target: str) -> Decimal:
    if source == target:
        return value
    if source == "C":
        kelvin = value + _KELVIN_OFFSET
    else:
        if value < 0:
            raise InvalidValueError(f"temperature below absolute zero: {value} K")
        kelvin = value
    if target == "K":
        return kelvin
    return kelvin + _ABSOLUTE_ZERO_C


def convert(value: Numeric, from_unit: str, to_unit: str) -> Decimal:
    """Convert ``value`` from ``from_unit`` to ``to_unit`` exactly.

    Args:
        value: An ``int``, ``str`` or ``Decimal``. ``float`` and ``bool`` are
            rejected because they cannot be converted exactly.
        from_unit: Source unit symbol, e.g. ``"km"``, ``"kg"`` or ``"C"``.
        to_unit: Target unit symbol; must measure the same dimension.

    Returns:
        The converted value as a :class:`~decimal.Decimal`, unrounded.

    Raises:
        UnknownUnitError: A unit symbol is not recognised.
        DimensionMismatchError: The units measure different dimensions.
        InvalidValueError: The value is not a finite number of an accepted
            type, or a Kelvin input is negative.
    """
    number = _coerce_value(value)
    source_dim = unit_dimension(from_unit)
    target_dim = unit_dimension(to_unit)
    if source_dim is not target_dim:
        raise DimensionMismatchError(
            f"cannot convert {from_unit!r} ({source_dim.value}) "
            f"to {to_unit!r} ({target_dim.value})"
        )

    with localcontext() as ctx:
        ctx.prec = _CONVERSION_PRECISION
        if source_dim is Dimension.TEMPERATURE:
            return +_convert_temperature(number, from_unit, to_unit)
        factors = _FACTOR_TABLES[source_dim]
        base = number * factors[from_unit]
        return +(base / factors[to_unit])
