"""Dimension-checked conversion between metric length, mass and temperature units.

Linear units (length and mass) are converted through a base unit using exact
``Decimal`` factors, so results never pick up binary floating-point error.
Temperature scales are affine, so they are converted through kelvin with
explicit formulas; the only non-terminating operation is the ``5/9`` and
``9/5`` ratio, which is evaluated at a fixed high precision for determinism.

Incompatible conversions (for example length to mass) raise
:class:`DimensionMismatchError`.  Unknown unit symbols raise
:class:`UnknownUnitError`, and malformed or non-finite values raise
:class:`InvalidValueError`.  All of these derive from :class:`ConversionError`.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext
from enum import Enum

__all__ = [
    "ConversionError",
    "DimensionMismatchError",
    "Dimension",
    "InvalidValueError",
    "UnknownUnitError",
    "UNITS",
    "Unit",
    "convert",
    "dimension_of",
    "supported_units",
]

_TEMPERATURE_PRECISION = 50
_KELVIN_OFFSET = Decimal("273.15")
_ABSOLUTE_ZERO = Decimal("0")


class ConversionError(ValueError):
    """Base class for every error raised by this module."""


class UnknownUnitError(ConversionError):
    """A unit symbol is not one of the supported metric units."""


class DimensionMismatchError(ConversionError):
    """Source and target units measure different physical dimensions."""


class InvalidValueError(ConversionError):
    """A value is not a finite number or is outside its physical range."""


class Dimension(str, Enum):
    LENGTH = "length"
    MASS = "mass"
    TEMPERATURE = "temperature"


@dataclass(frozen=True)
class Unit:
    """A supported unit.

    ``factor`` is the number of base units in one of this unit for linear
    dimensions (metres for length, kilograms for mass).  It is ``None`` for
    temperature units, which are converted through dedicated formulas.
    """

    symbol: str
    dimension: Dimension
    factor: Decimal | None


UNITS: dict[str, Unit] = {
    "km": Unit("km", Dimension.LENGTH, Decimal("1000")),
    "m": Unit("m", Dimension.LENGTH, Decimal("1")),
    "cm": Unit("cm", Dimension.LENGTH, Decimal("0.01")),
    "mm": Unit("mm", Dimension.LENGTH, Decimal("0.001")),
    "t": Unit("t", Dimension.MASS, Decimal("1000")),
    "kg": Unit("kg", Dimension.MASS, Decimal("1")),
    "g": Unit("g", Dimension.MASS, Decimal("0.001")),
    "mg": Unit("mg", Dimension.MASS, Decimal("0.000001")),
    "c": Unit("C", Dimension.TEMPERATURE, None),
    "f": Unit("F", Dimension.TEMPERATURE, None),
    "k": Unit("K", Dimension.TEMPERATURE, None),
}


def supported_units() -> tuple[str, ...]:
    """Return the canonical unit symbols, sorted for stable output."""
    return tuple(sorted(unit.symbol for unit in UNITS.values()))


def _lookup(symbol: str) -> Unit:
    if not isinstance(symbol, str):
        raise UnknownUnitError(f"unit must be a string, got {type(symbol).__name__}")
    key = symbol.strip().lower()
    unit = UNITS.get(key)
    if unit is None:
        raise UnknownUnitError(f"unknown unit: {symbol!r}")
    return unit


def dimension_of(symbol: str) -> Dimension:
    """Return the physical dimension measured by ``symbol``."""
    return _lookup(symbol).dimension


def _coerce(value: object) -> Decimal:
    if isinstance(value, bool):
        raise InvalidValueError("boolean is not a numeric value")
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
            f"value must be Decimal, int or str, got {type(value).__name__}; "
            "floats are rejected to avoid binary rounding"
        )
    if not number.is_finite():
        raise InvalidValueError(f"value must be finite, got {value!r}")
    return number


def _to_kelvin(value: Decimal, unit: Unit) -> Decimal:
    if unit.symbol == "K":
        kelvin = value
    elif unit.symbol == "C":
        kelvin = value + _KELVIN_OFFSET
    else:  # Fahrenheit
        with localcontext() as ctx:
            ctx.prec = _TEMPERATURE_PRECISION
            kelvin = (value - 32) * 5 / 9 + _KELVIN_OFFSET
    if kelvin < _ABSOLUTE_ZERO:
        raise InvalidValueError(
            f"{value} {unit.symbol} is below absolute zero"
        )
    return kelvin


def _from_kelvin(kelvin: Decimal, unit: Unit) -> Decimal:
    if unit.symbol == "K":
        return kelvin
    if unit.symbol == "C":
        return kelvin - _KELVIN_OFFSET
    with localcontext() as ctx:  # Fahrenheit
        ctx.prec = _TEMPERATURE_PRECISION
        return (kelvin - _KELVIN_OFFSET) * 9 / 5 + 32


def convert(value: object, from_unit: str, to_unit: str) -> Decimal:
    """Convert ``value`` from ``from_unit`` to ``to_unit``.

    ``value`` may be an ``int``, ``Decimal`` or numeric ``str``.  Unit symbols
    are case-insensitive.  Raises :class:`DimensionMismatchError` when the two
    units measure different dimensions, :class:`UnknownUnitError` for an
    unsupported symbol, and :class:`InvalidValueError` for a value that is not
    a finite number or is below absolute zero.
    """
    source = _lookup(from_unit)
    target = _lookup(to_unit)
    if source.dimension is not target.dimension:
        raise DimensionMismatchError(
            f"cannot convert {source.symbol} ({source.dimension.value}) "
            f"to {target.symbol} ({target.dimension.value})"
        )
    number = _coerce(value)

    if source.dimension is Dimension.TEMPERATURE:
        return _from_kelvin(_to_kelvin(number, source), target)

    assert source.factor is not None and target.factor is not None
    return number * (source.factor / target.factor)
