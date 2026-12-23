"""Parse and format human-readable byte quantities with exact integer arithmetic.

Pure standard library.  Two unit families are supported:

- binary: ``KiB`` (1024), ``MiB`` (1024**2), ``GiB`` (1024**3);
- decimal: ``KB`` (1000), ``MB`` (1000**2), ``GB`` (1000**3);

plus the plain byte unit ``B`` (also the default when no unit is given).
Unit names are matched exactly (case-sensitive).

:func:`parse_byte_size` accepts a non-negative decimal number, optionally
followed by a unit, for example ``"512"``, ``"1.5 KiB"`` or ``"2GB"``.  The
result must be a whole number of bytes; fractions that do not resolve to
whole bytes (such as ``"0.1 B"``) are rejected rather than rounded.

:func:`format_byte_size` renders a non-negative integer byte count in the
largest unit of the chosen family whose value, rounded half-up to
``precision`` decimal places, is at least one.  Trailing zeros are dropped,
so ``1536`` becomes ``"1.5 KiB"``.  Values below one kilobyte are shown as
whole bytes.
"""

from __future__ import annotations

import re

__all__ = [
    "BINARY_UNITS",
    "DECIMAL_UNITS",
    "MAX_PRECISION",
    "SYSTEMS",
    "format_byte_size",
    "parse_byte_size",
]

#: Unit name to byte factor for the binary (IEC) family.
BINARY_UNITS: dict[str, int] = {"B": 1, "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3}

#: Unit name to byte factor for the decimal (SI) family.
DECIMAL_UNITS: dict[str, int] = {"B": 1, "KB": 1000, "MB": 1000**2, "GB": 1000**3}

#: Accepted values for the ``system`` argument of :func:`format_byte_size`.
SYSTEMS = ("binary", "decimal")

#: Largest accepted ``precision`` for :func:`format_byte_size`.
MAX_PRECISION = 10

_ALL_UNITS: dict[str, int] = {**DECIMAL_UNITS, **BINARY_UNITS}
_PATTERN = re.compile(r"(?P<number>[0-9]+(?:\.[0-9]+)?)\s*(?P<unit>[A-Za-z]*)")


def parse_byte_size(text: str) -> int:
    """Return the number of bytes denoted by ``text``.

    Raises :class:`TypeError` when ``text`` is not a string, and
    :class:`ValueError` when it is empty, malformed, uses an unknown unit,
    or does not amount to a whole number of bytes.
    """
    if not isinstance(text, str):
        raise TypeError(f"byte size must be a str, got {type(text).__name__}")
    match = _PATTERN.fullmatch(text.strip())
    if match is None:
        raise ValueError(f"malformed byte size: {text!r}")
    unit = match.group("unit") or "B"
    factor = _ALL_UNITS.get(unit)
    if factor is None:
        raise ValueError(f"unknown byte unit {unit!r} in {text!r}")
    whole, _, fraction = match.group("number").partition(".")
    numerator = int(whole + fraction) * factor
    denominator = 10 ** len(fraction)
    if numerator % denominator:
        raise ValueError(f"{text!r} is not a whole number of bytes")
    return numerator // denominator


def format_byte_size(num_bytes: int, *, system: str = "binary", precision: int = 2) -> str:
    """Return ``num_bytes`` as a human-readable string such as ``"1.5 KiB"``.

    ``system`` is ``"binary"`` or ``"decimal"``; ``precision`` is the number
    of decimal places (0 to :data:`MAX_PRECISION`) kept after half-up
    rounding.  Raises :class:`TypeError` for a non-integer ``num_bytes`` or
    ``precision``, and :class:`ValueError` for a negative ``num_bytes``, an
    unknown ``system`` or an out-of-range ``precision``.
    """
    if isinstance(num_bytes, bool) or not isinstance(num_bytes, int):
        raise TypeError(f"num_bytes must be an int, got {type(num_bytes).__name__}")
    if num_bytes < 0:
        raise ValueError(f"num_bytes must not be negative, got {num_bytes}")
    if isinstance(precision, bool) or not isinstance(precision, int):
        raise TypeError(f"precision must be an int, got {type(precision).__name__}")
    if not 0 <= precision <= MAX_PRECISION:
        raise ValueError(f"precision must be between 0 and {MAX_PRECISION}, got {precision}")
    if system == "binary":
        units = BINARY_UNITS
    elif system == "decimal":
        units = DECIMAL_UNITS
    else:
        raise ValueError(f"system must be one of {SYSTEMS}, got {system!r}")

    scale = 10**precision
    for unit, factor in sorted(units.items(), key=lambda item: item[1], reverse=True):
        if factor == 1:
            break
        scaled = _round_half_up(num_bytes * scale, factor)
        if scaled >= scale:
            return f"{_render(scaled, precision)} {unit}"
    return f"{num_bytes} B"


def _round_half_up(numerator: int, denominator: int) -> int:
    """Return ``numerator / denominator`` rounded half-up, using integers only."""
    return (2 * numerator + denominator) // (2 * denominator)


def _render(scaled: int, precision: int) -> str:
    """Render ``scaled`` (value times ``10**precision``) as a decimal string."""
    if precision == 0:
        return str(scaled)
    whole, fraction = divmod(scaled, 10**precision)
    digits = f"{fraction:0{precision}d}".rstrip("0")
    return f"{whole}.{digits}" if digits else str(whole)
