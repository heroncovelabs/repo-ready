"""Parse and format byte quantities in binary and decimal units.

Binary units are ``B``, ``KiB``, ``MiB`` and ``GiB`` (powers of 1024); decimal
units are ``B``, ``KB``, ``MB`` and ``GB`` (powers of 1000).  Unit names are
matched case-insensitively.

All arithmetic is exact:

- :func:`parse_byte_size` uses :class:`fractions.Fraction`, so ``"1.5 KiB"``
  gives ``1536`` and a quantity that is not a whole number of bytes is
  rejected instead of being rounded.
- :func:`format_byte_size` uses integer arithmetic only.  It picks the largest
  unit (up to GiB or GB) that does not exceed the value, shows at most two
  decimal places rounded half up, and strips trailing zeros.

Examples::

    parse_byte_size("1.5 KiB")                 -> 1536
    format_byte_size(1536)                     -> "1.5 KiB"
    format_byte_size(1000, system="decimal")   -> "1 KB"
"""

from __future__ import annotations

import re
from fractions import Fraction

__all__ = [
    "BINARY_UNITS",
    "DECIMAL_UNITS",
    "SYSTEMS",
    "format_byte_size",
    "parse_byte_size",
]

#: ``(unit name, bytes per unit)`` pairs, smallest first.
BINARY_UNITS: tuple[tuple[str, int], ...] = (
    ("B", 1),
    ("KiB", 1024),
    ("MiB", 1024**2),
    ("GiB", 1024**3),
)
DECIMAL_UNITS: tuple[tuple[str, int], ...] = (
    ("B", 1),
    ("KB", 1000),
    ("MB", 1000**2),
    ("GB", 1000**3),
)

_SYSTEMS: dict[str, tuple[tuple[str, int], ...]] = {
    "binary": BINARY_UNITS,
    "decimal": DECIMAL_UNITS,
}

#: Accepted ``system`` names for :func:`format_byte_size`.
SYSTEMS: tuple[str, ...] = tuple(_SYSTEMS)

_UNIT_FACTORS: dict[str, int] = {
    name.lower(): factor
    for units in (BINARY_UNITS, DECIMAL_UNITS)
    for name, factor in units
}

_QUANTITY = re.compile(r"([0-9]+)(?:\.([0-9]+))?\s*([A-Za-z]*)")


def parse_byte_size(text: str) -> int:
    """Return the number of bytes denoted by ``text``.

    ``text`` is a non-negative decimal number with an optional fractional part,
    optional whitespace and an optional unit.  A missing unit means bytes.

    Raises :class:`ValueError` for a non-string or empty input, a malformed
    quantity, an unknown unit, or a quantity that is not a whole number of
    bytes (for example ``"0.5 B"``).
    """
    if not isinstance(text, str):
        raise ValueError(f"byte size must be a string, got {text!r}")
    stripped = text.strip()
    if not stripped:
        raise ValueError("byte size is empty")
    match = _QUANTITY.fullmatch(stripped)
    if match is None:
        raise ValueError(f"malformed byte size: {text!r}")
    whole, fraction, unit = match.groups()
    unit = unit or "B"
    factor = _UNIT_FACTORS.get(unit.lower())
    if factor is None:
        raise ValueError(f"unknown byte size unit: {unit!r}")
    value = Fraction(int(whole))
    if fraction:
        value += Fraction(int(fraction), 10 ** len(fraction))
    total = value * factor
    if total.denominator != 1:
        raise ValueError(f"byte size is not a whole number of bytes: {text!r}")
    return total.numerator


def format_byte_size(num_bytes: int, *, system: str = "binary") -> str:
    """Return ``num_bytes`` as a human-readable string such as ``"1.5 KiB"``.

    ``system`` is ``"binary"`` (default, KiB/MiB/GiB) or ``"decimal"``
    (KB/MB/GB).  Values below one kilobyte are shown in bytes without decimals.
    Larger values show at most two decimal places, rounded half up, with
    trailing zeros removed.  Rounding that reaches the next unit's threshold
    moves the value up to that unit, so ``1048575`` renders as ``"1 MiB"``.

    Raises :class:`ValueError` for a non-integer or negative ``num_bytes``
    (``bool`` is rejected too) or an unknown ``system``.
    """
    if isinstance(num_bytes, bool) or not isinstance(num_bytes, int):
        raise ValueError(f"num_bytes must be an int, got {num_bytes!r}")
    if num_bytes < 0:
        raise ValueError(f"num_bytes must not be negative, got {num_bytes}")
    if system not in _SYSTEMS:
        raise ValueError(f"unknown system {system!r}; expected one of {SYSTEMS}")
    units = _SYSTEMS[system]

    index = 0
    for position, (_, factor) in enumerate(units):
        if num_bytes >= factor:
            index = position
    name, factor = units[index]
    if factor == 1:
        return f"{num_bytes} B"

    while True:
        # Round half up: floor(100 * num_bytes / factor + 1/2), in integers.
        hundredths = (num_bytes * 200 + factor) // (2 * factor)
        if index + 1 < len(units):
            next_factor = units[index + 1][1]
            if hundredths >= 100 * next_factor // factor:
                index += 1
                name, factor = units[index]
                continue
        break

    whole, frac = divmod(hundredths, 100)
    text = str(whole)
    if frac:
        text += "." + f"{frac:02d}".rstrip("0")
    return f"{text} {name}"
