"""Parse and format human-readable byte quantities with exact integer arithmetic.

:func:`parse_byte_size` turns strings such as ``"1.5 KiB"``, ``"20MB"`` or
``"4096"`` into an exact number of bytes.  Binary units (``KiB``, ``MiB``,
``GiB``) are powers of 1024 and decimal units (``KB``, ``MB``, ``GB``) are
powers of 1000; a bare number or ``B`` means bytes.  Unit names are matched
case-insensitively.  Fractional quantities are accepted only when they denote
a whole number of bytes, so ``"0.5 KiB"`` is 512 but ``"0.1 KiB"`` is rejected.

:func:`format_byte_size` renders a byte count using the largest unit that does
not exceed it, rounding half up to ``precision`` decimal places and trimming
trailing zeros, e.g. ``1536 -> "1.5 KiB"``.  No floating point is used, so
output is identical on every platform.
"""

from __future__ import annotations

import re

_BINARY_UNITS: tuple[tuple[str, int], ...] = (
    ("B", 1),
    ("KiB", 1024),
    ("MiB", 1024**2),
    ("GiB", 1024**3),
)
_DECIMAL_UNITS: tuple[tuple[str, int], ...] = (
    ("B", 1),
    ("KB", 1000),
    ("MB", 1000**2),
    ("GB", 1000**3),
)
_FACTORS: dict[str, int] = {
    name.lower(): factor for name, factor in _BINARY_UNITS + _DECIMAL_UNITS
}
_QUANTITY = re.compile(r"([0-9]+)(?:\.([0-9]+))?[ \t]*([A-Za-z]*)")


class ByteSizeError(ValueError):
    """Raised for malformed byte quantities or invalid formatting arguments."""


def parse_byte_size(text: str) -> int:
    """Return the exact number of bytes denoted by ``text``.

    Raises :class:`ByteSizeError` for non-string input, malformed numbers,
    unknown units, or quantities that are not a whole number of bytes.
    """
    if not isinstance(text, str):
        raise ByteSizeError(f"byte size must be a string, got {type(text).__name__}")
    match = _QUANTITY.fullmatch(text.strip())
    if match is None:
        raise ByteSizeError(f"malformed byte size: {text!r}")
    whole, fraction, unit = match.groups()
    unit_key = (unit or "B").lower()
    if unit_key not in _FACTORS:
        raise ByteSizeError(f"unknown byte unit {unit!r} in {text!r}")
    fraction = fraction or ""
    numerator = int(whole + fraction) * _FACTORS[unit_key]
    denominator = 10 ** len(fraction)
    size, remainder = divmod(numerator, denominator)
    if remainder:
        raise ByteSizeError(f"byte size is not a whole number of bytes: {text!r}")
    return size


def format_byte_size(size: int, *, binary: bool = True, precision: int = 2) -> str:
    """Render ``size`` bytes with binary (default) or decimal units.

    The value is rounded half up to ``precision`` decimal places and trailing
    zeros are dropped.  If rounding reaches the next unit (``1023.999 KiB``)
    the next unit is used instead (``1 MiB``).  Plain bytes are always integral.

    Raises :class:`ByteSizeError` if ``size`` is not a non-negative ``int`` or
    ``precision`` is not a non-negative ``int``.
    """
    if isinstance(size, bool) or not isinstance(size, int):
        raise ByteSizeError(f"size must be an int, got {type(size).__name__}")
    if size < 0:
        raise ByteSizeError(f"size must be non-negative, got {size}")
    if isinstance(precision, bool) or not isinstance(precision, int):
        raise ByteSizeError(
            f"precision must be an int, got {type(precision).__name__}"
        )
    if precision < 0:
        raise ByteSizeError(f"precision must be non-negative, got {precision}")

    units = _BINARY_UNITS if binary else _DECIMAL_UNITS
    index = sum(1 for _, factor in units[1:] if factor <= size)
    scale = 10**precision
    scaled = _round_half_up(size * scale, units[index][1])
    if index + 1 < len(units):
        next_factor = units[index + 1][1]
        if scaled * units[index][1] >= next_factor * scale:
            index += 1
            scaled = _round_half_up(size * scale, next_factor)
    name = units[index][0]
    whole, fraction = divmod(scaled, scale)
    digits = str(fraction).rjust(precision, "0").rstrip("0") if precision else ""
    return f"{whole}.{digits} {name}" if digits else f"{whole} {name}"


def _round_half_up(numerator: int, denominator: int) -> int:
    quotient, remainder = divmod(numerator, denominator)
    return quotient + 1 if 2 * remainder >= denominator else quotient
