"""Parse and format byte quantities (binary and decimal) with exact integer math."""

from __future__ import annotations

import re
from fractions import Fraction

__all__ = ["ByteSizeError", "parse_size", "format_size"]

_BINARY = (("TiB", 1024**4), ("GiB", 1024**3), ("MiB", 1024**2), ("KiB", 1024), ("B", 1))
_DECIMAL = (("TB", 1000**4), ("GB", 1000**3), ("MB", 1000**2), ("KB", 1000), ("B", 1))
_UNITS = {name.lower(): mult for name, mult in _BINARY + _DECIMAL}
_PATTERN = re.compile(r"([0-9]+)(?:\.([0-9]+))?[ ]?([A-Za-z]+)?")


class ByteSizeError(ValueError):
    """Raised for invalid byte-size input."""


def parse_size(text: str) -> int:
    """Parse e.g. '1.5 KiB' or '2MB' into an exact byte count.

    Units are case-insensitive; a missing unit means bytes. The result must be
    a whole number of bytes, otherwise ByteSizeError is raised.
    """
    if not isinstance(text, str):
        raise ByteSizeError("size must be a string")
    m = _PATTERN.fullmatch(text.strip())
    if m is None:
        raise ByteSizeError(f"invalid size: {text!r}")
    whole, frac, unit = m.group(1), m.group(2) or "", m.group(3)
    if unit is None:
        mult = 1
    else:
        mult = _UNITS.get(unit.lower())
        if mult is None:
            raise ByteSizeError(f"unknown unit: {unit!r}")
    value = Fraction(int(whole + frac), 10 ** len(frac)) * mult
    if value.denominator != 1:
        raise ByteSizeError(f"not a whole number of bytes: {text!r}")
    return int(value)


def format_size(num_bytes: int, *, binary: bool = True, precision: int = 2) -> str:
    """Format a byte count using the largest fitting unit.

    Values are rounded half-up to ``precision`` decimals (trailing zeros are
    trimmed) using integer arithmetic only.
    """
    if isinstance(num_bytes, bool) or not isinstance(num_bytes, int):
        raise ByteSizeError("num_bytes must be an int")
    if num_bytes < 0:
        raise ByteSizeError("num_bytes must be non-negative")
    if isinstance(precision, bool) or not isinstance(precision, int) or precision < 0:
        raise ByteSizeError("precision must be a non-negative int")
    units = _BINARY if binary else _DECIMAL
    name, mult = units[-1]
    for cand_name, cand_mult in units:
        if num_bytes >= cand_mult:
            name, mult = cand_name, cand_mult
            break
    if mult == 1:
        return f"{num_bytes} B"
    scale = 10**precision
    scaled = (num_bytes * scale * 2 + mult) // (2 * mult)  # round half up
    whole, frac = divmod(scaled, scale)
    out = str(whole)
    if precision and frac:
        out += "." + str(frac).rjust(precision, "0").rstrip("0")
    return f"{out} {name}"
