"""Parse and format human byte sizes using exact integer arithmetic.

Binary units (KiB, MiB, GiB, TiB) are powers of 1024; decimal units
(KB, MB, GB, TB) are powers of 1000.  No floats are used anywhere.
"""

from __future__ import annotations

import re

__all__ = ["parse_size", "format_size"]

_BINARY = (("TiB", 1024**4), ("GiB", 1024**3), ("MiB", 1024**2), ("KiB", 1024))
_DECIMAL = (("TB", 1000**4), ("GB", 1000**3), ("MB", 1000**2), ("KB", 1000))
_UNITS: dict[str, int] = {"B": 1, **dict(_BINARY), **dict(_DECIMAL)}
_LOOKUP = {k.lower(): v for k, v in _UNITS.items()}
_PATTERN = re.compile(r"(\d+)(?:\.(\d+))?\s*([A-Za-z]*)", re.ASCII)


def parse_size(text: str) -> int:
    """Parse e.g. ``"1.5 KiB"`` into an exact byte count.

    A missing unit means bytes.  Units are case-insensitive.  Raises
    ``TypeError`` for non-strings and ``ValueError`` for malformed input,
    unknown units, or quantities that are not a whole number of bytes.
    """
    if not isinstance(text, str):
        raise TypeError("size must be a string")
    m = _PATTERN.fullmatch(text.strip())
    if m is None:
        raise ValueError(f"invalid size: {text!r}")
    whole, frac, unit = m.group(1), m.group(2) or "", m.group(3)
    factor = _LOOKUP.get(unit.lower()) if unit else 1
    if factor is None:
        raise ValueError(f"unknown unit: {unit!r}")
    denom = 10 ** len(frac)
    numer = int(whole + frac) * factor
    if numer % denom:
        raise ValueError(f"not a whole number of bytes: {text!r}")
    return numer // denom


def format_size(num_bytes: int, *, binary: bool = True) -> str:
    """Format a byte count using the largest unit not exceeding it.

    The result is exact (trailing zeros trimmed), e.g. ``1536`` ->
    ``"1.5 KiB"``.  Raises ``TypeError`` for non-int (or bool) input and
    ``ValueError`` for negative values.
    """
    if isinstance(num_bytes, bool) or not isinstance(num_bytes, int):
        raise TypeError("num_bytes must be an int")
    if num_bytes < 0:
        raise ValueError("num_bytes must be non-negative")
    for name, factor in _BINARY if binary else _DECIMAL:
        if num_bytes >= factor:
            whole, rem = divmod(num_bytes, factor)
            if not rem:
                return f"{whole} {name}"
            # factor is 2**k or 10**k, so the expansion terminates.
            digits = 0
            scaled = rem
            while scaled % factor:
                scaled *= 10
                digits += 1
            frac = str(scaled // factor).zfill(digits)
            return f"{whole}.{frac} {name}"
    return f"{num_bytes} B"
