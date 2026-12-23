"""Exact parsing and formatting of human-readable byte quantities.

Binary units (``KiB``, ``MiB``, ``GiB``) are powers of 1024 and decimal units
(``KB``, ``MB``, ``GB``) are powers of 1000; ``B`` is a single byte.  Unit names
are case-sensitive.  Only integer arithmetic is used, so no value is ever
rounded and ``parse_byte_size(format_byte_size(n)) == n`` holds in both systems.
"""

from __future__ import annotations

import re

_BINARY_UNITS = (("GiB", 1024**3), ("MiB", 1024**2), ("KiB", 1024))
_DECIMAL_UNITS = (("GB", 1000**3), ("MB", 1000**2), ("KB", 1000))
_SYSTEMS = {"binary": _BINARY_UNITS, "decimal": _DECIMAL_UNITS}
_FACTORS = {"B": 1, **dict(_BINARY_UNITS), **dict(_DECIMAL_UNITS)}

_QUANTITY = re.compile(
    r"\s*(?P<whole>[0-9]+)(?:\.(?P<fraction>[0-9]+))?\s*(?P<unit>[A-Za-z]+)\s*",
    re.ASCII,
)


def parse_byte_size(text: str) -> int:
    """Return the number of bytes described by ``text``.

    ``text`` is an unsigned decimal number followed by one of ``B``, ``KB``,
    ``MB``, ``GB``, ``KiB``, ``MiB`` or ``GiB``.  ASCII whitespace is allowed
    around the number and the unit, for example ``"1.5 KiB"`` or ``"2GB"``.

    Raises ``TypeError`` if ``text`` is not a ``str`` and ``ValueError`` if it
    is malformed, names an unknown unit, or does not amount to a whole number
    of bytes.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    match = _QUANTITY.fullmatch(text)
    if match is None:
        raise ValueError(f"invalid byte size: {text!r}")
    factor = _FACTORS.get(match["unit"])
    if factor is None:
        raise ValueError(f"unknown byte unit: {match['unit']!r}")
    fraction = match["fraction"] or ""
    total, remainder = divmod(int(match["whole"] + fraction) * factor, 10 ** len(fraction))
    if remainder:
        raise ValueError(f"not a whole number of bytes: {text!r}")
    return total


def format_byte_size(size: int, *, system: str = "binary") -> str:
    """Format ``size`` bytes as ``"<number> <unit>"`` without losing precision.

    The unit is the largest one in ``system`` (``"binary"`` or ``"decimal"``)
    that does not exceed ``size``, falling back to ``B``.  The number carries
    every fractional digit needed to be exact, with no trailing zeros.

    Raises ``TypeError`` if ``size`` is not an ``int`` (``bool`` is rejected)
    and ``ValueError`` if ``size`` is negative or ``system`` is unknown.
    """
    if isinstance(size, bool) or not isinstance(size, int):
        raise TypeError("size must be an int")
    if size < 0:
        raise ValueError("size must be non-negative")
    if system not in ("binary", "decimal"):
        raise ValueError("system must be 'binary' or 'decimal'")

    unit, factor = next(
        ((name, value) for name, value in _SYSTEMS[system] if size >= value),
        ("B", 1),
    )
    whole, remainder = divmod(size, factor)
    digits: list[str] = []
    # Terminates because every factor's only prime divisors are 2 and 5.
    while remainder:
        digit, remainder = divmod(remainder * 10, factor)
        digits.append(str(digit))
    number = f"{whole}.{''.join(digits)}" if digits else str(whole)
    return f"{number} {unit}"
