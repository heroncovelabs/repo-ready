"""Strict canonical Roman numeral codec for integers 1..3999.

Parsing accepts only the canonical form: malformed subtractive sequences
(``IIII``, ``VX``, ``IC``, ``IIX``, ``XXXX``...) raise ``ValueError``.
Only uppercase input is accepted; the standard library alone is used.
"""

from __future__ import annotations

import re

__all__ = ["MAX_VALUE", "MIN_VALUE", "int_to_roman", "roman_to_int"]

MIN_VALUE = 1
MAX_VALUE = 3999

_TABLE: tuple[tuple[int, str], ...] = (
    (1000, "M"),
    (900, "CM"),
    (500, "D"),
    (400, "CD"),
    (100, "C"),
    (90, "XC"),
    (50, "L"),
    (40, "XL"),
    (10, "X"),
    (9, "IX"),
    (5, "V"),
    (4, "IV"),
    (1, "I"),
)

_CANONICAL = re.compile(
    r"M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})"
)


def int_to_roman(value: int) -> str:
    """Return the canonical Roman numeral for ``value`` (1..3999)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("value must be an int")
    if not MIN_VALUE <= value <= MAX_VALUE:
        raise ValueError(f"value must be between {MIN_VALUE} and {MAX_VALUE}")
    parts: list[str] = []
    for number, symbol in _TABLE:
        count, value = divmod(value, number)
        parts.append(symbol * count)
    return "".join(parts)


def roman_to_int(text: str) -> int:
    """Parse a strict canonical Roman numeral into an integer."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not text:
        raise ValueError("empty Roman numeral")
    if _CANONICAL.fullmatch(text) is None:
        raise ValueError(f"invalid Roman numeral: {text!r}")
    total = 0
    pos = 0
    for number, symbol in _TABLE:
        while text.startswith(symbol, pos):
            total += number
            pos += len(symbol)
    return total
