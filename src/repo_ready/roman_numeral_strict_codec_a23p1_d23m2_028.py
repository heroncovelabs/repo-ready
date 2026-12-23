"""Strict canonical Roman numeral codec for integers 1..3999.

Only the canonical (shortest, standard subtractive) form is accepted when
parsing. Malformed subtractive sequences such as ``IIII``, ``VX``, ``IC``,
``IM``, ``MMMM`` or ``XM`` raise :class:`RomanNumeralError`.
"""

from __future__ import annotations

import re

MIN_VALUE = 1
MAX_VALUE = 3999

_CANONICAL_PATTERN = re.compile(
    r"M{0,3}"
    r"(CM|CD|D?C{0,3})"
    r"(XC|XL|L?X{0,3})"
    r"(IX|IV|V?I{0,3})"
)

_SYMBOL_VALUES = {
    "I": 1,
    "V": 5,
    "X": 10,
    "L": 50,
    "C": 100,
    "D": 500,
    "M": 1000,
}

_INT_TO_ROMAN_TABLE = (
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


class RomanNumeralError(ValueError):
    """Raised for out-of-range integers and malformed Roman numeral strings."""


def int_to_roman(value: int) -> str:
    """Convert an integer in 1..3999 to its canonical Roman numeral.

    Raises:
        TypeError: if ``value`` is not an ``int`` (``bool`` is rejected too).
        RomanNumeralError: if ``value`` is outside 1..3999.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"expected int, got {type(value).__name__}")
    if value < MIN_VALUE or value > MAX_VALUE:
        raise RomanNumeralError(
            f"value {value} out of range {MIN_VALUE}..{MAX_VALUE}"
        )

    remaining = value
    parts: list[str] = []
    for amount, symbol in _INT_TO_ROMAN_TABLE:
        count, remaining = divmod(remaining, amount)
        parts.append(symbol * count)
    return "".join(parts)


def roman_to_int(numeral: str) -> int:
    """Parse a strict canonical Roman numeral into an integer in 1..3999.

    Only uppercase ``I V X L C D M`` are accepted, and the string must be the
    canonical form of its value (no repeated subtractive pairs, no more than
    three repeats of a symbol, no surrounding whitespace).

    Raises:
        TypeError: if ``numeral`` is not a ``str``.
        RomanNumeralError: if ``numeral`` is empty or not canonical.
    """
    if not isinstance(numeral, str):
        raise TypeError(f"expected str, got {type(numeral).__name__}")
    if numeral == "":
        raise RomanNumeralError("empty Roman numeral")
    if _CANONICAL_PATTERN.fullmatch(numeral) is None:
        raise RomanNumeralError(f"malformed Roman numeral: {numeral!r}")

    total = 0
    previous = 0
    for symbol in reversed(numeral):
        current = _SYMBOL_VALUES[symbol]
        if current < previous:
            total -= current
        else:
            total += current
            previous = current
    if total < MIN_VALUE or total > MAX_VALUE:
        raise RomanNumeralError(f"value {total} out of range")
    return total
