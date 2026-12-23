"""Strict codec between integers (1..3999) and canonical Roman numerals.

Only canonical upper-case numerals are accepted when decoding: malformed
subtractive sequences (``IIX``, ``IL``, ``VX``, ``IXI``), excessive repetition
(``IIII``, ``VV``), non-canonical orderings and anything else that the encoder
would never produce are rejected with :class:`RomanNumeralError`.
"""

from __future__ import annotations

import re

MIN_VALUE = 1
MAX_VALUE = 3999

_SYMBOLS: tuple[tuple[int, str], ...] = (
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

_CANONICAL_PATTERN = re.compile(
    r"M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})"
)


class RomanNumeralError(ValueError):
    """Raised when a value cannot be encoded or decoded strictly."""


def to_roman(value: int) -> str:
    """Encode ``value`` (1..3999) as a canonical Roman numeral."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise RomanNumeralError(
            f"value must be an int, got {type(value).__name__}"
        )
    if not MIN_VALUE <= value <= MAX_VALUE:
        raise RomanNumeralError(
            f"value must be between {MIN_VALUE} and {MAX_VALUE}, got {value}"
        )
    parts: list[str] = []
    remaining = value
    for amount, symbol in _SYMBOLS:
        count, remaining = divmod(remaining, amount)
        parts.append(symbol * count)
    return "".join(parts)


def from_roman(numeral: str) -> int:
    """Decode a canonical upper-case Roman numeral into an integer."""
    if not isinstance(numeral, str):
        raise RomanNumeralError(
            f"numeral must be a str, got {type(numeral).__name__}"
        )
    if not numeral:
        raise RomanNumeralError("numeral must not be empty")
    if _CANONICAL_PATTERN.fullmatch(numeral) is None:
        raise RomanNumeralError(f"not a canonical Roman numeral: {numeral!r}")
    total = 0
    index = 0
    for amount, symbol in _SYMBOLS:
        while numeral.startswith(symbol, index):
            total += amount
            index += len(symbol)
    return total


def is_canonical_roman(numeral: str) -> bool:
    """Return ``True`` if ``numeral`` is a canonical Roman numeral."""
    try:
        from_roman(numeral)
    except RomanNumeralError:
        return False
    return True
