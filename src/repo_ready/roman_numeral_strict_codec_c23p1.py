"""Strict encoder and decoder for canonical Roman numerals (1..3999).

Pure standard library.  :func:`to_roman` renders an integer as its canonical
Roman numeral and :func:`from_roman` parses one back.  The decoder is strict:
only the canonical form is accepted, so malformed subtractive sequences such as
``IIII``, ``VV``, ``IC``, ``IIX``, ``XXXX`` or ``LD`` are rejected instead of
being guessed at.

Canonical form
--------------
A numeral is canonical when it matches, in order, thousands, hundreds, tens and
units groups, each drawn from exactly one of the allowed patterns::

    M{0,3} (CM|CD|D?C{0,3}) (XC|XL|L?X{0,3}) (IX|IV|V?I{0,3})

Only uppercase letters are accepted and the empty string is not a numeral.
"""

from __future__ import annotations

import re

__all__ = [
    "MAX_VALUE",
    "MIN_VALUE",
    "RomanNumeralError",
    "from_roman",
    "is_canonical_roman",
    "to_roman",
]

MIN_VALUE = 1
MAX_VALUE = 3999

# Value and symbol pairs from largest to smallest, including subtractive pairs.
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

_SYMBOL_VALUES: dict[str, int] = {symbol: value for value, symbol in _SYMBOLS}

_CANONICAL_PATTERN = re.compile(
    r"(?=.)"  # reject the empty string
    r"M{0,3}"
    r"(CM|CD|D?C{0,3})"
    r"(XC|XL|L?X{0,3})"
    r"(IX|IV|V?I{0,3})"
    r"\Z"
)


class RomanNumeralError(ValueError):
    """Raised when a value cannot be encoded or is not a canonical numeral."""


def is_canonical_roman(text: object) -> bool:
    """Return ``True`` when *text* is a canonical Roman numeral in 1..3999."""
    if not isinstance(text, str):
        return False
    if _CANONICAL_PATTERN.match(text) is None:
        return False
    return MIN_VALUE <= from_roman(text) <= MAX_VALUE


def to_roman(value: int) -> str:
    """Encode an integer in ``1..3999`` as its canonical Roman numeral.

    Raises :class:`RomanNumeralError` for non-integers (including ``bool``) and
    for values outside the supported range.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise RomanNumeralError(
            f"expected an int in {MIN_VALUE}..{MAX_VALUE}, got {type(value).__name__}"
        )
    if not MIN_VALUE <= value <= MAX_VALUE:
        raise RomanNumeralError(
            f"value {value} is outside {MIN_VALUE}..{MAX_VALUE}"
        )

    parts: list[str] = []
    remaining = value
    for amount, symbol in _SYMBOLS:
        count, remaining = divmod(remaining, amount)
        parts.append(symbol * count)
    return "".join(parts)


def from_roman(text: str) -> int:
    """Decode a canonical Roman numeral into an integer in ``1..3999``.

    Raises :class:`RomanNumeralError` when *text* is not a string, is empty,
    contains characters other than ``M C D X L V I``, or is not in the canonical
    form (for example ``IIII``, ``VV``, ``IC`` or ``IIX``).
    """
    if not isinstance(text, str):
        raise RomanNumeralError(f"expected a str, got {type(text).__name__}")
    if not text:
        raise RomanNumeralError("empty string is not a Roman numeral")
    if _CANONICAL_PATTERN.match(text) is None:
        raise RomanNumeralError(f"not a canonical Roman numeral: {text!r}")

    total = 0
    index = 0
    while index < len(text):
        pair = text[index:index + 2]
        if len(pair) == 2 and pair in _SYMBOL_VALUES:
            total += _SYMBOL_VALUES[pair]
            index += 2
        else:
            total += _SYMBOL_VALUES[text[index]]
            index += 1

    if not MIN_VALUE <= total <= MAX_VALUE:  # pragma: no cover - defensive
        raise RomanNumeralError(f"value {total} is outside {MIN_VALUE}..{MAX_VALUE}")
    return total
