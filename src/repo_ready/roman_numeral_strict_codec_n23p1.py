"""Strict codec between integers (1..3999) and canonical Roman numerals.

Only the canonical uppercase form is accepted when decoding: malformed
subtractive sequences (``IL``, ``IC``, ``VX``, ``IIV``), over-long repeats
(``IIII``, ``VV``) and out-of-order symbols (``IM``, ``XM``) are rejected.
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

_DIGIT_VALUES: dict[str, int] = {
    "I": 1,
    "V": 5,
    "X": 10,
    "L": 50,
    "C": 100,
    "D": 500,
    "M": 1000,
}

_CANONICAL = re.compile(r"M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})")


def to_roman(value: int) -> str:
    """Encode ``value`` (1..3999) as a canonical Roman numeral.

    Raises ``TypeError`` for non-integers (including ``bool``) and
    ``ValueError`` for integers outside the supported range.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"value must be an int, got {type(value).__name__}")
    if not MIN_VALUE <= value <= MAX_VALUE:
        raise ValueError(f"value must be between {MIN_VALUE} and {MAX_VALUE}, got {value}")

    parts: list[str] = []
    remaining = value
    for amount, symbol in _SYMBOLS:
        count, remaining = divmod(remaining, amount)
        parts.append(symbol * count)
    return "".join(parts)


def from_roman(text: str) -> int:
    """Decode a canonical uppercase Roman numeral into an integer.

    Raises ``TypeError`` for non-strings and ``ValueError`` for empty input,
    unknown characters, or any non-canonical numeral.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if not text:
        raise ValueError("text must not be empty")
    invalid = sorted({char for char in text if char not in _DIGIT_VALUES})
    if invalid:
        raise ValueError(f"invalid Roman numeral characters: {''.join(invalid)!r}")
    if _CANONICAL.fullmatch(text) is None:
        raise ValueError(f"not a canonical Roman numeral: {text!r}")

    total = 0
    for current, following in zip(text, text[1:] + " "):
        digit = _DIGIT_VALUES[current]
        if _DIGIT_VALUES.get(following, 0) > digit:
            total -= digit
        else:
            total += digit
    return total


def is_canonical_roman(text: object) -> bool:
    """Return ``True`` if ``text`` is a canonical Roman numeral for 1..3999."""
    if not isinstance(text, str) or not text:
        return False
    return _CANONICAL.fullmatch(text) is not None
