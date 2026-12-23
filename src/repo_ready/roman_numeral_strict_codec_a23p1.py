"""Strict codec between integers (1..3999) and canonical Roman numerals.

Encoding always produces the canonical uppercase form. Decoding accepts only
that canonical form: lowercase letters, surrounding whitespace, repeated
``V``/``L``/``D``, more than three repeats of ``I``/``X``/``C``/``M``, and
malformed subtractive sequences such as ``IL``, ``IC``, ``VX`` or ``IIX`` are
all rejected with :class:`RomanNumeralError`.
"""

from __future__ import annotations

MIN_VALUE = 1
MAX_VALUE = 3999

_ENCODE_TABLE: tuple[tuple[int, str], ...] = (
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

_SYMBOL_VALUES: dict[str, int] = {
    "I": 1,
    "V": 5,
    "X": 10,
    "L": 50,
    "C": 100,
    "D": 500,
    "M": 1000,
}


class RomanNumeralError(ValueError):
    """Raised when a value or numeral cannot be converted strictly."""


def int_to_roman(value: int) -> str:
    """Return the canonical Roman numeral for ``value`` (1..3999)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"value must be an int, got {type(value).__name__}")
    if not MIN_VALUE <= value <= MAX_VALUE:
        raise RomanNumeralError(
            f"value must be between {MIN_VALUE} and {MAX_VALUE}, got {value}"
        )
    parts: list[str] = []
    remaining = value
    for amount, symbol in _ENCODE_TABLE:
        count, remaining = divmod(remaining, amount)
        parts.append(symbol * count)
    return "".join(parts)


def roman_to_int(numeral: str) -> int:
    """Return the integer for a strictly canonical Roman ``numeral``."""
    if not isinstance(numeral, str):
        raise TypeError(f"numeral must be a str, got {type(numeral).__name__}")
    if not numeral:
        raise RomanNumeralError("numeral must not be empty")
    invalid = sorted({char for char in numeral if char not in _SYMBOL_VALUES})
    if invalid:
        raise RomanNumeralError(
            f"numeral {numeral!r} contains invalid characters: {''.join(invalid)!r}"
        )

    total = 0
    for index, char in enumerate(numeral):
        current = _SYMBOL_VALUES[char]
        following = (
            _SYMBOL_VALUES[numeral[index + 1]] if index + 1 < len(numeral) else 0
        )
        total += -current if current < following else current

    if not MIN_VALUE <= total <= MAX_VALUE or int_to_roman(total) != numeral:
        raise RomanNumeralError(f"numeral {numeral!r} is not in canonical form")
    return total
