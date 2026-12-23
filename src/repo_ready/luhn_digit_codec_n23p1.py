"""Luhn (mod 10) check-digit generation and verification.

Inputs must be non-empty ``str`` values made only of the ASCII digits ``0-9``.
Whitespace, separators, signs and non-ASCII digits (for example ``"٣"`` or
``"²"``) are rejected with ``ValueError``; non-string inputs raise ``TypeError``.

- ``compute_check_digit`` returns the check digit for a payload;
- ``append_check_digit`` returns the payload followed by its check digit;
- ``is_valid`` verifies a number whose last digit is the check digit.
"""

from __future__ import annotations

ASCII_DIGITS = frozenset("0123456789")


def _require_digits(value: object, name: str, min_length: int) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if len(value) < min_length:
        raise ValueError(f"{name} must contain at least {min_length} digit(s)")
    for index, char in enumerate(value):
        if char not in ASCII_DIGITS:
            raise ValueError(f"{name} contains non-digit character {char!r} at index {index}")
    return value


def _luhn_sum(digits: str, double_rightmost: bool) -> int:
    total = 0
    double = double_rightmost
    for char in reversed(digits):
        digit = ord(char) - ord("0")
        if double:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
        double = not double
    return total


def compute_check_digit(payload: str) -> str:
    """Return the single Luhn check digit for ``payload``."""
    digits = _require_digits(payload, "payload", 1)
    return str((10 - _luhn_sum(digits, double_rightmost=True) % 10) % 10)


def append_check_digit(payload: str) -> str:
    """Return ``payload`` with its Luhn check digit appended."""
    return payload + compute_check_digit(payload)


def is_valid(number: str) -> bool:
    """Return whether ``number`` (payload plus trailing check digit) passes Luhn."""
    digits = _require_digits(number, "number", 2)
    return _luhn_sum(digits, double_rightmost=False) % 10 == 0
