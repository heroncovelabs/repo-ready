"""Luhn (mod 10) check-digit generation and verification over digit strings."""

from __future__ import annotations

__all__ = [
    "append_check_digit",
    "compute_check_digit",
    "is_valid",
]

_DIGITS = frozenset("0123456789")


def _require_digits(value: str, *, name: str, min_length: int) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if len(value) < min_length:
        raise ValueError(f"{name} must contain at least {min_length} digit(s)")
    for index, char in enumerate(value):
        if char not in _DIGITS:
            raise ValueError(f"{name} contains non-digit character {char!r} at index {index}")


def _luhn_sum(digits: str, *, double_rightmost: bool) -> int:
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
    """Return the Luhn check digit for ``payload`` as a single-character string.

    ``payload`` must be a non-empty string of ASCII digits ``0``-``9``.
    """
    _require_digits(payload, name="payload", min_length=1)
    return str((10 - _luhn_sum(payload, double_rightmost=True) % 10) % 10)


def append_check_digit(payload: str) -> str:
    """Return ``payload`` with its Luhn check digit appended."""
    return payload + compute_check_digit(payload)


def is_valid(number: str) -> bool:
    """Return whether ``number`` (payload plus trailing check digit) passes Luhn.

    ``number`` must be a string of at least two ASCII digits; anything else
    raises rather than silently returning ``False``.
    """
    _require_digits(number, name="number", min_length=2)
    return _luhn_sum(number, double_rightmost=False) % 10 == 0
