"""Luhn (mod 10) check-digit generation and verification.

Pure standard library.  Every function works on strings of ASCII digits
``0``-``9`` only; anything else (spaces, dashes, signs, Unicode digits such
as ``"٣"`` or ``"²"``) is rejected with :class:`LuhnError` instead of being
silently stripped.  Non-string arguments raise :class:`TypeError`.

    >>> compute_check_digit("7992739871")
    '3'
    >>> append_check_digit("7992739871")
    '79927398713'
    >>> is_valid("79927398713")
    True
"""

from __future__ import annotations

__all__ = [
    "LuhnError",
    "append_check_digit",
    "compute_check_digit",
    "is_valid",
]

_ASCII_DIGITS = frozenset("0123456789")


class LuhnError(ValueError):
    """Raised when an input is not a usable string of ASCII digits."""


def _require_digits(value: object, *, name: str, min_length: int) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if len(value) < min_length:
        raise LuhnError(f"{name} must contain at least {min_length} digit(s), got {len(value)}")
    for index, char in enumerate(value):
        if char not in _ASCII_DIGITS:
            raise LuhnError(f"{name} contains non-digit character {char!r} at index {index}")
    return value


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
    """Return the single Luhn check digit for ``payload`` (without check digit)."""
    digits = _require_digits(payload, name="payload", min_length=1)
    return str((10 - _luhn_sum(digits, double_rightmost=True) % 10) % 10)


def append_check_digit(payload: str) -> str:
    """Return ``payload`` followed by its Luhn check digit."""
    return payload + compute_check_digit(payload)


def is_valid(number: str) -> bool:
    """Return whether ``number`` (payload plus trailing check digit) passes Luhn.

    ``number`` needs at least two digits: one payload digit and the check digit.
    Malformed input raises :class:`LuhnError` rather than returning ``False``.
    """
    digits = _require_digits(number, name="number", min_length=2)
    return _luhn_sum(digits, double_rightmost=False) % 10 == 0
