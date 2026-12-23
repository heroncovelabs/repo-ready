"""Luhn (mod 10) check-digit generation and verification.

Pure standard library. Inputs are strings of ASCII digits ``0``-``9``; leading
zeros are preserved. Nothing is stripped or normalised, so spaces, hyphens,
signs and non-ASCII digits are all rejected.

- ``compute_check_digit``: the digit that completes a payload.
- ``append_check_digit``: the payload followed by its check digit.
- ``verify_check_digit``: whether a number (check digit last) passes Luhn.

All three raise ``TypeError`` for non-string input and ``ValueError`` for an
empty string or a string containing a non-digit character.
"""

from __future__ import annotations

import re

__all__ = ["append_check_digit", "compute_check_digit", "verify_check_digit"]

_NON_DIGIT_RE = re.compile(r"[^0-9]")


def _require_digits(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"expected a digit string, got {type(value).__name__}")
    if not value:
        raise ValueError("digit string must not be empty")
    match = _NON_DIGIT_RE.search(value)
    if match is not None:
        raise ValueError(
            f"non-digit character {match.group()!r} at index {match.start()}"
        )
    return value


def _check_value(payload: str) -> int:
    """Return the check value (0-9) for an already validated payload."""
    total = 0
    for position, char in enumerate(reversed(payload)):
        digit = int(char)
        # The rightmost payload digit sits next to the check digit: double it.
        if position % 2 == 0:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return -total % 10


def compute_check_digit(payload: str) -> str:
    """Return the Luhn check digit for ``payload`` as a one-character string."""
    return str(_check_value(_require_digits(payload)))


def append_check_digit(payload: str) -> str:
    """Return ``payload`` with its Luhn check digit appended."""
    check_digit = compute_check_digit(payload)
    return payload + check_digit


def verify_check_digit(number: str) -> bool:
    """Return True when the last digit of ``number`` is its Luhn check digit.

    A single digit is treated as a check digit over an empty payload, so only
    ``"0"`` passes.
    """
    digits = _require_digits(number)
    return _check_value(digits[:-1]) == int(digits[-1])
