"""Luhn (mod 10) check-digit generation and verification for digit strings.

Pure standard library.  Inputs must be ``str`` and contain only ASCII digits
``0``-``9``; anything else is rejected:

- :func:`compute_check_digit` returns the single digit that, appended to a
  payload, makes the whole number pass the Luhn test.
- :func:`append_check_digit` returns the payload with its check digit appended.
- :func:`is_valid_luhn` tells whether a complete number passes the Luhn test.
- :func:`verify_luhn` is the strict form of :func:`is_valid_luhn`; it returns
  ``True``/``False`` for valid digit strings and raises on malformed input.

Malformed input (non-``str``, empty strings, or any non-ASCII-digit character)
raises :class:`TypeError` or :class:`ValueError` with a clear message.
"""

from __future__ import annotations

__all__ = [
    "append_check_digit",
    "compute_check_digit",
    "is_valid_luhn",
    "verify_luhn",
]

_DIGITS = frozenset("0123456789")


def _require_digits(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a str, got {type(value).__name__}")
    if not value:
        raise ValueError(f"{field} must not be empty")
    bad = sorted({ch for ch in value if ch not in _DIGITS})
    if bad:
        raise ValueError(f"{field} must contain only ASCII digits 0-9, found {bad!r}")
    return value


def _luhn_sum(digits: str, first_doubled: bool) -> int:
    """Sum ``digits`` right to left, doubling every second digit.

    ``first_doubled`` selects whether the rightmost digit is doubled.  A doubled
    digit above 9 has 9 subtracted, which equals summing its two decimal digits.
    """
    total = 0
    double = first_doubled
    for ch in reversed(digits):
        value = ord(ch) - ord("0")
        if double:
            value *= 2
            if value > 9:
                value -= 9
        total += value
        double = not double
    return total


def compute_check_digit(payload: str) -> str:
    """Return the Luhn check digit for ``payload`` (a non-empty digit string).

    The check digit is the one that will sit to the right of ``payload``, so
    the rightmost payload digit is doubled.
    """
    _require_digits(payload, "payload")
    return str((10 - _luhn_sum(payload, first_doubled=True) % 10) % 10)


def append_check_digit(payload: str) -> str:
    """Return ``payload`` with its Luhn check digit appended."""
    return payload + compute_check_digit(payload)


def is_valid_luhn(number: str) -> bool:
    """Return ``True`` when the digit string ``number`` passes the Luhn test.

    Raises :class:`TypeError` or :class:`ValueError` for malformed input.
    """
    _require_digits(number, "number")
    return _luhn_sum(number, first_doubled=False) % 10 == 0


def verify_luhn(number: str) -> bool:
    """Strictly verify ``number``; identical to :func:`is_valid_luhn`.

    Provided as the validating entry point: it raises on any non-digit input
    instead of returning ``False``.
    """
    return is_valid_luhn(number)
