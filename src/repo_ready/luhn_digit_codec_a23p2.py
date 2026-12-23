"""Luhn (mod 10) check-digit verification and generation for digit strings.

Pure standard library.  A number is a non-empty string made only of the ASCII
digits ``0``-``9``; any other character (including whitespace, signs and
non-ASCII digits) is rejected with :class:`ValueError`.

- :func:`luhn_checksum` returns the Luhn sum of a digit string; the rightmost
  digit is never doubled, every second digit to its left is doubled (digits
  above 9 have 9 subtracted).  A string is valid when its sum is divisible by 10.
- :func:`compute_check_digit` returns the single digit that, appended to a
  payload, makes the full number valid.
- :func:`append_check_digit` returns ``payload + compute_check_digit(payload)``.
- :func:`is_luhn_valid` reports whether a complete number passes the check.
"""

from __future__ import annotations

__all__ = [
    "append_check_digit",
    "compute_check_digit",
    "is_luhn_valid",
    "luhn_checksum",
]

_DIGITS = frozenset("0123456789")


def _require_digits(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string of digits, got {value!r}")
    if not value:
        raise ValueError(f"{field} must not be empty")
    bad = sorted({ch for ch in value if ch not in _DIGITS})
    if bad:
        raise ValueError(f"{field} contains non-digit characters: {bad!r}")
    return value


def _doubled_digit_sum(digit: int) -> int:
    doubled = digit * 2
    return doubled - 9 if doubled > 9 else doubled


def luhn_checksum(number: str) -> int:
    """Return the Luhn sum of ``number`` (rightmost digit undoubled).

    Raises :class:`ValueError` when ``number`` is empty or contains a non-digit.
    """
    digits = _require_digits(number, "number")
    total = 0
    for offset, ch in enumerate(reversed(digits)):
        digit = int(ch)
        total += _doubled_digit_sum(digit) if offset % 2 == 1 else digit
    return total


def compute_check_digit(payload: str) -> str:
    """Return the Luhn check digit (``"0"``-``"9"``) for ``payload``.

    ``payload`` is the number without its check digit.  Raises
    :class:`ValueError` when it is empty or contains a non-digit.
    """
    digits = _require_digits(payload, "payload")
    total = 0
    # The check digit sits to the right of the payload, so the payload's
    # rightmost digit is the one that gets doubled.
    for offset, ch in enumerate(reversed(digits)):
        digit = int(ch)
        total += _doubled_digit_sum(digit) if offset % 2 == 0 else digit
    return str((10 - total % 10) % 10)


def append_check_digit(payload: str) -> str:
    """Return ``payload`` with its Luhn check digit appended."""
    return payload + compute_check_digit(payload)


def is_luhn_valid(number: str) -> bool:
    """Return ``True`` when the complete digit string passes the Luhn check.

    Raises :class:`ValueError` when ``number`` is empty or contains a non-digit.
    """
    return luhn_checksum(number) % 10 == 0
