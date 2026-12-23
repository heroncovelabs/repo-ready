"""Luhn (mod 10) check-digit generation and verification for digit strings.

``luhn_check_digit`` computes the single check digit that, appended to a
payload of decimal digits, makes the whole string pass the Luhn test.
``is_luhn_valid`` runs that test on a complete number.  ``append_check_digit``
combines both for convenience.

Only ASCII ``0``-``9`` are accepted.  Empty strings, whitespace, signs,
separators and any other character raise ``ValueError`` instead of being
stripped or coerced, and non-``str`` input raises ``TypeError``.  Only the
standard library is used, and identical input always yields identical output.
"""

from __future__ import annotations

__all__ = [
    "append_check_digit",
    "is_luhn_valid",
    "luhn_check_digit",
]


def _validate_digits(digits: object, *, name: str, allow_empty: bool) -> str:
    """Return ``digits`` if it is a string of ASCII digits, else raise."""
    if not isinstance(digits, str):
        raise TypeError(f"{name} must be a str, not {type(digits).__name__}")
    if not digits:
        if allow_empty:
            return digits
        raise ValueError(f"{name} must not be empty")
    for char in digits:
        if char not in "0123456789":
            raise ValueError(f"{name} may only contain ASCII digits 0-9, found {char!r}")
    return digits


def _luhn_sum(digits: str, *, double_rightmost: bool) -> int:
    """Return the Luhn sum of ``digits``.

    Every second digit counting from the right is doubled (digits above 9
    contribute the sum of their decimal digits).  ``double_rightmost`` selects
    whether the rightmost digit is one of the doubled positions.
    """
    total = 0
    double = double_rightmost
    for char in reversed(digits):
        value = ord(char) - ord("0")
        if double:
            value *= 2
            if value > 9:
                value -= 9
        total += value
        double = not double
    return total


def luhn_check_digit(payload: str) -> str:
    """Return the check digit that completes ``payload`` to a valid Luhn number.

    ``payload`` is the number without its check digit and may be empty, in
    which case the check digit for an empty payload is ``"0"``.  Raises
    ``TypeError`` for non-string input and ``ValueError`` for any non-digit
    character.
    """
    _validate_digits(payload, name="payload", allow_empty=True)
    # The appended check digit occupies the rightmost position, so the payload's
    # own rightmost digit is the one that gets doubled.
    checksum = _luhn_sum(payload, double_rightmost=True)
    return str((10 - checksum % 10) % 10)


def is_luhn_valid(number: str) -> bool:
    """Return ``True`` when the complete digit string ``number`` passes the Luhn test.

    Raises ``TypeError`` for non-string input, and ``ValueError`` for an empty
    string or any non-digit character.
    """
    _validate_digits(number, name="number", allow_empty=False)
    # The rightmost digit is the check digit, so it is not doubled.
    return _luhn_sum(number, double_rightmost=False) % 10 == 0


def append_check_digit(payload: str) -> str:
    """Return ``payload`` with its Luhn check digit appended.

    Raises the same errors as :func:`luhn_check_digit`.
    """
    return payload + luhn_check_digit(payload)
