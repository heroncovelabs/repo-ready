"""Validate and complete EAN-13 and UPC-A barcodes.

Pure standard library, fully deterministic.

- ``ean13_check_digit`` / ``upca_check_digit`` compute the check digit for a
  body of 12 (EAN-13) or 11 (UPC-A) ASCII digits.
- ``complete_ean13`` / ``complete_upca`` append the check digit to a body.
- ``is_valid_ean13`` / ``is_valid_upca`` validate a full code and never raise
  for bad input: anything that is not a string of exactly 13 (resp. 12) ASCII
  digits with a correct check digit yields ``False``.

The ``*_check_digit`` and ``complete_*`` helpers raise ``TypeError`` for
non-string input and ``ValueError`` for strings that are not exactly the
expected number of ASCII digits.

UPC-A is treated as EAN-13 with a leading zero, so both share one algorithm.
"""

from __future__ import annotations

__all__ = [
    "complete_ean13",
    "complete_upca",
    "ean13_check_digit",
    "is_valid_ean13",
    "is_valid_upca",
    "upca_check_digit",
]

_DIGITS = frozenset("0123456789")
_EAN13_BODY_LENGTH = 12
_EAN13_LENGTH = 13
_UPCA_BODY_LENGTH = 11
_UPCA_LENGTH = 12


def _check_ascii_digits(value: object, length: int, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    if len(value) != length or not all(ch in _DIGITS for ch in value):
        raise ValueError(f"{name} must be exactly {length} ASCII digits")
    return value


def _ean_check_digit(body: str) -> int:
    # Weights 1 and 3 alternate starting with 1 at the leftmost digit.
    total = 0
    for index, ch in enumerate(body):
        weight = 1 if index % 2 == 0 else 3
        total += weight * int(ch)
    return (10 - total % 10) % 10


def ean13_check_digit(body: str) -> int:
    """Return the EAN-13 check digit for the first 12 digits of ``body``."""
    _check_ascii_digits(body, _EAN13_BODY_LENGTH, "EAN-13 body")
    return _ean_check_digit(body)


def upca_check_digit(body: str) -> int:
    """Return the UPC-A check digit for the first 11 digits of ``body``."""
    _check_ascii_digits(body, _UPCA_BODY_LENGTH, "UPC-A body")
    return _ean_check_digit("0" + body)


def complete_ean13(body: str) -> str:
    """Append the check digit to a 12-digit EAN-13 body."""
    return body + str(ean13_check_digit(body))


def complete_upca(body: str) -> str:
    """Append the check digit to an 11-digit UPC-A body."""
    return body + str(upca_check_digit(body))


def is_valid_ean13(code: object) -> bool:
    """Return True if ``code`` is 13 ASCII digits with a correct check digit."""
    if not isinstance(code, str) or len(code) != _EAN13_LENGTH:
        return False
    if not all(ch in _DIGITS for ch in code):
        return False
    return ean13_check_digit(code[:_EAN13_BODY_LENGTH]) == int(code[-1])


def is_valid_upca(code: object) -> bool:
    """Return True if ``code`` is 12 ASCII digits with a correct check digit."""
    if not isinstance(code, str) or len(code) != _UPCA_LENGTH:
        return False
    if not all(ch in _DIGITS for ch in code):
        return False
    return upca_check_digit(code[:_UPCA_BODY_LENGTH]) == int(code[-1])
