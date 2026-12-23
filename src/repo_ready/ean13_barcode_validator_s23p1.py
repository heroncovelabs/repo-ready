"""Validate EAN-13 and UPC-A barcodes and compute their check digits.

Pure standard library and deterministic.  A code is a ``str`` of ASCII digits
``0``-``9``; nothing is stripped or normalised, so spaces, hyphens, signs and
non-ASCII digits are rejected.

A *code* includes its check digit (13 digits for EAN-13, 12 for UPC-A) and a
*payload* is the same code without it (12 and 11 digits).  A 12-digit string
can therefore be a UPC-A code or an EAN-13 payload, so the check-digit
functions are named for the format they expect.

A value that is not a ``str`` raises :class:`TypeError`; a string with the
wrong length or a non-digit character raises :class:`ValueError`.  A well-formed
code whose check digit is wrong is not an error: validation returns ``False``.
"""

from __future__ import annotations

EAN13_LENGTH = 13
UPC_A_LENGTH = 12

_DIGITS = frozenset("0123456789")


def _require_text(value: str, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")


def _require_digits(value: str, name: str, length: int) -> None:
    _require_text(value, name)
    if len(value) != length:
        raise ValueError(f"{name} must be {length} digits, got {len(value)} characters")
    if not _DIGITS.issuperset(value):
        raise ValueError(f"{name} must contain only the digits 0-9: {value!r}")


def _check_digit(payload: str) -> str:
    # GS1 modulo 10: weights alternate 3, 1 starting from the rightmost digit.
    total = sum(
        int(digit) * (3 if index % 2 == 0 else 1)
        for index, digit in enumerate(reversed(payload))
    )
    return str(-total % 10)


def ean13_check_digit(payload: str) -> str:
    """Return the check digit for a 12-digit EAN-13 payload."""
    _require_digits(payload, "EAN-13 payload", EAN13_LENGTH - 1)
    return _check_digit(payload)


def upc_a_check_digit(payload: str) -> str:
    """Return the check digit for an 11-digit UPC-A payload."""
    _require_digits(payload, "UPC-A payload", UPC_A_LENGTH - 1)
    return _check_digit(payload)


def complete_ean13(payload: str) -> str:
    """Return the 13-digit EAN-13 code for a 12-digit payload."""
    return payload + ean13_check_digit(payload)


def complete_upc_a(payload: str) -> str:
    """Return the 12-digit UPC-A code for an 11-digit payload."""
    return payload + upc_a_check_digit(payload)


def is_valid_ean13(code: str) -> bool:
    """Return whether a 13-digit EAN-13 code has the correct check digit."""
    _require_digits(code, "EAN-13 code", EAN13_LENGTH)
    return _check_digit(code[:-1]) == code[-1]


def is_valid_upc_a(code: str) -> bool:
    """Return whether a 12-digit UPC-A code has the correct check digit."""
    _require_digits(code, "UPC-A code", UPC_A_LENGTH)
    return _check_digit(code[:-1]) == code[-1]


def is_valid_barcode(code: str) -> bool:
    """Validate a code as EAN-13 (13 digits) or UPC-A (12 digits) by length."""
    _require_text(code, "barcode")
    if len(code) == EAN13_LENGTH:
        return is_valid_ean13(code)
    if len(code) == UPC_A_LENGTH:
        return is_valid_upc_a(code)
    raise ValueError(
        f"barcode must be {UPC_A_LENGTH} or {EAN13_LENGTH} digits, got {len(code)} characters"
    )
