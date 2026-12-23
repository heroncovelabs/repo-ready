"""Validate EAN-13 and UPC-A barcodes and compute their check digits.

Both symbologies use the GTIN mod-10 checksum: digits are weighted 3 and 1
alternately starting from the rightmost payload digit, and the check digit
brings the weighted sum up to the next multiple of ten.

Malformed input (non-string, wrong length, non-ASCII-digit characters) raises
:class:`BarcodeError` (or ``TypeError`` for non-strings). The ``is_valid_*``
helpers never raise for string input and return ``False`` instead.
"""

from __future__ import annotations

EAN13_LENGTH = 13
UPCA_LENGTH = 12


class BarcodeError(ValueError):
    """Raised when a barcode string is malformed or its check digit is wrong."""


def _require_digits(code: object, length: int, label: str) -> str:
    if not isinstance(code, str):
        raise TypeError(f"{label} must be a str, got {type(code).__name__}")
    if len(code) != length:
        raise BarcodeError(f"{label} must be exactly {length} digits, got {len(code)}")
    if not (code.isascii() and code.isdigit()):
        raise BarcodeError(f"{label} must contain only ASCII digits 0-9: {code!r}")
    return code


def _check_digit(payload: str) -> int:
    total = sum(
        int(digit) * (3 if index % 2 == 0 else 1)
        for index, digit in enumerate(reversed(payload))
    )
    return (10 - total % 10) % 10


def ean13_check_digit(payload: str) -> int:
    """Return the check digit for a 12-digit EAN-13 payload."""
    return _check_digit(_require_digits(payload, EAN13_LENGTH - 1, "EAN-13 payload"))


def upca_check_digit(payload: str) -> int:
    """Return the check digit for an 11-digit UPC-A payload."""
    return _check_digit(_require_digits(payload, UPCA_LENGTH - 1, "UPC-A payload"))


def complete_ean13(payload: str) -> str:
    """Append the computed check digit to a 12-digit EAN-13 payload."""
    return f"{payload}{ean13_check_digit(payload)}"


def complete_upca(payload: str) -> str:
    """Append the computed check digit to an 11-digit UPC-A payload."""
    return f"{payload}{upca_check_digit(payload)}"


def _validate(code: object, length: int, label: str) -> str:
    digits = _require_digits(code, length, label)
    expected = _check_digit(digits[:-1])
    actual = int(digits[-1])
    if actual != expected:
        raise BarcodeError(
            f"{label} {digits} has check digit {actual}, expected {expected}"
        )
    return digits


def validate_ean13(code: str) -> str:
    """Return ``code`` unchanged if it is a valid EAN-13, else raise."""
    return _validate(code, EAN13_LENGTH, "EAN-13")


def validate_upca(code: str) -> str:
    """Return ``code`` unchanged if it is a valid UPC-A, else raise."""
    return _validate(code, UPCA_LENGTH, "UPC-A")


def is_valid_ean13(code: str) -> bool:
    """Return ``True`` if ``code`` is a well-formed EAN-13 with a correct check digit."""
    try:
        validate_ean13(code)
    except (BarcodeError, TypeError):
        return False
    return True


def is_valid_upca(code: str) -> bool:
    """Return ``True`` if ``code`` is a well-formed UPC-A with a correct check digit."""
    try:
        validate_upca(code)
    except (BarcodeError, TypeError):
        return False
    return True


def upca_to_ean13(code: str) -> str:
    """Convert a valid UPC-A code to its EAN-13 form by prefixing ``0``."""
    return "0" + validate_upca(code)
