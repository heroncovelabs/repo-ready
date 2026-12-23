"""Validate EAN-13 and UPC-A barcodes and compute their check digits.

Both symbologies use the GTIN mod-10 check digit: counting from the rightmost
payload digit, digits are weighted alternately 3, 1, 3, ... and the check
digit is the amount needed to round the weighted sum up to a multiple of 10.

All functions accept only ``str`` input made of ASCII digits; no whitespace,
hyphens, or other normalisation is applied.
"""

from __future__ import annotations

EAN13_LENGTH = 13
UPCA_LENGTH = 12

_ASCII_DIGITS = frozenset("0123456789")


class BarcodeError(ValueError):
    """Raised when a barcode or barcode payload is malformed or invalid."""


def _require_digits(value: object, length: int, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a str, got {type(value).__name__}")
    if not value or not set(value) <= _ASCII_DIGITS:
        raise BarcodeError(f"{label} must contain only ASCII digits: {value!r}")
    if len(value) != length:
        raise BarcodeError(
            f"{label} must be {length} digits long, got {len(value)}: {value!r}"
        )
    return value


def _check_digit(payload: str) -> int:
    total = sum(
        int(digit) * (3 if index % 2 == 0 else 1)
        for index, digit in enumerate(reversed(payload))
    )
    return (10 - total % 10) % 10


def compute_ean13_check_digit(payload: str) -> int:
    """Return the check digit for a 12-digit EAN-13 payload."""
    return _check_digit(_require_digits(payload, EAN13_LENGTH - 1, "EAN-13 payload"))


def compute_upca_check_digit(payload: str) -> int:
    """Return the check digit for an 11-digit UPC-A payload."""
    return _check_digit(_require_digits(payload, UPCA_LENGTH - 1, "UPC-A payload"))


def complete_ean13(payload: str) -> str:
    """Return the full 13-digit EAN-13 code for a 12-digit payload."""
    return f"{payload}{compute_ean13_check_digit(payload)}"


def complete_upca(payload: str) -> str:
    """Return the full 12-digit UPC-A code for an 11-digit payload."""
    return f"{payload}{compute_upca_check_digit(payload)}"


def _validate(code: str, length: int, label: str) -> str:
    _require_digits(code, length, label)
    expected = _check_digit(code[:-1])
    if int(code[-1]) != expected:
        raise BarcodeError(
            f"{label} {code!r} has check digit {code[-1]}, expected {expected}"
        )
    return code


def validate_ean13(code: str) -> str:
    """Return ``code`` if it is a valid EAN-13, otherwise raise ``BarcodeError``."""
    return _validate(code, EAN13_LENGTH, "EAN-13 code")


def validate_upca(code: str) -> str:
    """Return ``code`` if it is a valid UPC-A, otherwise raise ``BarcodeError``."""
    return _validate(code, UPCA_LENGTH, "UPC-A code")


def is_valid_ean13(code: str) -> bool:
    """Return whether ``code`` is a well-formed EAN-13 with a correct check digit."""
    try:
        validate_ean13(code)
    except (BarcodeError, TypeError):
        return False
    return True


def is_valid_upca(code: str) -> bool:
    """Return whether ``code`` is a well-formed UPC-A with a correct check digit."""
    try:
        validate_upca(code)
    except (BarcodeError, TypeError):
        return False
    return True


def upca_to_ean13(code: str) -> str:
    """Convert a valid UPC-A code to its EAN-13 form by prefixing ``0``."""
    return "0" + validate_upca(code)
