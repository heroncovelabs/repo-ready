"""Validate EAN-13 and UPC-A barcodes and compute their check digits.

Both symbologies use the same GS1 mod-10 scheme: starting from the digit
immediately left of the check digit and moving left, payload digits are
weighted alternately 3 and 1; the check digit is the amount needed to round
the weighted sum up to the next multiple of ten.

Inputs must be ``str`` values made only of ASCII digits ``0``-``9``. No
whitespace, separators or Unicode digits are accepted. Non-string inputs raise
``TypeError``; malformed strings raise :class:`BarcodeError`.
"""

from __future__ import annotations

from dataclasses import dataclass

EAN13_LENGTH = 13
UPCA_LENGTH = 12


class BarcodeError(ValueError):
    """Raised when a barcode string is malformed (wrong length or characters)."""


@dataclass(frozen=True)
class BarcodeResult:
    """Outcome of :func:`validate_barcode`."""

    code: str
    symbology: str
    valid: bool
    expected_check_digit: int


def _require_digits(value: object, length: int, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a str, got {type(value).__name__}")
    if len(value) != length:
        raise BarcodeError(f"{label} must be exactly {length} digits, got {len(value)} characters")
    if not (value.isascii() and value.isdigit()):
        raise BarcodeError(f"{label} must contain only ASCII digits 0-9: {value!r}")
    return value


def _mod10_check_digit(payload: str) -> int:
    total = sum(int(digit) * (3 if index % 2 == 0 else 1) for index, digit in enumerate(reversed(payload)))
    return (10 - total % 10) % 10


def compute_ean13_check_digit(payload: str) -> int:
    """Return the check digit for a 12-digit EAN-13 payload."""
    return _mod10_check_digit(_require_digits(payload, EAN13_LENGTH - 1, "EAN-13 payload"))


def compute_upca_check_digit(payload: str) -> int:
    """Return the check digit for an 11-digit UPC-A payload."""
    return _mod10_check_digit(_require_digits(payload, UPCA_LENGTH - 1, "UPC-A payload"))


def complete_ean13(payload: str) -> str:
    """Append the computed check digit to a 12-digit EAN-13 payload."""
    return f"{payload}{compute_ean13_check_digit(payload)}"


def complete_upca(payload: str) -> str:
    """Append the computed check digit to an 11-digit UPC-A payload."""
    return f"{payload}{compute_upca_check_digit(payload)}"


def is_valid_ean13(code: str) -> bool:
    """Return whether a 13-digit EAN-13 code has a correct check digit.

    Raises :class:`BarcodeError` if ``code`` is not exactly 13 ASCII digits.
    """
    _require_digits(code, EAN13_LENGTH, "EAN-13 code")
    return _mod10_check_digit(code[:-1]) == int(code[-1])


def is_valid_upca(code: str) -> bool:
    """Return whether a 12-digit UPC-A code has a correct check digit.

    Raises :class:`BarcodeError` if ``code`` is not exactly 12 ASCII digits.
    """
    _require_digits(code, UPCA_LENGTH, "UPC-A code")
    return _mod10_check_digit(code[:-1]) == int(code[-1])


def upca_to_ean13(code: str) -> str:
    """Convert a valid UPC-A code to its EAN-13 form by prefixing ``0``.

    Raises :class:`BarcodeError` if ``code`` is malformed or its check digit
    is wrong.
    """
    if not is_valid_upca(code):
        raise BarcodeError(f"UPC-A code has an invalid check digit: {code!r}")
    return f"0{code}"


def validate_barcode(code: str) -> BarcodeResult:
    """Validate a code, choosing UPC-A or EAN-13 by its length (12 or 13)."""
    if not isinstance(code, str):
        raise TypeError(f"barcode must be a str, got {type(code).__name__}")
    if len(code) == UPCA_LENGTH:
        symbology = "UPC-A"
    elif len(code) == EAN13_LENGTH:
        symbology = "EAN-13"
    else:
        raise BarcodeError(
            f"barcode must be {UPCA_LENGTH} (UPC-A) or {EAN13_LENGTH} (EAN-13) digits, got {len(code)} characters"
        )
    _require_digits(code, len(code), f"{symbology} code")
    expected = _mod10_check_digit(code[:-1])
    return BarcodeResult(code=code, symbology=symbology, valid=expected == int(code[-1]), expected_check_digit=expected)
