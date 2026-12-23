"""Validate EAN-13 / UPC-A barcodes and compute check digits."""

from __future__ import annotations


class BarcodeError(ValueError):
    """Raised for invalid barcode input."""


def _require_digits(code: str, lengths: tuple[int, ...]) -> None:
    if not isinstance(code, str):
        raise BarcodeError("code must be a string")
    if not (code.isascii() and code.isdigit()):
        raise BarcodeError("code must contain only ASCII digits")
    if len(code) not in lengths:
        expected = " or ".join(str(n) for n in lengths)
        raise BarcodeError(f"code must have {expected} digits, got {len(code)}")


def _check_digit(body: str) -> int:
    """Check digit for a body of 12 (EAN-13) or 11 (UPC-A) digits."""
    total = 0
    for i, ch in enumerate(reversed(body)):
        total += int(ch) * (3 if i % 2 == 0 else 1)
    return (10 - total % 10) % 10


def compute_check_digit(body: str) -> int:
    """Compute the check digit for 12 digits (EAN-13) or 11 digits (UPC-A)."""
    _require_digits(body, (11, 12))
    return _check_digit(body)


def complete_code(body: str) -> str:
    """Return body with its check digit appended."""
    return body + str(compute_check_digit(body))


def is_valid(code: str) -> bool:
    """True if code is a valid 13-digit EAN-13 or 12-digit UPC-A.

    Raises BarcodeError on non-string, non-digit, or wrong-length input.
    """
    _require_digits(code, (12, 13))
    return _check_digit(code[:-1]) == int(code[-1])


def normalize_to_ean13(code: str) -> str:
    """Validate code and return it as a 13-digit EAN-13 (UPC-A gets a leading 0)."""
    if not is_valid(code):
        raise BarcodeError("invalid check digit")
    return code.zfill(13)
