"""Deterministic EAN-13 and UPC-A barcode validation and check-digit computation.

An EAN-13 code is 13 ASCII digits: 12 data digits followed by a check digit.
A UPC-A code is 12 ASCII digits: 11 data digits followed by a check digit.
UPC-A is the EAN-13 code with a leading ``0`` digit, so the same weighting
scheme applies to both.

Digits are weighted 1, 3, 1, 3, ... from the left (for UPC-A, after the implicit
leading zero, so the first UPC digit has weight 3).  The check digit is the
amount needed to bring the weighted sum up to the next multiple of ten.

Malformed input (wrong length, non-ASCII-digit characters, or a non-``str``
value) is rejected explicitly with :class:`InvalidBarcodeError` or
:class:`TypeError`; well-formed codes with a wrong check digit simply validate
as ``False``.
"""

from __future__ import annotations

__all__ = [
    "EAN13_LENGTH",
    "UPCA_LENGTH",
    "InvalidBarcodeError",
    "compute_ean13_check_digit",
    "compute_upca_check_digit",
    "complete_ean13",
    "complete_upca",
    "validate_ean13",
    "validate_upca",
]

EAN13_LENGTH = 13
UPCA_LENGTH = 12

_ASCII_DIGITS = frozenset("0123456789")


class InvalidBarcodeError(ValueError):
    """Raised when barcode input has the wrong length or contains non-digits."""


def _require_digits(value: object, length: int, label: str) -> str:
    """Return ``value`` if it is a ``str`` of exactly ``length`` ASCII digits."""
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a str, not {type(value).__name__}")
    if len(value) != length:
        raise InvalidBarcodeError(
            f"{label} must be {length} digits, got {len(value)} characters"
        )
    if not _ASCII_DIGITS.issuperset(value):
        raise InvalidBarcodeError(f"{label} must contain only ASCII digits 0-9")
    return value


def _ean13_check_digit(data: str) -> int:
    """Compute the check digit for 12 validated EAN-13 data digits."""
    total = 0
    for index, char in enumerate(data):
        weight = 1 if index % 2 == 0 else 3
        total += weight * int(char)
    return (10 - total % 10) % 10


def compute_ean13_check_digit(data: str) -> int:
    """Return the check digit for the first 12 digits of an EAN-13 code.

    ``data`` must be exactly 12 ASCII digits.  Raises :class:`TypeError` for a
    non-``str`` value and :class:`InvalidBarcodeError` for any other malformed
    input.
    """
    return _ean13_check_digit(_require_digits(data, EAN13_LENGTH - 1, "EAN-13 data"))


def compute_upca_check_digit(data: str) -> int:
    """Return the check digit for the first 11 digits of a UPC-A code.

    ``data`` must be exactly 11 ASCII digits.  Raises :class:`TypeError` for a
    non-``str`` value and :class:`InvalidBarcodeError` for any other malformed
    input.
    """
    checked = _require_digits(data, UPCA_LENGTH - 1, "UPC-A data")
    return _ean13_check_digit("0" + checked)


def complete_ean13(data: str) -> str:
    """Return the full 13-digit EAN-13 code for 12 data digits."""
    return data + str(compute_ean13_check_digit(data))


def complete_upca(data: str) -> str:
    """Return the full 12-digit UPC-A code for 11 data digits."""
    return data + str(compute_upca_check_digit(data))


def validate_ean13(code: str) -> bool:
    """Return ``True`` if ``code`` is a 13-digit EAN-13 code with a correct check digit.

    Raises :class:`TypeError` for a non-``str`` value and
    :class:`InvalidBarcodeError` for the wrong length or non-digit characters.
    """
    checked = _require_digits(code, EAN13_LENGTH, "EAN-13 code")
    return _ean13_check_digit(checked[:-1]) == int(checked[-1])


def validate_upca(code: str) -> bool:
    """Return ``True`` if ``code`` is a 12-digit UPC-A code with a correct check digit.

    Raises :class:`TypeError` for a non-``str`` value and
    :class:`InvalidBarcodeError` for the wrong length or non-digit characters.
    """
    checked = _require_digits(code, UPCA_LENGTH, "UPC-A code")
    return compute_upca_check_digit(checked[:-1]) == int(checked[-1])
