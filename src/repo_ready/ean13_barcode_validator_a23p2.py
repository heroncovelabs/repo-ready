"""Validate EAN-13 and UPC-A barcodes and compute their missing check digits.

Pure standard library.  :func:`validate_ean13` and :func:`validate_upca` take a
string of digits and return a :class:`BarcodeValidation` describing whether the
check digit is correct.  :func:`compute_ean13_check_digit` and
:func:`compute_upca_check_digit` return the check digit for a body of digits,
and :func:`complete_ean13` and :func:`complete_upca` append it.

Check digit
-----------
Digits are weighted from the left.  For EAN-13 the 12 body digits alternate
weights 1, 3, 1, 3, ...; for UPC-A the 11 body digits alternate weights 3, 1,
3, 1, ....  The check digit is ``(10 - total % 10) % 10``.

Input handling
--------------
A non-string argument raises :class:`TypeError`.  For validation, a string that
is not exactly the right number of ASCII digits is reported as invalid (never
raised), with ``expected_check_digit`` set to ``None``.  For computation, a body
that is not exactly the right number of ASCII digits raises :class:`ValueError`.
Only ASCII ``0``-``9`` count as digits; whitespace and separators are rejected.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "EAN13",
    "UPCA",
    "SYMBOLOGIES",
    "BarcodeValidation",
    "compute_ean13_check_digit",
    "compute_upca_check_digit",
    "complete_ean13",
    "complete_upca",
    "validate_ean13",
    "validate_upca",
]

#: Symbology names.
EAN13 = "EAN-13"
UPCA = "UPC-A"
#: Supported symbologies.
SYMBOLOGIES: tuple[str, ...] = (EAN13, UPCA)

_LENGTHS: dict[str, int] = {EAN13: 13, UPCA: 12}
_FIRST_WEIGHT: dict[str, int] = {EAN13: 1, UPCA: 3}
_DIGITS_RE = re.compile(r"[0-9]*")


@dataclass(frozen=True)
class BarcodeValidation:
    """Result of validating one barcode.

    ``expected_check_digit`` is ``None`` when the code has the wrong length or
    contains non-digit characters, because no check digit can be derived.
    """

    value: str
    symbology: str
    valid: bool
    expected_check_digit: int | None
    reason: str


def _weighted_check_digit(body: str, first_weight: int) -> int:
    total = 0
    for index, char in enumerate(body):
        weight = first_weight if index % 2 == 0 else 4 - first_weight
        total += int(char) * weight
    return (10 - total % 10) % 10


def _check_body(body: object, symbology: str) -> str:
    length = _LENGTHS[symbology] - 1
    if not isinstance(body, str):
        raise TypeError(f"{symbology} body must be a string, got {type(body).__name__}")
    if not _DIGITS_RE.fullmatch(body) or len(body) != length:
        raise ValueError(f"{symbology} body must be exactly {length} ASCII digits, got {body!r}")
    return body


def _validate(code: object, symbology: str) -> BarcodeValidation:
    if not isinstance(code, str):
        raise TypeError(f"{symbology} code must be a string, got {type(code).__name__}")
    length = _LENGTHS[symbology]
    if not _DIGITS_RE.fullmatch(code):
        return BarcodeValidation(code, symbology, False, None, "contains non-digit characters")
    if len(code) != length:
        return BarcodeValidation(code, symbology, False, None, f"expected {length} digits, got {len(code)}")
    expected = _weighted_check_digit(code[:-1], _FIRST_WEIGHT[symbology])
    if int(code[-1]) != expected:
        return BarcodeValidation(
            code, symbology, False, expected, f"check digit mismatch: expected {expected}"
        )
    return BarcodeValidation(code, symbology, True, expected, "ok")


def validate_ean13(code: str) -> BarcodeValidation:
    """Validate a 13-digit EAN-13 code; see the module docstring."""
    return _validate(code, EAN13)


def validate_upca(code: str) -> BarcodeValidation:
    """Validate a 12-digit UPC-A code; see the module docstring."""
    return _validate(code, UPCA)


def compute_ean13_check_digit(body: str) -> int:
    """Return the check digit for the 12-digit EAN-13 ``body``."""
    return _weighted_check_digit(_check_body(body, EAN13), _FIRST_WEIGHT[EAN13])


def compute_upca_check_digit(body: str) -> int:
    """Return the check digit for the 11-digit UPC-A ``body``."""
    return _weighted_check_digit(_check_body(body, UPCA), _FIRST_WEIGHT[UPCA])


def complete_ean13(body: str) -> str:
    """Return the 13-digit EAN-13 made by appending the check digit to ``body``."""
    return body + str(compute_ean13_check_digit(body))


def complete_upca(body: str) -> str:
    """Return the 12-digit UPC-A made by appending the check digit to ``body``."""
    return body + str(compute_upca_check_digit(body))
