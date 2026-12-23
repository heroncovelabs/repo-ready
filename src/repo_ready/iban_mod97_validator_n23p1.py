"""Validate IBAN formatting, country length and ISO 7064 MOD 97-10 checksum.

Pure standard library. ``validate_iban`` accepts an IBAN in electronic form
(``GB82WEST12345698765432``) or print form (groups of four separated by single
spaces, ``GB82 WEST 1234 5698 7654 32``). ASCII letters are case-insensitive.
Surrounding whitespace, other separators and non-ASCII characters are rejected.

The result is a dict with:

- ``valid``: True when ``error`` is None.
- ``error``: None, or the first failing check, in this order:
  ``not_a_string``, ``bad_format``, ``unknown_country``, ``bad_length``,
  ``bad_check_digits`` (00, 01 and 99 are never issued), ``bad_checksum``.
- ``iban``: the upper-case electronic form, or None if the input could not be
  parsed (``not_a_string`` or ``bad_format``).
- ``country``: the two-letter country code, or None when ``iban`` is None.

Only the basic structure is checked: country-specific BBAN layouts and national
check digits are not, and a valid result does not mean the account exists.
"""

from __future__ import annotations

import re

__all__ = ["IBAN_LENGTHS", "mod97", "validate_iban"]

# Total IBAN length per country code, following the SWIFT IBAN Registry.
IBAN_LENGTHS: dict[str, int] = {
    "AD": 24, "AE": 23, "AL": 28, "AT": 20, "AZ": 28, "BA": 20, "BE": 16,
    "BG": 22, "BH": 22, "BI": 27, "BR": 29, "BY": 28, "CH": 21, "CR": 22,
    "CY": 28, "CZ": 24, "DE": 22, "DJ": 27, "DK": 18, "DO": 28, "EE": 20,
    "EG": 29, "ES": 24, "FI": 18, "FK": 18, "FO": 18, "FR": 27, "GB": 22,
    "GE": 22, "GI": 23, "GL": 18, "GR": 27, "GT": 28, "HN": 28, "HR": 21,
    "HU": 28, "IE": 22, "IL": 23, "IQ": 23, "IS": 26, "IT": 27, "JO": 30,
    "KW": 30, "KZ": 20, "LB": 28, "LC": 32, "LI": 21, "LT": 20, "LU": 20,
    "LV": 21, "LY": 25, "MC": 27, "MD": 24, "ME": 22, "MK": 19, "MN": 20,
    "MR": 27, "MT": 31, "MU": 30, "NI": 28, "NL": 18, "NO": 15, "OM": 23,
    "PK": 24, "PL": 28, "PS": 29, "PT": 25, "QA": 29, "RO": 24, "RS": 22,
    "RU": 33, "SA": 24, "SC": 31, "SD": 18, "SE": 24, "SI": 19, "SK": 24,
    "SM": 27, "SO": 23, "ST": 25, "SV": 28, "TL": 23, "TN": 24, "TR": 26,
    "UA": 29, "VA": 22, "VG": 24, "XK": 20, "YE": 30,
}

_ELECTRONIC_RE = re.compile(r"[A-Za-z]{2}[0-9]{2}[A-Za-z0-9]+")
_PRINT_RE = re.compile(
    r"[A-Za-z]{2}[0-9]{2}(?: [A-Za-z0-9]{4})*(?: [A-Za-z0-9]{1,4})"
)


def mod97(iban: str) -> int:
    """Return the ISO 7064 MOD 97-10 remainder of a compact IBAN.

    The first four characters are moved to the end and letters are expanded to
    10..35. A correct IBAN has remainder 1. ``iban`` must contain only ASCII
    letters and digits.
    """
    remainder = 0
    for char in iban[4:] + iban[:4]:
        value = int(char, 36)
        remainder = (remainder * (10 if value < 10 else 100) + value) % 97
    return remainder


def _result(error: str | None, iban: str | None = None) -> dict:
    return {
        "valid": error is None,
        "error": error,
        "iban": iban,
        "country": None if iban is None else iban[:2],
    }


def validate_iban(value: object) -> dict:
    """Validate one IBAN and report the first failing check."""
    if not isinstance(value, str):
        return _result("not_a_string")
    if not (_ELECTRONIC_RE.fullmatch(value) or _PRINT_RE.fullmatch(value)):
        return _result("bad_format")

    iban = value.replace(" ", "").upper()
    length = IBAN_LENGTHS.get(iban[:2])
    if length is None:
        return _result("unknown_country", iban)
    if len(iban) != length:
        return _result("bad_length", iban)
    if iban[2:4] in ("00", "01", "99"):
        return _result("bad_check_digits", iban)
    if mod97(iban) != 1:
        return _result("bad_checksum", iban)
    return _result(None, iban)
