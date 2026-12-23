"""Deterministic IBAN validation: format, country length and ISO 7064 Mod-97-10.

``check_iban`` validates an International Bank Account Number and raises
:class:`IbanError` with a specific message when it is malformed.  The checks
are, in order:

- the input is a ``str`` (anything else raises :class:`TypeError`);
- once ASCII spaces are removed and letters upper-cased, only ``A-Z`` and
  ``0-9`` remain and the value is at least 5 characters long;
- the first two characters are a known country code with a registered length;
- the total length matches that country's IBAN length exactly;
- the check digits (characters 3-4) are numeric and the Mod-97-10 remainder
  of the rotated, letter-expanded number is 1.

Validation is pure and uses only the standard library, so the same input
always yields the same result.
"""

from __future__ import annotations

import re

__all__ = [
    "COUNTRY_IBAN_LENGTHS",
    "IbanError",
    "check_iban",
    "is_valid_iban",
    "mod97",
    "normalize_iban",
]


class IbanError(ValueError):
    """Raised when a value is not a well-formed, checksum-valid IBAN."""


# Registered IBAN lengths by ISO 3166-1 alpha-2 country code (SWIFT registry).
COUNTRY_IBAN_LENGTHS: dict[str, int] = {
    "AD": 24,
    "AE": 23,
    "AL": 28,
    "AT": 20,
    "AZ": 28,
    "BA": 20,
    "BE": 16,
    "BG": 22,
    "BH": 22,
    "BR": 29,
    "BY": 28,
    "CH": 21,
    "CR": 22,
    "CY": 28,
    "CZ": 24,
    "DE": 22,
    "DK": 18,
    "DO": 28,
    "EE": 20,
    "EG": 29,
    "ES": 24,
    "FI": 18,
    "FO": 18,
    "FR": 27,
    "GB": 22,
    "GE": 22,
    "GI": 23,
    "GL": 18,
    "GR": 27,
    "GT": 28,
    "HR": 21,
    "HU": 28,
    "IE": 22,
    "IL": 23,
    "IQ": 23,
    "IS": 26,
    "IT": 27,
    "JO": 30,
    "KW": 30,
    "KZ": 20,
    "LB": 28,
    "LC": 32,
    "LI": 21,
    "LT": 20,
    "LU": 20,
    "LV": 21,
    "MC": 27,
    "MD": 24,
    "ME": 22,
    "MK": 19,
    "MR": 27,
    "MT": 31,
    "MU": 30,
    "NL": 18,
    "NO": 15,
    "PK": 24,
    "PL": 28,
    "PS": 29,
    "PT": 25,
    "QA": 29,
    "RO": 24,
    "RS": 22,
    "SA": 24,
    "SC": 31,
    "SE": 24,
    "SI": 19,
    "SK": 24,
    "SM": 27,
    "ST": 25,
    "SV": 28,
    "TL": 23,
    "TN": 24,
    "TR": 26,
    "UA": 29,
    "VA": 22,
    "VG": 24,
    "XK": 20,
}

_MIN_LENGTH = 5
_ALNUM_RE = re.compile(r"[A-Z0-9]*")
_COUNTRY_RE = re.compile(r"[A-Z]{2}")
_CHECK_RE = re.compile(r"[0-9]{2}")


def normalize_iban(value: str) -> str:
    """Return ``value`` with ASCII spaces removed and letters upper-cased.

    Raises :class:`TypeError` for non-``str`` input and :class:`IbanError`
    when the result contains anything other than ``A-Z`` and ``0-9``.
    """
    if not isinstance(value, str):
        raise TypeError(f"IBAN must be a str, not {type(value).__name__}")
    compact = value.replace(" ", "").upper()
    if not _ALNUM_RE.fullmatch(compact):
        raise IbanError("IBAN may contain only letters A-Z and digits 0-9 (spaces allowed)")
    return compact


def mod97(numeric: str) -> int:
    """Return the Mod-97 remainder of a digit string, computed iteratively.

    Raises :class:`ValueError` if ``numeric`` is empty or contains a
    non-digit character.
    """
    if not numeric or not numeric.isdigit() or not numeric.isascii():
        raise ValueError("mod97 requires a non-empty string of ASCII digits")
    remainder = 0
    for digit in numeric:
        remainder = (remainder * 10 + int(digit)) % 97
    return remainder


def _expand_letters(rotated: str) -> str:
    """Map each letter to its two-digit value (A=10 ... Z=35)."""
    return "".join(
        str(ord(char) - ord("A") + 10) if char.isalpha() else char for char in rotated
    )


def check_iban(value: str) -> str:
    """Validate ``value`` as an IBAN and return its normalized form.

    Raises :class:`TypeError` for non-``str`` input and :class:`IbanError`
    describing the first failed check otherwise.
    """
    iban = normalize_iban(value)
    if len(iban) < _MIN_LENGTH:
        raise IbanError(f"IBAN is too short: {len(iban)} characters")

    country = iban[:2]
    if not _COUNTRY_RE.fullmatch(country):
        raise IbanError("IBAN must start with a two-letter country code")
    expected = COUNTRY_IBAN_LENGTHS.get(country)
    if expected is None:
        raise IbanError(f"unsupported IBAN country code: {country}")
    if len(iban) != expected:
        raise IbanError(
            f"IBAN for {country} must be {expected} characters, got {len(iban)}"
        )

    if not _CHECK_RE.fullmatch(iban[2:4]):
        raise IbanError("IBAN check digits (characters 3-4) must be numeric")

    rotated = iban[4:] + iban[:4]
    if mod97(_expand_letters(rotated)) != 1:
        raise IbanError("IBAN failed Mod-97-10 checksum")
    return iban


def is_valid_iban(value: str) -> bool:
    """Return ``True`` when ``value`` passes :func:`check_iban`.

    Malformed strings return ``False``; non-``str`` input still raises
    :class:`TypeError` so programming errors are not silently swallowed.
    """
    try:
        check_iban(value)
    except IbanError:
        return False
    return True
