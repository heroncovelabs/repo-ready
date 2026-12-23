"""Validate IBAN formatting, country lengths and ISO 7064 Mod-97-10 checksums.

Pure standard library.  :func:`validate_iban` takes the text of an IBAN and
returns an :class:`IbanResult` describing whether it passed and, when it did
not, the first failing check.  The checks run in this order:

1. ``empty``: nothing is left after spaces are removed.
2. ``bad_format``: the value is not two letters, two digits and then letters
   or digits (``[A-Z]{2}[0-9]{2}[A-Z0-9]+`` after normalisation).
3. ``unknown_country``: the two-letter country code is not in
   :data:`COUNTRY_LENGTHS`.
4. ``wrong_length``: the length differs from the country's registered length.
5. ``bad_checksum``: moving the first four characters to the end and mapping
   ``A``-``Z`` to ``10``-``35`` does not give a number with remainder ``1``
   modulo 97.

Normalisation removes ASCII spaces and upper-cases the text, so
``"gb82 west 1234 5698 7654 32"`` is accepted.  Other whitespace is not
removed and makes the value ``bad_format``.  A non-string value raises
:class:`TypeError`.

:func:`compute_check_digits` returns the two check digits for a country and
BBAN, and :func:`mod97` returns the remainder of an alphanumeric string.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "BAD_CHECKSUM",
    "BAD_FORMAT",
    "COUNTRY_LENGTHS",
    "EMPTY",
    "REASONS",
    "UNKNOWN_COUNTRY",
    "WRONG_LENGTH",
    "IbanResult",
    "check_iban",
    "compute_check_digits",
    "is_valid_iban",
    "mod97",
    "normalise_iban",
    "validateIban",
    "validate_iban",
]

#: Total IBAN length per two-letter country code (registry snapshot).
COUNTRY_LENGTHS: dict[str, int] = {
    "AD": 24, "AE": 23, "AL": 28, "AT": 20, "AZ": 28, "BA": 20, "BE": 16,
    "BG": 22, "BH": 22, "BR": 29, "CH": 21, "CY": 28, "CZ": 24, "DE": 22,
    "DK": 18, "EE": 20, "ES": 24, "FI": 18, "FR": 27, "GB": 22, "GE": 22,
    "GI": 23, "GR": 27, "HR": 21, "HU": 28, "IE": 22, "IL": 23, "IS": 26,
    "IT": 27, "JO": 30, "KW": 30, "KZ": 20, "LB": 28, "LI": 21, "LT": 20,
    "LU": 20, "LV": 21, "MC": 27, "MD": 24, "ME": 22, "MK": 19, "MR": 27,
    "MT": 31, "MU": 30, "NL": 18, "NO": 15, "PK": 24, "PL": 28, "PS": 29,
    "PT": 25, "QA": 29, "RO": 24, "RS": 22, "SA": 24, "SE": 24, "SI": 19,
    "SK": 24, "SM": 27, "TN": 24, "TR": 26, "VG": 24, "XK": 20,
}

EMPTY = "empty"
BAD_FORMAT = "bad_format"
UNKNOWN_COUNTRY = "unknown_country"
WRONG_LENGTH = "wrong_length"
BAD_CHECKSUM = "bad_checksum"
#: Failure reasons in the order the checks run; ``""`` means valid.
REASONS: tuple[str, ...] = (EMPTY, BAD_FORMAT, UNKNOWN_COUNTRY, WRONG_LENGTH, BAD_CHECKSUM)

_FORMAT_RE = re.compile(r"[A-Z]{2}[0-9]{2}[A-Z0-9]+")
_COUNTRY_RE = re.compile(r"[A-Z]{2}")


@dataclass(frozen=True)
class IbanResult:
    """Outcome of :func:`validate_iban`.

    ``iban`` is the normalised text and ``country`` the two-letter code; both
    are empty when they cannot be read.  ``reason`` is ``""`` when ``valid``
    is ``True`` and one of :data:`REASONS` otherwise.
    """

    valid: bool
    reason: str
    iban: str
    country: str


def normalise_iban(value: str) -> str:
    """Return ``value`` with ASCII spaces removed and letters upper-cased."""
    if not isinstance(value, str):
        raise TypeError(f"IBAN must be a string, got {type(value).__name__}")
    return value.replace(" ", "").upper()


def mod97(value: str) -> int:
    """Return the remainder of ``value`` read as a number modulo 97.

    Digits keep their value and ``A``-``Z`` count as ``10``-``35``, so the
    input must be a non-empty string of ASCII letters and digits.
    """
    if not isinstance(value, str):
        raise TypeError(f"value must be a string, got {type(value).__name__}")
    if not value or not value.isascii() or not value.isalnum():
        raise ValueError(f"value must be non-empty ASCII letters and digits: {value!r}")
    digits = "".join(str(int(char, 36)) for char in value.upper())
    return int(digits) % 97


def compute_check_digits(country: str, bban: str) -> str:
    """Return the two check digits (``"00"``-``"98"``) for ``country`` and ``bban``.

    ``country`` must be two ASCII letters and ``bban`` non-empty ASCII letters
    and digits.  The result is zero-padded to two characters.
    """
    if not isinstance(country, str) or not isinstance(bban, str):
        raise TypeError("country and bban must be strings")
    country = country.upper()
    if not _COUNTRY_RE.fullmatch(country):
        raise ValueError(f"country must be two ASCII letters: {country!r}")
    if not bban or not bban.isascii() or not bban.isalnum():
        raise ValueError(f"bban must be non-empty ASCII letters and digits: {bban!r}")
    remainder = mod97(bban + country + "00")
    return f"{98 - remainder:02d}"


def check_iban(value: str) -> IbanResult:
    """Check ``value`` and return an :class:`IbanResult`; see the module docstring."""
    iban = normalise_iban(value)
    if not iban:
        return IbanResult(False, EMPTY, "", "")
    if not _FORMAT_RE.fullmatch(iban):
        return IbanResult(False, BAD_FORMAT, iban, "")
    country = iban[:2]
    expected = COUNTRY_LENGTHS.get(country)
    if expected is None:
        return IbanResult(False, UNKNOWN_COUNTRY, iban, country)
    if len(iban) != expected:
        return IbanResult(False, WRONG_LENGTH, iban, country)
    if mod97(iban[4:] + iban[:4]) != 1:
        return IbanResult(False, BAD_CHECKSUM, iban, country)
    return IbanResult(True, "", iban, country)


def validate_iban(value: str) -> IbanResult:
    """Validate ``value`` as an IBAN; see the module docstring."""
    return check_iban(value)


def is_valid_iban(value: str) -> bool:
    """Return ``True`` when :func:`validate_iban` accepts ``value``."""
    return validate_iban(value).valid


validateIban = validate_iban
