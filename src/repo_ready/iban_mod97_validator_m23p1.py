"""Validate IBAN formatting, country length and ISO 7064 MOD 97-10 checksum.

Pure standard library.  :func:`validate_iban` takes a string and returns an
:class:`IbanValidationResult`; :func:`is_valid_iban` returns only the verdict.

Accepted input
--------------
Only ASCII ``A-Z``, ``0-9`` and the space character are allowed.  An IBAN is
written either without spaces (electronic format) or in groups of four
separated by single spaces, the last group holding one to four characters
(print format).  Lowercase letters, other whitespace, punctuation and
surrounding spaces are not accepted.

Checks
------
Checks run in :data:`ERRORS` order and the first failure is reported:

- ``invalid_characters``: a character outside the accepted set;
- ``invalid_grouping``: spaces that do not follow the print format;
- ``invalid_format``: not two letters followed by two digits;
- ``unsupported_country``: country code absent from :data:`COUNTRY_LENGTHS`;
- ``invalid_length``: wrong number of characters for the country;
- ``invalid_check_digits``: check digits ``00``, ``01`` or ``99``, which MOD
  97-10 never generates;
- ``checksum_mismatch``: the MOD 97-10 remainder is not 1.

The country-specific internal structure of the account part is not checked.
A non-string argument raises :class:`TypeError`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

__all__ = [
    "COUNTRY_LENGTHS",
    "ERRORS",
    "IbanValidationResult",
    "is_valid_iban",
    "mod97_10",
    "validate_iban",
]

#: Total IBAN length (without spaces) by country code, after the SWIFT registry.
COUNTRY_LENGTHS: Mapping[str, int] = MappingProxyType(
    {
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
)

INVALID_CHARACTERS = "invalid_characters"
INVALID_GROUPING = "invalid_grouping"
INVALID_FORMAT = "invalid_format"
UNSUPPORTED_COUNTRY = "unsupported_country"
INVALID_LENGTH = "invalid_length"
INVALID_CHECK_DIGITS = "invalid_check_digits"
CHECKSUM_MISMATCH = "checksum_mismatch"

#: Error codes, in the order the checks run.
ERRORS: tuple[str, ...] = (
    INVALID_CHARACTERS,
    INVALID_GROUPING,
    INVALID_FORMAT,
    UNSUPPORTED_COUNTRY,
    INVALID_LENGTH,
    INVALID_CHECK_DIGITS,
    CHECKSUM_MISMATCH,
)

_CHARACTERS_RE = re.compile(r"[A-Z0-9 ]*")
_PRINT_RE = re.compile(r"[A-Z0-9]{4}(?: [A-Z0-9]{4})*(?: [A-Z0-9]{1,3})?")
_PREFIX_RE = re.compile(r"[A-Z]{2}[0-9]{2}")
_ALNUM_RE = re.compile(r"[A-Z0-9]+")
_IMPOSSIBLE_CHECK_DIGITS = frozenset({"00", "01", "99"})


@dataclass(frozen=True)
class IbanValidationResult:
    """Outcome of validating one IBAN.

    ``iban`` is the electronic (space-free) form of a valid IBAN and ``None``
    otherwise.  ``error`` is one of :data:`ERRORS`, or ``None`` when valid.
    """

    valid: bool
    iban: str | None = None
    error: str | None = None


def mod97_10(text: str) -> int:
    """Return the ISO 7064 MOD 97-10 remainder of ``text``.

    Letters count as ``A=10`` to ``Z=35``.  The characters are used in the
    order given; no IBAN rearrangement is applied.

    Raises :class:`TypeError` if ``text`` is not a string and
    :class:`ValueError` if it is empty or holds anything but ``A-Z``/``0-9``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    if not _ALNUM_RE.fullmatch(text):
        raise ValueError("text must be a non-empty string of A-Z and 0-9")
    remainder = 0
    for char in text:
        value = int(char, 36)
        remainder = (remainder * (100 if value > 9 else 10) + value) % 97
    return remainder


def _find_error(iban: str) -> str | None:
    """Return the first error code for ``iban``, or ``None`` if it is valid."""
    if not _CHARACTERS_RE.fullmatch(iban):
        return INVALID_CHARACTERS
    if " " in iban and not _PRINT_RE.fullmatch(iban):
        return INVALID_GROUPING
    compact = iban.replace(" ", "")
    if not _PREFIX_RE.match(compact):
        return INVALID_FORMAT
    length = COUNTRY_LENGTHS.get(compact[:2])
    if length is None:
        return UNSUPPORTED_COUNTRY
    if len(compact) != length:
        return INVALID_LENGTH
    if compact[2:4] in _IMPOSSIBLE_CHECK_DIGITS:
        return INVALID_CHECK_DIGITS
    if mod97_10(compact[4:] + compact[:4]) != 1:
        return CHECKSUM_MISMATCH
    return None


def validate_iban(iban: str) -> IbanValidationResult:
    """Validate ``iban`` and report the first failed check.

    Raises :class:`TypeError` if ``iban`` is not a string.
    """
    if not isinstance(iban, str):
        raise TypeError(f"iban must be str, not {type(iban).__name__}")
    error = _find_error(iban)
    if error is not None:
        return IbanValidationResult(valid=False, error=error)
    return IbanValidationResult(valid=True, iban=iban.replace(" ", ""))


def is_valid_iban(iban: str) -> bool:
    """Return whether ``iban`` passes every check of :func:`validate_iban`."""
    return validate_iban(iban).valid
