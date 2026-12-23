"""Validate IBANs: basic formatting, country lengths and ISO 7064 Mod-97-10.

Pure standard library and deterministic.  :func:`validate_iban` normalises its
input (spaces removed, letters upper-cased) and returns an
:class:`IbanValidation` whose ``reason`` is ``None`` for a valid IBAN or one of
:data:`REASONS` describing the first failed check.  Checks run in this order:

1. ``empty`` - nothing left after removing spaces;
2. ``invalid_characters`` - anything other than ASCII letters and digits;
3. ``invalid_country_code`` - the first two characters are not letters;
4. ``invalid_check_digits`` - the third and fourth characters are not digits;
5. ``unknown_country`` - the country is not in :data:`IBAN_LENGTHS`;
6. ``invalid_length`` - the length differs from the country's registered one;
7. ``checksum_mismatch`` - the Mod-97-10 remainder is not ``1``.

Passing a non-``str`` value raises :class:`TypeError`; :func:`compute_check_digits`
and :func:`format_iban` raise :class:`ValueError` for malformed arguments.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "IBAN_LENGTHS",
    "REASONS",
    "IbanValidation",
    "compute_check_digits",
    "format_iban",
    "is_valid_iban",
    "mod97",
    "normalize_iban",
    "validate_iban",
]

#: Registered IBAN length per ISO 3166-1 alpha-2 country code.
IBAN_LENGTHS: dict[str, int] = {
    "AD": 24, "AE": 23, "AL": 28, "AT": 20, "AZ": 28, "BA": 20, "BE": 16,
    "BG": 22, "BH": 22, "BI": 27, "BR": 29, "BY": 28, "CH": 21, "CR": 22,
    "CY": 28, "CZ": 24, "DE": 22, "DJ": 27, "DK": 18, "DO": 28, "EE": 20,
    "EG": 29, "ES": 24, "FI": 18, "FK": 18, "FO": 18, "FR": 27, "GB": 22,
    "GE": 22, "GI": 23, "GL": 18, "GR": 27, "GT": 28, "HR": 21, "HU": 28,
    "IE": 22, "IL": 23, "IQ": 23, "IS": 26, "IT": 27, "JO": 30, "KW": 30,
    "KZ": 20, "LB": 28, "LC": 32, "LI": 21, "LT": 20, "LU": 20, "LV": 21,
    "LY": 25, "MC": 27, "MD": 24, "ME": 22, "MK": 19, "MN": 20, "MR": 27,
    "MT": 31, "MU": 30, "NI": 28, "NL": 18, "NO": 15, "OM": 23, "PK": 24,
    "PL": 28, "PS": 29, "PT": 25, "QA": 29, "RO": 24, "RS": 22, "RU": 33,
    "SA": 24, "SC": 31, "SD": 18, "SE": 24, "SI": 19, "SK": 24, "SM": 27,
    "SO": 23, "ST": 25, "SV": 28, "TL": 23, "TN": 24, "TR": 26, "UA": 29,
    "VA": 22, "VG": 24, "XK": 20, "YE": 30,
}

#: Failure reasons reported by :func:`validate_iban`, in check order.
REASONS: tuple[str, ...] = (
    "empty",
    "invalid_characters",
    "invalid_country_code",
    "invalid_check_digits",
    "unknown_country",
    "invalid_length",
    "checksum_mismatch",
)

_ALPHANUMERIC = frozenset("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")


@dataclass(frozen=True)
class IbanValidation:
    """Outcome of :func:`validate_iban` for one input."""

    iban: str
    reason: str | None

    @property
    def valid(self) -> bool:
        return self.reason is None

    @property
    def country(self) -> str:
        return self.iban[:2]


def _require_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    return value


def _is_alphanumeric(value: str) -> bool:
    return all(char in _ALPHANUMERIC for char in value)


def normalize_iban(value: str) -> str:
    """Return ``value`` with spaces removed and letters upper-cased."""
    return _require_str(value, "value").replace(" ", "").upper()


def mod97(value: str) -> int:
    """Return the ISO 7064 Mod-97-10 remainder of an alphanumeric string.

    Letters count as two-digit numbers (``A`` = 10 ... ``Z`` = 35).  The
    string is used as given; IBAN rearrangement is done by the callers.
    """
    _require_str(value, "value")
    if not value or not _is_alphanumeric(value):
        raise ValueError("value must be a non-empty string of A-Z and 0-9")
    remainder = 0
    for char in value:
        digits = str(int(char, 36))
        remainder = int(f"{remainder}{digits}") % 97
    return remainder


def compute_check_digits(country: str, bban: str) -> str:
    """Return the two check digits for ``country`` and ``bban``."""
    country = _require_str(country, "country").upper()
    bban = normalize_iban(_require_str(bban, "bban"))
    if len(country) != 2 or not country.isascii() or not country.isalpha():
        raise ValueError("country must be two ASCII letters")
    if not bban or not _is_alphanumeric(bban):
        raise ValueError("bban must be a non-empty string of A-Z and 0-9")
    return f"{98 - mod97(bban + country + '00'):02d}"


def validate_iban(value: str) -> IbanValidation:
    """Validate ``value`` and report the first failed check, if any."""
    iban = normalize_iban(value)
    return IbanValidation(iban=iban, reason=_first_failure(iban))


def _first_failure(iban: str) -> str | None:
    if not iban:
        return "empty"
    if not _is_alphanumeric(iban):
        return "invalid_characters"
    country, check_digits = iban[:2], iban[2:4]
    if len(country) < 2 or not country.isalpha():
        return "invalid_country_code"
    if len(check_digits) < 2 or not check_digits.isdigit():
        return "invalid_check_digits"
    if country not in IBAN_LENGTHS:
        return "unknown_country"
    if len(iban) != IBAN_LENGTHS[country]:
        return "invalid_length"
    if mod97(iban[4:] + iban[:4]) != 1:
        return "checksum_mismatch"
    return None


def is_valid_iban(value: str) -> bool:
    """Return ``True`` when ``value`` passes every check of :func:`validate_iban`."""
    return validate_iban(value).valid


def format_iban(value: str) -> str:
    """Return a valid IBAN in print format: groups of four separated by spaces."""
    result = validate_iban(value)
    if not result.valid:
        raise ValueError(f"invalid IBAN: {result.reason}")
    iban = result.iban
    return " ".join(iban[index:index + 4] for index in range(0, len(iban), 4))
