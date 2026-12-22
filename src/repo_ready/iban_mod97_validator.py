"""Deterministic IBAN validation: formatting, country length and Mod-97-10.

An IBAN (ISO 13616) is a string of 15 to 34 alphanumeric characters: a
two-letter country code, two check digits and a country-specific BBAN.  The
check digits are chosen so that the whole IBAN, with the first four characters
moved to the end and letters expanded to numbers (``A`` -> ``10`` ... ``Z`` ->
``35``), is congruent to ``1`` modulo ``97`` (ISO 7064 Mod-97-10).

This module validates an IBAN in three independent steps and reports every
problem it finds instead of stopping at the first one:

* :func:`normalize_iban` -- strip spaces and upper-case the input.
* :func:`check_format` -- character set, length bounds and country code.
* :func:`check_country_length` -- the total length registered for the country.
* :func:`check_mod97` -- the ISO 7064 Mod-97-10 checksum.

:func:`validate_iban` combines them into a :class:`IbanValidation` result.
All functions are pure and deterministic: the same input always yields the
same output, and invalid input is reported through the result object or a
:class:`IbanError` rather than by raising unexpected exceptions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "COUNTRY_LENGTHS",
    "IbanError",
    "IbanValidation",
    "check_country_length",
    "check_format",
    "check_mod97",
    "country_length",
    "is_valid_iban",
    "mod97",
    "normalize_iban",
    "validate_iban",
]

MIN_LENGTH = 15
MAX_LENGTH = 34
CHECK_DIGITS = "0123456789"
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_ALPHANUMERIC = frozenset(CHECK_DIGITS + _LETTERS)

#: Registered IBAN total lengths per ISO 13616 country code.
COUNTRY_LENGTHS: dict[str, int] = {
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


class IbanError(ValueError):
    """Raised when an IBAN cannot be inspected at all (bad argument type)."""


@dataclass(frozen=True)
class IbanValidation:
    """Outcome of :func:`validate_iban`.

    ``iban`` is the normalized IBAN (spaces removed, upper-cased) and
    ``errors`` holds stable, human-readable messages; it is empty exactly when
    ``valid`` is true.  ``country`` is the two-letter country code when the
    input is long enough to carry one, otherwise ``""``.
    """

    iban: str
    country: str = ""
    errors: tuple[str, ...] = field(default=())

    @property
    def valid(self) -> bool:
        """Return whether the IBAN passed every check."""
        return not self.errors


def normalize_iban(iban: str) -> str:
    """Return ``iban`` without spaces and upper-cased.

    Raises :class:`IbanError` for non-strings.
    """
    if not isinstance(iban, str):
        raise IbanError(f"IBAN must be a string, got {type(iban).__name__}")
    return "".join(iban.split()).upper()


def country_length(country: str) -> int | None:
    """Return the registered IBAN length for ``country`` or ``None``."""
    if not isinstance(country, str):
        raise IbanError(
            f"country code must be a string, got {type(country).__name__}"
        )
    return COUNTRY_LENGTHS.get(country.strip().upper())


def check_format(iban: str) -> tuple[str, ...]:
    """Return formatting errors for an already normalized IBAN.

    Checks the character set, the 15..34 length bounds, the two-letter country
    code and the two numeric check digits.  An empty tuple means the shape is
    acceptable; country-specific length is checked by
    :func:`check_country_length`.
    """
    errors: list[str] = []
    if not iban:
        return ("IBAN is empty",)
    if len(iban) < MIN_LENGTH or len(iban) > MAX_LENGTH:
        errors.append(
            f"IBAN length {len(iban)} is outside {MIN_LENGTH}..{MAX_LENGTH}"
        )
    bad = sorted({char for char in iban if char not in _ALPHANUMERIC})
    if bad:
        errors.append("IBAN contains invalid characters: " + "".join(bad))
    if len(iban) >= 2 and not (iban[0] in _LETTERS and iban[1] in _LETTERS):
        errors.append("IBAN country code must be two letters")
    if len(iban) >= 4 and not all(char in CHECK_DIGITS for char in iban[2:4]):
        errors.append("IBAN check digits must be two digits")
    return tuple(errors)


def check_country_length(iban: str) -> tuple[str, ...]:
    """Return errors about the country code and its registered length."""
    if len(iban) < 2:
        return ("IBAN is too short to carry a country code",)
    country = iban[:2]
    if not (country[0] in _LETTERS and country[1] in _LETTERS):
        return ("IBAN country code must be two letters",)
    expected = COUNTRY_LENGTHS.get(country)
    if expected is None:
        return (f"unknown IBAN country code: {country}",)
    if len(iban) != expected:
        return (
            f"IBAN for {country} must be {expected} characters, got {len(iban)}",
        )
    return ()


def mod97(iban: str) -> int:
    """Return the ISO 7064 Mod-97-10 remainder of a normalized IBAN.

    The first four characters are moved to the end and each letter is replaced
    by its two-digit value (``A`` -> ``10`` ... ``Z`` -> ``35``).  Raises
    :class:`IbanError` for non-strings or characters outside ``0-9A-Z``.
    """
    if not isinstance(iban, str):
        raise IbanError(f"IBAN must be a string, got {type(iban).__name__}")
    if len(iban) < 4:
        raise IbanError("IBAN must have at least 4 characters to compute mod-97")
    rearranged = iban[4:] + iban[:4]
    remainder = 0
    for char in rearranged:
        if char in CHECK_DIGITS:
            digits = char
        elif char in _LETTERS:
            digits = str(ord(char) - ord("A") + 10)
        else:
            raise IbanError(f"invalid IBAN character: {char!r}")
        for digit in digits:
            remainder = (remainder * 10 + int(digit)) % 97
    return remainder


def check_mod97(iban: str) -> tuple[str, ...]:
    """Return a checksum error unless the Mod-97-10 remainder is 1."""
    try:
        remainder = mod97(iban)
    except IbanError as error:
        return (str(error),)
    if remainder != 1:
        return (f"IBAN checksum failed: mod-97 remainder is {remainder}, expected 1",)
    return ()


def validate_iban(iban: str) -> IbanValidation:
    """Validate ``iban`` and return every problem found, deterministically.

    The input is normalized first (spaces removed, upper-cased).  Formatting
    errors are reported before country-length and checksum errors, and the
    checksum is only evaluated when the characters are all valid.
    """
    normalized = normalize_iban(iban)
    country = normalized[:2] if len(normalized) >= 2 else ""
    errors = list(check_format(normalized))
    if not errors:
        errors.extend(check_country_length(normalized))
        errors.extend(check_mod97(normalized))
    return IbanValidation(normalized, country, tuple(errors))


def is_valid_iban(iban: str) -> bool:
    """Return whether ``iban`` passes formatting, length and checksum checks."""
    return validate_iban(iban).valid
