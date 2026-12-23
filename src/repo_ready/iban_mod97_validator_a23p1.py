"""Validate IBAN formatting, country lengths and ISO 7064 Mod-97-10 checksums.

Pure standard library.  :func:`validate_iban` takes an IBAN as text and returns
an :class:`IbanResult` that reports three independent checks:

- ``format_ok``: after normalisation the value is two ASCII letters (country),
  two digits (check digits) and 11 to 30 ASCII letters or digits (BBAN), which
  gives a total length of 15 to 34 characters;
- ``length_ok``: the country code is in :data:`COUNTRY_LENGTHS` and the total
  length equals the length registered for that country;
- ``checksum_ok``: moving the first four characters to the end, replacing each
  letter by its two-digit value (A=10 ... Z=35) and reading the result as an
  integer gives a remainder of 1 modulo 97.

Normalisation removes all whitespace and upper-cases the text, so grouped
(``"DE89 3704 0044 0532 0130 00"``) and lower-case input is accepted.  Non-text
input raises :class:`TypeError`.  Malformed input is never an exception: it is
reported through the result flags, and the checks that cannot be evaluated
are reported as ``False``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "COUNTRY_LENGTHS",
    "IbanResult",
    "is_valid_iban",
    "mod97_remainder",
    "normalize_iban",
    "validate_iban",
]

#: Total IBAN length registered for each supported country code.
COUNTRY_LENGTHS: dict[str, int] = {
    "AT": 20,
    "BE": 16,
    "CH": 21,
    "CZ": 24,
    "DE": 22,
    "DK": 18,
    "ES": 24,
    "FI": 18,
    "FR": 27,
    "GB": 22,
    "GR": 27,
    "HU": 28,
    "IE": 22,
    "IT": 27,
    "LU": 20,
    "NL": 18,
    "NO": 15,
    "PL": 28,
    "PT": 25,
    "SE": 24,
}

_FORMAT_RE = re.compile(r"[A-Z]{2}[0-9]{2}[A-Z0-9]{11,30}")
_MOD97_INPUT_RE = re.compile(r"[0-9A-Z]{5,}")


@dataclass(frozen=True)
class IbanResult:
    """Outcome of :func:`validate_iban`; see the module docstring for the checks."""

    normalized: str
    country: str
    format_ok: bool
    length_ok: bool
    checksum_ok: bool

    @property
    def valid(self) -> bool:
        """Return ``True`` when the format, length and checksum checks all pass."""
        return self.format_ok and self.length_ok and self.checksum_ok


def normalize_iban(value: str) -> str:
    """Return ``value`` without whitespace and upper-cased.

    Raises :class:`TypeError` when ``value`` is not a string.
    """
    if not isinstance(value, str):
        raise TypeError(f"IBAN must be a string, got {type(value).__name__}")
    return "".join(value.split()).upper()


def mod97_remainder(iban: str) -> int:
    """Return the Mod-97-10 remainder of an upper-case alphanumeric IBAN.

    The IBAN is rearranged (first four characters moved to the end) and each
    letter is expanded to its two-digit value before the modulo is taken.  A
    valid IBAN gives a remainder of 1.  Raises :class:`TypeError` for non-text
    input and :class:`ValueError` when the input is shorter than five
    characters or contains anything but ``0-9`` and ``A-Z``.
    """
    if not isinstance(iban, str):
        raise TypeError(f"IBAN must be a string, got {type(iban).__name__}")
    if not _MOD97_INPUT_RE.fullmatch(iban):
        raise ValueError(f"IBAN for checksum must be 5+ characters of 0-9 and A-Z: {iban!r}")
    rearranged = iban[4:] + iban[:4]
    digits = "".join(str(int(char, 36)) for char in rearranged)
    return int(digits) % 97


def validate_iban(value: str) -> IbanResult:
    """Check ``value`` for format, country length and Mod-97-10 checksum."""
    normalized = normalize_iban(value)
    if not _FORMAT_RE.fullmatch(normalized):
        return IbanResult(normalized, "", False, False, False)
    country = normalized[:2]
    expected_length = COUNTRY_LENGTHS.get(country)
    length_ok = expected_length is not None and len(normalized) == expected_length
    checksum_ok = mod97_remainder(normalized) == 1
    return IbanResult(normalized, country, True, length_ok, checksum_ok)


def is_valid_iban(value: str) -> bool:
    """Return ``True`` when :func:`validate_iban` reports a fully valid IBAN."""
    return validate_iban(value).valid
