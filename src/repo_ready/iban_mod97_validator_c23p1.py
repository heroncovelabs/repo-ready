"""Deterministic IBAN validation: format, country length, ISO 7064 Mod 97-10."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "IbanError",
    "IbanResult",
    "COUNTRY_LENGTHS",
    "normalize_iban",
    "compute_check_digits",
    "mod97",
    "is_valid_iban",
    "validate_iban",
]

_LENGTHS = (
    "AD24 AE23 AL28 AT20 AZ28 BA20 BE16 BG22 BH22 BR29 BY28 CH21 CR22 CY28 "
    "CZ24 DE22 DK18 DO28 EE20 EG29 ES24 FI18 FO18 FR27 GB22 GE22 GI23 GL18 "
    "GR27 GT28 HR21 HU28 IE22 IL23 IQ23 IS26 IT27 JO30 KW30 KZ20 LB28 LC32 "
    "LI21 LT20 LU20 LV21 MC27 MD24 ME22 MK19 MR27 MT31 MU30 NL18 NO15 PK24 "
    "PL28 PS29 PT25 QA29 RO24 RS22 SA24 SC31 SE24 SI19 SK24 SM27 ST25 SV28 "
    "TL23 TN24 TR26 UA29 VA22 VG24 XK20"
)

COUNTRY_LENGTHS: dict[str, int] = {t[:2]: int(t[2:]) for t in _LENGTHS.split()}


class IbanError(ValueError):
    """Raised for invalid input to the IBAN helpers."""


@dataclass(frozen=True)
class IbanResult:
    valid: bool
    iban: str
    country: str
    reason: str


def normalize_iban(value: str) -> str:
    """Strip spaces, upper-case; reject non-strings, empty and non-alphanumerics."""
    if not isinstance(value, str):
        raise IbanError("IBAN must be a string")
    text = value.strip().replace(" ", "").upper()
    if not text:
        raise IbanError("IBAN is empty")
    if not all(c.isascii() and c.isalnum() for c in text):
        raise IbanError("IBAN contains invalid characters")
    return text


def mod97(text: str) -> int:
    """Mod 97 of an upper-case alphanumeric string where A=10 .. Z=35."""
    if not isinstance(text, str) or not text:
        raise IbanError("mod97 input must be a non-empty string")
    digits = ""
    for c in text:
        if not (c.isascii() and c.isalnum()) or c.islower():
            raise IbanError(f"invalid character {c!r}")
        digits += str(ord(c) - 55) if c.isalpha() else c
    return int(digits) % 97


def compute_check_digits(country: str, bban: str) -> str:
    """Return the two check digits for a country code and BBAN."""
    if not isinstance(country, str) or len(country) != 2 or not (
        country.isascii() and country.isalpha() and country.isupper()
    ):
        raise IbanError("country must be two upper-case letters")
    if not isinstance(bban, str) or not bban:
        raise IbanError("BBAN must be a non-empty string")
    return f"{98 - mod97(bban + country + '00'):02d}"


def validate_iban(value: str) -> IbanResult:
    """Validate an IBAN; non-string input raises, other problems are reported."""
    if not isinstance(value, str):
        raise IbanError("IBAN must be a string")
    try:
        iban = normalize_iban(value)
    except IbanError as exc:
        return IbanResult(False, "", "", str(exc))
    country = iban[:2]
    if not (country.isalpha() and iban[2:4].isdigit()):
        return IbanResult(False, iban, country, "bad prefix: expected 2 letters and 2 digits")
    expected = COUNTRY_LENGTHS.get(country)
    if expected is None:
        return IbanResult(False, iban, country, "unknown country")
    if len(iban) != expected:
        return IbanResult(
            False, iban, country, f"wrong length: expected {expected}, got {len(iban)}"
        )
    if iban[2:4] in ("00", "01", "99"):
        return IbanResult(False, iban, country, "invalid check digits")
    if mod97(iban[4:] + iban[:4]) != 1:
        return IbanResult(False, iban, country, "checksum mismatch")
    return IbanResult(True, iban, country, "ok")


def is_valid_iban(value: str) -> bool:
    """Boolean form of :func:`validate_iban`."""
    return validate_iban(value).valid
