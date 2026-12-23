"""Parse and validate ISO-9362 BIC/SWIFT codes.

A BIC is either 8 or 11 characters long:

* 4 letters  - institution (bank) code
* 2 letters  - ISO 3166-1 alpha-2 country code
* 2 alnum    - location code; the second character ``0`` marks a test BIC
* 3 alnum    - optional branch code (8-character codes have none)

Input is stripped of surrounding whitespace and upper-cased before validation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["BicParseError", "BicCode", "parse_bic"]

_BANK_RE = re.compile(r"[A-Z]{4}")
_COUNTRY_RE = re.compile(r"[A-Z]{2}")
_LOCATION_RE = re.compile(r"[A-Z0-9]{2}")
_BRANCH_RE = re.compile(r"[A-Z0-9]{3}")

_VALID_LENGTHS = (8, 11)


class BicParseError(ValueError):
    """Raised when a BIC/SWIFT code is malformed."""


@dataclass(frozen=True)
class BicCode:
    """Decomposed BIC/SWIFT code.

    ``branch_code`` is ``None`` for 8-character codes. ``is_primary_office``
    is true when the branch code is ``XXX``; it is false for 8-character codes.
    ``is_test`` is true when the location code's second character is ``0``.
    """

    bic: str
    bank_code: str
    country_code: str
    location_code: str
    branch_code: str | None

    @property
    def is_primary_office(self) -> bool:
        return self.branch_code == "XXX"

    @property
    def is_test(self) -> bool:
        return self.location_code[1] == "0"


def parse_bic(value: object) -> BicCode:
    """Parse and validate a BIC/SWIFT code.

    Raises ``BicParseError`` for non-string input, empty input, wrong length,
    or any field with characters outside its allowed set.
    """
    if not isinstance(value, str):
        raise BicParseError(f"BIC must be a string, got {type(value).__name__}")
    code = value.strip().upper()
    if not code:
        raise BicParseError("BIC must not be empty")
    if len(code) not in _VALID_LENGTHS:
        raise BicParseError(
            f"BIC must be 8 or 11 characters, got {len(code)} in {code!r}"
        )

    bank = code[0:4]
    country = code[4:6]
    location = code[6:8]
    branch: str | None = code[8:11] if len(code) == 11 else None

    if not _BANK_RE.fullmatch(bank):
        raise BicParseError(f"bank code must be 4 letters, got {bank!r}")
    if not _COUNTRY_RE.fullmatch(country):
        raise BicParseError(f"country code must be 2 letters, got {country!r}")
    if not _LOCATION_RE.fullmatch(location):
        raise BicParseError(f"location code must be 2 alphanumerics, got {location!r}")
    if branch is not None and not _BRANCH_RE.fullmatch(branch):
        raise BicParseError(f"branch code must be 3 alphanumerics, got {branch!r}")

    return BicCode(
        bic=code,
        bank_code=bank,
        country_code=country,
        location_code=location,
        branch_code=branch,
    )
