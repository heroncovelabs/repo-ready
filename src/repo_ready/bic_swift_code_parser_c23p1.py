"""Parse and validate ISO-9362 BIC/SWIFT codes.

A BIC is either 8 or 11 characters long:

* 4 letters -- institution (bank) code
* 2 letters -- ISO 3166-1 alpha-2 country code
* 2 letters or digits -- location code.  The second character ``0`` marks a
  test BIC.
* optional 3 letters or digits -- branch code.  ``XXX`` designates the
  primary office; an 8-character code has no branch code and also refers to
  the primary office.

Input is accepted case-insensitively and surrounding whitespace is ignored;
the returned fields are always upper case.  Malformed input raises
:class:`ValueError` with a message that names the problem but never echoes
the rejected value.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

PRIMARY_OFFICE_BRANCH = "XXX"
_BIC_RE = re.compile(
    r"\A(?P<bank>[A-Z]{4})(?P<country>[A-Z]{2})(?P<location>[A-Z0-9]{2})"
    r"(?P<branch>[A-Z0-9]{3})?\Z"
)


@dataclass(frozen=True)
class BicCode:
    """The fields of one validated BIC/SWIFT code.

    ``branch_code`` is ``None`` for an 8-character code.  ``is_primary_office``
    is true for 8-character codes and for branch code ``XXX``.
    ``is_test_bic`` is true when the location code's second character is ``0``.
    """

    bank_code: str
    country_code: str
    location_code: str
    branch_code: str | None

    @property
    def bic(self) -> str:
        """The normalized code, 8 or 11 characters long."""
        return self.bank_code + self.country_code + self.location_code + (
            self.branch_code or ""
        )

    @property
    def is_primary_office(self) -> bool:
        """True for an 8-character code or branch code ``XXX``."""
        return self.branch_code is None or self.branch_code == PRIMARY_OFFICE_BRANCH

    @property
    def is_test_bic(self) -> bool:
        """True when the location code marks a test BIC (second char ``0``)."""
        return self.location_code[1] == "0"


def parse_bic(value: str) -> BicCode:
    """Parse and validate one BIC/SWIFT code.

    Raises:
        TypeError: if ``value`` is not a string.
        ValueError: if ``value`` is empty, is not 8 or 11 characters after
            stripping whitespace, or does not match the ISO-9362 layout.
    """
    if not isinstance(value, str):
        raise TypeError("BIC must be a str")
    text = value.strip().upper()
    if not text:
        raise ValueError("BIC must not be empty")
    if len(text) not in (8, 11):
        raise ValueError(
            f"BIC must be 8 or 11 characters, got {len(text)}"
        )
    match = _BIC_RE.match(text)
    if match is None:
        raise ValueError(
            "BIC must be 4 letters (bank), 2 letters (country), "
            "2 alphanumerics (location) and an optional 3 alphanumerics (branch)"
        )
    return BicCode(
        bank_code=match.group("bank"),
        country_code=match.group("country"),
        location_code=match.group("location"),
        branch_code=match.group("branch"),
    )


def is_valid_bic(value: str) -> bool:
    """Return True if ``value`` is a valid BIC/SWIFT code.

    Raises:
        TypeError: if ``value`` is not a string.
    """
    try:
        parse_bic(value)
    except ValueError:
        return False
    return True
