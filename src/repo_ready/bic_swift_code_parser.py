"""Parse and validate ISO-9362 BIC/SWIFT codes (8 or 11 characters).

Layout: 4 letters bank code, 2 letters country code, 2 alphanumeric location
code, optional 3 alphanumeric branch code. Input must be an uppercase string
without surrounding whitespace; anything else raises ``BicError``.
An 8-character code is reported with the primary-office branch ``"XXX"``
in ``branch`` while ``has_branch`` is False.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["BicError", "BicCode", "parse_bic", "is_valid_bic"]

_BIC_RE = re.compile(r"^([A-Z]{4})([A-Z]{2})([A-Z0-9]{2})([A-Z0-9]{3})?$")
PRIMARY_BRANCH = "XXX"


class BicError(ValueError):
    """Raised when a BIC/SWIFT code is invalid."""


@dataclass(frozen=True)
class BicCode:
    bank: str
    country: str
    location: str
    branch: str
    has_branch: bool

    @property
    def bic8(self) -> str:
        return self.bank + self.country + self.location

    @property
    def bic11(self) -> str:
        return self.bic8 + self.branch

    @property
    def is_test(self) -> bool:
        """Location code ending in position 2 == '0' denotes a test BIC."""
        return self.location[1] == "0"

    @property
    def is_primary_office(self) -> bool:
        return self.branch == PRIMARY_BRANCH


def parse_bic(code: str) -> BicCode:
    """Parse ``code`` into a ``BicCode`` or raise ``BicError``."""
    if not isinstance(code, str):
        raise BicError("BIC must be a string")
    if len(code) not in (8, 11):
        raise BicError(f"BIC must be 8 or 11 characters, got {len(code)}")
    match = _BIC_RE.fullmatch(code)
    if match is None:
        raise BicError(f"invalid BIC format: {code!r}")
    bank, country, location, branch = match.groups()
    return BicCode(
        bank=bank,
        country=country,
        location=location,
        branch=branch if branch is not None else PRIMARY_BRANCH,
        has_branch=branch is not None,
    )


def is_valid_bic(code: object) -> bool:
    """Return True when ``code`` is a valid BIC; never raises."""
    if not isinstance(code, str):
        return False
    try:
        parse_bic(code)
    except BicError:
        return False
    return True
